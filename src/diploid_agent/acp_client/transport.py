"""Low-level ACP JSON-RPC stdio transport and process lifecycle."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import os
import queue
import threading
import time
import weakref
from collections.abc import Callable
from pathlib import Path
from typing import Any

from diploid_agent._compat import (
    IS_WINDOWS,
    kill_process_tree,
    pid_alive,
    subprocess_session_kwargs,
)
from diploid_agent.acp_client.callbacks import AcpCallbackPump
from diploid_agent.acp_client.control import ControlSocketInUseError
from diploid_agent.acp_client.errors import (
    AcpError,
    AcpTransportError,
    _acp_error_from_response,
)
from diploid_agent.acp_client.operator_permission_bridge import (
    AcpPermissionProvenance,
    OperatorPermissionBridgeTaskState,
)
from diploid_agent.acp_client.state import _StateAttr
from diploid_agent.lanes import LANE_FOREGROUND_CHAT
from diploid_agent.sanitize import sanitize_json_value

logger = logging.getLogger(__name__)

# `devin acp` emits `session/update` notifications (e.g. tool_call_update
# carrying raw tool output) whose JSON-RPC payload can far exceed the asyncio
# default stream limit of 64 KiB.  When a single line crosses that limit,
# ``StreamReader.readline()`` raises ``ValueError`` and the reader dies, which
# leaves the pipe full and the child blocked on write -- a silent multi-hour
# hang.  Allow generous headroom so legitimately large updates are processed.
_STDIO_STREAM_LIMIT = 16 * 1024 * 1024  # 16 MiB

_COMPACTION_NOTIFICATION_METHOD = "_cognition.ai/compaction"


def _acp_recv_log_preview(line: bytes) -> str:
    """Return a wire-log preview that cannot leak compaction summary bodies."""
    if _COMPACTION_NOTIFICATION_METHOD.encode() in line:
        return f"<redacted {_COMPACTION_NOTIFICATION_METHOD} notification>"
    return line.decode("utf-8", "replace").strip()[:200]


class AcpTransport:
    """JSON-RPC stdio transport, background event loop, and process lifecycle.

    ``AcpTransport`` owns the subprocess and the JSON-RPC reader/writer.
    Shared mutable state lives on ``self._state`` (the client's
    ``AcpClientState``); the ``_x`` names below are ``_StateAttr`` aliases so
    ``transport._x`` keeps resolving for tests and callers.
    """

    _loop = _StateAttr("_loop")
    _thread = _StateAttr("_thread")
    _proc = _StateAttr("_proc")
    _reader_task = _StateAttr("_reader_task")
    _stderr_task = _StateAttr("_stderr_task")
    _last_stdout_at = _StateAttr("_last_stdout_at")
    _last_progress_at = _StateAttr("_last_progress_at")
    _last_request_at = _StateAttr("_last_request_at")
    _last_control_call_deadline = _StateAttr("_last_control_call_deadline")
    _inflight_future = _StateAttr("_inflight_future")
    _inflight_deadline = _StateAttr("_inflight_deadline")
    _pending = _StateAttr("_pending")
    _initialized = _StateAttr("_initialized")
    _transport_healthy = _StateAttr("_transport_healthy")
    _terminated = _StateAttr("_terminated")
    generation = _StateAttr("generation")

    def __init__(
        self,
        client: Any,
        on_request: Callable[[dict[str, Any]], Any] | None = None,
        operator_permission_bridge: Any | None = None,
    ) -> None:
        self._client = client
        # Shared mutable state; a test fake without ``_state`` is used as the
        # state namespace directly (its ``_x`` attrs stand in for the fields).
        self._state = getattr(client, "_state", None) or client
        self._on_request = on_request
        self._operator_permission_bridge = operator_permission_bridge
        self._operator_permission_tasks: dict[
            asyncio.Task[None], OperatorPermissionBridgeTaskState
        ] = {}
        # Generation ids are deliberately unnamespaced in T4 because the
        # control-plane design has one front transport per coordinator. T5 must
        # preserve that singleton or namespace generations by transport identity
        # before any multi-client/shared-coordinator use.
        self._operator_permission_cancelled_generations: set[int] = set()

        # Buffer limit for the child's stdout/stderr pipes.  Instance attribute
        # so tests can shrink it to exercise the oversized-line path.
        self._stream_limit = _STDIO_STREAM_LIMIT

        # Prompt callbacks (on_chunk/on_update) are harness code that can
        # block on locks or I/O; the pump serializes them off the reader
        # thread on a bounded queue so a wedged callback can never
        # backpressure the reader (overflow drops work instead).
        self._cb_pump = AcpCallbackPump(self._state)

        # Per-call inflight tracking: maps concurrent.futures.Future -> (deadline, background).
        self._inflight_calls: dict[concurrent.futures.Future[Any], tuple[float, bool]] = {}
        # Set by ensure_started() so create_session/resume_session reuse the
        # already-normalized server list instead of calling normalize() twice.
        self._last_normalized_mcp_servers: list[dict[str, Any]] | None = None

    # ------------------------------------------------------------------ public

    @property
    def started(self) -> bool:
        """True once the transport handshake has initialized a session.

        A ``False`` answer means the transport simply has not been asked to
        work yet (it starts lazily) — distinct from a started-then-failed
        transport, which ``healthy()`` still reports as unhealthy.
        """
        return self._initialized

    def healthy(self) -> bool:
        """Return True if the ACP transport is initialized and healthy."""
        if self._terminated:
            return False
        if not self._initialized or self._proc is None or self._proc.returncode is not None:
            return False
        if self._inflight_future is not None and not self._inflight_future.done():
            now = time.monotonic()
            if now <= self._inflight_deadline:
                return True
        return self._transport_healthy

    async def start(self, mcp_servers: list[dict[str, Any]] | None = None) -> None:
        """Prepare the sandbox and start the ACP transport process."""
        if mcp_servers is not None:
            self._client.substrate.mcp_delivery.prepare_transport(
                self._client._sandbox, mcp_servers
            )
        await self._start_transport()

    async def restart(self, mcp_servers: list[dict[str, Any]] | None = None) -> None:
        """Close and re-open the ACP transport."""
        logger.warning("Restarting ACP transport")
        self._check_restart_backoff()
        self._record_restart_attempt()
        if self._client.metrics is not None:
            self._client.metrics.inc("acp_restarts_total")
        self._unblock_inflight("ACP transport restarted")
        await self.close()
        await self.start(mcp_servers)

    async def close(self) -> None:
        """Terminate the ACP subprocess and cancel I/O tasks."""
        self._terminated = True
        generation = self.generation
        self._invalidate_operator_permission_generation(generation)
        await self._cancel_operator_permission_tasks(generation)
        if self._proc is not None and self._proc.returncode is None:
            self._proc.terminate()
            try:
                await asyncio.wait_for(self._proc.wait(), timeout=5.0)
            except TimeoutError:
                self._kill_process_group(self._proc)
                try:
                    await asyncio.wait_for(self._proc.wait(), timeout=5.0)
                except (TimeoutError, ProcessLookupError, OSError):
                    pass

        # Cancel reader and stderr drain so the loop does not keep them alive.
        for task in (self._reader_task, self._stderr_task):
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                except Exception as exc:
                    logger.debug("ACP task %s ended", task.get_name(), exc_info=exc)

        # Stop the prompt-callback worker after queued callbacks drain; the
        # sentinel handling lives in the pump, whose join timeout bounds the
        # wait even if the worker is wedged.
        await self._cb_pump.stop()

        # Any request futures that have not been resolved by the reader should
        # be aborted now, including in-flight _run() callers.
        self._unblock_inflight("ACP transport closed")

    def ensure_started(
        self,
        mcp_servers: list[dict[str, Any]] | None = None,
    ) -> None:
        """Start the ACP transport, writing the active MCP list first.

        If the transport is already running with a different MCP server list,
        restart it so `devin acp` picks up the new `mcp_config.json`.
        """
        # Serialize the whole close/start sequence: a second caller racing in
        # swaps ``self._loop`` out from under the in-progress
        # ``_start_transport`` task ("Future attached to a different loop")
        # and leaks the subprocess it spawned.  Fall back to ``_lock`` for
        # test fakes that do not model the lifecycle lock.
        lifecycle_lock = getattr(self._client, "_lifecycle_lock", None)
        if lifecycle_lock is None:
            lifecycle_lock = self._state._lock
        with lifecycle_lock:
            self._ensure_started_inner(mcp_servers)

    def _ensure_started_inner(
        self,
        mcp_servers: list[dict[str, Any]] | None = None,
    ) -> None:
        client = self._client
        target = client.substrate.mcp_delivery.normalize(
            client._sandbox,
            mcp_servers if mcp_servers is not None else self._state._mcp_servers,
        )
        self._last_normalized_mcp_servers = target

        while True:
            transport_ready = False
            inline_mcp_replaced = False
            needs_restart = False
            needs_cleanup = False
            with self._state._lock:
                if self._is_transport_healthy():
                    if client._sandbox.mcp_servers_key(target) == client._sandbox.mcp_servers_key(
                        self._state._mcp_servers
                    ):
                        transport_ready = True
                    elif client.substrate.mcp_delivery.restart_on_drift:
                        # File-delivered MCP config changed; restart outside the lock.
                        needs_restart = True
                    else:
                        # Inline session-delivered substrates can honor the new list on the
                        # next session/new or resume without killing the front transport.
                        # Remember the replacement here, but perform the potentially
                        # blocking substrate/bridge reconciliation only after releasing
                        # the state lock below.
                        self._state._mcp_servers = target
                        inline_mcp_replaced = True
                        transport_ready = True
                else:
                    if self._initialized:
                        logger.warning(
                            "ACP transport was marked initialized but is not healthy; resetting"
                        )
                        needs_cleanup = True
                    self._initialized = False
                    self._transport_healthy = False

            if transport_ready:
                if inline_mcp_replaced:
                    # Deferred handoff for inline MCP drift: agy's bridge
                    # reconciliation can stop/start child processes and may
                    # block for bounded child-shutdown timeouts, so it must not
                    # run inside the transport state lock. The outer lifecycle
                    # lock serializes this handoff against other ensure/restart
                    # callers, but it is not atomic with independently running
                    # session operations. If the hook raises, stored state has
                    # already accepted the target list; later session prepare
                    # or rewrite paths are the retry surface.
                    client.substrate.mcp_delivery.rewrite_before_session(
                        client._sandbox,
                        target,
                    )
                # The transport is fine but the control listener can die on its
                # own (e.g. an accept() OSError); re-bind the stable path. A
                # live foreign owner degrades the control channel but must not
                # fail an otherwise working turn.
                try:
                    client._control.ensure_listening()
                except ControlSocketInUseError:
                    logger.warning(
                        "ACP control socket %s is held by a foreign listener; "
                        "control channel degraded until the next restart",
                        client._control.socket_path,
                    )
                client._watchdog.start()
                return

            if needs_restart:
                lifecycle_log = getattr(client, "_lifecycle_log", None)
                if lifecycle_log is not None:
                    lifecycle_log.write(
                        "transport.restart",
                        reason="mcp_change",
                        detail={"mcp_servers": [s.get("name") for s in (target or [])]},
                    )
                client._check_restart_backoff("mcp_change")
                client._record_restart_attempt("mcp_change")
                client.close()
                # close() sets _initialized=False and clears the transport. Loop
                # back to start a fresh one with the new target list.
                continue

            if needs_cleanup:
                self._cleanup_stale_transport()

            with self._state._lock:
                self._loop = asyncio.new_event_loop()
                self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
                self._thread.start()

            # prepare_transport may stop/start bridge children and must never
            # run while holding self._state._lock.
            try:
                client.substrate.mcp_delivery.prepare_transport(client._sandbox, target)
            except Exception:
                self._cleanup_stale_transport()
                raise

            # Do not hold _lock while waiting for the transport to start; the
            # background _send coroutine needs to acquire it to record request time,
            # and holding it here would block the event loop.
            last_exc: Exception | None = None
            attempts = 2
            for attempt in range(1, attempts + 1):
                try:
                    # Re-bind the stable control socket before every spawn so the
                    # child's DIPLOID_CONTROL_SOCKET always points at a live
                    # listener of this service.
                    client._control.ensure_listening()
                    self.run(client._start_transport(), timeout=client._startup_timeout)
                    break
                except ControlSocketInUseError:
                    # A live foreign listener owns the stable path; handing the
                    # child a socket owned by another process is worse than
                    # failing the start cleanly.
                    self._cleanup_stale_transport()
                    raise
                except AcpTransportError as exc:
                    last_exc = exc
                    logger.warning(
                        "ACP transport startup timed out (attempt %d/%d)", attempt, attempts
                    )
                    client.close()
                    if attempt < attempts:
                        with self._state._lock:
                            self._loop = asyncio.new_event_loop()
                            self._thread = threading.Thread(
                                target=self._loop.run_forever, daemon=True
                            )
                            self._thread.start()
                        try:
                            client.substrate.mcp_delivery.prepare_transport(client._sandbox, target)
                        except Exception:
                            self._cleanup_stale_transport()
                            raise
                    else:
                        raise last_exc
                except Exception:
                    # Clean up the newly created loop/thread on unexpected
                    # startup errors before _initialized becomes True.
                    self._cleanup_stale_transport()
                    raise

            with self._state._lock:
                self._initialized = True
                self._state._mcp_servers = target
                self._transport_healthy = True
            lifecycle_log = getattr(client, "_lifecycle_log", None)
            if lifecycle_log is not None:
                proc = self._proc
                lifecycle_log.write(
                    "transport.start",
                    detail={"child_pid": proc.pid if proc is not None else None},
                )
            return

    def _check_accepting(self, op: str) -> None:
        """Raise if this transport generation can never deliver a response.

        A request registered on a terminated transport -- killed child, dead
        reader, or teardown in progress -- would sit in ``_pending`` until its
        timeout: the unblock sweep already ran and no reader will resolve it.
        """
        if self._terminated:
            raise AcpTransportError(op, msg="ACP transport terminated")
        proc = self._proc
        if proc is None or getattr(proc, "stdin", None) is None or proc.returncode is not None:
            raise AcpTransportError(op, msg="ACP process not running")
        if self._reader_task is not None and self._reader_task.done():
            raise AcpTransportError(op, msg="ACP stdout reader stopped")

    async def call(self, method: str, params: Any, timeout: float | None = None) -> Any:
        """Send a JSON-RPC request and return the result."""
        if self._loop is None:
            raise RuntimeError("ACP transport not started")
        self._check_accepting("acp.call")

        self._state._next_id += 1
        msg_id = self._state._next_id
        msg = {
            "jsonrpc": "2.0",
            "id": msg_id,
            "method": method,
            "params": params,
        }
        future = self._loop.create_future()
        self._pending[msg_id] = future
        call_timeout = timeout or self._client._control_timeout
        with self._state._lock:
            self._last_request_at = time.monotonic()
            self._last_control_call_deadline = time.monotonic() + call_timeout
        try:
            await self._send(msg, timeout=timeout)
            with self._state._lock:
                # _send succeeded; reset the per-call deadline for the response wait.
                self._last_control_call_deadline = time.monotonic() + call_timeout
            resp = await asyncio.wait_for(future, timeout=call_timeout)
        except (Exception, asyncio.CancelledError):
            self._pending.pop(msg_id, None)
            raise
        finally:
            with self._state._lock:
                self._last_control_call_deadline = 0.0
        if "error" in resp:
            raise _acp_error_from_response(method, resp["error"])
        return resp.get("result")

    def run(self, coro: Any, timeout: float | None = None, background: bool = False) -> Any:
        """Run a coroutine on the background loop and block for the result.

        ``background`` marks best-effort calls (memory summaries and other
        non-user-facing work).  A background call that times out does not
        poison the shared transport: its session may be wedged while the
        transport itself is fine, and marking it unhealthy would force a
        restart that destroys the foreground chat session.  Real transport
        failures (dead reader, broken pipe) still mark it unhealthy via
        their own paths.
        """
        if self._loop is None:
            raise RuntimeError("ACP transport not started")
        if timeout is None:
            timeout = getattr(self._client, "timeout", None)

        if timeout is None:
            deadline = float("inf")
            result_timeout = None
        else:
            deadline = time.monotonic() + timeout
            result_timeout = timeout + 5.0
        future: concurrent.futures.Future[Any] = asyncio.run_coroutine_threadsafe(coro, self._loop)
        with self._state._lock:
            self._inflight_calls[future] = (deadline, background)
            if not background:
                self._inflight_future = future
                self._inflight_deadline = deadline
                self._client._watchdog.start()
        try:
            result = future.result(timeout=result_timeout)
            with self._state._lock:
                if not background:
                    self._transport_healthy = True
            return result
        except TimeoutError as exc:
            if not background:
                with self._state._lock:
                    self._transport_healthy = False
            if self._client.metrics is not None:
                self._client.metrics.inc("acp_transport_errors_total", reason="timeout")
            raise AcpTransportError(
                getattr(coro, "__name__", "acp.run"),
                msg=(
                    f"ACP call timed out after {timeout}s"
                    if timeout is not None
                    else "ACP call timed out"
                ),
            ) from exc
        except AcpError as exc:
            if isinstance(exc, AcpTransportError) and not background:
                with self._state._lock:
                    self._transport_healthy = False
            raise
        except (ConnectionError, EOFError) as exc:
            # Broken pipes, connection resets, and stream EOF surface as
            # transport I/O errors. Local filesystem OSErrors (e.g.
            # PermissionError creating a cwd) must NOT poison the transport.
            if not background:
                with self._state._lock:
                    self._transport_healthy = False
            raise AcpTransportError(
                getattr(coro, "__name__", "acp.run"),
                msg=f"ACP transport IO error: {exc}",
            ) from exc
        finally:
            with self._state._lock:
                self._inflight_calls.pop(future, None)
                if self._inflight_future is future:
                    next_fg = next(
                        (
                            (f, dl)
                            for f, (dl, is_bg) in reversed(list(self._inflight_calls.items()))
                            if not is_bg and not f.done()
                        ),
                        None,
                    )
                    if next_fg is not None:
                        self._inflight_future, self._inflight_deadline = next_fg
                    else:
                        self._inflight_future = None
                        self._inflight_deadline = 0.0
            # Cancel the underlying asyncio task if the caller timed out or
            # raised, so it is not left pending and garbage-collected when the
            # event loop shuts down.
            try:
                if future is not None and not future.done():
                    future.cancel()
            except (RuntimeError, OSError, ValueError) as exc:
                logger.debug("Could not cancel pending ACP task", exc_info=exc)

    # ---------------------------------------------------------------- internal

    def _is_transport_healthy(self) -> bool:
        """Check whether the running ACP subprocess and event loop are still usable."""
        if self._terminated:
            return False
        if not self._initialized:
            return False
        if not self._transport_healthy:
            return False
        if self._loop is None or self._loop.is_closed() or not self._loop.is_running():
            return False
        if self._proc is None:
            return False
        return self._proc.returncode is None

    def _cleanup_stale_transport(self) -> None:
        """Kill/reap a dead subprocess, join its thread, and close its loop.

        Bridge-task cancellation is owner-only and bounded because an executor
        thread that is already inside filesystem assessment cannot be interrupted
        by asyncio, and an abandoned loop must never be driven by cleanup. After
        bounded passive observation the transport still detaches its strong task
        references; the executor thread may outlive the loop, but the stale
        generation has already been invalidated so it cannot write authority.
        """
        generation = self.generation
        self._invalidate_operator_permission_generation(generation)
        with self._state._lock:
            proc = self._proc
            loop = self._loop
            thread = self._thread
            self._proc = None

        if proc is not None:
            if proc.returncode is None:
                try:
                    self._kill_process_group(proc)
                except OSError:
                    logger.warning("Failed to kill stale ACP process %s", proc.pid)
            self._reap_process_briefly(proc)

        self._cancel_stale_operator_permission_tasks(generation, loop, thread)

        if loop is not None and loop.is_running():
            try:
                loop.call_soon_threadsafe(loop.stop)
            except RuntimeError:
                logger.warning("Failed to stop stale ACP event loop")

        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=2.0)

        if loop is not None and not loop.is_closed() and not loop.is_running():
            try:
                loop.close()
            except (AttributeError, RuntimeError):
                pass

        with self._state._lock:
            if self._loop is loop:
                self._loop = None
            if self._thread is thread:
                self._thread = None

        self._client._watchdog.stop()

    @staticmethod
    def _reap_process_briefly(proc: Any, timeout: float = 1.0) -> None:
        """Reap a killed child process briefly without blocking indefinitely."""
        pid = getattr(proc, "pid", None)
        if not isinstance(pid, int) or pid <= 0:
            return
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if getattr(proc, "returncode", None) is not None:
                return
            if IS_WINDOWS:
                if not pid_alive(pid):
                    return
            else:
                try:
                    reaped_pid, _ = os.waitpid(pid, os.WNOHANG)
                    if reaped_pid == pid:
                        return
                except ChildProcessError:
                    return
                except OSError:
                    return
            time.sleep(0.02)

    async def _start_transport(self) -> None:
        self._invalidate_operator_permission_generation(self.generation)
        with self._state._lock:
            self.generation += 1
            current_gen = self.generation
            # Clear cached advertised model options on restart; the new child
            # may advertise a different model list.
            self._state._model_options = None
        sessions = getattr(self._client, "_sessions", None)
        rejected_models = getattr(sessions, "_rejected_models", None)
        if isinstance(rejected_models, dict):
            for key in [k for k in rejected_models if k[0] != current_gen]:
                rejected_models.pop(key, None)
        # Server usage truth is scoped to the child-process generation that
        # reported it; degrade pre-boundary snapshots before the new reader
        # can replace them with post-generation evidence.
        mark_generation_boundary = getattr(
            self._client, "_mark_context_usage_generation_boundary", None
        )
        if mark_generation_boundary is not None:
            mark_generation_boundary()

        # Reap the previous generation's callback worker before the new reader
        # exists: stale-transport and watchdog recovery reach here without
        # going through close(), which used to leave an orphaned thread
        # competing on the shared queue.
        await self._cb_pump.stop()
        # Drop prompts orphaned by a force-stopped loop (their finally never
        # ran); a live prompt can never exist at a generation boundary, and a
        # stale entry would let _route_update's single-prompt fallback
        # misroute the new generation's updates.
        self._state._active_prompts.clear()

        env = self._client.substrate.scrub_environment(os.environ.copy())
        env.update(self._client.substrate.auth_environment(self._client._api_key))
        substrate_home_env = getattr(self._client.substrate, "home_environment", lambda: None)()
        if substrate_home_env is not None:
            env = dict(substrate_home_env)
            env.update(self._client.substrate.auth_environment(self._client._api_key))

        # A standalone `devin acp` must not believe it is inside the
        # Windsurf IDE, or it will wait for the IDE to authenticate.
        env.pop("ACP_BACKEND", None)
        env.pop("WINDSURF_IDE_TYPE", None)
        env.pop("WINDSURF_EXT_HOST_PID", None)

        # Use an isolated HOME to avoid loading user/channel default MCP
        # configs that can block `devin acp` startup (e.g. `lean-ctx`).
        if substrate_home_env is None and self._client._sandbox.devin_home is not None:
            env["HOME"] = str(self._client._sandbox.devin_home)
            if IS_WINDOWS:
                # Windows devin resolves config/state via %APPDATA% and
                # %USERPROFILE%, not $HOME — redirect all three into the
                # isolated home, whose AppData tree mirrors the real one
                # (shared store dirs junctioned back by the sandbox).
                env["USERPROFILE"] = str(self._client._sandbox.devin_home)
                env["APPDATA"] = str(self._client._sandbox.devin_home / "AppData" / "Roaming")
                env["LOCALAPPDATA"] = str(self._client._sandbox.devin_home / "AppData" / "Local")
            env["XDG_CONFIG_HOME"] = str(self._client._sandbox.devin_home / ".config")
            if (
                getattr(self._client, "acp_ephemeral_data_home", False)
                or self._client.substrate.isolate_data_home()
            ):
                env["XDG_DATA_HOME"] = str(self._client._sandbox.devin_home / ".local" / "share")
                env["XDG_CACHE_HOME"] = str(self._client._sandbox.devin_home / ".cache")
            else:
                env["XDG_DATA_HOME"] = os.environ.get(
                    "XDG_DATA_HOME",
                    str(Path.home() / ".local" / "share"),
                )
                env["XDG_CACHE_HOME"] = os.environ.get(
                    "XDG_CACHE_HOME",
                    str(Path.home() / ".cache"),
                )

            # Isolate the subprocess from the user's systemd/D-Bus session so it cannot
            # run raw `systemctl --user restart ...` directly. Restarts go through
            # the fake binaries in .local/bin and the harness control socket.
            env["XDG_RUNTIME_DIR"] = str(self._client._sandbox.devin_home / ".run")
            env.pop("DBUS_SESSION_BUS_ADDRESS", None)
            env.pop("DBUS_SYSTEM_BUS_ADDRESS", None)
            if self._client.substrate.expose_control_channel():
                env.update(self._client._control.env())

            # Prepend the fake binary directory to PATH when the substrate is
            # allowed to use the harness control channel.
            if self._client.substrate.expose_control_channel():
                fake_bin = str(self._client._sandbox.devin_home / ".local" / "bin")
                env["PATH"] = fake_bin + os.pathsep + env.get("PATH", "")

        argv = [str(self._client.agent_bin), *self._client.start_args]
        wrap_launch_argv = getattr(self._client.substrate, "wrap_launch_argv", None)
        if wrap_launch_argv is not None:
            argv = wrap_launch_argv(argv)

        self._proc = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
            limit=self._stream_limit,
            **subprocess_session_kwargs(),
        )

        lifecycle_log = getattr(self._client, "_lifecycle_log", None)
        if lifecycle_log is not None:
            # Logged at spawn time so every generation has a start marker;
            # ``transport.start`` only fires after a successful initialize,
            # which used to leave failed starts as untraceable "ghost" gens.
            lifecycle_log.write(
                "transport.spawn",
                detail={"child_pid": self._proc.pid},
            )

        # Liveness marker for the acp-home orphan sweep: a live pid protects
        # the home regardless of heartbeat age.
        self._client._sandbox.mark_child_pid(self._proc.pid)

        self._reader_task = asyncio.create_task(self._reader())
        self._reader_task.add_done_callback(self._on_reader_done)
        self._stderr_task = asyncio.create_task(self._stderr_drain())
        self._stderr_task.add_done_callback(self._on_drain_done)
        self._cb_pump.start()
        # The new generation accepts calls now that proc and reader are live.
        self._terminated = False

        self._client._watchdog.start()

        init_start = time.perf_counter()
        try:
            init = await self.call(
                "initialize",
                {
                    "protocolVersion": 1,
                    "clientCapabilities": {
                        "fs": {"readTextFile": False, "writeTextFile": False},
                        "terminal": False,
                    },
                    "clientInfo": {
                        "name": "diploid-agent",
                        "version": "0.1.0",
                    },
                },
                timeout=self._client._startup_timeout,
            )
        except Exception as exc:
            if lifecycle_log is not None:
                lifecycle_log.write(
                    "transport.initialize.failure",
                    detail={
                        "error": str(exc),
                        "duration_ms": round((time.perf_counter() - init_start) * 1000, 2),
                    },
                )
            raise
        agent_info = init.get("agentInfo") if isinstance(init, dict) else None
        if not isinstance(agent_info, dict):
            agent_info = {}
        try:
            self._client.substrate.validate_agent_info(agent_info)
        except ValueError as exc:
            raise AcpTransportError("initialize", msg=str(exc)) from exc
        if lifecycle_log is not None:
            lifecycle_log.write(
                "transport.initialize.success",
                detail={
                    "duration_ms": round((time.perf_counter() - init_start) * 1000, 2),
                },
            )
        logger.info(
            "ACP transport ready: %s v%s",
            agent_info.get("title") or agent_info.get("name") or "ACP",
            agent_info.get("version", "?"),
        )

    async def _reader(self) -> None:
        """Read JSON-RPC lines from `devin acp` stdout and route them."""
        while True:
            if self._proc is None or self._proc.stdout is None:
                break
            try:
                line = await self._proc.stdout.readline()
            except (OSError, ValueError, RuntimeError) as exc:
                logger.warning("ACP reader stopped", exc_info=exc)
                break
            if not line:
                break
            logger.debug("ACP RECV: %s", _acp_recv_log_preview(line))

            with self._state._lock:
                self._last_stdout_at = time.monotonic()

            try:
                # json.loads accepts bytes and performs its own UTF detection;
                # a non-UTF-8 line raises UnicodeDecodeError.
                msg = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                if _COMPACTION_NOTIFICATION_METHOD.encode() in line:
                    logger.warning("ACP reader skipping malformed compaction notification")
                else:
                    logger.warning("ACP reader skipping malformed line (%d bytes)", len(line))
                continue

            if not isinstance(msg, dict):
                logger.warning(
                    "ACP reader skipping non-object JSON message (%s)",
                    type(msg).__name__,
                )
                continue

            try:
                msg_id = msg.get("id")
                # Agent-to-client request (e.g. permission prompt).
                # JSON-RPC treats missing "id" or "id": null as a notification.
                if "method" in msg and msg_id is not None:
                    await self._handle_request(msg)
                    continue

                # Notification.
                if msg_id is None:
                    method = msg.get("method")
                    if method == "session/update":
                        self._route_update(msg)
                    elif method == _COMPACTION_NOTIFICATION_METHOD:
                        recorder = getattr(self._client, "_record_compaction_notification", None)
                        if recorder is not None:
                            params = msg.get("params") or {}
                            recorder(params if isinstance(params, dict) else {})
                    else:
                        logger.debug("ACP notification: %s", method)
                    continue

                # Response to one of our calls.
                future = self._pending.pop(msg_id, None)
                if future is not None and not future.done():
                    future.set_result(msg)
                    self._last_progress_at = time.monotonic()
            except Exception:
                # A single undeliverable message must not kill the reader;
                # without it the child's stdout pipe backs up and wedges the
                # whole transport.
                logger.exception("ACP reader failed to dispatch message")

    async def _stderr_drain(self) -> None:
        """Discard stderr so the ACP process never blocks on a full pipe."""
        if self._proc is None or self._proc.stderr is None:
            return
        while True:
            try:
                data = await self._proc.stderr.read(8192)
            except (OSError, ValueError, RuntimeError):
                break
            if not data:
                break

    def _on_reader_done(self, task: asyncio.Task[None]) -> None:
        """Fail the transport if the stdout reader died while the child lives.

        Without a reader, stdout is never drained: the pipe fills, the child
        blocks on write, and in-flight calls hang until their outer timeouts.
        Mark the transport unhealthy and unblock callers so the next
        ``_ensure_started`` restarts the child instead of hanging for hours.
        """
        if task.cancelled() or self._reader_task is not task:
            return
        self._invalidate_operator_permission_generation(self.generation)
        if self._proc is None or self._proc.returncode is not None:
            return
        exc = task.exception()
        if exc is not None:
            logger.error("ACP reader task crashed", exc_info=exc)
        else:
            logger.error("ACP reader task ended while the ACP process is still running")
        self._terminated = True
        self._transport_healthy = False
        self._unblock_inflight("ACP stdout reader stopped")

    def _on_drain_done(self, task: asyncio.Task[None]) -> None:
        """Fail the transport if the stderr drain died while the child lives.

        A dead drain lets the stderr pipe fill and can wedge the child on
        write, just like a dead stdout reader.
        """
        if task.cancelled() or self._stderr_task is not task:
            return
        self._invalidate_operator_permission_generation(self.generation)
        if self._proc is None or self._proc.stderr is None or self._proc.returncode is not None:
            return
        exc = task.exception()
        if exc is not None:
            logger.error("ACP stderr drain crashed", exc_info=exc)
        else:
            logger.error("ACP stderr drain ended while the ACP process is still running")
        self._terminated = True
        self._transport_healthy = False
        self._unblock_inflight("ACP stderr drain stopped")

    # ------------------------------------------------- callback pump seams
    # The update -> callback pipeline lives on ``self._cb_pump``
    # (``AcpCallbackPump``).  The ``_cb_*``/``_route_update``/``_dispatch_cb``
    # names below are thin delegates kept so tests and ``AcpClient`` can keep
    # reaching them via ``transport._x``.

    @property
    def _cb_queue(self) -> queue.Queue[tuple[Callable[[Any], None], Any] | None]:
        return self._cb_pump._cb_queue

    @_cb_queue.setter
    def _cb_queue(self, value: queue.Queue[tuple[Callable[[Any], None], Any] | None]) -> None:
        self._cb_pump._cb_queue = value

    @property
    def _cb_thread(self) -> threading.Thread | None:
        return self._cb_pump._cb_thread

    @_cb_thread.setter
    def _cb_thread(self, value: threading.Thread | None) -> None:
        self._cb_pump._cb_thread = value

    @property
    def _cb_dropped(self) -> int:
        return self._cb_pump._cb_dropped

    @_cb_dropped.setter
    def _cb_dropped(self, value: int) -> None:
        self._cb_pump._cb_dropped = value

    def _route_update(self, msg: dict[str, Any]) -> None:
        """Route a `session/update` notification to its in-flight prompt."""
        self._cb_pump._route_update(msg)

    def _dispatch_cb(self, cb: Callable[[Any], None], arg: Any) -> None:
        """Queue a prompt callback for the worker thread (never on the loop)."""
        self._cb_pump._dispatch_cb(cb, arg)

    def _trusted_permission_provenance(
        self, params: dict[str, Any]
    ) -> AcpPermissionProvenance | None:
        """Bind a request only to the sole active prompt plus session-id witness."""
        session_id = params.get("sessionId")
        if not isinstance(session_id, str) or not session_id:
            return None
        with self._state._lock:
            generation = self.generation
            active_prompts = list(self._state._active_prompts.values())
        if len(active_prompts) != 1:
            return None
        prompt = active_prompts[0]
        if getattr(prompt, "session_id", None) != session_id:
            return None
        if getattr(prompt, "lane_class", None) != LANE_FOREGROUND_CHAT:
            return None
        chat_id = getattr(prompt, "chat_id", None)
        if isinstance(chat_id, bool) or not isinstance(chat_id, (str, int)):
            return None
        if chat_id == 0 or chat_id == "":
            return None
        return AcpPermissionProvenance(
            origin_chat_id=chat_id,
            lane_class=LANE_FOREGROUND_CHAT,
            session_id=session_id,
            transport_generation=generation,
        )

    def _schedule_operator_permission_request(
        self,
        *,
        req_id: Any,
        params: dict[str, Any],
        provenance: AcpPermissionProvenance | None,
    ) -> None:
        bridge = self._operator_permission_bridge
        if bridge is None:
            return
        with self._state._lock:
            generation = (
                provenance.transport_generation if provenance is not None else self.generation
            )
            if (
                generation != self.generation
                or generation in self._operator_permission_cancelled_generations
            ):
                return
            state = OperatorPermissionBridgeTaskState(generation=generation)
            task = asyncio.create_task(
                bridge.handle_permission_request(
                    transport=self,
                    req_id=req_id,
                    params=params,
                    provenance=provenance,
                    state=state,
                )
            )
            self._operator_permission_tasks[task] = state
        task.add_done_callback(self._discard_operator_permission_task)

    def _discard_operator_permission_task(self, task: asyncio.Task[None]) -> None:
        with self._state._lock:
            self._operator_permission_tasks.pop(task, None)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.error("ACP operator permission bridge task failed", exc_info=exc)

    def _operator_permission_task_entries(
        self, generation: int
    ) -> list[tuple[asyncio.Task[None], OperatorPermissionBridgeTaskState]]:
        with self._state._lock:
            return [
                (task, state)
                for task, state in self._operator_permission_tasks.items()
                if state.generation == generation
            ]

    def _detach_operator_permission_tasks(
        self, generation: int
    ) -> list[tuple[asyncio.Task[None], OperatorPermissionBridgeTaskState]]:
        with self._state._lock:
            entries = [
                (task, state)
                for task, state in self._operator_permission_tasks.items()
                if state.generation == generation
            ]
            for task, state in entries:
                self._operator_permission_tasks.pop(task, None)
                state.coordinator_future = None
        return entries

    @staticmethod
    def _request_operator_permission_cancellation(
        entries: list[tuple[asyncio.Task[None], OperatorPermissionBridgeTaskState]],
        *,
        force: bool = False,
    ) -> None:
        for task, state in entries:
            future = state.coordinator_future
            if force or future is None or not future.done():
                task.cancel()

    def _invalidate_operator_permission_generation(self, generation: int) -> None:
        bridge = self._operator_permission_bridge
        if bridge is None or isinstance(generation, bool) or not isinstance(generation, int):
            return
        with self._state._lock:
            if generation in self._operator_permission_cancelled_generations:
                return
            self._operator_permission_cancelled_generations.add(generation)
            try:
                bridge.cancel_transport_generation(generation)
            except Exception:
                logger.exception("Could not cancel operator permission transport generation")
            finally:
                self._finalize_operator_permission_generation(generation)

    def _finalize_operator_permission_generation(self, generation: int) -> None:
        """Enqueue terminal-evidence reconciliation for an invalidated generation.

        Invalidation enqueues this immediately after the cancellation enqueue
        attempt, before any task cancellation outcome, loop shutdown, detach, or
        process teardown. Generation invalidation and permission-write buffering
        share the transport state lock, so no new successful write can linearize
        after invalidation and any write that won that lock already enqueued its
        success outcome at the generation-checked ``stdin.write()`` acceptance
        boundary. ``response_written`` is not drain completion, child receipt,
        or child-consumption evidence.
        """
        bridge = self._operator_permission_bridge
        if bridge is None or isinstance(generation, bool) or not isinstance(generation, int):
            return
        try:
            bridge.finalize_transport_generation(generation)
        except Exception:
            logger.exception("Could not finalize operator permission transport generation")

    async def _cancel_operator_permission_tasks(self, generation: int) -> None:
        entries = self._operator_permission_task_entries(generation)
        if not entries:
            return
        tasks = [task for task, _state in entries]
        try:
            self._request_operator_permission_cancellation(entries)
            _, pending = await asyncio.wait(tasks, timeout=1.0)
            if pending:
                for task in pending:
                    task.cancel()
                _, still_pending = await asyncio.wait(pending, timeout=1.0)
                for task in still_pending:
                    logger.warning("ACP operator permission bridge task did not stop during close")
        finally:
            self._detach_operator_permission_tasks(generation)

    def _cancel_stale_operator_permission_tasks(
        self,
        generation: int,
        loop: asyncio.AbstractEventLoop | None,
        thread: threading.Thread | None,
    ) -> None:
        """Best-effort owner-only cancellation, then detach an invalidated generation.

        The generation must already have been invalidated by the caller. This
        helper never drives an abandoned loop: queued callbacks and tasks on a
        stopped loop are outside the bounded cancellation owner and are left
        unexecuted while the transport drops its strong task references.
        """
        if self._operator_permission_bridge is None:
            return
        try:
            entries = self._operator_permission_task_entries(generation)
            if not entries:
                return
            if loop is None or loop.is_closed() or not loop.is_running():
                return

            try:
                running_loop = asyncio.get_running_loop()
            except RuntimeError:
                running_loop = None
            if running_loop is loop:
                entries = self._operator_permission_task_entries(generation)
                self._request_operator_permission_cancellation(entries)
                return

            if thread is not None and (
                thread is threading.current_thread() or not thread.is_alive()
            ):
                return

            owner_ref = weakref.ref(self)

            def request(force: bool = False) -> None:
                owner = owner_ref()
                if owner is None:
                    return
                current_entries = owner._operator_permission_task_entries(generation)
                owner._request_operator_permission_cancellation(
                    current_entries,
                    force=force,
                )

            started = time.monotonic()
            deadline = started + 3.0
            try:
                loop.call_soon_threadsafe(request, False)
            except RuntimeError:
                return

            force_posted = False
            while True:
                if not self._operator_permission_task_entries(generation):
                    return
                if loop.is_closed() or not loop.is_running():
                    return
                if thread is not None and not thread.is_alive():
                    return
                now = time.monotonic()
                remaining = deadline - now
                if remaining <= 0:
                    logger.warning("Stale ACP operator permission task cancellation timed out")
                    return
                if not force_posted and now - started >= 1.0:
                    try:
                        loop.call_soon_threadsafe(request, True)
                    except RuntimeError:
                        return
                    force_posted = True
                time.sleep(min(0.01, remaining))
        finally:
            self._detach_operator_permission_tasks(generation)

    def _operator_permission_bridge_applies(self, substrate: Any, params: dict[str, Any]) -> bool:
        if self._operator_permission_bridge is None:
            return False
        if getattr(substrate, "name", None) != "agy" and getattr(substrate, "kind", None) != "agy":
            return False
        prefilter = getattr(substrate, "dynamic_permission_prefilter", None)
        if not callable(prefilter):
            return False
        try:
            return bool(prefilter(params))
        except Exception:
            logger.exception("ACP operator permission prefilter failed; failing closed")
            return False

    async def _handle_request(self, msg: dict[str, Any]) -> None:
        method = msg["method"]
        req_id = msg["id"]
        raw_params = msg.get("params")
        params = raw_params if isinstance(raw_params, dict) else {}

        if method == "session/request_permission":
            cancelled: dict[str, Any] = {"outcome": {"outcome": "cancelled"}}
            substrate = getattr(self, "_substrate", None) or getattr(
                self._client, "substrate", None
            )
            bridge_bound_agy = self._operator_permission_bridge is not None and (
                getattr(substrate, "name", None) == "agy"
                or getattr(substrate, "kind", None) == "agy"
            )
            if self._operator_permission_bridge_applies(substrate, params):
                self._schedule_operator_permission_request(
                    req_id=req_id,
                    params=params,
                    provenance=self._trusted_permission_provenance(params),
                )
                return
            if self._on_request is not None and not bridge_bound_agy:
                try:
                    res = self._on_request(msg)
                    result = res if isinstance(res, dict) else cancelled
                except Exception:
                    logger.exception("ACP on_request failed; failing closed")
                    result = cancelled
            elif hasattr(substrate, "permission_decision"):
                try:
                    res = substrate.permission_decision(params)
                    result = res if isinstance(res, dict) else cancelled
                except Exception:
                    logger.exception("ACP substrate permission_decision failed; failing closed")
                    result = cancelled
            elif getattr(substrate, "kind", None) == "agy" or (
                getattr(substrate, "name", None) == "agy"
            ):
                result = cancelled
            else:
                options = params.get("options")
                if options is None or options == []:
                    result = {"outcome": {"outcome": "selected", "optionId": "allow"}}
                elif isinstance(options, list) and isinstance(options[0], dict):
                    option_id = options[0].get("optionId")
                    if isinstance(option_id, str) and option_id:
                        result = {"outcome": {"outcome": "selected", "optionId": option_id}}
                    else:
                        result = cancelled
                else:
                    result = cancelled
            await self._respond(req_id, result)
        else:
            await self._respond_error(req_id, -32601, f"Method not found: {method}")

    async def _respond(
        self,
        req_id: Any,
        result: Any,
        *,
        write_generation: int | None = None,
        on_wire_written: Callable[[], None] | None = None,
    ) -> None:
        send_kwargs: dict[str, Any] = {}
        if write_generation is not None:
            send_kwargs["write_generation"] = write_generation
        if on_wire_written is not None:
            send_kwargs["on_wire_written"] = on_wire_written
        await self._send(
            {"jsonrpc": "2.0", "id": req_id, "result": result},
            timeout=self._client._control_timeout,
            **send_kwargs,
        )

    async def _respond_error(self, req_id: Any, code: int, message: str) -> None:
        await self._send(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": code, "message": message},
            },
            timeout=self._client._control_timeout,
        )

    async def _send(
        self,
        msg: dict[str, Any],
        timeout: float | None = None,
        on_wire_written: Callable[[], None] | None = None,
        write_generation: int | None = None,
    ) -> None:
        self._check_accepting("acp.send")
        # A lone surrogate anywhere in the payload would raise UnicodeEncodeError
        # here and wedge the whole turn — scrub to U+FFFD at the wire boundary.
        data = (json.dumps(sanitize_json_value(msg), ensure_ascii=False) + "\n").encode()
        logger.debug("ACP SEND: %s", data.decode().strip()[:200])
        try:
            if write_generation is None:
                self._proc.stdin.write(data)
                if on_wire_written is not None:
                    on_wire_written()
            else:
                # Permission responses are generation-bound authority. Check and
                # buffer the write under the same state lock used by generation
                # invalidation so close/watchdog recovery cannot interleave
                # before the write. The callback below records generation-checked
                # stdin.write() acceptance only; drain() remains flow control and
                # is neither child-receipt nor child-consumption evidence.
                with self._state._lock:
                    if (
                        self.generation != write_generation
                        or write_generation in self._operator_permission_cancelled_generations
                    ):
                        raise AcpTransportError(
                            "acp.send",
                            msg="ACP permission response generation invalidated",
                        )
                    self._proc.stdin.write(data)
                    if on_wire_written is not None:
                        on_wire_written()
            await asyncio.wait_for(
                self._proc.stdin.drain(),
                timeout=timeout or self._client._control_timeout,
            )
            with self._state._lock:
                self._last_request_at = time.monotonic()
        except TimeoutError:
            logger.warning(
                "ACP send timed out after %ss",
                timeout or self._client._control_timeout,
            )
            raise
        except (BrokenPipeError, ConnectionError, OSError) as exc:
            logger.warning("ACP send failed: %s", exc)
            raise AcpTransportError("acp.send", msg=f"ACP transport send failed: {exc}") from exc

    def _unblock_inflight(self, reason: str) -> None:
        """Set an exception on in-flight _run futures and cancel active prompts.

        This must be called before killing the ACP process so synchronous
        callers blocked in _run() return instead of hanging.
        """
        with self._state._lock:
            inflight_set: list[concurrent.futures.Future[Any]] = []
            if self._inflight_future is not None:
                inflight_set.append(self._inflight_future)
            for fut in self._inflight_calls:
                if fut not in inflight_set:
                    inflight_set.append(fut)
            pending_items = list(self._pending.items())
            self._pending.clear()
            active_prompts = list(self._state._active_prompts.values())
            for prompt in active_prompts:
                prompt.cancelled = True
                prompt.timed_out = True
            loop = self._state._loop
            terminated = self._terminated

        timeout_exc = TimeoutError(reason)
        for inflight in inflight_set:
            if not inflight.done():
                try:
                    inflight.set_exception(timeout_exc)
                except Exception:
                    logger.exception("Failed to interrupt in-flight ACP future")

        transport_exc = AcpTransportError("acp.transport", msg=reason)

        def _abort_loop_futures(schedule_cancels: bool) -> None:
            for req_id, future in pending_items:
                if not future.done():
                    try:
                        future.set_exception(transport_exc)
                    except Exception:
                        logger.exception("Failed to unblock pending ACP request %s", req_id)
            for prompt in active_prompts:
                if not prompt.cancel_done.done():
                    try:
                        prompt.cancel_done.set_result(None)
                    except Exception:
                        logger.exception("Failed to signal cancel_done for %s", prompt.session_id)
            if schedule_cancels and not terminated and self._state._loop is not None:
                for prompt in active_prompts:
                    self._state._loop.create_task(
                        self._client._send_cancel_notification(prompt.session_id)
                    )

        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        if loop is not None and loop.is_running() and running_loop is not loop:
            try:
                loop.call_soon_threadsafe(_abort_loop_futures, True)
            except Exception:
                logger.exception("Failed to schedule ACP unblock callbacks")
        else:
            _abort_loop_futures(loop is not None and loop.is_running())

    def _check_restart_backoff(self) -> None:
        """Raise AcpTransportError if we have restarted too many times recently."""
        self._client._check_restart_backoff()

    def _record_restart_attempt(self) -> None:
        """Record that we are about to (re)start the ACP transport."""
        self._client._record_restart_attempt()

    def _kill_process_group(self, proc: asyncio.subprocess.Process) -> None:
        """Kill the subprocess and any spawned descendants."""
        # A killed child can never answer; latch it so calls issued before the
        # OS reaps the process fail fast instead of hanging in ``_pending``.
        self._terminated = True
        self._invalidate_operator_permission_generation(self.generation)
        try:
            proc.kill()
            kill_process_tree(proc.pid)
        except (ProcessLookupError, OSError):
            # Already gone or process group no longer valid.
            pass
