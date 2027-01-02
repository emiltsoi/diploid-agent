"""Harness-owned restart-continuation runner.

The wake queue only leases and orders work. This runner owns the continuation
lifecycle itself: validate the armed row, dedupe against the terminal journal,
execute deterministic probes harness-side, deliver the visible report, append
terminal evidence, and only then complete the wake. Model-shaped judgement is
not part of outcome selection.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from diploid_agent._compat import kill_process_tree, safe_dir_name, subprocess_session_kwargs
from diploid_agent.acp_client.utils import _normalize_model, _resolve_agent_bin
from diploid_agent.config import AgySettingsConfig, Config
from diploid_agent.engine import TurnRequest
from diploid_agent.lanes import LANE_CONTINUATION_OR_RESUMED
from diploid_agent.models import WakeEvent
from diploid_agent.runtime.continuation_journal import ContinuationJournal
from diploid_agent.runtime.continuation_probes import CONTINUATION_PROBE_NAMES
from diploid_agent.runtime.restart import (
    CONTINUATION_REPORT_SHAPE,
    CONTINUATION_WITNESSES,
    RESTART_CONTINUE_REASON,
)

logger = logging.getLogger(__name__)

_MIN_LEASE_REMAINING_SECONDS = 30.0
_PROBE_TIMEOUT_SECONDS = 5.0
_MCP_TOTAL_PROBE_TIMEOUT_SECONDS = 20.0


def _agy_continuation_start_args(*, terminal_sandbox: bool) -> list[str]:
    args = ["acp", "--process-per-session"]
    if terminal_sandbox:
        args.append("--sandbox")
    args += ["--disable-telemetry", "--include-default-customizations=false"]
    return args


def _agy_continuation_settings(*, terminal_sandbox: bool) -> AgySettingsConfig | None:
    """Minimal native settings payload for an unsandboxed continuation child."""
    return None if terminal_sandbox else AgySettingsConfig(enableTerminalSandbox=False)


def _substrate_kind(engine_config: Any) -> str:
    substrate = getattr(engine_config, "substrate", None)
    return str(getattr(substrate, "kind", "devin") or "devin")


def _normalize_health_host(listen_host: str) -> str:
    """Normalize bind-all and loopback listen addresses to ``localhost``."""
    raw = (listen_host or "").strip()
    if raw in ("", "0.0.0.0", "::", "[::]", "127.0.0.1", "::1", "[::1]"):
        return "localhost"
    if ":" in raw and not raw.startswith("["):
        return f"[{raw}]"
    return raw


def continuation_child_start_args(
    model: str, *, substrate_kind: str = "devin", agy_terminal_sandbox: bool = True
) -> list[str]:
    """Argv for the structurally constrained continuation formatter child."""
    if substrate_kind == "agy":
        return _agy_continuation_start_args(terminal_sandbox=agy_terminal_sandbox)
    return ["acp", "--agent-type", "summarizer", "--model", _normalize_model(model)]


def continuation_child_engine_config(engine_config):
    """Dedicated child config: constrained child, ephemeral data home, no fallback."""
    kind = _substrate_kind(engine_config)
    substrate = getattr(engine_config, "substrate", None)
    sandbox = bool(getattr(substrate, "agy_terminal_sandbox", True))
    update: dict[str, Any] = {
        "start_args": continuation_child_start_args(
            engine_config.model,
            substrate_kind=kind,
            agy_terminal_sandbox=sandbox,
        ),
        "acp_ephemeral_data_home": True,
        "permission_mode": "normal",
    }
    # The constrained formatter child keeps its own trust shape: per-seat
    # operator agy settings do not inherit into it. An unsandboxed child still
    # carries the minimal native disable declaration so its launch policy stays
    # internally consistent.
    if kind == "agy" and substrate is not None:
        child_settings = _agy_continuation_settings(terminal_sandbox=sandbox)
        if getattr(substrate, "agy_settings", None) is not None or child_settings is not None:
            update["substrate"] = substrate.model_copy(update={"agy_settings": child_settings})
    return engine_config.model_copy(update=update)


class ContinuationRunner:
    """Execute armed ``restart_continue`` wake rows under harness ownership."""

    def __init__(
        self,
        *,
        config: Config,
        wake_queue: Any,
        continuation_journal: ContinuationJournal,
        outbox: Any,
        runtime_api: Any,
        incidents: Any,
        service_active_fn: Callable[[str], tuple[bool, dict[str, Any]]],
        child_engine_factory: Callable[[], Any],
        now_fn: Callable[[], float] = time.time,
    ) -> None:
        self._config = config
        self._wake_queue = wake_queue
        self._journal = continuation_journal
        self._outbox = outbox
        self._runtime_api = runtime_api
        self._incidents = incidents
        self._service_active_fn = service_active_fn
        self._child_engine_factory = child_engine_factory
        self._now = now_fn

    def run(self, row: WakeEvent) -> None:
        """Run one leased continuation row with per-chat serialization preserved."""
        manager = getattr(self._runtime_api, "instance_manager", None)
        if manager is None:
            self._run_serialized(row)
            return
        if not manager.acquire(row.chat_id):
            retry_after = row.payload.get("retry_after", 30.0)
            self._wake_queue.defer(row.id, retry_after=retry_after)
            return
        try:
            self._run_serialized(row)
        finally:
            manager.release(row.chat_id)

    def _run_serialized(self, row: WakeEvent) -> None:
        """Run one leased continuation row through its terminal lifecycle."""
        now = self._now()
        self._validate_row_state(row, now)
        expiry = row.payload["expiry"]
        if expiry <= now:
            self._close_expired(row, expiry, now)
            return

        terminal = self._journal.terminal_outcome(row.id)
        if terminal is not None:
            self._close_duplicate_visible(row, terminal)
            return

        lease_remaining = self._lease_remaining(row, now)
        if lease_remaining is not None and lease_remaining < _MIN_LEASE_REMAINING_SECONDS:
            # Do not start a bounded but multi-step lifecycle inside a lease that
            # is already nearly gone. Deferral is contention, not a failure.
            self._wake_queue.defer(row.id, retry_after=_MIN_LEASE_REMAINING_SECONDS)
            return

        started = time.monotonic()
        probes = self._execute_intent_probes(row)
        probe_outcome = (
            "cleared" if all(result["ok"] for result in probes.values()) else "escalated"
        )
        lease_remaining_before_child = self._lease_remaining(row, self._now())
        report_text, child_evidence = self._format_report_with_child(
            row, probe_outcome, probes, lease_remaining_before_child
        )
        outcome = probe_outcome if child_evidence["accepted"] else "escalated"
        if not child_evidence["accepted"]:
            report_text = self._render_report(row, outcome, probes)
            report_text += "\n- child_report: FAILED — " + child_evidence["detail"][:160]
        delivery = self._deliver_report(row, report_text, outcome=outcome)
        evidence = {
            "service": row.payload.get("service"),
            "witness": row.payload.get("witness"),
            "intent": row.payload.get("intent"),
            "probes": probes,
            "child_report": child_evidence,
            "probe_duration_ms": round((time.monotonic() - started) * 1000, 3),
            "report": {
                "shape": CONTINUATION_REPORT_SHAPE,
                "chars": len(report_text),
                "outcome": outcome,
            },
            "report_acceptance": delivery,
            "lease_remaining_seconds": lease_remaining,
            "overlap_prevention": (
                "single event-bus dispatch thread + harness instance lock + per-chat serialization"
            ),
            "execution_bounding": (
                "serialized; child budget is recomputed after probes and does not claim strict lease proof"
            ),
        }
        try:
            self._journal.append_terminal(
                row.id,
                outcome,
                chat_id=row.chat_id,
                restart_nonce=row.payload.get("restart_nonce"),
                evidence=evidence,
                now=self._now(),
            )
        except Exception:
            self._record_runner_incident(
                row,
                "evidence_failed",
                f"{row.payload.get('service')}: terminal evidence write failed for {row.id}",
            )
            raise
        # Completion is strictly after durable terminal evidence. If the process
        # dies in the seam before this line, a later lease expiry may duplicate the
        # visible report, but must never silently lose the outcome.
        self._wake_queue.complete(row.id)

    def _validate_row_state(self, row: WakeEvent, now: float) -> None:
        if row.reason != RESTART_CONTINUE_REASON:
            raise ValueError(f"continuation runner received wrong reason {row.reason!r}")
        if not row.ready:
            raise ValueError(f"continuation wake {row.id} is dormant; refusing execution")
        if row.scheduled_at > now:
            raise ValueError(f"continuation wake {row.id} is not due")
        if row.leased_until is not None and row.leased_until <= now:
            raise ValueError(f"continuation wake {row.id} lease expired before execution")
        if not isinstance(row.payload.get("service"), str) or not row.payload.get("service"):
            raise ValueError(f"continuation wake {row.id} has no service")
        if not isinstance(row.payload.get("restart_nonce"), str) or not row.payload.get(
            "restart_nonce"
        ):
            raise ValueError(f"continuation wake {row.id} has no restart nonce")
        if row.payload.get("witness") not in CONTINUATION_WITNESSES:
            raise ValueError(f"continuation wake {row.id} has invalid witness provenance")
        if not isinstance(row.payload.get("expiry"), (int, float)):
            raise TypeError(f"continuation wake {row.id} has no numeric expiry")

    def _lease_remaining(self, row: WakeEvent, now: float) -> float | None:
        if row.leased_until is None:
            return None
        return max(0.0, row.leased_until - now)

    def _close_expired(self, row: WakeEvent, expiry: float, now: float) -> None:
        try:
            self._journal.append_terminal(
                row.id,
                "expired",
                chat_id=row.chat_id,
                restart_nonce=row.payload.get("restart_nonce"),
                evidence={
                    "service": row.payload.get("service"),
                    "witness": row.payload.get("witness"),
                    "expiry": expiry,
                    "expired_before": "execution",
                    "validated_at": now,
                },
                now=now,
            )
        except Exception:
            self._record_runner_incident(
                row,
                "evidence_failed",
                f"{row.payload.get('service')}: expired evidence write failed for {row.id}",
            )
            raise
        self._wake_queue.complete(row.id)

    def _close_duplicate_visible(self, row: WakeEvent, terminal: dict[str, Any]) -> None:
        text = (
            f"[restart-continuation] duplicate suppressed for "
            f"{row.payload.get('service')}: terminal outcome "
            f"{terminal.get('outcome')} is already recorded for {row.id}."
        )
        self._deliver_report(row, text, outcome="duplicate_visible")
        self._wake_queue.complete(row.id)

    def dead_letter(self, row: WakeEvent, *, last_error: str | None = None) -> bool:
        """Own one quarantined continuation inline: escalation, then terminal evidence.

        Returns True when this call created the terminal ``dead_lettered`` row.
        Existing terminal evidence wins and never produces another logical
        escalation. The deterministic incident id is keyed by wake id, so a
        crash/retry seam may duplicate transport delivery but not the logical
        incident. The row is already quarantined/removed by the wake queue; this
        method never re-arms or re-fires it.
        """
        existing = self._journal.terminal_outcome(row.id)
        if existing is not None:
            return False
        service = row.payload.get("service")
        incident_id = f"restart-continuation-dead-letter-{row.id}"
        incident_created = False
        if self._incidents is not None and hasattr(self._incidents, "record_if_absent"):
            _incident, incident_created = self._incidents.record_if_absent(
                incident_id,
                plugin="self_management",
                phase="restart_continuation",
                error=f"{service}: continuation dead-lettered for {row.id}: {last_error or 'unknown'}",
                action="dead_lettered",
                chat_id=row.chat_id,
            )
        text = (
            f"[restart-continuation escalation] {service}: dead_lettered\n"
            f"- wake: {row.id}\n"
            f"- attempts: {row.attempts}\n"
            f"- error: {(last_error or 'unknown')[:160]}\n"
            "- no automatic re-fire will be attempted"
        )
        delivery = self._deliver_report(row, text, outcome="dead_lettered")
        evidence = {
            "service": service,
            "witness": row.payload.get("witness"),
            "attempts": row.attempts,
            "last_error": last_error,
            "incident": {"id": incident_id, "created": incident_created},
            "delivery": delivery,
            "no_refire": True,
        }
        _terminal, created = self._journal.append_terminal(
            row.id,
            "dead_lettered",
            chat_id=row.chat_id,
            restart_nonce=row.payload.get("restart_nonce"),
            evidence=evidence,
            now=self._now(),
        )
        return created

    def reconcile_dead_letters(self, *, limit: int = 20) -> dict[str, int]:
        """Bounded backstop for quarantined continuation rows missing evidence."""
        counts = {"scanned": 0, "reconciled": 0, "already_terminal": 0, "errors": 0}
        rows = [
            row
            for row in self._wake_queue.quarantined()
            if row.get("reason") == RESTART_CONTINUE_REASON
        ]
        for data in rows[-limit:]:
            counts["scanned"] += 1
            wake_id = str(data.get("id") or "")
            if not wake_id:
                continue
            if self._journal.terminal_outcome(wake_id) is not None:
                counts["already_terminal"] += 1
                continue
            # Crash ambiguity is live-wins: a row present in both the live queue
            # and the quarantine file is still owned by normal wake recovery,
            # not dead-letter classification.
            if self._wake_queue.get(wake_id) is not None:
                counts.setdefault("live_ambiguous", 0)
                counts["live_ambiguous"] += 1
                continue
            try:
                event = WakeEvent.from_dict(data)
                if self.dead_letter(event, last_error=data.get("last_error")):
                    counts["reconciled"] += 1
            except Exception:
                counts["errors"] += 1
                logger.warning(
                    "Failed to reconcile continuation dead letter %s", wake_id, exc_info=True
                )
        return counts

    def _execute_intent_probes(self, row: WakeEvent) -> dict[str, dict[str, Any]]:
        intent = row.payload.get("intent")
        probe_names = intent.get("probes") if isinstance(intent, dict) else None
        if not isinstance(probe_names, list) or not probe_names:
            return {
                "intent": {
                    "ok": False,
                    "detail": "missing or malformed continuation intent probes",
                    "evidence": {"intent": intent},
                }
            }
        results: dict[str, dict[str, Any]] = {}
        for name in probe_names:
            if name not in CONTINUATION_PROBE_NAMES:
                results[str(name)] = {
                    "ok": False,
                    "detail": "unknown continuation probe",
                    "evidence": {"probe": name},
                }
                continue
            started = time.monotonic()
            try:
                ok, detail, evidence = self._execute_probe(str(name), row)
            except Exception as exc:  # noqa: BLE001 — probe failure is evidence, never runner death
                ok, detail, evidence = False, f"probe raised: {exc}", {"exception": str(exc)}
            results[str(name)] = {
                "ok": ok,
                "detail": detail,
                "evidence": evidence,
                "duration_ms": round((time.monotonic() - started) * 1000, 3),
            }
        return results

    def _execute_probe(self, name: str, row: WakeEvent) -> tuple[bool, str, dict[str, Any]]:
        service = str(row.payload.get("service") or "")
        if name == "health_endpoint":
            return self._probe_health_endpoint()
        if name == "service_active":
            active, evidence = self._service_active_fn(service)
            return active, "service is active" if active else "service is not active", evidence
        if name == "mcp_tools_loaded":
            return self._probe_mcp_tools_loaded(row.chat_id)
        return False, "unknown continuation probe", {"probe": name}

    def _probe_health_endpoint(self) -> tuple[bool, str, dict[str, Any]]:
        host = _normalize_health_host(self._config.harness.listen_host)
        port = self._config.harness.listen_port
        url = f"http://{host}:{port}/health"
        try:
            import httpx
        except Exception as exc:  # noqa: BLE001
            return False, f"HTTP client unavailable: {exc}", {"url": url, "error": str(exc)}

        # The continuation is armed immediately at boot while uvicorn is still
        # finishing lifespan startup. Retry inside one small deterministic probe
        # budget instead of converting that startup race into a false escalation.
        deadline = time.monotonic() + _PROBE_TIMEOUT_SECONDS
        attempts = 0
        while True:
            attempts += 1
            try:
                response = httpx.get(url, timeout=1.0)
                try:
                    body = response.json()
                except Exception:  # noqa: BLE001
                    body = {"unparseable_body": response.text[:500]}
                status = body.get("status") if isinstance(body, dict) else None
                ok = response.status_code == 200 and status == "ok"
                if ok or time.monotonic() >= deadline:
                    detail = "health endpoint is ok" if ok else f"health endpoint status={status!r}"
                    return (
                        ok,
                        detail,
                        {
                            "url": url,
                            "status_code": response.status_code,
                            "body_status": status,
                            "components": body.get("components")
                            if isinstance(body, dict)
                            else None,
                            "attempts": attempts,
                            "timeout_seconds": _PROBE_TIMEOUT_SECONDS,
                        },
                    )
            except Exception as exc:  # noqa: BLE001
                if time.monotonic() >= deadline:
                    return (
                        False,
                        f"health endpoint unreachable: {exc}",
                        {
                            "url": url,
                            "error": str(exc),
                            "attempts": attempts,
                            "timeout_seconds": _PROBE_TIMEOUT_SECONDS,
                        },
                    )
            time.sleep(0.2)

    def _mcp_probe_cwd(self, chat_id: str) -> Path:
        chat_dir_fn = getattr(self._runtime_api, "chat_dir", None)
        if callable(chat_dir_fn):
            return Path(chat_dir_fn(chat_id))
        return Path(self._config.harness.sessions_root) / safe_dir_name(chat_id)

    def _probe_one_mcp_server(
        self,
        server: dict[str, Any],
        chat_id: str,
        timeout: float,
    ) -> dict[str, Any]:
        """Handshake one rendered stdio MCP server and enumerate its tools."""
        name = str(server.get("name") or "")
        command = str(server.get("command") or "")
        args = [str(arg) for arg in server.get("args") or []]
        evidence: dict[str, Any] = {
            "name": name,
            "command": command,
            "args_count": len(args),
            "timeout_seconds": timeout,
        }
        if not name or not command:
            evidence["error"] = "invalid MCP server definition"
            return evidence

        raw_env = server.get("env") or []
        env_pairs: dict[str, str] = {}
        if isinstance(raw_env, dict):
            env_pairs = {str(k): str(v) for k, v in raw_env.items()}
        else:
            for entry in raw_env:
                if isinstance(entry, str) and "=" in entry:
                    key, value = entry.split("=", 1)
                    env_pairs[key] = value
        env = os.environ.copy()
        env.update(env_pairs)
        evidence["env_keys"] = sorted(env_pairs)

        cwd = self._mcp_probe_cwd(chat_id)
        evidence["cwd"] = str(cwd)
        if not cwd.is_dir():
            evidence["error"] = "chat cwd does not exist"
            return evidence

        requests = [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "diploid-continuation-probe", "version": "1"},
                },
            },
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        ]
        wire = "".join(json.dumps(request) + "\n" for request in requests)
        proc = None
        responses: dict[int, dict[str, Any]] = {}
        protocol_errors = 0
        terminated_by_probe = False
        try:
            proc = subprocess.Popen(
                [command, *args],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                cwd=cwd,
                env=env,
                **subprocess_session_kwargs(),
            )
            line_queue: queue.Queue[str | None] = queue.Queue()

            def _reader() -> None:
                assert proc.stdout is not None
                try:
                    for raw_line in proc.stdout:
                        line_queue.put(raw_line)
                finally:
                    line_queue.put(None)

            threading.Thread(target=_reader, daemon=True, name="mcp-probe-reader").start()
            if proc.stdin is not None:
                try:
                    proc.stdin.write(wire)
                    proc.stdin.flush()
                except OSError:
                    pass
                finally:
                    try:
                        proc.stdin.close()
                    except OSError:
                        pass

            deadline = time.monotonic() + timeout
            timed_out = False
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    break
                try:
                    line = line_queue.get(timeout=remaining)
                except queue.Empty:
                    timed_out = True
                    break
                if line is None:
                    break
                if not line.strip():
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    protocol_errors += 1
                    continue
                if isinstance(msg, dict) and isinstance(msg.get("id"), int):
                    responses[msg["id"]] = msg
                    if 1 in responses and 2 in responses:
                        break

            if timed_out:
                try:
                    kill_process_tree(proc.pid)
                except Exception:  # noqa: BLE001
                    proc.kill()
                try:
                    proc.wait(timeout=1.0)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("MCP probe cleanup wait failed: %s", exc)
                evidence["error"] = "MCP probe timed out"
                return evidence

            # Give the child a brief window to exit on its own; terminate servers
            # that stay alive after answering tools/list instead of hanging.
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                terminated_by_probe = True
                try:
                    proc.terminate()
                    proc.wait(timeout=1.0)
                except Exception:  # noqa: BLE001
                    try:
                        kill_process_tree(proc.pid)
                    except Exception:  # noqa: BLE001
                        proc.kill()
                    try:
                        proc.wait(timeout=1.0)
                    except Exception as exc:  # noqa: BLE001
                        logger.debug("MCP probe terminate wait failed: %s", exc)
        except Exception as exc:  # noqa: BLE001
            if proc is not None and proc.poll() is None:
                try:
                    kill_process_tree(proc.pid)
                except Exception:  # noqa: BLE001
                    proc.kill()
            evidence["error"] = f"MCP server spawn/probe failed: {exc}"
            return evidence

        evidence["exit_code"] = proc.returncode
        evidence["protocol_errors"] = protocol_errors
        if protocol_errors:
            evidence["error"] = "MCP server wrote non-JSON output on stdout"
            return evidence
        initialize = responses.get(1)
        tools_response = responses.get(2)
        if initialize is None or "result" not in initialize:
            evidence["error"] = "MCP initialize handshake failed"
            return evidence
        if tools_response is None or "result" not in tools_response:
            evidence["error"] = "MCP tools/list failed"
            return evidence
        tools = tools_response.get("result", {}).get("tools")
        if not isinstance(tools, list):
            evidence["error"] = "MCP tools/list result is malformed"
            return evidence
        tool_names = [str(tool.get("name")) for tool in tools if isinstance(tool, dict)]
        evidence["server_info"] = initialize.get("result", {}).get("serverInfo")
        evidence["tool_count"] = len(tool_names)
        evidence["tools"] = tool_names[:20]
        evidence["tools_truncated"] = len(tool_names) > 20
        if not terminated_by_probe and proc.returncode != 0:
            evidence["error"] = "MCP server exited nonzero after probe"
        return evidence

    def _probe_mcp_tools_loaded(self, chat_id: str) -> tuple[bool, str, dict[str, Any]]:
        """Handshake rendered MCP servers and enumerate their tools."""
        manager = getattr(self._runtime_api, "mcp", None)
        if manager is None:
            return False, "MCP manager unavailable", {"chat_id": chat_id}
        servers = manager.enabled_servers(chat_id)
        deadline = time.monotonic() + _MCP_TOTAL_PROBE_TIMEOUT_SECONDS
        results: list[dict[str, Any]] = []
        failures: list[str] = []
        for server in servers:
            remaining = deadline - time.monotonic()
            name = str(server.get("name") or "<unnamed>")
            if remaining <= 0:
                results.append({"name": name, "error": "total MCP probe deadline exhausted"})
                failures.append(name)
                continue
            result = self._probe_one_mcp_server(
                server,
                chat_id,
                timeout=min(_PROBE_TIMEOUT_SECONDS, remaining),
            )
            results.append(result)
            if result.get("error"):
                failures.append(name)
        ok = not failures
        detail = (
            f"{len(servers)} MCP server(s) handshook and enumerated tools"
            if ok
            else "MCP probe failed for: " + ", ".join(failures)
        )
        return (
            ok,
            detail,
            {
                "chat_id": chat_id,
                "server_count": len(servers),
                "servers": results,
                "semantics": "stdio MCP initialize + tools/list",
                "total_timeout_seconds": _MCP_TOTAL_PROBE_TIMEOUT_SECONDS,
            },
        )

    def _child_binary_evidence(self) -> dict[str, Any]:
        """Resolved configured binary and version evidence for the child."""
        cached = getattr(self, "_child_binary_evidence_cache", None)
        if cached is not None:
            return dict(cached)
        raw_bin = getattr(self._config.engine, "bin", None)
        evidence: dict[str, Any] = {
            "configured_binary": str(raw_bin) if raw_bin else None,
            "resolved_binary_path": None,
            "binary_version": None,
        }
        if raw_bin:
            try:
                resolved = _resolve_agent_bin(raw_bin).resolve()
                evidence["resolved_binary_path"] = str(resolved)
                proc = subprocess.run(
                    [str(resolved), "--version"],
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                    check=False,
                )
                version_text = (proc.stdout or proc.stderr).strip().splitlines()
                evidence["binary_version"] = version_text[0] if version_text else None
                evidence["binary_version_exit_code"] = proc.returncode
            except Exception as exc:  # noqa: BLE001 — evidence, not a hidden fallback
                evidence["binary_version_error"] = str(exc)
        self._child_binary_evidence_cache = dict(evidence)
        return evidence

    def _format_report_with_child(
        self,
        row: WakeEvent,
        outcome: str,
        probes: dict[str, dict[str, Any]],
        lease_remaining: float | None,
    ) -> tuple[str, dict[str, Any]]:
        """Format the bounded report in a fresh structurally tool-less child.

        Containment comes from the dedicated ``--agent-type summarizer`` ACP
        process (an agent type with no tools) plus an explicitly empty MCP
        surface. The prompt is only formatting instructions; it is not a
        containment boundary. Output validation remains mechanical.
        """
        fallback = self._render_report(row, outcome, probes)
        compact_probes = {}
        for name, result in probes.items():
            detail = str(result["detail"])
            if len(detail) > 240:
                detail = detail[:237] + "..."
            compact_probes[name] = {"ok": result["ok"], "detail": detail}
        probe_json = json.dumps({"outcome": outcome, "probes": compact_probes}, sort_keys=True)
        if len(probe_json) > 5000:
            probe_json = probe_json[:4997] + "..."
        required_probe_names = ", ".join(sorted(probes))
        heading = (
            "[restart-continuation escalation]"
            if outcome == "escalated"
            else "[restart-continuation]"
        )
        prompt = (
            "Format one restart-continuation operator report. Return only the report text.\n"
            "Rules: maximum 1200 characters; first line must be exactly the requested heading "
            "plus service and outcome; include every probe name and whether it passed; do not "
            "add advice beyond the evidence.\n"
            f"Required heading: {heading} {row.payload.get('service')}: {outcome}\n"
            f"Required probe names: {required_probe_names}\n"
            f"Machine-readable evidence: {probe_json}"
        )
        cwd = (
            Path(self._config.harness.sessions_root)
            / "_restart_continuation"
            / safe_dir_name(row.id)
        )
        if lease_remaining is None:
            hard_timeout = 65.0
        else:
            # Leave a small post-child reserve for validation/report/journal work.
            hard_timeout = min(65.0, max(0.0, lease_remaining - 5.0))
        soft_timeout = max(1.0, hard_timeout - 5.0)
        binary_evidence = self._child_binary_evidence()
        substrate_kind = _substrate_kind(self._config.engine)
        evidence: dict[str, Any] = {
            "mode": "constrained-child",
            "agent_type": "agy-sandbox" if substrate_kind == "agy" else "summarizer",
            "mcp_servers": [],
            "cwd": str(cwd),
            "soft_timeout": soft_timeout,
            "timeout": hard_timeout,
            "xdg_data_home": "isolated_ephemeral_child_home",
            "accepted": False,
            **binary_evidence,
        }
        if hard_timeout < 10.0:
            evidence["detail"] = (
                "insufficient remaining execution budget for child formatting after probes"
            )
            return fallback, evidence

        engine = None
        try:
            cwd.mkdir(parents=True, exist_ok=True)
            evidence["cwd_created"] = True
            engine = self._child_engine_factory()
            client = getattr(engine, "_client", None)
            if client is None:
                raise RuntimeError("continuation child engine construction is not inspectable")
            start_args = list(getattr(client, "start_args", []) or [])
            evidence["start_args"] = start_args
            evidence["process_argv"] = [
                str(getattr(client, "agent_bin", "")),
                *start_args,
            ]
            evidence["ephemeral_data_home"] = bool(
                getattr(client, "acp_ephemeral_data_home", False)
            )
            child_substrate = getattr(self._config.engine, "substrate", None)
            child_sandbox = bool(getattr(child_substrate, "agy_terminal_sandbox", True))
            expected_settings = _agy_continuation_settings(terminal_sandbox=child_sandbox)
            expected_args = continuation_child_start_args(
                self._config.engine.model,
                substrate_kind=substrate_kind,
                agy_terminal_sandbox=child_sandbox,
            )
            if substrate_kind == "agy" and expected_settings is not None:
                expected_args = [
                    f"--settings={expected_settings.canonical_json()}",
                    *expected_args,
                ]
            if start_args != expected_args:
                raise RuntimeError(
                    "continuation child is not the dedicated constrained configuration"
                )
            if not evidence["ephemeral_data_home"]:
                raise RuntimeError("continuation child data home is not ephemeral")
            result = engine.prompt(
                TurnRequest(
                    prompt=prompt,
                    cwd=cwd,
                    model=self._config.engine.model,
                    mcp_servers=[],
                    soft_timeout=soft_timeout,
                    timeout=hard_timeout,
                    chat_id=row.chat_id,
                    lane_class=LANE_CONTINUATION_OR_RESUMED,
                    background=True,
                )
            )
            text = result.reply.strip()
            evidence.update(
                {
                    "model": result.model,
                    "session_id": result.session_id,
                    "stop_reason": result.stop_reason,
                    "timed_out": result.timed_out,
                    "cancelled": result.cancelled,
                    "chars": len(text),
                }
            )
            valid, detail = self._validate_child_report(
                text, row, outcome, probes, result.timed_out or result.cancelled or result.partial
            )
            evidence["accepted"] = valid
            evidence["detail"] = detail
            return (text, evidence) if valid else (fallback, evidence)
        except Exception as exc:  # noqa: BLE001 — child failure is escalation evidence
            evidence["detail"] = f"child formatting failed: {exc}"
            return fallback, evidence
        finally:
            close = getattr(engine, "close", None) if engine is not None else None
            if close is not None:
                try:
                    close()
                except Exception:
                    logger.warning("Failed to close continuation child engine", exc_info=True)
            if evidence.get("cwd_created"):
                shutil.rmtree(cwd, ignore_errors=True)

    def _validate_child_report(
        self,
        text: str,
        row: WakeEvent,
        outcome: str,
        probes: dict[str, dict[str, Any]],
        incomplete: bool,
    ) -> tuple[bool, str]:
        if incomplete:
            return False, "child report incomplete"
        if not text:
            return False, "child report missing"
        if len(text) > 1200:
            return False, "child report exceeds bounded length"
        heading = (
            "[restart-continuation escalation]"
            if outcome == "escalated"
            else "[restart-continuation]"
        )
        first = text.splitlines()[0] if text.splitlines() else ""
        if not first.startswith(f"{heading} {row.payload.get('service')}: {outcome}"):
            return False, "child report heading malformed"
        missing = [name for name in probes if name not in text]
        if missing:
            return False, "child report omits probe(s): " + ", ".join(missing)
        return True, "accepted"

    def _render_report(
        self,
        row: WakeEvent,
        outcome: str,
        probes: dict[str, dict[str, Any]],
    ) -> str:
        service = row.payload.get("service")
        heading = (
            "[restart-continuation escalation]"
            if outcome == "escalated"
            else "[restart-continuation]"
        )
        lines = [f"{heading} {service}: {outcome}"]
        for name, result in probes.items():
            mark = "ok" if result["ok"] else "FAILED"
            detail = str(result["detail"])
            if len(detail) > 160:
                detail = detail[:157] + "..."
            lines.append(f"- {name}: {mark} — {detail}")
        nonce = row.payload.get("restart_nonce")
        if nonce:
            lines.append(f"nonce: {nonce}")
        return "\n".join(lines)

    def _deliver_report(
        self,
        row: WakeEvent,
        text: str,
        *,
        outcome: str,
    ) -> dict[str, Any]:
        """Durably accept the report into the operator path, then best-effort deliver."""
        return self._outbox.accept_restart_continuation_report(
            row.chat_id,
            text,
            wake_id=row.id,
            service=row.payload.get("service"),
            outcome=outcome,
            report_shape=CONTINUATION_REPORT_SHAPE,
        )

    def _record_runner_incident(self, row: WakeEvent, action: str, error: str) -> None:
        if self._incidents is None:
            return
        try:
            self._incidents.record(
                plugin="self_management",
                phase="restart_continuation",
                error=error,
                action=action,
                chat_id=row.chat_id,
            )
        except Exception:
            logger.warning("Failed to record continuation runner incident", exc_info=True)
