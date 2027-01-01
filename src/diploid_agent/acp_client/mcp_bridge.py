"""Client-supervised stdio-to-HTTP MCP bridges for ACP substrates.

agy does not start inline stdio MCP servers in the build characterized by the
B2 probes, but it does connect to loopback HTTP MCP endpoints.  This module
lets the harness own the stdio MCP process and exposes it to the substrate as
a bounded loopback HTTP endpoint.  The bridge never logs MCP payloads or the
per-bridge authorization token.
"""

from __future__ import annotations

import copy
import json
import math
import os
import queue
import secrets
import signal
import subprocess
import threading
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import MappingProxyType
from typing import Any
from urllib.parse import quote, unquote, urlsplit

from diploid_agent._compat import kill_process_tree, subprocess_session_kwargs
from diploid_agent.acp_client.agy_child_containment import wrap_contained_argv
from diploid_agent.sanitize import sanitize_json_value

BRIDGE_AUTH_HEADER = "X-Diploid-Mcp-Bridge-Token"
_MAX_POST_BYTES = 8 * 1024 * 1024
_POLICY_DENY_CODE = -32040
_LIFECYCLE_REQUEST_METHODS = {"initialize", "ping"}
_LIFECYCLE_NOTIFICATION_METHODS = {
    "notifications/initialized",
    "notifications/cancelled",
    "notifications/roots/list_changed",
    "notifications/progress",
}


class DuplicateMcpRequestIdError(RuntimeError):
    """A second in-flight request attempted to reuse a pending JSON-RPC id."""


@dataclass(frozen=True)
class BridgeServerPolicy:
    """Runtime invocation policy for one bridged MCP server.

    ``methods`` and ``tools`` contain exact names. The string ``"*"`` is the
    explicit wildcard internal used by the legacy/permissive test helper; agy
    production policy construction validates method names as exact-only and
    only permits the tool wildcard when the operator wrote it explicitly.
    """

    methods: frozenset[str] = field(default_factory=frozenset)
    tools: frozenset[str] = field(default_factory=frozenset)
    request_timeout_s: float | None = None
    tool_timeouts: Mapping[str, float] = field(default_factory=dict)
    expires_at_epoch: float | None = None

    def __post_init__(self) -> None:
        methods = frozenset(str(method) for method in self.methods)
        tools = frozenset(str(tool) for tool in self.tools)
        object.__setattr__(self, "methods", methods)
        object.__setattr__(self, "tools", tools)
        if self.request_timeout_s is not None:
            _validate_positive_finite(self.request_timeout_s, "bridge request timeout")
        timeouts = {str(tool): float(timeout) for tool, timeout in self.tool_timeouts.items()}
        for tool, timeout in timeouts.items():
            if not tool or tool == "*":
                raise ValueError("bridge tool timeout keys must be exact nonempty tool names")
            _validate_positive_finite(timeout, "bridge tool timeout")
        object.__setattr__(self, "tool_timeouts", MappingProxyType(timeouts))
        if self.expires_at_epoch is not None and not math.isfinite(self.expires_at_epoch):
            raise ValueError("bridge expiry timestamp must be finite")

    @classmethod
    def exact(
        cls,
        *,
        methods: Iterable[str],
        tools: Iterable[str],
        request_timeout_s: float | None = None,
        tool_timeouts: Mapping[str, float] | None = None,
        expires_at_epoch: float | None = None,
    ) -> BridgeServerPolicy:
        """Build an exact-name restrictive policy."""
        return cls(
            methods=frozenset(methods),
            tools=frozenset(tools),
            request_timeout_s=request_timeout_s,
            tool_timeouts=MappingProxyType(dict(tool_timeouts or {})),
            expires_at_epoch=expires_at_epoch,
        )

    @classmethod
    def permissive(cls, request_timeout_s: float | None = None) -> BridgeServerPolicy:
        """Explicit open policy for legacy direct bridge tests only."""
        return cls(
            methods=frozenset({"*"}),
            tools=frozenset({"*"}),
            request_timeout_s=request_timeout_s,
        )

    def allows_method(self, method: str) -> bool:
        return "*" in self.methods or method in self.methods

    def allows_tool(self, tool: str | None) -> bool:
        if "*" in self.tools:
            return True
        return tool is not None and tool in self.tools

    def timeout_for_tool(self, tool: str | None = None) -> float | None:
        if tool is not None and tool in self.tool_timeouts:
            return self.tool_timeouts[tool]
        return self.request_timeout_s

    def expired(self, now: float | None = None) -> bool:
        """Return whether the bridged grant has expired at the wall clock."""
        if self.expires_at_epoch is None:
            return False
        import time

        return (time.time() if now is None else now) >= self.expires_at_epoch


def _validate_positive_finite(value: float, field_name: str) -> None:
    if value <= 0 or not math.isfinite(value):
        raise ValueError(f"{field_name} must be a positive finite number of seconds")


def _empty_policy_counter() -> dict[str, Any]:
    return {
        "methods": {"allowed": 0, "denied": 0},
        "tools": {"allowed": 0, "denied": 0},
        "notifications": {"allowed": 0, "denied": 0},
        "timeouts": 0,
        "expired": 0,
    }


def _json_key(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _env_list_to_map(env: Any) -> dict[str, str]:
    if env is None:
        return {}
    if isinstance(env, dict):
        return {str(k): str(v) for k, v in env.items()}
    out: dict[str, str] = {}
    if isinstance(env, list):
        for entry in env:
            if isinstance(entry, str) and "=" in entry:
                key, value = entry.split("=", 1)
                out[key] = value
    return out


def _minimal_child_env(configured: dict[str, str]) -> dict[str, str]:
    keep = (
        "PATH",
        "HOME",
        "TMPDIR",
        "TMP",
        "TEMP",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "SYSTEMROOT",
        "COMSPEC",
    )
    env = {key: os.environ[key] for key in keep if key in os.environ}
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.update(configured)
    return env


class StdioMcpChild:
    """One harness-owned stdio MCP subprocess with JSON-RPC demultiplexing."""

    def __init__(self, name: str, spec: dict[str, Any], request_timeout: float = 30.0) -> None:
        self.name = name
        self.spec = dict(spec)
        self.spec_key = _json_key(self.spec)
        self.request_timeout = request_timeout
        self._proc: subprocess.Popen[bytes] | None = None
        self._write_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending: dict[str, queue.Queue[dict[str, Any]]] = {}
        self._reader_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._initialize_response: dict[str, Any] | None = None
        self._initialize_lock = threading.Lock()

    def start(self) -> None:
        if self.is_alive():
            return
        with self._initialize_lock:
            self._initialize_response = None
        command = str(self.spec.get("command", ""))
        args = [str(a) for a in self.spec.get("args", [])]
        if not command:
            raise RuntimeError(f"stdio MCP server {self.name!r} has no command")
        env = _minimal_child_env(_env_list_to_map(self.spec.get("env")))
        cwd = self.spec.get("cwd")
        try:
            containment = self.spec.get("containment")
            contained = isinstance(containment, dict) and containment.get("backend") == "seatbelt"
            if contained:
                env["HOME"] = str(containment["home"])
                env["TMPDIR"] = str(containment["tmp"])
                env.pop("TMP", None)
                env.pop("TEMP", None)
            argv = (
                wrap_contained_argv(command, args, containment)
                if isinstance(containment, dict)
                else [command, *args]
            )
            launch_cwd = str(cwd) if cwd else (str(containment["home"]) if contained else None)
            self._proc = subprocess.Popen(
                argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=launch_cwd,
                env=env,
                bufsize=0,
                **subprocess_session_kwargs(),
            )
        except OSError as exc:
            raise RuntimeError(f"stdio MCP server {self.name!r} failed to start: {exc}") from exc

        self._reader_thread = threading.Thread(target=self._reader, daemon=True)
        self._reader_thread.start()
        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stderr_thread.start()

    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _reader(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            while True:
                try:
                    raw = proc.stdout.readline()
                except (OSError, ValueError):
                    break
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    message = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(message, dict) or "id" not in message:
                    continue
                if "method" in message:
                    # MCP servers may make client-directed requests (roots,
                    # sampling, elicitation). The bridge cannot satisfy those
                    # as the harness, so answer explicitly rather than letting
                    # the child wait forever.
                    try:
                        self._write(
                            {
                                "jsonrpc": "2.0",
                                "id": message.get("id"),
                                "error": {
                                    "code": -32601,
                                    "message": "client-directed MCP requests are unsupported by the bridge",
                                },
                            }
                        )
                    except RuntimeError:
                        pass
                    continue
                key = _json_key(message.get("id"))
                with self._pending_lock:
                    waiter = self._pending.get(key)
                if waiter is not None:
                    try:
                        waiter.put_nowait(message)
                    except queue.Full:
                        pass
        finally:
            with self._pending_lock:
                pending = list(self._pending.values())
            for waiter in pending:
                try:
                    waiter.put_nowait(
                        {
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": {"code": -32000, "message": "stdio MCP server stdout closed"},
                            "_diploid_bridge_error": True,
                        }
                    )
                except queue.Full:
                    pass

    def _drain_stderr(self) -> None:
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        try:
            while proc.stderr.readline():
                pass
        except (OSError, ValueError):
            pass

    def _write(self, message: dict[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.poll() is not None or proc.stdin is None:
            raise RuntimeError(f"stdio MCP server {self.name!r} is not running")
        data = (
            json.dumps(
                sanitize_json_value(message), ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8")
            + b"\n"
        )
        with self._write_lock:
            try:
                proc.stdin.write(data)
                proc.stdin.flush()
            except (BrokenPipeError, OSError, ValueError) as exc:
                raise RuntimeError(f"stdio MCP server {self.name!r} is not writable") from exc

    def _send_request(
        self, message: dict[str, Any], timeout: float | None = None
    ) -> dict[str, Any]:
        req_id = message.get("id")
        key = _json_key(req_id)
        waiter: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
        with self._pending_lock:
            if key in self._pending:
                raise DuplicateMcpRequestIdError(
                    f"stdio MCP server {self.name!r} already has an in-flight request with this id"
                )
            self._pending[key] = waiter
        try:
            self._write(message)
            response = waiter.get(timeout=timeout if timeout is not None else self.request_timeout)
        except queue.Empty as exc:
            raise TimeoutError(f"stdio MCP server {self.name!r} request timed out") from exc
        finally:
            with self._pending_lock:
                self._pending.pop(key, None)
        if response.get("_diploid_bridge_error"):
            raise RuntimeError(f"stdio MCP server {self.name!r} closed stdout")
        return response

    def request(self, message: dict[str, Any], timeout: float | None = None) -> dict[str, Any]:
        req_id = message.get("id")
        if message.get("method") == "initialize":
            with self._initialize_lock:
                if self._initialize_response is not None:
                    cached = copy.deepcopy(self._initialize_response)
                    cached["id"] = req_id
                    return cached
                response = self._send_request(message, timeout=timeout)
                if "result" in response:
                    cached = copy.deepcopy(response)
                    cached.pop("id", None)
                    self._initialize_response = cached
                return response
        return self._send_request(message, timeout=timeout)

    def notify(self, message: dict[str, Any]) -> None:
        self._write(message)

    def stop(self) -> None:
        proc = self._proc
        if proc is None:
            return
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
        # The process group can outlive the MCP leader if the server spawned
        # children of its own. Signal the group even when the leader has
        # already exited; absence of the group is harmless.
        try:
            kill_process_tree(proc.pid, signal.SIGTERM)
        except (OSError, ProcessLookupError):
            pass
        if proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            try:
                kill_process_tree(proc.pid)
            except (OSError, ProcessLookupError):
                pass
            if proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass
        for thread in (self._reader_thread, self._stderr_thread):
            if thread is not None and thread.is_alive():
                thread.join(timeout=0.5)
        if proc.stdout is not None and (
            self._reader_thread is None or not self._reader_thread.is_alive()
        ):
            try:
                proc.stdout.close()
            except OSError:
                pass
        if proc.stderr is not None and (
            self._stderr_thread is None or not self._stderr_thread.is_alive()
        ):
            try:
                proc.stderr.close()
            except OSError:
                pass
        self._proc = None


class McpHttpBridgeManager:
    """Owns one loopback HTTP listener and any number of stdio MCP children."""

    def __init__(self, request_timeout: float = 30.0) -> None:
        self.request_timeout = request_timeout
        self._token = secrets.token_urlsafe(32)
        self._httpd: ThreadingHTTPServer | None = None
        self._http_thread: threading.Thread | None = None
        self._children: dict[str, StdioMcpChild] = {}
        self._policies: dict[str, BridgeServerPolicy] = {}
        self._policy_counters: dict[str, dict[str, Any]] = {}
        self._lock = threading.RLock()
        self._reconcile_lock = threading.Lock()

    @property
    def auth_header(self) -> dict[str, str]:
        return {"name": BRIDGE_AUTH_HEADER, "value": self._token}

    def ensure_listener(self) -> int:
        with self._lock:
            if self._httpd is not None:
                return int(self._httpd.server_address[1])

            manager = self

            class BridgeHTTPServer(ThreadingHTTPServer):
                daemon_threads = True

            class Handler(BaseHTTPRequestHandler):
                timeout = 30.0

                def log_message(self, fmt: str, *args: Any) -> None:
                    return

                def do_GET(self) -> None:
                    self.send_response(405)
                    self.send_header("Content-Length", "0")
                    self.end_headers()

                def do_POST(self) -> None:
                    try:
                        length = int(self.headers.get("Content-Length", "0") or "0")
                    except ValueError:
                        length = 0
                    supplied = self.headers.get(BRIDGE_AUTH_HEADER) or ""
                    if not secrets.compare_digest(supplied, manager._token):
                        if 0 < length <= _MAX_POST_BYTES:
                            self.rfile.read(length)
                        self.send_response(403)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    if length <= 0 or length > _MAX_POST_BYTES:
                        self.send_response(413)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    raw = self.rfile.read(length)
                    status, payload = manager.handle_post(self.path, raw)
                    if status == 202:
                        self.send_response(202)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

            self._httpd = BridgeHTTPServer(("127.0.0.1", 0), Handler)
            self._http_thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
            self._http_thread.start()
            return int(self._httpd.server_address[1])

    def endpoint(self, name: str) -> str:
        port = self.ensure_listener()
        return f"http://127.0.0.1:{port}/mcp/{quote(name, safe='')}"

    def _increment_policy_counter(
        self, name: str, category: str, outcome: str | None = None
    ) -> None:
        with self._lock:
            counter = self._policy_counters.setdefault(name, _empty_policy_counter())
            if category == "timeouts":
                counter["timeouts"] += 1
            elif category == "expired":
                counter["expired"] += 1
            elif outcome is not None:
                counter[category][outcome] += 1

    @staticmethod
    def _tool_name(request: dict[str, Any]) -> str | None:
        params = request.get("params")
        if not isinstance(params, dict):
            return None
        tool = params.get("name")
        return tool if isinstance(tool, str) and tool else None

    @staticmethod
    def _policy_denial(
        request: dict[str, Any], *, notification: bool, reason: str | None = None
    ) -> tuple[int, dict[str, Any]]:
        data: dict[str, Any] = {"diploid_policy_deny": True}
        if reason is not None:
            data["reason"] = reason
        payload = {
            "jsonrpc": "2.0",
            "id": None if notification else request.get("id"),
            "error": {
                "code": _POLICY_DENY_CODE,
                "message": "MCP request denied by containment policy",
                "data": data,
            },
        }
        return (403 if notification else 200), payload

    @staticmethod
    def _filter_tools_list_response(
        response: dict[str, Any], policy: BridgeServerPolicy
    ) -> dict[str, Any]:
        if "*" in policy.tools:
            return response
        result = response.get("result")
        if not isinstance(result, dict) or not isinstance(result.get("tools"), list):
            return response
        filtered = copy.deepcopy(response)
        filtered_result = copy.deepcopy(result)
        filtered_result["tools"] = [
            tool
            for tool in result["tools"]
            if isinstance(tool, dict) and tool.get("name") in policy.tools
        ]
        filtered["result"] = filtered_result
        return filtered

    def handle_post(self, path: str, raw: bytes) -> tuple[int, dict[str, Any]]:
        parts = urlsplit(path).path.strip("/").split("/", 1)
        if len(parts) != 2 or parts[0] != "mcp":
            return 404, {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32601, "message": "unknown bridge endpoint"},
            }
        name = unquote(parts[1])
        with self._lock:
            child = self._children.get(name)
            policy = self._policies.get(name)
        try:
            request = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return 400, {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": "invalid JSON"},
            }
        if not isinstance(request, dict) or isinstance(request, list):
            return 400, {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "batch or non-object JSON-RPC is unsupported"},
            }
        if child is None or policy is None or not child.is_alive():
            return 404, {
                "jsonrpc": "2.0",
                "id": request.get("id"),
                "error": {"code": -32000, "message": "stdio MCP server is not running"},
            }

        if policy.expired():
            self._increment_policy_counter(name, "expired")
            return self._policy_denial(request, notification="id" not in request, reason="expired")

        notification = "id" not in request
        raw_method = request.get("method")
        method = raw_method if isinstance(raw_method, str) else ""
        if notification:
            method_allowed = method in _LIFECYCLE_NOTIFICATION_METHODS or (
                bool(method) and policy.allows_method(method)
            )
        else:
            method_allowed = method in _LIFECYCLE_REQUEST_METHODS or (
                bool(method) and policy.allows_method(method)
            )

        if not notification:
            self._increment_policy_counter(
                name, "methods", "allowed" if method_allowed else "denied"
            )
        if not method_allowed:
            if notification:
                self._increment_policy_counter(name, "notifications", "denied")
            return self._policy_denial(request, notification=notification)

        tool_name: str | None = None
        if method == "tools/call":
            tool_name = self._tool_name(request)
            tool_allowed = policy.allows_tool(tool_name)
            self._increment_policy_counter(name, "tools", "allowed" if tool_allowed else "denied")
            if not tool_allowed:
                if notification:
                    self._increment_policy_counter(name, "notifications", "denied")
                return self._policy_denial(request, notification=notification)

        if notification:
            self._increment_policy_counter(name, "notifications", "allowed")
            try:
                child.notify(request)
            except RuntimeError as exc:
                return 502, {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32000, "message": str(exc)},
                }
            return 202, {}

        timeout = policy.timeout_for_tool(tool_name if method == "tools/call" else None)
        try:
            response = child.request(
                request, timeout=timeout if timeout is not None else self.request_timeout
            )
        except TimeoutError:
            self._increment_policy_counter(name, "timeouts")
            return 504, {
                "jsonrpc": "2.0",
                "id": request.get("id"),
                "error": {"code": -32000, "message": "stdio MCP request timed out"},
            }
        except DuplicateMcpRequestIdError:
            return 409, {
                "jsonrpc": "2.0",
                "id": request.get("id"),
                "error": {
                    "code": -32600,
                    "message": "duplicate in-flight JSON-RPC id",
                    "data": {"diploid_duplicate_id": True},
                },
            }
        except RuntimeError as exc:
            return 502, {
                "jsonrpc": "2.0",
                "id": request.get("id"),
                "error": {"code": -32000, "message": str(exc)},
            }
        if method == "tools/list":
            response = self._filter_tools_list_response(response, policy)
        return 200, response

    def reconcile(
        self,
        specs: Mapping[str, dict[str, Any]],
        policies: Mapping[str, BridgeServerPolicy],
    ) -> None:
        if set(specs) != set(policies):
            raise ValueError("every bridged MCP spec requires exactly one matching policy")
        spec_copies = copy.deepcopy(dict(specs))
        policy_copies = dict(policies)
        for policy in policy_copies.values():
            if not isinstance(policy, BridgeServerPolicy):
                raise TypeError("bridge policies must be BridgeServerPolicy instances")
        with self._reconcile_lock:
            to_stop: list[StdioMcpChild] = []
            to_start: list[tuple[str, StdioMcpChild, BridgeServerPolicy]] = []
            with self._lock:
                desired_names = set(spec_copies)
                for name in sorted(set(self._children) - desired_names):
                    to_stop.append(self._children.pop(name))
                for name in sorted(set(self._policies) - desired_names):
                    self._policies.pop(name, None)
                for name, spec in spec_copies.items():
                    key = _json_key(spec)
                    policy = policy_copies[name]
                    child = self._children.get(name)
                    if child is not None and (child.spec_key != key or not child.is_alive()):
                        to_stop.append(self._children.pop(name))
                        self._policies.pop(name, None)
                        child = None
                    if child is None:
                        new_child = StdioMcpChild(name, spec, request_timeout=self.request_timeout)
                        to_start.append((name, new_child, policy))
                    else:
                        self._policies[name] = policy

            for child in to_stop:
                child.stop()

            started: list[tuple[str, StdioMcpChild, BridgeServerPolicy]] = []
            try:
                for name, child, policy in to_start:
                    child.start()
                    started.append((name, child, policy))
            except Exception:
                for _, child, _ in started:
                    child.stop()
                raise

            with self._lock:
                for name, child, policy in started:
                    self._children[name] = child
                    self._policies[name] = policy

    def revoke_child(self, name: str) -> bool:
        """Synchronously stop and forget one bridged child, if present."""
        with self._lock:
            child = self._children.pop(name, None)
            self._policies.pop(name, None)
        if child is None:
            return False
        child.stop()
        return True

    def child_specs(self) -> dict[str, dict[str, Any]]:
        """Return a defensive copy of live child specs for harness-internal reconciliation.

        These specs can contain operator-approved environment values. They are
        a same-trust harness inspection seam and must never be logged or sent
        on an MCP/ACP wire payload.
        """
        with self._lock:
            return copy.deepcopy({name: child.spec for name, child in self._children.items()})

    def policy_counters(self) -> dict[str, dict[str, Any]]:
        """Return a copy of privacy-safe in-memory policy counters."""
        with self._lock:
            return copy.deepcopy(self._policy_counters)

    def stop_all(self) -> None:
        with self._lock:
            children = list(self._children.values())
            self._children.clear()
            self._policies.clear()
            self._policy_counters.clear()
        for child in children:
            child.stop()
        httpd = self._httpd
        self._httpd = None
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
        if self._http_thread is not None and self._http_thread.is_alive():
            self._http_thread.join(timeout=1.0)
        self._http_thread = None
        # Tokens appearing in old substrate state or transcripts must stop
        # being useful once the listener they belonged to has been torn down.
        self._token = secrets.token_urlsafe(32)

    def child_count(self) -> int:
        with self._lock:
            return len(self._children)


def stdio_spec_from_server(server: dict[str, Any]) -> dict[str, Any]:
    """Extract the subprocess spec carried internally by normalized bridge entries."""
    spec = {
        "command": str(server.get("command", "")),
        "args": [str(a) for a in server.get("args", [])],
        "env": _env_list_to_map(server.get("env")),
    }
    if server.get("cwd"):
        spec["cwd"] = str(server["cwd"])
    return spec
