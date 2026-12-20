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
import os
import queue
import secrets
import signal
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import quote, unquote, urlsplit

from diploid_agent._compat import kill_process_tree, subprocess_session_kwargs

BRIDGE_AUTH_HEADER = "X-Diploid-Mcp-Bridge-Token"
_MAX_POST_BYTES = 8 * 1024 * 1024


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
        command = str(self.spec.get("command", ""))
        args = [str(a) for a in self.spec.get("args", [])]
        if not command:
            raise RuntimeError(f"stdio MCP server {self.name!r} has no command")
        env = _minimal_child_env(_env_list_to_map(self.spec.get("env")))
        cwd = self.spec.get("cwd")
        try:
            self._proc = subprocess.Popen(
                [command, *args],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=str(cwd) if cwd else None,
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
                raw = proc.stdout.readline()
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
                    waiter.put(message)
        finally:
            with self._pending_lock:
                pending = list(self._pending.values())
            for waiter in pending:
                waiter.put(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32000, "message": "stdio MCP server stdout closed"},
                        "_diploid_bridge_error": True,
                    }
                )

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
        data = json.dumps(message, ensure_ascii=False, separators=(",", ":")).encode() + b"\n"
        with self._write_lock:
            try:
                proc.stdin.write(data)
                proc.stdin.flush()
            except (BrokenPipeError, OSError, ValueError) as exc:
                raise RuntimeError(f"stdio MCP server {self.name!r} is not writable") from exc

    def request(self, message: dict[str, Any], timeout: float | None = None) -> dict[str, Any]:
        req_id = message.get("id")
        if message.get("method") == "initialize":
            with self._initialize_lock:
                if self._initialize_response is not None:
                    cached = copy.deepcopy(self._initialize_response)
                    cached["id"] = req_id
                    return cached
        key = _json_key(req_id)
        waiter: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
        with self._pending_lock:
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
        if message.get("method") == "initialize" and "result" in response:
            cached = copy.deepcopy(response)
            cached.pop("id", None)
            with self._initialize_lock:
                if self._initialize_response is None:
                    self._initialize_response = cached
        return response

    def notify(self, message: dict[str, Any]) -> None:
        self._write(message)

    def stop(self) -> None:
        proc = self._proc
        if proc is None:
            return
        # The process group can outlive the MCP leader if the server spawned
        # children of its own. Signal the group even when the leader has
        # already exited; absence of the group is harmless.
        try:
            kill_process_tree(proc.pid, signal.SIGTERM)
        except (OSError, ProcessLookupError):
            pass
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            try:
                kill_process_tree(proc.pid)
            except (OSError, ProcessLookupError):
                pass
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
        for thread in (self._reader_thread, self._stderr_thread):
            if thread is not None and thread.is_alive():
                thread.join(timeout=0.5)
        self._proc = None


class McpHttpBridgeManager:
    """Owns one loopback HTTP listener and any number of stdio MCP children."""

    def __init__(self, request_timeout: float = 30.0) -> None:
        self.request_timeout = request_timeout
        self._token = secrets.token_urlsafe(32)
        self._httpd: ThreadingHTTPServer | None = None
        self._http_thread: threading.Thread | None = None
        self._children: dict[str, StdioMcpChild] = {}
        self._lock = threading.Lock()

    @property
    def auth_header(self) -> dict[str, str]:
        return {"name": BRIDGE_AUTH_HEADER, "value": self._token}

    def ensure_listener(self) -> int:
        with self._lock:
            if self._httpd is not None:
                return int(self._httpd.server_address[1])

            manager = self

            class Handler(BaseHTTPRequestHandler):
                def log_message(self, fmt: str, *args: Any) -> None:
                    return

                def do_GET(self) -> None:
                    self.send_response(405)
                    self.send_header("Content-Length", "0")
                    self.end_headers()

                def do_POST(self) -> None:
                    if self.headers.get(BRIDGE_AUTH_HEADER) != manager._token:
                        self.send_response(403)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    try:
                        length = int(self.headers.get("Content-Length", "0") or "0")
                    except ValueError:
                        length = 0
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

            self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            self._http_thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
            self._http_thread.start()
            return int(self._httpd.server_address[1])

    def endpoint(self, name: str) -> str:
        port = self.ensure_listener()
        return f"http://127.0.0.1:{port}/mcp/{quote(name, safe='')}"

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
        if child is None or not child.is_alive():
            return 404, {
                "jsonrpc": "2.0",
                "id": request.get("id"),
                "error": {"code": -32000, "message": "stdio MCP server is not running"},
            }
        if "id" not in request:
            try:
                child.notify(request)
            except RuntimeError as exc:
                return 502, {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32000, "message": str(exc)},
                }
            return 202, {}
        try:
            response = child.request(request, timeout=self.request_timeout)
        except TimeoutError:
            return 504, {
                "jsonrpc": "2.0",
                "id": request.get("id"),
                "error": {"code": -32000, "message": "stdio MCP request timed out"},
            }
        except RuntimeError as exc:
            return 502, {
                "jsonrpc": "2.0",
                "id": request.get("id"),
                "error": {"code": -32000, "message": str(exc)},
            }
        return 200, response

    def reconcile(self, specs: dict[str, dict[str, Any]]) -> None:
        with self._lock:
            desired_names = set(specs)
            for name in sorted(set(self._children) - desired_names):
                child = self._children.pop(name)
                child.stop()
            for name, spec in specs.items():
                key = _json_key(spec)
                child = self._children.get(name)
                if child is not None and child.spec_key != key:
                    child.stop()
                    self._children.pop(name, None)
                    child = None
                if child is None:
                    child = StdioMcpChild(name, spec, request_timeout=self.request_timeout)
                    child.start()
                    self._children[name] = child
                elif not child.is_alive():
                    child.stop()
                    child = StdioMcpChild(name, spec, request_timeout=self.request_timeout)
                    child.start()
                    self._children[name] = child

    def stop_all(self) -> None:
        with self._lock:
            children = list(self._children.values())
            self._children.clear()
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
