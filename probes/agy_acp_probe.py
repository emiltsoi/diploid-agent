#!/usr/bin/env python3
"""Offline-first ACP substrate probe harness.

WO B1 uses this harness only against the scripted fixture in this repository.
A later, separately approved live-probe WO may point the same machinery at a
real substrate binary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import queue
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

SENSITIVE_KEY_PARTS = (
    "api_key",
    "apikey",
    "authorization",
    "credential",
    "secret",
    "token",
)


def _is_sensitive_key(key: str) -> bool:
    lowered = key.lower()
    return any(part in lowered for part in SENSITIVE_KEY_PARTS)


def sanitize(value: Any, *, home=None) -> Any:
    """Recursively redact credentials and operator-local home paths."""
    home = home or str(Path.home())
    if isinstance(value, dict):
        named_secret = _is_sensitive_key(str(value.get("name", "")))
        return {
            key: (
                "<redacted>"
                if _is_sensitive_key(str(key)) or (named_secret and str(key) == "value")
                else sanitize(item, home=home)
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [sanitize(item, home=home) for item in value]
    if isinstance(value, str):
        return value.replace(home, "<HOME>") if home and home in value else value
    return value


def _canonical_sha(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


class StdioAcpProbe:
    """Minimal synchronous newline-JSON ACP client for probe evidence."""

    def __init__(self, argv: list[str], cwd: Path, timeout: float = 10.0) -> None:
        self.argv = argv
        self.cwd = cwd
        self.timeout = timeout
        self.process: subprocess.Popen[str] | None = None
        self.transcript: list[dict[str, Any]] = []
        self._next_id = 1
        self._stdout_queue: queue.Queue[str | None] = queue.Queue()
        self._stderr_chunks: list[str] = []
        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None

    def _read_stdout(self) -> None:
        assert self.process is not None and self.process.stdout is not None
        try:
            for line in iter(self.process.stdout.readline, ""):
                self._stdout_queue.put(line)
        except (OSError, ValueError):
            pass
        finally:
            self._stdout_queue.put(None)

    def _read_stderr(self) -> None:
        assert self.process is not None and self.process.stderr is not None
        try:
            for chunk in iter(lambda: self.process.stderr.read(4096), ""):
                self._stderr_chunks.append(chunk)
        except (OSError, ValueError):
            pass

    def __enter__(self):
        self._stdout_queue = queue.Queue()
        self._stderr_chunks = []
        self.process = subprocess.Popen(
            self.argv,
            cwd=self.cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._stdout_thread = threading.Thread(target=self._read_stdout, daemon=True)
        self._stderr_thread = threading.Thread(target=self._read_stderr, daemon=True)
        self._stdout_thread.start()
        self._stderr_thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.process and self.process.poll() is None:
            self.process.kill()
        if self.process:
            self.process.wait(timeout=2)
        if self._stdout_thread is not None:
            self._stdout_thread.join(timeout=1)
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=1)

    def request(self, method: str, params=None) -> dict[str, Any]:
        if not self.process or not self.process.stdin or not self.process.stdout:
            raise RuntimeError("probe process is not running")
        request_id = self._next_id
        self._next_id += 1
        payload = {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params or {}}
        self.transcript.append({"direction": "out", "payload": payload})
        self.process.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
        self.process.stdin.flush()
        deadline = time.monotonic() + self.timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"timed out waiting for {method}")
            try:
                line = self._stdout_queue.get(timeout=remaining)
            except queue.Empty:
                raise TimeoutError(f"timed out waiting for {method}") from None
            if line is None:
                raise RuntimeError("probe process closed stdout")
            message = json.loads(line)
            self.transcript.append({"direction": "in", "payload": message})
            if message.get("id") == request_id:
                if "error" in message:
                    raise RuntimeError(f"{method} failed: {message['error']}")
                return message.get("result") or {}

    def close_process(self):
        if not self.process:
            return None, ""
        if self.process.stdin and not self.process.stdin.closed:
            self.process.stdin.close()
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=2)
        if self._stdout_thread is not None:
            self._stdout_thread.join(timeout=2)
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=2)
        stderr = "".join(self._stderr_chunks)
        return self.process.returncode, stderr


def run_smoke_probe(argv: list[str], output: Path) -> dict[str, Any]:
    """Run the standard offline smoke scenario and write sanitized evidence."""
    with tempfile.TemporaryDirectory(prefix="acp-probe-") as scratch:
        scratch_path = Path(scratch)
        results: dict[str, Any] = {}
        with StdioAcpProbe(argv, scratch_path) as probe:
            results["initialize"] = probe.request(
                "initialize",
                {
                    "protocolVersion": 1,
                    "clientCapabilities": {"fs": {"readTextFile": True, "writeTextFile": True}},
                },
            )
            mcp_servers = [
                {
                    "name": "fixture-mcp",
                    "command": sys.executable,
                    "args": [str(Path(__file__).with_name("synthetic_mcp_server.py"))],
                    "env": [{"name": "FIXTURE_TOKEN", "value": "fixture-secret"}],
                }
            ]
            results["session_new"] = probe.request(
                "session/new", {"cwd": str(scratch_path), "mcpServers": mcp_servers}
            )
            session_id = results["session_new"].get("sessionId", "fixture-session")
            results["prompt"] = probe.request(
                "session/prompt",
                {
                    "sessionId": session_id,
                    "prompt": [{"type": "text", "text": "Reply with a short fixture response."}],
                },
            )
            results["close"] = probe.request("session/close", {"sessionId": session_id})
            returncode, stderr = probe.close_process()
            transcript = sanitize(probe.transcript)

        capabilities = {
            "protocol_version": results["initialize"].get("protocolVersion"),
            "agent": results["initialize"].get("agentInfo"),
            "session_config_option_ids": [
                option.get("id")
                for option in results["session_new"].get("configOptions", [])
                if isinstance(option, dict)
            ],
            "inline_mcp_payload_accepted": bool(results["session_new"].get("sessionId")),
            "prompt_stop_reason": results["prompt"].get("stopReason"),
            "session_close_result": results["close"],
        }
        agent_info = results["initialize"].get("agentInfo") or {}
        matrix_rows = [
            {
                "id": "acp.initialize.protocol_version",
                "status": "observed" if capabilities["protocol_version"] else "absent",
                "value": capabilities["protocol_version"],
                "evidence": "transcript",
            },
            {
                "id": "acp.session.new",
                "status": "observed" if capabilities["inline_mcp_payload_accepted"] else "error",
                "value": capabilities["inline_mcp_payload_accepted"],
                "evidence": "transcript",
            },
            {
                "id": "acp.session.config_options",
                "status": "observed",
                "value": capabilities["session_config_option_ids"],
                "evidence": "transcript",
            },
            {
                "id": "acp.mcp.inline_stdio_payload",
                "status": "observed" if capabilities["inline_mcp_payload_accepted"] else "unknown",
                "value": "accepted" if capabilities["inline_mcp_payload_accepted"] else None,
                "evidence": "transcript",
            },
            {
                "id": "acp.session.prompt",
                "status": "observed" if capabilities["prompt_stop_reason"] else "error",
                "value": capabilities["prompt_stop_reason"],
                "evidence": "transcript",
            },
            {
                "id": "acp.session.close",
                "status": "observed" if capabilities["session_close_result"] else "unknown",
                "value": capabilities["session_close_result"],
                "evidence": "transcript",
            },
        ]
        capability_matrix = {
            "schema": "agy-acp-capability-matrix/v1",
            "substrate": {
                "name": agent_info.get("name", "unknown"),
                "version": agent_info.get("version"),
            },
            "generated_by": "offline-fixture",
            "rows": matrix_rows,
        }
        evidence = {
            "schema": "agy-acp-probe/v1",
            "fixture_only": True,
            "argv": sanitize(argv),
            "result": sanitize(results),
            "capabilities": sanitize(capabilities),
            "capability_matrix": sanitize(capability_matrix),
            "process": {"returncode": returncode, "stderr": sanitize(stderr)},
            "transcript": transcript,
            "transcript_sha256": _canonical_sha(transcript),
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
        return evidence


def fixture_command() -> list[str]:
    return [sys.executable, str(Path(__file__).with_name("fake_acp_server.py"))]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixture", action="store_true", help="use the offline fixture server")
    parser.add_argument(
        "--agent-cmd",
        help="substrate command as a shell-like string; live use requires separate approval",
    )
    args = parser.parse_args(argv)
    if args.fixture:
        command = fixture_command()
    elif args.agent_cmd:
        command = shlex.split(args.agent_cmd)
    else:
        parser.error("pass --fixture for offline B1 operation")
    evidence = run_smoke_probe(command, args.output)
    print(json.dumps({"ok": True, "transcript_sha256": evidence["transcript_sha256"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
