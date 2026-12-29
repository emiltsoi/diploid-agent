"""Read-only scoped file-memory MCP server.

This server is launched with one exact pre-existing --memory-root. It performs
no network I/O, reads no harness credentials, and exposes only scoped read
tools. Writes, namespace selection, and backend endpoint selection are absent
by design.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

from diploid_agent.memory_backends import ScopedFileMemoryBackend
from diploid_agent.memory_models import MEMORY_KINDS

DEFAULT_PROTOCOL_VERSION = "2024-11-05"


def _error_response(req_id: Any, message: str) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32602, "message": message},
    }


def _tool_result(req_id: Any, text: str, is_error: bool = False) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "result": {
            "content": [{"type": "text", "text": text}],
            "isError": is_error,
        },
    }


class ScopedMemoryMcpServer:
    _RECALL_ALLOWED_ARGS = frozenset({"query", "kind", "max_tokens"})

    def __init__(self, memory_root: str | Path, max_chars: int = 8192) -> None:
        if isinstance(max_chars, bool) or max_chars <= 0:
            raise ValueError("max_chars must be a positive integer")
        self.backend = ScopedFileMemoryBackend(Path(memory_root), max_chat_memory_chars=max_chars)

    def _tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "scoped_memory_recall",
                "description": "Recall memories only from this server's fixed scoped memory root.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "kind": {
                            "type": "string",
                            "enum": sorted(MEMORY_KINDS),
                            "description": (
                                "Typed route: restrict recall to a canonical memory class."
                            ),
                        },
                        "max_tokens": {
                            "type": "integer",
                            "description": (
                                "Interface-compatible budget hint; file recall is character-capped, "
                                "not token-precise."
                            ),
                        },
                    },
                    "required": ["query"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "scoped_memory_status",
                "description": "Return privacy-minimized status for this fixed scoped memory root.",
                "inputSchema": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
            },
        ]

    def _handle(self, request: Any) -> dict[str, Any] | None:
        if not isinstance(request, dict):
            return _error_response(None, "Invalid request: expected object")
        method = request.get("method")
        req_id = request.get("id")
        raw_params = request.get("params")
        if raw_params is not None and not isinstance(raw_params, dict):
            return _error_response(req_id, "Invalid params: expected object")
        params = raw_params if isinstance(raw_params, dict) else {}

        if method == "initialize":
            protocol = params.get("protocolVersion", DEFAULT_PROTOCOL_VERSION)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": protocol,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "diploid-scoped-memory", "version": "0.1.0"},
                },
            }

        if method == "notifications/initialized":
            return None

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": self._tools()}}

        if method == "tools/call":
            name = params.get("name")
            raw_args = params.get("arguments")
            if raw_args is not None and not isinstance(raw_args, dict):
                return _error_response(req_id, "Invalid arguments: expected object")
            arguments = raw_args if isinstance(raw_args, dict) else {}
            if name in ("scoped_memory_recall", "scoped_memory_status"):
                return self._call_tool(name, arguments, req_id)
            return _error_response(req_id, f"Unknown tool: {name}")

        if "id" not in request or (isinstance(method, str) and method.startswith("notifications/")):
            return None
        return _error_response(req_id, f"Unknown method: {method}")

    def _call_tool(self, name: str, arguments: dict[str, Any], req_id: Any) -> dict[str, Any]:
        if name == "scoped_memory_recall":
            extra = set(arguments) - self._RECALL_ALLOWED_ARGS
            if extra:
                return _tool_result(
                    req_id,
                    f"Unexpected arguments: {', '.join(sorted(extra))}",
                    is_error=True,
                )
            query = arguments.get("query")
            if not isinstance(query, str):
                return _tool_result(req_id, "query must be a string", is_error=True)
            kind = arguments.get("kind")
            if kind is not None and kind not in MEMORY_KINDS:
                return _tool_result(req_id, f"Unknown memory kind: {kind}", is_error=True)
            max_tokens = arguments.get("max_tokens", 1500)
            if isinstance(max_tokens, bool) or not isinstance(max_tokens, int):
                return _tool_result(req_id, "max_tokens must be an integer", is_error=True)
            if max_tokens <= 0:
                return _tool_result(req_id, "max_tokens must be positive", is_error=True)
            try:
                text = self.backend.recall(query, kind=kind, max_tokens=max_tokens)
            except ValueError as exc:
                return _tool_result(req_id, str(exc), is_error=True)
            return _tool_result(req_id, text)

        if name == "scoped_memory_status":
            if arguments:
                return _tool_result(
                    req_id,
                    f"Unexpected arguments: {', '.join(sorted(arguments))}",
                    is_error=True,
                )
            try:
                text = json.dumps(self.backend.scoped_evidence(), ensure_ascii=False, indent=2)
            except ValueError as exc:
                return _tool_result(req_id, str(exc), is_error=True)
            return _tool_result(req_id, text)

        return _error_response(req_id, f"Unknown tool: {name}")

    def run(self) -> None:
        while True:
            try:
                line = sys.stdin.readline()
            except KeyboardInterrupt:
                break
            if not line:
                break
            line = line.strip()
            if not line:
                continue

            try:
                request = json.loads(line)
            except json.JSONDecodeError as exc:
                _write(_error_response(None, f"Invalid JSON: {exc}"))
                continue

            if isinstance(request, list):
                response = [self._handle(r) for r in request]
                response = [r for r in response if r is not None]
                if response:
                    _write(response)
            else:
                response = self._handle(request)
                if response is not None:
                    _write(response)


def _write(message: dict[str, Any] | list[dict[str, Any]]) -> None:
    text = json.dumps(message, ensure_ascii=False)
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only scoped file-memory MCP server.")
    parser.add_argument("--memory-root", required=True)
    parser.add_argument("--max-chars", type=int, default=8192)
    parser.add_argument("--log-file", default=None)
    args = parser.parse_args(argv)

    if args.log_file:
        logging.basicConfig(
            filename=args.log_file,
            level=logging.DEBUG,
            format="%(asctime)s %(levelname)s %(name)s %(message)s",
        )

    try:
        server = ScopedMemoryMcpServer(memory_root=args.memory_root, max_chars=args.max_chars)
    except ValueError as exc:
        parser.error(str(exc))
    server.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
