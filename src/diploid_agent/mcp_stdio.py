"""Reusable base class for stdio MCP servers."""

from __future__ import annotations

import json
import sys
from typing import Any

from diploid_agent.sanitize import sanitize_json_value

DEFAULT_PROTOCOL_VERSION = "2024-11-05"


def _error_response(req_id: Any, message: str, code: int = -32602) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": code, "message": message},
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


class StdioMcpServer:
    """Minimal stdio MCP server. Subclasses implement _tools() and _call_tool()."""

    def __init__(self, name: str, version: str = "0.1.0") -> None:
        self.name = name
        self.version = version

    def _tools(self) -> list[dict[str, Any]]:
        return []

    def _call_tool(self, name: str, arguments: dict[str, Any], req_id: Any) -> dict[str, Any]:
        return _error_response(req_id, f"Tool {name} not implemented")

    def _handle(self, request: Any) -> dict[str, Any] | None:
        if not isinstance(request, dict):
            return _error_response(None, "Invalid Request", code=-32600)

        is_notification = "id" not in request
        req_id = request.get("id")
        method = request.get("method")
        if not isinstance(method, str) or not method:
            if is_notification:
                return None
            return _error_response(req_id, "Invalid Request", code=-32600)

        raw_params = request.get("params")
        if raw_params is None:
            params: dict[str, Any] = {}
        elif isinstance(raw_params, dict):
            params = raw_params
        else:
            if is_notification:
                return None
            return _error_response(req_id, "Invalid params: expected object", code=-32602)

        if method == "initialize":
            if is_notification:
                return None
            protocol = params.get("protocolVersion", DEFAULT_PROTOCOL_VERSION)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": protocol,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": self.name, "version": self.version},
                },
            }

        if method == "notifications/initialized":
            return None

        if method == "ping":
            if is_notification:
                return None
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            if is_notification:
                return None
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": self._tools()}}

        if method == "tools/call":
            if is_notification:
                return None
            name = params.get("name")
            if not isinstance(name, str) or not name:
                return _error_response(req_id, "Invalid params: tool name must be a string")
            raw_args = params.get("arguments")
            if raw_args is None:
                arguments: dict[str, Any] = {}
            elif isinstance(raw_args, dict):
                arguments = raw_args
            else:
                return _error_response(req_id, "Invalid params: arguments must be an object")
            try:
                return self._call_tool(name, arguments, req_id)
            except Exception as exc:  # noqa: BLE001
                return _error_response(req_id, f"Internal error: {exc}", code=-32603)

        if is_notification:
            return None
        return _error_response(req_id, f"Unknown method: {method}", code=-32601)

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
                try:
                    _write(_error_response(None, f"Invalid JSON: {exc}", code=-32700))
                except BrokenPipeError:
                    break
                continue

            if isinstance(request, list):
                if not request:
                    response: dict[str, Any] | list[dict[str, Any]] | None = _error_response(
                        None, "Invalid Request", code=-32600
                    )
                else:
                    batched = [self._handle(r) for r in request]
                    response = [r for r in batched if r is not None] or None
            else:
                response = self._handle(request)

            if response is not None:
                try:
                    _write(response)
                except BrokenPipeError:
                    break


def _write(message: dict[str, Any] | list[dict[str, Any]]) -> None:
    text = json.dumps(sanitize_json_value(message), ensure_ascii=False)
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    StdioMcpServer("noop").run()
