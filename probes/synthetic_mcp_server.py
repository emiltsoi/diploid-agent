#!/usr/bin/env python3
"""Synthetic MCP stdio server used only by offline probe/test fixtures.

It implements the small JSON-RPC surface needed for fixture probes:
initialize, tools/list, tools/call, and notification counters. The process
never needs network access or real credentials; environment echoing is limited
to explicitly requested keys so tests can prove which configured entries did or
did not cross the bridge boundary.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any

_NOTIFICATION_COUNTS = {
    "initialized": 0,
    "cancelled": 0,
    "probe": 0,
}


def _write(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def _tool_schemas() -> list[dict[str, Any]]:
    object_schema: dict[str, Any] = {"type": "object"}
    return [
        {
            "name": "probe.echo",
            "description": "Return the supplied probe text unchanged.",
            "inputSchema": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        },
        {
            "name": "probe.env",
            "description": "Return explicitly requested environment keys visible to the child.",
            "inputSchema": object_schema,
        },
        {
            "name": "probe.state",
            "description": "Return synthetic notification counters.",
            "inputSchema": object_schema,
        },
        {
            "name": "probe.sleep",
            "description": "Respond after a short caller-selected delay.",
            "inputSchema": object_schema,
        },
        {
            "name": "probe.hang",
            "description": "Never respond until the process is killed.",
            "inputSchema": object_schema,
        },
        {
            "name": "probe.crash",
            "description": "Exit the synthetic process immediately.",
            "inputSchema": object_schema,
        },
        {
            "name": "probe.malformed",
            "description": "Write a malformed line and never answer the request.",
            "inputSchema": object_schema,
        },
    ]


def _text_result(text: str) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": text}], "isError": False}


def _tool_result(request: dict[str, Any]) -> dict[str, Any]:
    params = request.get("params") or {}
    name = str(params.get("name", ""))
    arguments = params.get("arguments") or {}
    if name == "probe.echo":
        return _text_result(str(arguments.get("text", "")))
    if name == "probe.env":
        keys = arguments.get("keys", [])
        if not isinstance(keys, list):
            keys = []
        visible = {str(key): os.environ[str(key)] for key in keys if str(key) in os.environ}
        return _text_result(json.dumps(visible, sort_keys=True, separators=(",", ":")))
    if name == "probe.state":
        return _text_result(json.dumps(_NOTIFICATION_COUNTS, sort_keys=True))
    if name == "probe.sleep":
        seconds = float(arguments.get("seconds", 0.25))
        time.sleep(max(0.0, min(seconds, 5.0)))
        return _text_result("slept")
    if name == "probe.hang":
        time.sleep(3600.0)
        return _text_result("unreachable")
    if name == "probe.crash":
        os._exit(1)
    if name == "probe.malformed":
        sys.stdout.write("this-is-not-json-rpc\n")
        sys.stdout.flush()
        time.sleep(3600.0)
        return _text_result("unreachable")
    return {
        "content": [{"type": "text", "text": "unknown synthetic tool"}],
        "isError": True,
    }


def main() -> int:
    for line in sys.stdin:
        try:
            request = json.loads(line)
        except json.JSONDecodeError:
            continue
        method = request.get("method")
        request_id = request.get("id")
        if method == "initialize":
            result = {
                "protocolVersion": "2024-11-05",
                "serverInfo": {"name": "synthetic-probe-mcp", "version": "0"},
                "capabilities": {"tools": {}},
            }
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": _tool_schemas()}
        elif method == "tools/call":
            result = _tool_result(request)
        elif method == "notifications/initialized":
            _NOTIFICATION_COUNTS["initialized"] += 1
            continue
        elif method == "notifications/cancelled":
            _NOTIFICATION_COUNTS["cancelled"] += 1
            continue
        elif method == "notifications/probe":
            _NOTIFICATION_COUNTS["probe"] += 1
            continue
        elif method and method.startswith("notifications/"):
            continue
        else:
            result = {}
        if request_id is not None:
            _write({"jsonrpc": "2.0", "id": request_id, "result": result})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
