#!/usr/bin/env python3
"""Synthetic MCP stdio server used only by probe fixtures.

It implements the small JSON-RPC surface needed for later live probes:
initialize, tools/list, and tools/call with one deterministic echo tool.
"""

from __future__ import annotations

import json
import sys
from typing import Any


def _write(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, separators=(",", ":")) + "\n")
    sys.stdout.flush()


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
        elif method == "tools/list":
            result = {
                "tools": [
                    {
                        "name": "probe.echo",
                        "description": "Return the supplied probe text unchanged.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"text": {"type": "string"}},
                            "required": ["text"],
                        },
                    }
                ]
            }
        elif method == "tools/call":
            params = request.get("params") or {}
            arguments = params.get("arguments") or {}
            result = {
                "content": [{"type": "text", "text": str(arguments.get("text", ""))}],
                "isError": False,
            }
        elif method and method.startswith("notifications/"):
            continue
        else:
            result = {}
        if request_id is not None:
            _write({"jsonrpc": "2.0", "id": request_id, "result": result})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
