#!/usr/bin/env python3
"""Scripted ACP fixture server for offline substrate probes.

This is deliberately tiny: newline-delimited JSON-RPC over stdio, with fixed
responses that exercise the probe harness without auth, network, or a model.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def _write(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def main() -> int:
    session_id = "fixture-session"
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError:
            continue
        method = request.get("method")
        request_id = request.get("id")
        if method == "initialize":
            result = {
                "protocolVersion": 1,
                "agentInfo": {"name": "fixture-acp", "version": "0"},
                "capabilities": {"session": {"fork": True}},
            }
        elif method == "session/new":
            params = request.get("params") or {}
            cwd = params.get("cwd") or str(Path.cwd())
            result = {
                "sessionId": session_id,
                "configOptions": [
                    {
                        "id": "model",
                        "currentValue": "fixture-model",
                        "options": [{"value": "fixture-model"}],
                    },
                    {
                        "id": "mode",
                        "currentValue": "default",
                        "options": [{"value": "default"}, {"value": "plan"}],
                    },
                ],
                "cwdEcho": cwd,
            }
        elif method == "session/prompt":
            _write(
                {
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": session_id,
                        "update": {
                            "sessionUpdate": "agent_message_chunk",
                            "content": {"type": "text", "text": "fixture reply"},
                        },
                    },
                }
            )
            result = {"stopReason": "end_turn"}
        elif method in {"session/resume", "session/load"}:
            result = {"sessionId": session_id, "replayed": False}
        elif method == "session/close":
            result = {"closed": True}
        else:
            result = {}
        if request_id is not None:
            _write({"jsonrpc": "2.0", "id": request_id, "result": result})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
