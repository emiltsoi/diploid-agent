"""Tests for the diploid-memory MCP server."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import respx
from httpx import Response

from diploid_agent.memory_mcp import MemoryMcpServer


def _exchange(monkeypatch, messages, chat_id="chat-1", harness_url="http://127.0.0.1:4003"):
    server = MemoryMcpServer(chat_id, harness_url)
    stdin_lines = [json.dumps(m) for m in messages]
    stdin = io.StringIO("\n".join(stdin_lines) + "\n")
    stdout = io.StringIO()
    monkeypatch.setattr(sys, "stdin", stdin)
    monkeypatch.setattr(sys, "stdout", stdout)
    server.run()
    stdout.seek(0)
    return [json.loads(line) for line in stdout if line.strip()]


def test_memory_mcp_lists_tools(tmp_path: Path, monkeypatch) -> None:
    responses = _exchange(
        monkeypatch,
        [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        ],
    )
    assert len(responses) == 2
    tools = responses[1]["result"]["tools"]
    names = {t["name"] for t in tools}
    assert names == {"memory_recall", "memory_retain", "memory_promote", "memory_status"}


@respx.mock
def test_memory_mcp_recalls_via_http(tmp_path: Path, monkeypatch) -> None:
    route = respx.post("http://127.0.0.1:4003/recall").mock(
        return_value=Response(200, json={"reply": "Memory from previous turns:\n\nfoo"})
    )
    responses = _exchange(
        monkeypatch,
        [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "memory_recall",
                    "arguments": {"query": "foo"},
                },
            },
        ],
    )
    assert len(responses) == 2
    assert not responses[1]["result"]["isError"]
    assert "foo" in responses[1]["result"]["content"][0]["text"]
    assert route.called


@respx.mock
def test_memory_mcp_retains_via_http(tmp_path: Path, monkeypatch) -> None:
    route = respx.post("http://127.0.0.1:4003/retain").mock(
        return_value=Response(200, json={"reply": "Retained."})
    )
    responses = _exchange(
        monkeypatch,
        [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "memory_retain",
                    "arguments": {"content": "We agreed on tea.", "tags": ["agreement"]},
                },
            },
        ],
    )
    assert len(responses) == 2
    assert not responses[1]["result"]["isError"]
    assert route.called
    assert json.loads(route.calls.last.request.content) == {
        "chat_id": "chat-1",
        "content": "We agreed on tea.",
        "tags": ["agreement"],
    }


@respx.mock
def test_memory_mcp_promotes_via_http(tmp_path: Path, monkeypatch) -> None:
    route = respx.post("http://127.0.0.1:4003/promote").mock(
        return_value=Response(200, json={"reply": "Promoted to persona memory."})
    )
    responses = _exchange(
        monkeypatch,
        [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "memory_promote",
                    "arguments": {"fact": "The user prefers tea."},
                },
            },
        ],
    )
    assert len(responses) == 2
    assert not responses[1]["result"]["isError"]
    assert route.called
    assert json.loads(route.calls.last.request.content) == {
        "chat_id": "chat-1",
        "message": "The user prefers tea.",
    }


@respx.mock
def test_memory_mcp_sends_api_key_when_configured(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HARNESS_API_KEY", "test-key-123")
    route = respx.post("http://127.0.0.1:4003/recall").mock(
        return_value=Response(200, json={"reply": "ok"})
    )
    _exchange(
        monkeypatch,
        [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "memory_recall", "arguments": {"query": "x"}},
            },
        ],
    )
    assert route.called
    assert route.calls[0].request.headers["X-API-Key"] == "test-key-123"


@respx.mock
def test_memory_mcp_omits_api_key_when_unset(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("HARNESS_API_KEY", raising=False)
    route = respx.post("http://127.0.0.1:4003/recall").mock(
        return_value=Response(200, json={"reply": "ok"})
    )
    _exchange(
        monkeypatch,
        [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "memory_recall", "arguments": {"query": "x"}},
            },
        ],
    )
    assert route.called
    assert "X-API-Key" not in route.calls[0].request.headers


@respx.mock
def test_memory_mcp_recall_passes_kind(tmp_path: Path, monkeypatch) -> None:
    route = respx.post("http://127.0.0.1:4003/recall").mock(
        return_value=Response(200, json={"reply": "ok"})
    )
    responses = _exchange(
        monkeypatch,
        [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "memory_recall",
                    "arguments": {"query": "x", "kind": "decision"},
                },
            },
        ],
    )
    assert not responses[1]["result"]["isError"]
    assert route.called
    sent = json.loads(route.calls[0].request.content)
    assert sent["kind"] == "decision"


def test_memory_mcp_recall_kind_schema_is_closed(tmp_path: Path, monkeypatch) -> None:
    responses = _exchange(
        monkeypatch,
        [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        ],
    )
    recall = next(t for t in responses[1]["result"]["tools"] if t["name"] == "memory_recall")
    kinds = recall["inputSchema"]["properties"]["kind"]["enum"]
    assert "decision" in kinds
    assert "watchpoint" in kinds
    assert len(kinds) == len(set(kinds))


@respx.mock
def test_memory_mcp_status_url_encodes_chat_id(monkeypatch) -> None:
    route = respx.get("http://127.0.0.1:4003/status/mesh%3Apeer%2F1").mock(
        return_value=Response(200, json={"backend": "file"})
    )
    responses = _exchange(
        monkeypatch,
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "memory_status", "arguments": {}},
            }
        ],
        chat_id="mesh:peer/1",
    )
    assert route.called
    assert not responses[0]["result"]["isError"]


def test_memory_mcp_guards_invalid_types_and_notifications(monkeypatch) -> None:
    responses = _exchange(
        monkeypatch,
        [
            "not-a-dict",
            {"jsonrpc": "2.0", "id": 1, "method": "ping", "params": "bad"},
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "memory_recall", "arguments": "bad"},
            },
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "memory_recall",
                    "arguments": {"query": "x", "max_tokens": True},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "memory_recall",
                    "arguments": {"query": "x", "max_tokens": "abc"},
                },
            },
            {"jsonrpc": "2.0", "method": "notifications/unknown", "params": {}},
            {"jsonrpc": "2.0", "method": "unknown_notification"},
        ],
    )
    assert len(responses) == 5
    assert "Invalid request" in responses[0]["error"]["message"]
    assert "Invalid params" in responses[1]["error"]["message"]
    assert "Invalid arguments" in responses[2]["error"]["message"]
    assert responses[3]["result"]["isError"] is True
    assert "max_tokens" in responses[3]["result"]["content"][0]["text"]
    assert responses[4]["result"]["isError"] is True
    assert "max_tokens" in responses[4]["result"]["content"][0]["text"]


@respx.mock
def test_memory_mcp_prefers_broker_token_and_routes(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DIPLOID_HARNESS_BROKER_TOKEN", "broker-token-123")
    monkeypatch.setenv("HARNESS_API_KEY", "general-key")
    legacy = respx.post("http://127.0.0.1:4003/recall").mock(
        return_value=Response(200, json={"reply": "legacy"})
    )
    broker = respx.post("http://127.0.0.1:4003/broker/memory/recall").mock(
        return_value=Response(200, json={"reply": "broker"})
    )
    responses = _exchange(
        monkeypatch,
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "memory_recall", "arguments": {"query": "x"}},
            }
        ],
    )
    assert broker.called
    assert not legacy.called
    assert broker.calls[0].request.headers["X-Broker-Token"] == "broker-token-123"
    assert "X-API-Key" not in broker.calls[0].request.headers
    assert "broker" in responses[0]["result"]["content"][0]["text"]


@respx.mock
def test_memory_mcp_broker_status_uses_memory_broker_route(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DIPLOID_HARNESS_BROKER_TOKEN", "broker-token-123")
    route = respx.get("http://127.0.0.1:4003/broker/memory/status/chat-1").mock(
        return_value=Response(200, json={"backend": "file"})
    )
    responses = _exchange(
        monkeypatch,
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "memory_status", "arguments": {}},
            }
        ],
    )
    assert route.called
    assert route.calls[0].request.headers["X-Broker-Token"] == "broker-token-123"
    assert not responses[0]["result"]["isError"]
