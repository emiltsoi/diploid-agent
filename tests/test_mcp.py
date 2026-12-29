"""Tests for MCP configuration manager."""

from pathlib import Path

from diploid_agent.config import Config, McpConfig, McpServerConfig
from diploid_agent.mcp import McpManager


def test_mcp_manager_returns_enabled_servers() -> None:
    config = Config(
        persona={"name": "test-pilot", "profile_root": "/tmp"},
        harness={
            "mcp": McpConfig(
                servers=[
                    McpServerConfig(
                        name="github",
                        command="npx",
                        args=["-y", "@modelcontextprotocol/server-github"],
                        env=[],
                    ),
                    McpServerConfig(
                        name="local",
                        command="/bin/echo",
                        args=["hello"],
                        env=[],
                        disabled=True,
                    ),
                ],
                default_enabled=["github"],
            )
        },
    )
    manager = McpManager(config)
    enabled = manager.enabled_servers(chat_id="12345", enabled_names=None)
    assert [s["name"] for s in enabled] == ["github"]


def test_mcp_manager_honors_chat_override() -> None:
    config = Config(
        persona={"name": "test-pilot", "profile_root": "/tmp"},
        harness={
            "mcp": McpConfig(
                servers=[
                    McpServerConfig(name="a", command="/bin/echo", args=["a"], env=[]),
                    McpServerConfig(name="b", command="/bin/echo", args=["b"], env=[]),
                ],
                default_enabled=["a"],
            )
        },
    )
    manager = McpManager(config)
    enabled = manager.enabled_servers(chat_id="12345", enabled_names={"a", "b"})
    assert [s["name"] for s in enabled] == ["a", "b"]


def test_mcp_manager_skips_disabled() -> None:
    config = Config(
        persona={"name": "test-pilot", "profile_root": "/tmp"},
        harness={
            "mcp": McpConfig(
                servers=[
                    McpServerConfig(
                        name="github",
                        command="npx",
                        args=["-y"],
                        env=[],
                        disabled=True,
                    ),
                ],
                default_enabled=["github"],
            )
        },
    )
    manager = McpManager(config)
    enabled = manager.enabled_servers(chat_id="12345", enabled_names=None)
    assert enabled == []


def test_mcp_manager_renders_placeholders(tmp_path: Path) -> None:
    config = Config(
        persona={"name": "test-pilot", "profile_root": "/tmp"},
        harness={
            "sessions_root": str(tmp_path),
            "mcp": McpConfig(
                servers=[
                    McpServerConfig(
                        name="example-mcp",
                        command="python",
                        args=[
                            "-m",
                            "diploid_agent.example_mcp",
                            "--chat-id",
                            "{chat_id}",
                            "--sessions-root",
                            "{sessions_root}",
                        ],
                        env=["CHAT_DIR={chat_dir}"],
                    ),
                ],
                default_enabled=["example-mcp"],
            ),
        },
    )
    manager = McpManager(config)
    enabled = manager.enabled_servers(chat_id="chat/1")
    assert len(enabled) == 1
    assert enabled[0]["name"] == "example-mcp"
    assert enabled[0]["args"][3] == "chat/1"
    assert Path(enabled[0]["args"][5]).is_absolute()
    assert f"CHAT_DIR={tmp_path / 'chat_1'}" in enabled[0]["env"]
    assert "HARNESS_URL=http://localhost:4003" in enabled[0]["env"]


def test_mcp_manager_renders_harness_url(tmp_path: Path) -> None:
    from diploid_agent.config import Config, McpConfig, McpServerConfig

    config = Config(
        persona={"name": "test-pilot", "profile_root": "/tmp"},
        harness={
            "listen_host": "127.0.0.1",
            "listen_port": 4003,
            "sessions_root": str(tmp_path),
            "mcp": McpConfig(
                servers=[
                    McpServerConfig(
                        name="diploid-memory",
                        command="python",
                        args=[
                            "-m",
                            "diploid_agent.memory_mcp",
                            "--chat-id",
                            "{chat_id}",
                            "--harness-url",
                            "{harness_url}",
                        ],
                        env=[],
                    ),
                ],
                default_enabled=["diploid-memory"],
            ),
        },
    )
    manager = McpManager(config)
    enabled = manager.enabled_servers(chat_id="chat-1")
    assert len(enabled) == 1
    assert enabled[0]["args"][5] == "http://localhost:4003"


def test_mcp_manager_normalizes_harness_url_hosts(tmp_path: Path) -> None:
    cases = [
        ("0.0.0.0", "http://localhost:4003"),
        ("::", "http://localhost:4003"),
        ("[::]", "http://localhost:4003"),
        ("127.0.0.1", "http://localhost:4003"),
        ("::1", "http://localhost:4003"),
        ("[::1]", "http://localhost:4003"),
        ("", "http://localhost:4003"),
        ("harness.internal", "http://harness.internal:4003"),
    ]
    for listen_host, expected in cases:
        config = Config(
            persona={"name": "test-pilot", "profile_root": "/tmp"},
            harness={
                "listen_host": listen_host,
                "listen_port": 4003,
                "sessions_root": str(tmp_path),
                "mcp": McpConfig(servers=[], default_enabled=[]),
            },
        )
        assert McpManager(config)._harness_url == expected


def test_mcp_manager_renders_http_server_shape(tmp_path: Path) -> None:
    config = Config(
        persona={"name": "test-pilot", "profile_root": "/tmp"},
        harness={
            "sessions_root": str(tmp_path),
            "listen_host": "127.0.0.1",
            "listen_port": 4003,
            "mcp": McpConfig(
                servers=[
                    McpServerConfig(
                        name="remote-mcp",
                        type="http",
                        url="https://mcp.example.test/{chat_id}",
                        headers=["Authorization=Bearer test-token", "X-Chat={chat_id}"],
                    ),
                ],
                default_enabled=["remote-mcp"],
            ),
        },
    )

    enabled = McpManager(config).enabled_servers(chat_id="chat-1")

    assert enabled == [
        {
            "type": "http",
            "name": "remote-mcp",
            "url": "https://mcp.example.test/chat-1",
            "headers": [
                {"name": "Authorization", "value": "Bearer test-token"},
                {"name": "X-Chat", "value": "chat-1"},
            ],
        }
    ]


def test_mcp_server_config_rejects_mixed_transport_shapes() -> None:
    import pytest

    with pytest.raises(ValueError, match="stdio MCP server requires command"):
        McpServerConfig(name="bad-stdio")

    with pytest.raises(ValueError, match="http MCP server requires url"):
        McpServerConfig(name="bad-http", type="http")

    with pytest.raises(ValueError, match="cannot define command/args/env"):
        McpServerConfig(name="mixed", type="http", url="https://x.test", command="cmd")


def test_stdio_mcp_server_jsonrpc_error_and_notification_handling(monkeypatch) -> None:
    import io
    import json

    from diploid_agent.mcp_stdio import StdioMcpServer, _write

    class BoomServer(StdioMcpServer):
        def _call_tool(self, name: str, arguments: dict, req_id):
            raise RuntimeError("boom")

    server = BoomServer("fixture")
    assert server._handle({"jsonrpc": "2.0", "method": "notifications/unknown"}) is None
    assert server._handle({"jsonrpc": "2.0", "id": 1, "method": "no/such"})["error"]["code"] == (
        -32601
    )
    assert server._handle("not-an-object")["error"]["code"] == -32600
    assert (
        server._handle({"jsonrpc": "2.0", "id": 2, "method": "ping", "params": []})["error"]["code"]
        == -32602
    )
    assert (
        server._handle(
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "boom"}}
        )["error"]["code"]
        == -32603
    )

    out = io.StringIO()
    monkeypatch.setattr("sys.stdin", io.StringIO("{bad json\n[]\n"))
    monkeypatch.setattr("sys.stdout", out)
    server.run()
    lines = [json.loads(line) for line in out.getvalue().splitlines()]
    assert lines[0]["error"]["code"] == -32700
    assert lines[1]["error"]["code"] == -32600

    sanitized_out = io.StringIO()
    monkeypatch.setattr("sys.stdout", sanitized_out)
    _write({"text": "a\ud800b"})
    assert json.loads(sanitized_out.getvalue()) == {"text": "a\ufffdb"}

    class BrokenStdout:
        def write(self, data: str) -> int:
            raise BrokenPipeError()

        def flush(self) -> None:
            raise BrokenPipeError()

    monkeypatch.setattr("sys.stdin", io.StringIO('{"jsonrpc":"2.0","id":1,"method":"ping"}\n'))
    monkeypatch.setattr("sys.stdout", BrokenStdout())
    server.run()
