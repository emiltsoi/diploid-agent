"""Offline tests for agy HTTP MCP delivery and stdio bridge supervision."""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from diploid_agent.acp_client.mcp_bridge import BRIDGE_AUTH_HEADER, McpHttpBridgeManager
from diploid_agent.acp_client.sandbox import AcpSandbox
from diploid_agent.acp_client.substrate import AgySubstrateProfile


def _agy_test_profile(tmp_path: Path) -> AgySubstrateProfile:
    return AgySubstrateProfile(seat_root=tmp_path / "seat", state_layout="isolated-seat")


def _post(url: str, payload: dict, token: str | None = None) -> tuple[int, dict]:
    body = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    if token is not None:
        req.add_header(BRIDGE_AUTH_HEADER, token)
    try:
        with urllib.request.urlopen(req, timeout=5) as response:
            raw = response.read()
            return response.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        return exc.code, json.loads(raw) if raw else {}


def test_stdio_bridge_round_trips_initialize_list_and_call() -> None:
    manager = McpHttpBridgeManager(request_timeout=5.0)
    fixture = Path(__file__).parents[1] / "probes" / "synthetic_mcp_server.py"
    try:
        spec = {"command": sys.executable, "args": [str(fixture)], "env": {}}
        manager.reconcile({"fixture": spec})
        url = manager.endpoint("fixture")
        token = manager.auth_header["value"]

        status, response = _post(
            url, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}, token
        )
        assert status == 200
        assert response["result"]["serverInfo"]["name"] == "synthetic-probe-mcp"

        status, response = _post(
            url, {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}, token
        )
        assert status == 200
        assert response["result"]["tools"][0]["name"] == "probe.echo"

        status, response = _post(
            url,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "probe.echo", "arguments": {"text": "bridge-canary"}},
            },
            token,
        )
        assert status == 200
        assert response["result"]["content"][0]["text"] == "bridge-canary"

        status, _ = _post(url, {"jsonrpc": "2.0", "method": "notifications/initialized"}, token)
        assert status == 202
    finally:
        manager.stop_all()

    assert manager.child_count() == 0


def test_stdio_bridge_requires_auth_token() -> None:
    manager = McpHttpBridgeManager(request_timeout=5.0)
    fixture = Path(__file__).parents[1] / "probes" / "synthetic_mcp_server.py"
    try:
        manager.reconcile(
            {"fixture": {"command": sys.executable, "args": [str(fixture)], "env": {}}}
        )
        status, _ = _post(
            manager.endpoint("fixture"),
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            token="wrong",
        )
        assert status == 403
    finally:
        manager.stop_all()


def test_agy_stdio_mcp_normalizes_to_http_wire_without_process_details(tmp_path: Path) -> None:
    profile = _agy_test_profile(tmp_path)
    delivery = profile.mcp_delivery
    sandbox = AcpSandbox()
    secret = "stdio-env-secret"
    try:
        normalized = delivery.normalize(
            sandbox,
            [
                {
                    "name": "fixture",
                    "command": sys.executable,
                    "args": ["server.py"],
                    "env": [f"FIXTURE_SECRET={secret}"],
                }
            ],
        )
        wire = delivery.new_payload(normalized)
        text = json.dumps(wire)

        assert wire[0]["type"] == "http"
        assert wire[0]["url"].startswith("http://127.0.0.1:")
        assert wire[0]["headers"][0]["name"] == BRIDGE_AUTH_HEADER
        assert "command" not in wire[0]
        assert "args" not in wire[0]
        assert "env" not in wire[0]
        assert "_diploid_bridge" not in wire[0]
        assert secret not in text
        assert sys.executable not in text
    finally:
        delivery.close()


def test_agy_direct_http_validation_and_header_shape(tmp_path: Path) -> None:
    delivery = _agy_test_profile(tmp_path).mcp_delivery
    sandbox = AcpSandbox()
    try:
        normalized = delivery.normalize(
            sandbox,
            [
                {
                    "type": "http",
                    "name": "remote",
                    "url": "https://mcp.example.test/mcp",
                    "headers": {"Authorization": "Bearer configured-secret"},
                }
            ],
        )
        assert delivery.new_payload(normalized)[0]["headers"] == [
            {"name": "Authorization", "value": "Bearer configured-secret"}
        ]

        for bad_url in (
            "http://mcp.example.test/mcp",
            "https://user:pass@mcp.example.test/mcp",
            "https://mcp.example.test/mcp?key=secret",
            "ftp://127.0.0.1/mcp",
        ):
            with pytest.raises(RuntimeError, match="agy HTTP MCP"):
                delivery.normalize(
                    sandbox,
                    [{"type": "http", "name": "bad", "url": bad_url}],
                )

        with pytest.raises(RuntimeError, match="header values"):
            delivery.normalize(
                sandbox,
                [
                    {
                        "type": "http",
                        "name": "bad-header",
                        "url": "https://mcp.example.test/mcp",
                        "headers": {"X-Bad": "one\ntwo"},
                    }
                ],
            )
    finally:
        delivery.close()


def test_agy_rejects_unsupported_mcp_shapes_fail_closed(tmp_path: Path) -> None:
    delivery = _agy_test_profile(tmp_path).mcp_delivery
    sandbox = AcpSandbox()
    try:
        with pytest.raises(RuntimeError, match="only HTTP MCP or bridged stdio"):
            delivery.normalize(sandbox, [{"type": "sse", "name": "bad", "url": "https://x.test"}])
        with pytest.raises(RuntimeError, match="unsupported fields"):
            delivery.normalize(
                sandbox,
                [{"type": "http", "name": "bad", "url": "https://x.test", "command": "cmd"}],
            )
        with pytest.raises(RuntimeError, match="requires a command"):
            delivery.normalize(sandbox, [{"name": "bad", "args": []}])
    finally:
        delivery.close()


def test_mcp_servers_key_detects_http_and_bridge_drift() -> None:
    sandbox = AcpSandbox()
    base = [{"type": "http", "name": "x", "url": "https://x.test", "headers": []}]
    changed_url = [{"type": "http", "name": "x", "url": "https://y.test", "headers": []}]
    bridged = [
        {
            "type": "http",
            "name": "x",
            "url": "http://127.0.0.1:1/mcp/x",
            "headers": [],
            "_diploid_bridge": {"command": "a", "args": [], "env": {}},
        }
    ]
    bridged_changed = [
        {
            "type": "http",
            "name": "x",
            "url": "http://127.0.0.1:1/mcp/x",
            "headers": [],
            "_diploid_bridge": {"command": "b", "args": [], "env": {}},
        }
    ]

    assert sandbox.mcp_servers_key(base) == sandbox.mcp_servers_key(base)
    assert sandbox.mcp_servers_key(base) != sandbox.mcp_servers_key(changed_url)
    assert sandbox.mcp_servers_key(bridged) != sandbox.mcp_servers_key(bridged_changed)


def test_delivery_prepare_starts_bridged_stdio_child_and_close_stops_it(tmp_path: Path) -> None:
    profile = _agy_test_profile(tmp_path)
    delivery = profile.mcp_delivery
    sandbox = AcpSandbox()
    fixture = Path(__file__).parents[1] / "probes" / "synthetic_mcp_server.py"
    try:
        normalized = delivery.normalize(
            sandbox,
            [{"name": "fixture", "command": sys.executable, "args": [str(fixture)], "env": []}],
        )
        assert delivery._bridge_manager.child_count() == 0

        delivery.prepare_transport(sandbox, normalized)
        assert delivery._bridge_manager.child_count() == 1

        status, response = _post(
            normalized[0]["url"],
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
            normalized[0]["headers"][0]["value"],
        )
        assert status == 200
        assert response["result"]["tools"][0]["name"] == "probe.echo"
    finally:
        delivery.close()

    assert delivery._bridge_manager.child_count() == 0


def test_header_validation_error_does_not_echo_secret_value(tmp_path: Path) -> None:
    delivery = _agy_test_profile(tmp_path).mcp_delivery
    sandbox = AcpSandbox()
    secret = "header-secret-value"
    try:
        with pytest.raises(RuntimeError) as excinfo:
            delivery.normalize(
                sandbox,
                [
                    {
                        "type": "http",
                        "name": "bad-header",
                        "url": "https://mcp.example.test/mcp",
                        "headers": {"X-Bad": f"one\n{secret}"},
                    }
                ],
            )
        assert secret not in str(excinfo.value)
    finally:
        delivery.close()


def test_agy_mcp_normalize_is_idempotent_for_bridged_state(tmp_path: Path) -> None:
    delivery = _agy_test_profile(tmp_path).mcp_delivery
    sandbox = AcpSandbox()
    try:
        raw = [{"name": "fixture", "command": sys.executable, "args": ["server.py"], "env": []}]
        first = delivery.normalize(sandbox, raw)
        second = delivery.normalize(sandbox, first)

        assert second[0]["name"] == first[0]["name"]
        assert second[0]["type"] == "http"
        assert second[0]["_diploid_bridge"] == first[0]["_diploid_bridge"]
        assert delivery.new_payload(second) == delivery.new_payload(first)
    finally:
        delivery.close()


def test_stdio_bridge_replays_cached_initialize_for_logical_sessions() -> None:
    manager = McpHttpBridgeManager(request_timeout=5.0)
    fixture = Path(__file__).parents[1] / "probes" / "synthetic_mcp_server.py"
    try:
        manager.reconcile(
            {"fixture": {"command": sys.executable, "args": [str(fixture)], "env": {}}}
        )
        url = manager.endpoint("fixture")
        token = manager.auth_header["value"]
        first_status, first = _post(
            url, {"jsonrpc": "2.0", "id": "one", "method": "initialize", "params": {}}, token
        )
        second_status, second = _post(
            url, {"jsonrpc": "2.0", "id": "two", "method": "initialize", "params": {}}, token
        )

        assert first_status == 200
        assert second_status == 200
        assert first["id"] == "one"
        assert second["id"] == "two"
        assert second["result"] == first["result"]
    finally:
        manager.stop_all()


def test_bridge_auth_token_rotates_when_listener_is_torn_down() -> None:
    manager = McpHttpBridgeManager()
    first = manager.auth_header["value"]
    manager.ensure_listener()
    manager.stop_all()
    second = manager.auth_header["value"]

    assert first != second
    assert manager.child_count() == 0
