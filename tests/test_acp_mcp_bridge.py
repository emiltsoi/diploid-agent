"""Offline tests for agy HTTP MCP delivery and stdio bridge supervision."""

from __future__ import annotations

import concurrent.futures
import json
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest

from diploid_agent.acp_client.mcp_bridge import (
    BRIDGE_AUTH_HEADER,
    BridgeServerPolicy,
    McpHttpBridgeManager,
)
from diploid_agent.acp_client.sandbox import AcpSandbox
from diploid_agent.acp_client.substrate import AgySubstrateProfile
from diploid_agent.config import AgyMcpPolicyConfig, AgyMcpServerGrantConfig


def _agy_test_profile(
    tmp_path: Path,
    policy: AgyMcpPolicyConfig | None = None,
    harness_api_key: str | None = None,
) -> AgySubstrateProfile:
    return AgySubstrateProfile(
        seat_root=tmp_path / "seat",
        state_layout="isolated-seat",
        mcp_policy=policy,
        harness_api_key=harness_api_key,
    )


def _stdio_grant(name: str = "fixture", **overrides: Any) -> AgyMcpServerGrantConfig:
    values: dict[str, Any] = {
        "name": name,
        "purpose": "offline containment fixture",
        "capability_classes": ["local-read"],
        "command_pin": sys.executable,
        "args_pin": [str(_fixture_path())],
        "accept_unsandboxed_child": True,
        "child_containment": {"backend": "none"},
        "methods": ["tools/list", "tools/call"],
        "tools": ["probe.echo"],
    }
    values.update(overrides)
    return AgyMcpServerGrantConfig(**values)


def _stdio_policy(name: str = "fixture", **overrides: Any) -> AgyMcpPolicyConfig:
    return AgyMcpPolicyConfig(
        trust_class="t2-trusted-persistent", grants=[_stdio_grant(name, **overrides)]
    )


def _http_grant(name: str = "remote", **overrides: Any) -> AgyMcpServerGrantConfig:
    values: dict[str, Any] = {
        "name": name,
        "purpose": "offline direct HTTP fixture",
        "transport": "http",
        "capability_classes": ["local-read"],
        "allow_unfiltered_http": True,
    }
    values.update(overrides)
    if values.get("allow_remote_http") and "capability_classes" not in overrides:
        values["capability_classes"] = ["external-remote"]
        values["accept_external_data_egress"] = True
        values["accept_exceptional_external"] = True
    return AgyMcpServerGrantConfig(**values)


def _fixture_path() -> Path:
    return Path(__file__).parents[1] / "probes" / "synthetic_mcp_server.py"


def _fixture_spec(env: dict[str, str] | None = None, **overrides: Any) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "command": sys.executable,
        "args": [str(_fixture_path())],
        "env": dict(env or {}),
    }
    spec.update(overrides)
    return spec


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
        manager.reconcile({"fixture": spec}, {"fixture": BridgeServerPolicy.permissive()})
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
            {"fixture": {"command": sys.executable, "args": [str(fixture)], "env": {}}},
            {"fixture": BridgeServerPolicy.permissive()},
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
    profile = _agy_test_profile(tmp_path, _stdio_policy(args_pin=["server.py"]))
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
    policy = AgyMcpPolicyConfig(
        trust_class="t3-high-trust-persistent",
        grants=[
            _http_grant("remote", allow_remote_http=True),
            _http_grant("bad", allow_remote_http=True),
            _http_grant("bad-header", allow_remote_http=True),
        ],
    )
    delivery = _agy_test_profile(tmp_path, policy).mcp_delivery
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
    policy = AgyMcpPolicyConfig(
        trust_class="t3-high-trust-persistent",
        grants=[
            _http_grant("bad-http", allow_remote_http=True),
            _stdio_grant("bad-stdio"),
        ],
    )
    delivery = _agy_test_profile(tmp_path, policy).mcp_delivery
    sandbox = AcpSandbox()
    try:
        with pytest.raises(RuntimeError, match="only HTTP MCP or bridged stdio"):
            delivery.normalize(sandbox, [{"type": "sse", "name": "bad", "url": "https://x.test"}])
        with pytest.raises(RuntimeError, match="unsupported fields"):
            delivery.normalize(
                sandbox,
                [
                    {
                        "type": "http",
                        "name": "bad-http",
                        "url": "https://x.test",
                        "command": "cmd",
                    }
                ],
            )
        with pytest.raises(RuntimeError, match="requires a command"):
            delivery.normalize(sandbox, [{"name": "bad-stdio", "args": []}])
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
    profile = _agy_test_profile(tmp_path, _stdio_policy())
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
    policy = AgyMcpPolicyConfig(
        trust_class="t3-high-trust-persistent",
        grants=[_http_grant("bad-header", allow_remote_http=True)],
    )
    delivery = _agy_test_profile(tmp_path, policy).mcp_delivery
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
    delivery = _agy_test_profile(tmp_path, _stdio_policy(args_pin=["server.py"])).mcp_delivery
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
            {"fixture": {"command": sys.executable, "args": [str(fixture)], "env": {}}},
            {"fixture": BridgeServerPolicy.permissive()},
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


def _post_raw(url: str, body: bytes, token: str | None = None) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    if token is not None:
        req.add_header(BRIDGE_AUTH_HEADER, token)
    try:
        with urllib.request.urlopen(req, timeout=5) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def _headers_only_post_response(url: str, declared_length: int, token: str) -> bytes:
    """Send only headers with an over-limit declared length and read the status.

    This intentionally does not send the declared body: the bounded 413 path
    must respond immediately rather than waiting to drain bytes that may never
    arrive.
    """
    parts = urlsplit(url)
    host = parts.hostname or "127.0.0.1"
    port = parts.port or 80
    request = (
        f"POST {parts.path} HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        "Content-Type: application/json\r\n"
        f"Content-Length: {declared_length}\r\n"
        f"{BRIDGE_AUTH_HEADER}: {token}\r\n"
        "Connection: close\r\n"
        "\r\n"
    ).encode()
    with socket.create_connection((host, port), timeout=2.0) as sock:
        sock.settimeout(2.0)
        sock.sendall(request)
        response = b""
        while b"\r\n\r\n" not in response:
            chunk = sock.recv(4096)
            if not chunk:
                break
            response += chunk
        return response


def test_empty_policy_admits_empty_list_and_denies_enabled_stdio_and_http(
    tmp_path: Path,
) -> None:
    delivery = _agy_test_profile(tmp_path).mcp_delivery
    sandbox = AcpSandbox()
    try:
        assert delivery.normalize(sandbox, []) == []
        assert (
            delivery.normalize(
                sandbox,
                [{"name": "disabled-ungranted", "command": sys.executable, "disabled": True}],
            )
            == []
        )
        with pytest.raises(RuntimeError, match="not granted"):
            delivery.normalize(
                sandbox,
                [{"name": "fixture", "command": sys.executable, "args": [], "env": []}],
            )
        with pytest.raises(RuntimeError, match="not granted"):
            delivery.normalize(
                sandbox,
                [{"type": "http", "name": "direct", "url": "http://127.0.0.1:8123/mcp"}],
            )
    finally:
        delivery.close()


def test_granted_stdio_roundtrip_and_tools_list_is_filtered(tmp_path: Path) -> None:
    delivery = _agy_test_profile(tmp_path, _stdio_policy()).mcp_delivery
    sandbox = AcpSandbox()
    try:
        normalized = delivery.normalize(
            sandbox,
            [
                {
                    "name": "fixture",
                    "command": sys.executable,
                    "args": [str(_fixture_path())],
                    "env": [],
                }
            ],
        )
        delivery.prepare_transport(sandbox, normalized)
        url = normalized[0]["url"]
        token = normalized[0]["headers"][0]["value"]

        status, initialize = _post(
            url, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}, token
        )
        assert status == 200
        assert initialize["result"]["serverInfo"]["name"] == "synthetic-probe-mcp"

        status, listed = _post(
            url, {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}, token
        )
        assert status == 200
        assert [tool["name"] for tool in listed["result"]["tools"]] == ["probe.echo"]

        status, called = _post(
            url,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "probe.echo", "arguments": {"text": "granted"}},
            },
            token,
        )
        assert status == 200
        assert called["result"]["content"][0]["text"] == "granted"
    finally:
        delivery.close()


def test_denied_method_and_tool_use_policy_error_without_argument_echo() -> None:
    manager = McpHttpBridgeManager(request_timeout=5.0)
    policy = BridgeServerPolicy.exact(methods=["tools/call"], tools=["probe.echo"])
    secret_argument = "fixture-policy-argument-secret"
    try:
        manager.reconcile({"fixture": _fixture_spec()}, {"fixture": policy})

        status, denied_method = manager.handle_post(
            "/mcp/fixture",
            json.dumps({"jsonrpc": "2.0", "id": "method-1", "method": "resources/list"}).encode(),
        )
        assert status == 200
        assert denied_method["id"] == "method-1"
        assert denied_method["error"]["code"] == -32040
        assert denied_method["error"]["data"] == {"diploid_policy_deny": True}

        status, denied_tool = manager.handle_post(
            "/mcp/fixture",
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": "tool-1",
                    "method": "tools/call",
                    "params": {
                        "name": "probe.env",
                        "arguments": {"text": secret_argument},
                    },
                }
            ).encode(),
        )
        assert status == 200
        assert denied_tool["id"] == "tool-1"
        assert denied_tool["error"]["code"] == -32040
        assert secret_argument not in json.dumps(denied_tool)

        status, allowed = manager.handle_post(
            "/mcp/fixture",
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": "tool-2",
                    "method": "tools/call",
                    "params": {"name": "probe.echo", "arguments": {"text": "still-usable"}},
                }
            ).encode(),
        )
        assert status == 200
        assert allowed["result"]["content"][0]["text"] == "still-usable"
    finally:
        manager.stop_all()


def test_lifecycle_methods_survive_restrictive_policy_and_probe_notification_is_denied() -> None:
    manager = McpHttpBridgeManager(request_timeout=5.0)
    policy = BridgeServerPolicy.exact(methods=["tools/call"], tools=["probe.state"])
    try:
        manager.reconcile({"fixture": _fixture_spec()}, {"fixture": policy})

        for request_id, method in ((1, "initialize"), (2, "ping")):
            status, response = manager.handle_post(
                "/mcp/fixture",
                json.dumps(
                    {"jsonrpc": "2.0", "id": request_id, "method": method, "params": {}}
                ).encode(),
            )
            assert status == 200
            assert "error" not in response

        for method in (
            "notifications/initialized",
            "notifications/cancelled",
            "notifications/roots/list_changed",
            "notifications/progress",
        ):
            status, _ = manager.handle_post(
                "/mcp/fixture", json.dumps({"jsonrpc": "2.0", "method": method}).encode()
            )
            assert status == 202

        status, denied = manager.handle_post(
            "/mcp/fixture",
            json.dumps({"jsonrpc": "2.0", "method": "notifications/probe"}).encode(),
        )
        assert status == 403
        assert denied["error"]["code"] == -32040

        status, state_response = manager.handle_post(
            "/mcp/fixture",
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "probe.state", "arguments": {}},
                }
            ).encode(),
        )
        assert status == 200
        counts = json.loads(state_response["result"]["content"][0]["text"])
        assert counts == {"cancelled": 1, "initialized": 1, "probe": 0}
    finally:
        manager.stop_all()


def test_policy_map_update_enables_exact_notification_without_child_restart() -> None:
    manager = McpHttpBridgeManager(request_timeout=5.0)
    spec = _fixture_spec()
    initial = BridgeServerPolicy.exact(methods=["tools/call"], tools=["probe.state"])
    updated = BridgeServerPolicy.exact(
        methods=["tools/call", "notifications/probe"], tools=["probe.state"]
    )
    try:
        manager.reconcile({"fixture": spec}, {"fixture": initial})
        with manager._lock:
            child_before = manager._children["fixture"]

        status, _ = manager.handle_post(
            "/mcp/fixture",
            json.dumps({"jsonrpc": "2.0", "method": "notifications/probe"}).encode(),
        )
        assert status == 403

        manager.reconcile({"fixture": spec}, {"fixture": updated})
        with manager._lock:
            assert manager._children["fixture"] is child_before

        status, _ = manager.handle_post(
            "/mcp/fixture",
            json.dumps({"jsonrpc": "2.0", "method": "notifications/probe"}).encode(),
        )
        assert status == 202

        status, state_response = manager.handle_post(
            "/mcp/fixture",
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": "probe.state", "arguments": {}},
                }
            ).encode(),
        )
        assert status == 200
        assert json.loads(state_response["result"]["content"][0]["text"])["probe"] == 1
    finally:
        manager.stop_all()


def test_env_sanitization_removes_unlisted_and_harness_values_from_internal_state(
    tmp_path: Path,
) -> None:
    policy = _stdio_policy(env_allowlist=["ALLOWED_VALUE"])
    delivery = _agy_test_profile(tmp_path, policy).mcp_delivery
    sandbox = AcpSandbox()
    secrets = {
        "ALLOWED_VALUE": "visible-fixture-value",
        "UNLISTED_VALUE": "unlisted-fixture-secret",
        "HARNESS_URL": "http://127.0.0.1:4003",
        "HARNESS_API_KEY": "fixture-harness-key",
    }
    try:
        normalized = delivery.normalize(
            sandbox,
            [
                {
                    "name": "fixture",
                    "command": sys.executable,
                    "args": [str(_fixture_path())],
                    "env": [f"{key}={value}" for key, value in secrets.items()],
                }
            ],
        )
        internal_env = normalized[0]["_diploid_bridge"]["env"]
        assert internal_env == {"ALLOWED_VALUE": "visible-fixture-value"}
        serialized_internal = json.dumps(normalized)
        serialized_wire = json.dumps(delivery.new_payload(normalized))
        for key in ("UNLISTED_VALUE", "HARNESS_URL", "HARNESS_API_KEY"):
            assert secrets[key] not in serialized_internal
            assert secrets[key] not in serialized_wire
    finally:
        delivery.close()


def test_explicit_harness_flags_allow_exactly_the_intended_env_keys(tmp_path: Path) -> None:
    policy = _stdio_policy(
        env_allowlist=["ALLOWED_VALUE"],
        allow_harness_url=True,
        allow_harness_api_key=True,
    )
    delivery = _agy_test_profile(tmp_path, policy).mcp_delivery
    sandbox = AcpSandbox()
    try:
        normalized = delivery.normalize(
            sandbox,
            [
                {
                    "name": "fixture",
                    "command": sys.executable,
                    "args": [str(_fixture_path())],
                    "env": {
                        "ALLOWED_VALUE": "visible",
                        "UNLISTED_VALUE": "hidden",
                        "HARNESS_URL": "http://127.0.0.1:4003",
                        "HARNESS_API_KEY": "fixture-harness-key",
                    },
                }
            ],
        )
        assert normalized[0]["_diploid_bridge"]["env"] == {
            "ALLOWED_VALUE": "visible",
            "HARNESS_URL": "http://127.0.0.1:4003",
            "HARNESS_API_KEY": "fixture-harness-key",
        }
    finally:
        delivery.close()


def test_harness_api_key_grant_injects_delivery_key_when_env_absent(tmp_path: Path) -> None:
    policy = _stdio_policy(allow_harness_api_key=True)
    delivery = _agy_test_profile(
        tmp_path, policy, harness_api_key="delivery-supplied-key"
    ).mcp_delivery
    sandbox = AcpSandbox()
    try:
        normalized = delivery.normalize(
            sandbox,
            [
                {
                    "name": "fixture",
                    "command": sys.executable,
                    "args": [str(_fixture_path())],
                    "env": [],
                }
            ],
        )
        assert normalized[0]["_diploid_bridge"]["env"] == {
            "HARNESS_API_KEY": "delivery-supplied-key",
        }
    finally:
        delivery.close()


def test_harness_api_key_not_injected_without_grant_flag(tmp_path: Path) -> None:
    policy = _stdio_policy()
    delivery = _agy_test_profile(
        tmp_path, policy, harness_api_key="delivery-supplied-key"
    ).mcp_delivery
    sandbox = AcpSandbox()
    try:
        normalized = delivery.normalize(
            sandbox,
            [
                {
                    "name": "fixture",
                    "command": sys.executable,
                    "args": [str(_fixture_path())],
                    "env": [],
                }
            ],
        )
        assert normalized[0]["_diploid_bridge"]["env"] == {}
    finally:
        delivery.close()


def test_bridged_child_receives_only_sanitized_configured_env(tmp_path: Path) -> None:
    policy = _stdio_policy(tools=["probe.env"], env_allowlist=["ALLOWED_VALUE"])
    delivery = _agy_test_profile(tmp_path, policy).mcp_delivery
    sandbox = AcpSandbox()
    try:
        normalized = delivery.normalize(
            sandbox,
            [
                {
                    "name": "fixture",
                    "command": sys.executable,
                    "args": [str(_fixture_path())],
                    "env": [
                        "ALLOWED_VALUE=visible",
                        "UNLISTED_VALUE=hidden",
                        "HARNESS_API_KEY=fixture-harness-key",
                    ],
                }
            ],
        )
        delivery.prepare_transport(sandbox, normalized)
        status, response = _post(
            normalized[0]["url"],
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "probe.env",
                    "arguments": {"keys": ["ALLOWED_VALUE", "UNLISTED_VALUE", "HARNESS_API_KEY"]},
                },
            },
            normalized[0]["headers"][0]["value"],
        )
        assert status == 200
        assert json.loads(response["result"]["content"][0]["text"]) == {"ALLOWED_VALUE": "visible"}
    finally:
        delivery.close()


def test_renormalize_re_sanitizes_persisted_bridge_env_under_narrowed_grant(
    tmp_path: Path,
) -> None:
    initial = _stdio_policy(
        env_allowlist=["SAFE_ONE", "SAFE_TWO"],
        allow_harness_url=True,
        allow_harness_api_key=True,
    )
    delivery = _agy_test_profile(tmp_path, initial).mcp_delivery
    sandbox = AcpSandbox()
    try:
        first = delivery.normalize(
            sandbox,
            [
                {
                    "name": "fixture",
                    "command": sys.executable,
                    "args": [str(_fixture_path())],
                    "env": {
                        "SAFE_ONE": "one",
                        "SAFE_TWO": "two",
                        "HARNESS_URL": "http://127.0.0.1:4003",
                        "HARNESS_API_KEY": "fixture-harness-key",
                    },
                }
            ],
        )
        assert set(first[0]["_diploid_bridge"]["env"]) == {
            "SAFE_ONE",
            "SAFE_TWO",
            "HARNESS_URL",
            "HARNESS_API_KEY",
        }

        narrowed = _stdio_policy(env_allowlist=["SAFE_ONE"])
        delivery.update_policy(narrowed)
        second = delivery.normalize(sandbox, first)

        assert second[0]["_diploid_bridge"]["env"] == {"SAFE_ONE": "one"}
        assert delivery.new_payload(second) == delivery.new_payload(first)
    finally:
        delivery.close()


def test_update_policy_revokes_children_and_env_narrowing_restarts_but_policy_only_does_not(
    tmp_path: Path,
) -> None:
    initial = _stdio_policy(
        tools=["probe.echo", "probe.env"],
        env_allowlist=["SAFE_ONE", "SAFE_TWO"],
        request_timeout_s=3.0,
    )
    delivery = _agy_test_profile(tmp_path, initial).mcp_delivery
    sandbox = AcpSandbox()
    try:
        normalized = delivery.normalize(
            sandbox,
            [
                {
                    "name": "fixture",
                    "command": sys.executable,
                    "args": [str(_fixture_path())],
                    "env": {
                        "SAFE_ONE": "one",
                        "SAFE_TWO": "two",
                        "UNLISTED_VALUE": "hidden",
                    },
                }
            ],
        )
        delivery.prepare_transport(sandbox, normalized)
        manager = delivery._bridge_manager
        with manager._lock:
            child_before = manager._children["fixture"]

        policy_only = AgyMcpPolicyConfig(
            trust_class="t2-trusted-persistent",
            grants=[
                _stdio_grant(
                    tools=["probe.echo", "probe.env", "probe.state"],
                    env_allowlist=["SAFE_ONE", "SAFE_TWO"],
                    request_timeout_s=0.5,
                )
            ],
        )
        delivery.update_policy(policy_only)
        with manager._lock:
            assert manager._children["fixture"] is child_before

        status, state_response = _post(
            normalized[0]["url"],
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "probe.state", "arguments": {}},
            },
            normalized[0]["headers"][0]["value"],
        )
        assert status == 200
        assert "error" not in state_response

        narrowed = AgyMcpPolicyConfig(
            trust_class="t2-trusted-persistent",
            grants=[
                _stdio_grant(
                    tools=["probe.echo", "probe.env", "probe.state"],
                    env_allowlist=["SAFE_ONE"],
                    request_timeout_s=0.5,
                )
            ],
        )
        delivery.update_policy(narrowed)
        with manager._lock:
            restarted_child = manager._children["fixture"]
        assert restarted_child is not child_before
        assert manager.child_specs()["fixture"]["env"] == {"SAFE_ONE": "one"}

        status, env_response = _post(
            normalized[0]["url"],
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "probe.env",
                    "arguments": {"keys": ["SAFE_ONE", "SAFE_TWO", "UNLISTED_VALUE"]},
                },
            },
            normalized[0]["headers"][0]["value"],
        )
        assert status == 200
        assert json.loads(env_response["result"]["content"][0]["text"]) == {"SAFE_ONE": "one"}

        delivery.update_policy(AgyMcpPolicyConfig())
        assert manager.child_count() == 0
        status, not_running = _post(
            normalized[0]["url"],
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "probe.echo", "arguments": {"text": "revoked"}},
            },
            normalized[0]["headers"][0]["value"],
        )
        assert status == 404
        assert not_running["error"]["message"] == "stdio MCP server is not running"
    finally:
        delivery.close()


def test_concurrent_duplicate_jsonrpc_ids_fail_closed_and_sequential_reuse_is_allowed() -> None:
    manager = McpHttpBridgeManager(request_timeout=5.0)
    policy = BridgeServerPolicy.exact(methods=["tools/call"], tools=["probe.sleep"])
    request = {
        "jsonrpc": "2.0",
        "id": "shared-id",
        "method": "tools/call",
        "params": {"name": "probe.sleep", "arguments": {"seconds": 0.3}},
    }
    try:
        manager.reconcile({"fixture": _fixture_spec()}, {"fixture": policy})
        with manager._lock:
            child = manager._children["fixture"]
        first_result: list[tuple[int, dict[str, Any]]] = []

        def first_call() -> None:
            first_result.append(manager.handle_post("/mcp/fixture", json.dumps(request).encode()))

        thread = threading.Thread(target=first_call)
        thread.start()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            with child._pending_lock:
                pending = bool(child._pending)
            if pending:
                break
            time.sleep(0.01)
        else:
            thread.join(timeout=2.0)
            raise AssertionError("first request never became pending")

        duplicate_status, duplicate = manager.handle_post(
            "/mcp/fixture", json.dumps(request).encode()
        )
        assert duplicate_status == 409
        assert duplicate["id"] == "shared-id"
        assert duplicate["error"]["code"] == -32600
        assert duplicate["error"]["data"] == {"diploid_duplicate_id": True}

        thread.join(timeout=3.0)
        assert first_result
        assert first_result[0][0] == 200
        assert first_result[0][1]["result"]["content"][0]["text"] == "slept"

        sequential_status, sequential = manager.handle_post(
            "/mcp/fixture", json.dumps(request).encode()
        )
        assert sequential_status == 200
        assert sequential["id"] == "shared-id"
    finally:
        manager.stop_all()


def test_per_server_timeout_uses_synthetic_hanging_fixture() -> None:
    manager = McpHttpBridgeManager(request_timeout=5.0)
    policy = BridgeServerPolicy.exact(
        methods=["tools/call"], tools=["probe.hang"], request_timeout_s=0.15
    )
    try:
        manager.reconcile({"fixture": _fixture_spec()}, {"fixture": policy})
        started = time.monotonic()
        status, response = manager.handle_post(
            "/mcp/fixture",
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": "probe.hang", "arguments": {}},
                }
            ).encode(),
        )
        elapsed = time.monotonic() - started
        assert status == 504
        assert response["error"]["message"] == "stdio MCP request timed out"
        assert elapsed < 2.0
        assert manager.policy_counters()["fixture"]["timeouts"] == 1
    finally:
        manager.stop_all()


def test_exact_tool_timeout_overrides_per_server_timeout() -> None:
    manager = McpHttpBridgeManager(request_timeout=5.0)
    policy = BridgeServerPolicy.exact(
        methods=["tools/call"],
        tools=["probe.hang"],
        request_timeout_s=5.0,
        tool_timeouts={"probe.hang": 0.1},
    )
    try:
        manager.reconcile({"fixture": _fixture_spec()}, {"fixture": policy})
        started = time.monotonic()
        status, _ = manager.handle_post(
            "/mcp/fixture",
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": "probe.hang", "arguments": {}},
                }
            ).encode(),
        )
        elapsed = time.monotonic() - started
        assert status == 504
        assert elapsed < 2.0
        assert manager.policy_counters()["fixture"]["timeouts"] == 1
    finally:
        manager.stop_all()


def test_bridge_malformed_json_batch_unknown_child_oversize_and_bad_auth_taxonomy() -> None:
    manager = McpHttpBridgeManager(request_timeout=5.0)
    policy = BridgeServerPolicy.permissive()
    try:
        manager.reconcile({"fixture": _fixture_spec()}, {"fixture": policy})
        url = manager.endpoint("fixture")
        token = manager.auth_header["value"]

        status, payload = manager.handle_post("/mcp/fixture", b"{")
        assert status == 400
        assert payload["error"]["code"] == -32700

        status, payload = manager.handle_post("/mcp/fixture", b"[]")
        assert status == 400
        assert payload["error"]["code"] == -32600

        status, payload = manager.handle_post("/mcp/fixture", b"42")
        assert status == 400
        assert payload["error"]["code"] == -32600

        status, payload = manager.handle_post(
            "/mcp/missing",
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}).encode(),
        )
        assert status == 404
        assert payload["error"]["message"] == "stdio MCP server is not running"

        response = _headers_only_post_response(url, 8 * 1024 * 1024 + 1, token)
        assert response.startswith(b"HTTP/1.0 413")

        status, body = _post_raw(
            url,
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}).encode(),
            "wrong-token",
        )
        assert status == 403
        assert body == b""
    finally:
        manager.stop_all()


def test_malformed_child_response_and_crash_keep_failure_taxonomy_shaped() -> None:
    manager = McpHttpBridgeManager(request_timeout=5.0)
    policy = BridgeServerPolicy.exact(
        methods=["tools/call"],
        tools=["probe.malformed", "probe.crash", "probe.echo"],
        request_timeout_s=0.2,
    )
    try:
        manager.reconcile({"fixture": _fixture_spec()}, {"fixture": policy})
        status, malformed = manager.handle_post(
            "/mcp/fixture",
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": "malformed",
                    "method": "tools/call",
                    "params": {"name": "probe.malformed", "arguments": {}},
                }
            ).encode(),
        )
        assert status == 504
        assert malformed["id"] == "malformed"
        assert malformed["error"]["code"] == -32000

        manager.revoke_child("fixture")
        manager.reconcile(
            {"fixture": _fixture_spec()},
            {
                "fixture": BridgeServerPolicy.exact(
                    methods=["tools/call"],
                    tools=["probe.malformed", "probe.crash", "probe.echo"],
                    request_timeout_s=0.5,
                )
            },
        )
        status, crash = manager.handle_post(
            "/mcp/fixture",
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": "crash",
                    "method": "tools/call",
                    "params": {"name": "probe.crash", "arguments": {}},
                }
            ).encode(),
        )
        assert status == 502
        assert crash["error"]["code"] == -32000

        status, down = manager.handle_post(
            "/mcp/fixture",
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": "down",
                    "method": "tools/call",
                    "params": {"name": "probe.echo", "arguments": {"text": "down"}},
                }
            ).encode(),
        )
        assert status == 404
        assert down["error"]["message"] == "stdio MCP server is not running"
    finally:
        manager.stop_all()


def test_direct_http_loopback_and_remote_flags_are_enforced_exactly(tmp_path: Path) -> None:
    loopback_policy = AgyMcpPolicyConfig(
        trust_class="t2-trusted-persistent", grants=[_http_grant("loopback")]
    )
    loopback_delivery = _agy_test_profile(tmp_path / "loop", loopback_policy).mcp_delivery
    sandbox = AcpSandbox()
    try:
        normalized = loopback_delivery.normalize(
            sandbox,
            [{"type": "http", "name": "loopback", "url": "http://127.0.0.1:8123/mcp"}],
        )
        assert normalized[0]["url"] == "http://127.0.0.1:8123/mcp"
    finally:
        loopback_delivery.close()

    remote_without_flag = AgyMcpPolicyConfig(
        trust_class="t2-trusted-persistent", grants=[_http_grant("remote")]
    )
    remote_delivery = _agy_test_profile(tmp_path / "remote", remote_without_flag).mcp_delivery
    try:
        with pytest.raises(RuntimeError, match="allow_remote_http"):
            remote_delivery.normalize(
                sandbox,
                [{"type": "http", "name": "remote", "url": "https://mcp.example.test/mcp"}],
            )
    finally:
        remote_delivery.close()

    remote_with_flag = AgyMcpPolicyConfig(
        trust_class="t3-high-trust-persistent",
        grants=[_http_grant("remote", allow_remote_http=True)],
    )
    allowed_remote = _agy_test_profile(tmp_path / "allowed", remote_with_flag).mcp_delivery
    try:
        normalized = allowed_remote.normalize(
            sandbox,
            [{"type": "http", "name": "remote", "url": "https://mcp.example.test/mcp"}],
        )
        assert normalized[0]["url"] == "https://mcp.example.test/mcp"
        with pytest.raises(RuntimeError, match="plaintext http only for loopback"):
            allowed_remote.normalize(
                sandbox,
                [{"type": "http", "name": "remote", "url": "http://mcp.example.test/mcp"}],
            )
    finally:
        allowed_remote.close()


def test_multi_server_policies_are_isolated(tmp_path: Path) -> None:
    policy = AgyMcpPolicyConfig(
        trust_class="t2-trusted-persistent",
        grants=[
            _stdio_grant("alpha", tools=["probe.echo"]),
            _stdio_grant("beta", methods=["tools/list", "tools/call"], tools=[]),
        ],
    )
    delivery = _agy_test_profile(tmp_path, policy).mcp_delivery
    sandbox = AcpSandbox()
    try:
        normalized = delivery.normalize(
            sandbox,
            [
                {
                    "name": "alpha",
                    "command": sys.executable,
                    "args": [str(_fixture_path())],
                    "env": [],
                },
                {
                    "name": "beta",
                    "command": sys.executable,
                    "args": [str(_fixture_path())],
                    "env": [],
                },
            ],
        )
        delivery.prepare_transport(sandbox, normalized)
        entries = {entry["name"]: entry for entry in normalized}

        alpha_status, alpha = _post(
            entries["alpha"]["url"],
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "probe.echo", "arguments": {"text": "alpha"}},
            },
            entries["alpha"]["headers"][0]["value"],
        )
        assert alpha_status == 200
        assert alpha["result"]["content"][0]["text"] == "alpha"

        beta_status, beta = _post(
            entries["beta"]["url"],
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "probe.echo", "arguments": {"text": "beta"}},
            },
            entries["beta"]["headers"][0]["value"],
        )
        assert beta_status == 200
        assert beta["error"]["code"] == -32040

        beta_status, beta_list = _post(
            entries["beta"]["url"],
            {"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": {}},
            entries["beta"]["headers"][0]["value"],
        )
        assert beta_status == 200
        assert beta_list["result"]["tools"] == []

        alpha_status, alpha_after = _post(
            entries["alpha"]["url"],
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "probe.echo", "arguments": {"text": "isolated"}},
            },
            entries["alpha"]["headers"][0]["value"],
        )
        assert alpha_status == 200
        assert alpha_after["result"]["content"][0]["text"] == "isolated"
    finally:
        delivery.close()


def test_stdio_launch_pins_match_exactly_and_mismatch_fails_admission(tmp_path: Path) -> None:
    fixture = str(_fixture_path())
    cwd = str(tmp_path)
    pinned = _stdio_policy(
        command_pin=sys.executable,
        args_pin=[fixture],
        cwd_pin=cwd,
    )
    delivery = _agy_test_profile(tmp_path, pinned).mcp_delivery
    sandbox = AcpSandbox()
    server = {
        "name": "fixture",
        "command": sys.executable,
        "args": [fixture],
        "cwd": cwd,
        "env": [],
    }
    try:
        assert delivery.normalize(sandbox, [dict(server)])[0]["name"] == "fixture"
    finally:
        delivery.close()

    for field, value in (
        ("command", "/bin/false"),
        ("args", [fixture, "extra"]),
        ("cwd", str(tmp_path / "other")),
    ):
        mismatched = dict(server)
        mismatched[field] = value
        delivery = _agy_test_profile(tmp_path / field, pinned).mcp_delivery
        try:
            with pytest.raises(RuntimeError, match="launch pin"):
                delivery.normalize(sandbox, [mismatched])
        finally:
            delivery.close()


def test_policy_counters_are_shaped_counts_without_sensitive_content() -> None:
    manager = McpHttpBridgeManager(request_timeout=5.0)
    policy = BridgeServerPolicy.exact(methods=["tools/call"], tools=["probe.echo"])
    secret_argument = "counter-sensitive-argument"
    try:
        manager.reconcile({"fixture": _fixture_spec()}, {"fixture": policy})
        manager.handle_post(
            "/mcp/fixture",
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}).encode(),
        )
        manager.handle_post(
            "/mcp/fixture",
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "resources/list"}).encode(),
        )
        manager.handle_post(
            "/mcp/fixture",
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "probe.env", "arguments": {"secret": secret_argument}},
                }
            ).encode(),
        )
        manager.handle_post(
            "/mcp/fixture",
            json.dumps({"jsonrpc": "2.0", "method": "notifications/probe"}).encode(),
        )
        manager.handle_post(
            "/mcp/fixture",
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {"name": "probe.echo", "arguments": {"text": "ok"}},
                }
            ).encode(),
        )

        counters = manager.policy_counters()
        assert counters == {
            "fixture": {
                "methods": {"allowed": 3, "denied": 1},
                "tools": {"allowed": 1, "denied": 1},
                "notifications": {"allowed": 0, "denied": 1},
                "timeouts": 0,
                "expired": 0,
            }
        }
        serialized = json.dumps(counters)
        assert secret_argument not in serialized
        assert "probe.env" not in serialized
        assert "probe.echo" not in serialized
        assert "resources/list" not in serialized

        copy_check = manager.policy_counters()
        copy_check["fixture"]["methods"]["allowed"] = 999
        assert manager.policy_counters()["fixture"]["methods"]["allowed"] == 3
    finally:
        manager.stop_all()


def test_reconcile_requires_exactly_one_policy_per_spec_and_specs_are_copied() -> None:
    manager = McpHttpBridgeManager()
    spec = _fixture_spec()
    with pytest.raises(ValueError, match="exactly one matching policy"):
        manager.reconcile({"fixture": spec}, {})
    with pytest.raises(ValueError, match="exactly one matching policy"):
        manager.reconcile({}, {"fixture": BridgeServerPolicy.permissive()})

    try:
        policies = {"fixture": BridgeServerPolicy.permissive()}
        manager.reconcile({"fixture": spec}, policies)
        spec["command"] = "/bin/definitely-changed"
        assert manager.child_specs()["fixture"]["command"] == sys.executable
        inspected = manager.child_specs()
        inspected["fixture"]["command"] = "/bin/mutated"
        assert manager.child_specs()["fixture"]["command"] == sys.executable
    finally:
        manager.stop_all()


def test_admission_failure_revokes_same_named_live_bridge_child(tmp_path: Path) -> None:
    policy = _stdio_policy(command_pin=sys.executable)
    delivery = _agy_test_profile(tmp_path, policy).mcp_delivery
    sandbox = AcpSandbox()
    try:
        normalized = delivery.normalize(
            sandbox,
            [
                {
                    "name": "fixture",
                    "command": sys.executable,
                    "args": [str(_fixture_path())],
                    "env": [],
                }
            ],
        )
        delivery.prepare_transport(sandbox, normalized)
        assert delivery._bridge_manager.child_count() == 1

        with pytest.raises(RuntimeError, match="launch pin"):
            delivery.normalize(
                sandbox,
                [
                    {
                        "name": "fixture",
                        "command": "/bin/not-the-fixture",
                        "args": [str(_fixture_path())],
                        "env": [],
                    }
                ],
            )
        assert delivery._bridge_manager.child_count() == 0
    finally:
        delivery.close()


def test_public_payload_rechecks_active_policy_after_revocation(tmp_path: Path) -> None:
    delivery = _agy_test_profile(tmp_path, _stdio_policy()).mcp_delivery
    sandbox = AcpSandbox()
    try:
        normalized = delivery.normalize(
            sandbox,
            [
                {
                    "name": "fixture",
                    "command": sys.executable,
                    "args": [str(_fixture_path())],
                    "env": [],
                }
            ],
        )
        assert len(delivery.new_payload(normalized)) == 1
        delivery.update_policy(AgyMcpPolicyConfig())
        with pytest.raises(RuntimeError, match="not granted by active policy"):
            delivery.new_payload(normalized)
    finally:
        delivery.close()


def test_revoked_grant_renormalize_fails_and_removes_stale_same_named_child(
    tmp_path: Path,
) -> None:
    delivery = _agy_test_profile(tmp_path, _stdio_policy()).mcp_delivery
    sandbox = AcpSandbox()
    try:
        normalized = delivery.normalize(
            sandbox,
            [
                {
                    "name": "fixture",
                    "command": sys.executable,
                    "args": [str(_fixture_path())],
                    "env": [],
                }
            ],
        )
        delivery.update_policy(AgyMcpPolicyConfig())
        # Simulate drift in the same-trust harness/bridge layer: a stale child
        # is still present when admission is retried without its grant.
        delivery._bridge_manager.reconcile(
            {"fixture": _fixture_spec()}, {"fixture": BridgeServerPolicy.permissive()}
        )
        assert delivery._bridge_manager.child_count() == 1

        with pytest.raises(RuntimeError, match="not granted"):
            delivery.normalize(sandbox, normalized)
        assert delivery._bridge_manager.child_count() == 0
    finally:
        delivery.close()


def test_transport_mismatched_grant_does_not_admit_server(tmp_path: Path) -> None:
    policy = AgyMcpPolicyConfig(
        trust_class="t2-trusted-persistent", grants=[_http_grant("fixture")]
    )
    delivery = _agy_test_profile(tmp_path, policy).mcp_delivery
    sandbox = AcpSandbox()
    try:
        with pytest.raises(RuntimeError, match="not granted"):
            delivery.normalize(
                sandbox,
                [
                    {
                        "name": "fixture",
                        "command": sys.executable,
                        "args": [str(_fixture_path())],
                        "env": [],
                    }
                ],
            )
    finally:
        delivery.close()


def test_wildcard_tool_grant_is_rejected_before_bridge_admission() -> None:
    with pytest.raises(ValueError, match="exact tool names, not wildcard"):
        _stdio_policy(tools=["*"])


def test_policy_default_timeout_reaches_bridge_for_granted_server(tmp_path: Path) -> None:
    grant = _stdio_grant(tools=["probe.hang"])
    policy = AgyMcpPolicyConfig(
        trust_class="t2-trusted-persistent", default_request_timeout_s=0.1, grants=[grant]
    )
    delivery = _agy_test_profile(tmp_path, policy).mcp_delivery
    sandbox = AcpSandbox()
    try:
        normalized = delivery.normalize(
            sandbox,
            [
                {
                    "name": "fixture",
                    "command": sys.executable,
                    "args": [str(_fixture_path())],
                    "env": [],
                }
            ],
        )
        delivery.prepare_transport(sandbox, normalized)
        started = time.monotonic()
        status, response = _post(
            normalized[0]["url"],
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "probe.hang", "arguments": {}},
            },
            normalized[0]["headers"][0]["value"],
        )
        assert status == 504
        assert time.monotonic() - started < 2.0
        assert response["error"]["message"] == "stdio MCP request timed out"
    finally:
        delivery.close()


def test_concurrent_policy_updates_are_serialized_through_bridge_reconcile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    delivery = _agy_test_profile(tmp_path, AgyMcpPolicyConfig()).mcp_delivery
    manager = delivery._bridge_manager
    original_reconcile = manager.reconcile
    first_reconcile_entered = threading.Event()
    release_first_reconcile = threading.Event()
    second_reconcile_entered = threading.Event()
    second_update_started = threading.Event()
    calls = 0
    calls_lock = threading.Lock()

    def blocking_reconcile(
        specs: dict[str, dict[str, Any]], policies: dict[str, BridgeServerPolicy]
    ) -> None:
        nonlocal calls
        with calls_lock:
            calls += 1
            call_number = calls
        if call_number == 1:
            first_reconcile_entered.set()
            assert release_first_reconcile.wait(timeout=2.0)
        else:
            second_reconcile_entered.set()
        original_reconcile(specs, policies)

    def marked_update() -> None:
        second_update_started.set()
        delivery.update_policy(AgyMcpPolicyConfig())

    monkeypatch.setattr(manager, "reconcile", blocking_reconcile)
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)
    try:
        first = executor.submit(delivery.update_policy, AgyMcpPolicyConfig())
        assert first_reconcile_entered.wait(timeout=2.0)
        second = executor.submit(marked_update)
        assert second_update_started.wait(timeout=2.0)
        assert not second_reconcile_entered.wait(timeout=0.05)
        release_first_reconcile.set()
        first.result(timeout=2.0)
        second.result(timeout=2.0)
        assert second_reconcile_entered.is_set()
        assert calls == 2
    finally:
        release_first_reconcile.set()
        executor.shutdown(wait=True)
        delivery.close()


def test_expired_bridge_policy_denies_before_method_and_tool_filters() -> None:
    manager = McpHttpBridgeManager(request_timeout=5.0)
    policy = BridgeServerPolicy.exact(
        methods=["tools/call"],
        tools=["probe.echo"],
        expires_at_epoch=time.time() - 0.1,
    )
    try:
        manager.reconcile({"fixture": _fixture_spec()}, {"fixture": policy})
        status, payload = manager.handle_post(
            "/mcp/fixture",
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": "probe.echo", "arguments": {"text": "no"}},
                }
            ).encode(),
        )
        assert status == 200
        assert payload["error"]["data"] == {"diploid_policy_deny": True, "reason": "expired"}
        counters = manager.policy_counters()["fixture"]
        assert counters["expired"] == 1
        assert counters["methods"]["allowed"] == 0
        assert counters["tools"]["allowed"] == 0
    finally:
        manager.stop_all()


def test_expired_bridge_policy_denies_notifications_and_boundary_is_inclusive() -> None:
    expiry = time.time() - 0.1
    policy = BridgeServerPolicy.exact(
        methods=["notifications/probe"],
        tools=[],
        expires_at_epoch=expiry,
    )
    assert policy.expired(now=expiry) is True
    manager = McpHttpBridgeManager(request_timeout=5.0)
    try:
        manager.reconcile({"fixture": _fixture_spec()}, {"fixture": policy})
        status, payload = manager.handle_post(
            "/mcp/fixture",
            json.dumps({"jsonrpc": "2.0", "method": "notifications/probe"}).encode(),
        )
        assert status == 403
        assert payload["error"]["data"]["reason"] == "expired"
        assert manager.policy_counters()["fixture"]["expired"] == 1
    finally:
        manager.stop_all()


def test_bridge_http_server_uses_daemon_threads_and_compare_digest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import secrets

    calls: list[tuple[str, str]] = []
    real_compare = secrets.compare_digest

    def spy_compare(a: Any, b: Any) -> bool:
        calls.append((str(a), str(b)))
        return real_compare(a, b)

    monkeypatch.setattr(secrets, "compare_digest", spy_compare)
    manager = McpHttpBridgeManager(request_timeout=5.0)
    try:
        manager.reconcile(
            {"fixture": _fixture_spec()}, {"fixture": BridgeServerPolicy.permissive()}
        )
        url = manager.endpoint("fixture")
        assert manager._httpd is not None
        assert manager._httpd.daemon_threads is True
        status, _ = _post(
            url, {"jsonrpc": "2.0", "id": 1, "method": "ping"}, manager.auth_header["value"]
        )
        assert status == 200
        assert calls
        status_bad, _ = _post(url, {"jsonrpc": "2.0", "id": 2, "method": "ping"}, "wrong")
        assert status_bad == 403
        assert len(calls) >= 2
    finally:
        manager.stop_all()


def test_stdio_child_stop_closes_all_streams() -> None:
    from diploid_agent.acp_client.mcp_bridge import StdioMcpChild

    child = StdioMcpChild("fixture", _fixture_spec(), request_timeout=5.0)
    child.start()
    proc = child._proc
    assert proc is not None
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
    child.stop()
    assert proc.stdin.closed
    assert proc.stdout.closed
    assert proc.stderr.closed


def test_stdio_child_write_sanitizes_lone_surrogates() -> None:
    from diploid_agent.acp_client.mcp_bridge import StdioMcpChild

    child = StdioMcpChild("fixture", _fixture_spec(), request_timeout=5.0)
    try:
        child.start()
        response = child.request(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "probe.echo", "arguments": {"text": "a\ud800b"}},
            },
            timeout=5.0,
        )
        assert response["result"]["content"][0]["text"] == "a\ufffdb"
    finally:
        child.stop()


def test_concurrent_initialize_calls_are_serialized() -> None:
    from diploid_agent.acp_client.mcp_bridge import StdioMcpChild

    child = StdioMcpChild("fixture", _fixture_spec(), request_timeout=5.0)
    child.start()
    send_count = 0
    count_lock = threading.Lock()
    original_send = child._send_request

    def counting_send(message: dict[str, Any], timeout: float | None = None) -> dict[str, Any]:
        nonlocal send_count
        if message.get("method") == "initialize":
            time.sleep(0.1)
            with count_lock:
                send_count += 1
        return original_send(message, timeout=timeout)

    child._send_request = counting_send  # type: ignore[method-assign]
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(
                child.request,
                {"jsonrpc": "2.0", "id": "first", "method": "initialize", "params": {}},
                5.0,
            )
            f2 = pool.submit(
                child.request,
                {"jsonrpc": "2.0", "id": "second", "method": "initialize", "params": {}},
                5.0,
            )
            r1 = f1.result(timeout=5.0)
            r2 = f2.result(timeout=5.0)
        assert send_count == 1
        assert {r1["id"], r2["id"]} == {"first", "second"}
        assert r1["result"] == r2["result"]
    finally:
        child.stop()


def test_reconcile_does_not_hold_lock_across_child_stop_and_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from diploid_agent.acp_client.mcp_bridge import StdioMcpChild

    manager = McpHttpBridgeManager(request_timeout=5.0)
    start_entered = threading.Event()
    release_start = threading.Event()
    original_start = StdioMcpChild.start
    original_stop = StdioMcpChild.stop
    lock_free_during_start = False
    lock_free_during_stop = False

    def spy_start(self: StdioMcpChild) -> None:
        nonlocal lock_free_during_start
        # From another thread we check whether manager._lock is held.
        start_entered.set()
        assert release_start.wait(timeout=2.0)
        original_start(self)

    def spy_stop(self: StdioMcpChild) -> None:
        nonlocal lock_free_during_stop
        acquired_holder: list[bool] = []

        def probe() -> None:
            got = manager._lock.acquire(blocking=False)
            if got:
                manager._lock.release()
            acquired_holder.append(got)

        t = threading.Thread(target=probe)
        t.start()
        t.join(timeout=1.0)
        lock_free_during_stop = bool(acquired_holder and acquired_holder[0])
        original_stop(self)

    monkeypatch.setattr(StdioMcpChild, "start", spy_start)
    monkeypatch.setattr(StdioMcpChild, "stop", spy_stop)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(
            manager.reconcile,
            {"fixture": _fixture_spec()},
            {"fixture": BridgeServerPolicy.permissive()},
        )
        try:
            assert start_entered.wait(timeout=2.0)
            got = manager._lock.acquire(blocking=False)
            if got:
                manager._lock.release()
            lock_free_during_start = got
            release_start.set()
            future.result(timeout=5.0)
            assert lock_free_during_start is True

            manager.reconcile({}, {})
            assert lock_free_during_stop is True
        finally:
            release_start.set()
            manager.stop_all()


def test_stdio_mcp_child_start_resets_cached_initialize_response() -> None:
    from diploid_agent.acp_client.mcp_bridge import StdioMcpChild

    child = StdioMcpChild("fixture", _fixture_spec(), request_timeout=5.0)
    child._initialize_response = {"jsonrpc": "2.0", "result": {"serverInfo": {"name": "stale"}}}
    try:
        child.start()
        assert child._initialize_response is None
        resp = child.request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert resp["result"]["serverInfo"]["name"] == "synthetic-probe-mcp"
    finally:
        child.stop()


def test_stdio_mcp_child_reader_duplicate_id_does_not_deadlock() -> None:
    import io
    import queue

    from diploid_agent.acp_client.mcp_bridge import StdioMcpChild

    child = StdioMcpChild("fixture", _fixture_spec(), request_timeout=5.0)
    dup_lines = (
        b'{"jsonrpc":"2.0","id":1,"result":{"seq":1}}\n'
        b'{"jsonrpc":"2.0","id":1,"result":{"seq":2}}\n'
    )

    class FakeProc:
        stdout = io.BytesIO(dup_lines)

    waiter: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
    child._proc = FakeProc()  # type: ignore[assignment]
    child._pending["1"] = waiter

    reader_thread = threading.Thread(target=child._reader, daemon=True)
    reader_thread.start()
    reader_thread.join(timeout=2.0)
    assert not reader_thread.is_alive()
    assert waiter.get_nowait()["result"]["seq"] == 1


def test_prune_inactive_servers_skips_bad_entry_and_continues(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    import hashlib
    import logging

    import diploid_agent.acp_client.agy_child_containment as containment_mod
    from diploid_agent.acp_client.agy_child_containment import (
        AgyMcpChildContainmentBuilder,
        _server_key,
    )

    op_home = tmp_path / "operator-home"
    op_home.mkdir()
    monkeypatch.setattr(containment_mod, "_operator_home", lambda: op_home)

    seat_root = tmp_path / "seat"
    seat_root.mkdir()
    base_root = tmp_path / "containment"
    builder = AgyMcpChildContainmentBuilder(base_root=base_root, seat_root=seat_root)
    seat_dir = base_root / hashlib.sha256(str(builder.seat_root).encode()).hexdigest()[:16]
    seat_dir.mkdir(parents=True)

    active_dir = seat_dir / _server_key("keep")
    active_dir.mkdir()
    stale_dir = seat_dir / _server_key("stale")
    stale_dir.mkdir()
    rogue_file = seat_dir / "not-a-directory"
    rogue_file.write_text("bad", encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="diploid_agent.acp_client.agy_child_containment"):
        builder.prune_inactive_servers({"keep"})

    assert active_dir.exists()
    assert not stale_dir.exists()
    assert any("Failed to prune inactive" in rec.message for rec in caplog.records)
