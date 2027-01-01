"""Tests for ephemeral scoped harness broker credentials and routes."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from diploid_agent.config import (
    AgyMcpPolicyConfig,
    AgyMcpServerGrantConfig,
    Config,
    DiploidConfig,
    HarnessConfig,
    McpServerConfig,
    PersonaConfig,
    PlanConfig,
    Secrets,
    SubstrateConfig,
    TimerConfig,
)
from diploid_agent.harness_broker import HarnessBrokerCredentialIssuer
from diploid_agent.mcp import McpManager
from diploid_agent.runtime.agent_runtime import AgentRuntime
from diploid_agent.transport.http import create_app


def _fixture_root() -> Path:
    return Path(__file__).parent / "fixtures" / "test-pilot"


def _grant(
    name: str,
    scope: str,
    *,
    tools: list[str] | None = None,
    mesh: bool = False,
) -> AgyMcpServerGrantConfig:
    return AgyMcpServerGrantConfig(
        name=name,
        purpose="broker test grant",
        transport="stdio",
        capability_classes=["mesh"] if mesh else ["memory-read", "memory-write"],
        command_pin="/bin/python",
        args_pin=["-m", "fixture"],
        tools=tools
        or (
            ["memory_recall", "memory_retain", "memory_promote", "memory_status"]
            if not mesh
            else []
        ),
        accept_provider_data_exposure=not mesh,
        accept_memory_write_risk=not mesh,
        accept_external_side_effects=mesh,
        harness_credential_scopes=[scope],  # type: ignore[list-item]
    )


def _config(
    tmp_path: Path, *, with_servers: bool = False, listen_host: str = "127.0.0.1"
) -> Config:
    grants = [
        _grant("diploid-memory", "memory"),
        _grant(
            "diploid-mesh",
            "mesh-runtime",
            tools=["mesh_send", "mesh_status", "mesh_list", "mesh_thread"],
            mesh=True,
        ),
    ]
    servers = []
    if with_servers:
        servers = [
            McpServerConfig(
                name="diploid-memory",
                command="python",
                args=["-m", "diploid_agent.memory_mcp", "--chat-id", "{chat_id}"],
            ),
            McpServerConfig(
                name="diploid-mesh",
                command="python",
                args=["-m", "diploid_mesh.mcp", "--chat-id", "{chat_id}"],
            ),
        ]
    return Config(
        diploid=DiploidConfig(
            bin="/bin/echo",
            model="gemini-helium",
            permission_mode="default",
            substrate=SubstrateConfig(
                kind="agy",
                seat_root=tmp_path / "seat",
                state_layout="isolated-seat",
                mcp_policy=AgyMcpPolicyConfig(
                    trust_class="t3-high-trust-persistent",
                    grants=grants,
                ),
            ),
        ),
        persona=PersonaConfig(name="test-pilot", profile_root=_fixture_root()),
        harness=HarnessConfig(
            listen_host=listen_host,
            sessions_root=tmp_path / "sessions",
            session_store_path=tmp_path / "sessions.jsonl",
            plan=PlanConfig(root=tmp_path / "plans"),
            memory={"backend": "file"},  # type: ignore[arg-type]
            timer=TimerConfig(enabled=False),
            mcp={"servers": servers, "default_enabled": [s.name for s in servers]},  # type: ignore[arg-type]
            mesh={"agent_name": "test-pilot"},  # type: ignore[arg-type]
        ),
        secrets=Secrets(WINDSURF_API_KEY="test-key", HARNESS_API_KEY="harness-key"),
    )


def _runtime_and_client(tmp_path: Path) -> tuple[AgentRuntime, TestClient]:
    config = _config(tmp_path)
    runtime = AgentRuntime(config)
    return runtime, TestClient(create_app(config, runtime))


def test_scoped_broker_grants_require_loopback_even_when_operator_plane_disabled(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="scoped broker credentials require loopback"):
        _config(tmp_path, listen_host="0.0.0.0")


def test_issuer_scopes_are_stable_and_separated() -> None:
    issuer = HarnessBrokerCredentialIssuer()
    memory = issuer.issue(server_name="diploid-memory", chat_id="chat-1", scope="memory")
    again = issuer.issue(server_name="diploid-memory", chat_id="chat-1", scope="memory")
    mesh = issuer.issue(
        server_name="diploid-mesh",
        chat_id="chat-1",
        scope="mesh-runtime",
        sender="test-pilot",
    )

    assert memory == again
    assert memory != mesh
    assert len(memory) >= 32
    assert issuer.authenticate(memory, scope="memory") is not None
    assert issuer.authenticate(memory, scope="mesh-runtime") is None
    assert issuer.authenticate(mesh, scope="memory") is None
    assert issuer.authenticate("wrong", scope="memory") is None


def test_mcp_render_injects_exact_scoped_ephemeral_tokens(tmp_path: Path) -> None:
    config = _config(tmp_path, with_servers=True)
    issuer = HarnessBrokerCredentialIssuer()
    manager = McpManager(config, broker_issuer=issuer)

    rendered = {server["name"]: server for server in manager.enabled_servers("chat-1")}
    memory_env = dict(item.split("=", 1) for item in rendered["diploid-memory"]["env"])
    mesh_env = dict(item.split("=", 1) for item in rendered["diploid-mesh"]["env"])

    memory_token = memory_env["DIPLOID_HARNESS_BROKER_TOKEN"]
    mesh_token = mesh_env["DIPLOID_HARNESS_BROKER_TOKEN"]
    assert memory_token != mesh_token
    assert issuer.authenticate(memory_token, scope="memory").chat_id == "chat-1"  # type: ignore[union-attr]
    mesh_credential = issuer.authenticate(mesh_token, scope="mesh-runtime")
    assert mesh_credential is not None
    assert mesh_credential.sender == "test-pilot"

    rerendered = {server["name"]: server for server in manager.enabled_servers("chat-1")}
    memory_env_again = dict(item.split("=", 1) for item in rerendered["diploid-memory"]["env"])
    assert memory_env_again["DIPLOID_HARNESS_BROKER_TOKEN"] == memory_token


def test_broker_memory_routes_require_exact_token_and_chat(tmp_path: Path) -> None:
    runtime, client = _runtime_and_client(tmp_path)
    token = runtime.broker_credentials.issue(
        server_name="diploid-memory",
        chat_id="chat-1",
        scope="memory",
    )
    headers = {"X-Broker-Token": token}

    assert client.post("/broker/memory/retain", json={}).status_code == 422
    assert (
        client.post(
            "/broker/memory/retain",
            json={"chat_id": "chat-1", "content": "x"},
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/broker/memory/retain",
            headers={"X-Broker-Token": "wrong"},
            json={"chat_id": "chat-1", "content": "x"},
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/broker/memory/retain",
            headers=headers,
            json={"chat_id": "other", "content": "x"},
        ).status_code
        == 403
    )

    retained = client.post(
        "/broker/memory/retain",
        headers=headers,
        json={"chat_id": "chat-1", "content": "prefer tea", "tags": ["preference"]},
    )
    assert retained.status_code == 200

    recalled = client.post(
        "/broker/memory/recall",
        headers=headers,
        json={"chat_id": "chat-1", "query": "tea"},
    )
    assert recalled.status_code == 200
    assert "tea" in recalled.json()["reply"]

    promoted = client.post(
        "/broker/memory/promote",
        headers=headers,
        json={"chat_id": "chat-1", "message": "operator prefers tea"},
    )
    assert promoted.status_code == 200

    extra = client.post(
        "/broker/memory/recall",
        headers=headers,
        json={"chat_id": "chat-1", "query": "tea", "unexpected": True},
    )
    assert extra.status_code == 422


def test_broker_memory_status_is_minimized(tmp_path: Path) -> None:
    runtime, client = _runtime_and_client(tmp_path)
    token = runtime.broker_credentials.issue(
        server_name="diploid-memory",
        chat_id="chat-1",
        scope="memory",
    )
    resp = client.get("/broker/memory/status/chat-1", headers={"X-Broker-Token": token})
    assert resp.status_code == 200
    body = resp.json()
    assert body["backend"] == "file"
    assert "transcript_turns" in body
    for forbidden in ("model", "cwd", "session_id", "context_usage", "last_turn_metrics"):
        assert forbidden not in body


def test_broker_mesh_turn_state_is_minimized(tmp_path: Path) -> None:
    runtime, client = _runtime_and_client(tmp_path)
    token = runtime.broker_credentials.issue(
        server_name="diploid-mesh",
        chat_id="chat-1",
        scope="mesh-runtime",
        sender="test-pilot",
    )
    resp = client.get("/broker/mesh/turn-state/chat-1", headers={"X-Broker-Token": token})
    assert resp.status_code == 200
    assert resp.json() == {"chat_id": "chat-1", "status": "idle", "start_time": None}


def test_broker_mesh_notify_pins_sender_and_validates_msg_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime, client = _runtime_and_client(tmp_path)
    token = runtime.broker_credentials.issue(
        server_name="diploid-mesh",
        chat_id="chat-1",
        scope="mesh-runtime",
        sender="test-pilot",
    )
    calls: list[dict[str, Any]] = []

    def fake_float(chat_id: str, **kwargs: Any) -> None:
        calls.append({"chat_id": chat_id, **kwargs})

    monkeypatch.setattr(runtime, "float_mesh_to_telegram", fake_float)
    headers = {"X-Broker-Token": token}
    msg_id = str(uuid.uuid4())

    spoof = client.post(
        "/broker/mesh/notify/chat-1",
        headers=headers,
        json={
            "sender": "other",
            "recipient": "peer-agent",
            "body": "hello",
            "msg_id": msg_id,
        },
    )
    assert spoof.status_code == 403
    assert calls == []

    bad_id = client.post(
        "/broker/mesh/notify/chat-1",
        headers=headers,
        json={
            "sender": "test-pilot",
            "recipient": "peer-agent",
            "body": "hello",
            "msg_id": "not-a-uuid",
        },
    )
    assert bad_id.status_code == 422

    bad_action = client.post(
        "/broker/mesh/notify/chat-1",
        headers=headers,
        json={
            "sender": "test-pilot",
            "recipient": "peer-agent",
            "body": "hello",
            "action": "thread-close-now",
            "msg_id": msg_id,
        },
    )
    assert bad_action.status_code == 422

    bad_recipient = client.post(
        "/broker/mesh/notify/chat-1",
        headers=headers,
        json={
            "sender": "test-pilot",
            "recipient": "peer-agent\nspoofed",
            "body": "hello",
            "msg_id": msg_id,
        },
    )
    assert bad_recipient.status_code == 422

    ok = client.post(
        "/broker/mesh/notify/chat-1",
        headers=headers,
        json={
            "sender": "test-pilot",
            "recipient": "peer-agent",
            "body": "hello",
            "action": "info",
            "reply": "end",
            "msg_id": msg_id,
        },
    )
    assert ok.status_code == 202
    assert calls == [
        {
            "chat_id": "chat-1",
            "sender": "test-pilot",
            "recipient": "peer-agent",
            "body": "hello",
            "action": "info",
            "reply": "end",
            "msg_id": msg_id,
        }
    ]


def test_substrate_sanitizer_admits_broker_token_only_with_scope() -> None:
    from diploid_agent.acp_client.substrate import AgyHttpMcpDelivery

    delivery = AgyHttpMcpDelivery()
    env = [
        "DIPLOID_HARNESS_BROKER_TOKEN=broker-token",
        "HARNESS_API_KEY=general-key",
        "SAFE_VALUE=ok",
    ]
    scoped = _grant("diploid-memory", "memory")
    unscoped = AgyMcpServerGrantConfig(
        name="unscoped",
        purpose="broker test grant",
        transport="stdio",
        capability_classes=["memory-read"],
        command_pin="/bin/python",
        args_pin=["-m", "fixture"],
        tools=["memory_recall"],
        accept_provider_data_exposure=True,
        env_allowlist=["SAFE_VALUE"],
    )
    scoped.env_allowlist.append("SAFE_VALUE")

    scoped_env = delivery._sanitize_stdio_env(env, scoped)
    assert scoped_env["DIPLOID_HARNESS_BROKER_TOKEN"] == "broker-token"
    assert scoped_env["SAFE_VALUE"] == "ok"
    assert "HARNESS_API_KEY" not in scoped_env

    unscoped_env = delivery._sanitize_stdio_env(env, unscoped)
    assert "DIPLOID_HARNESS_BROKER_TOKEN" not in unscoped_env
    assert unscoped_env["SAFE_VALUE"] == "ok"
