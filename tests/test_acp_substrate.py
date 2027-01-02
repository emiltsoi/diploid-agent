"""Characterization tests for the WO A substrate seam."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

import diploid_agent.config as config_module
from diploid_agent.acp_client import AcpClient, AcpPromptResult, DevinSubstrateProfile
from diploid_agent.acp_client.sandbox import AcpSandbox
from diploid_agent.acp_client.substrate import AgySubstrateProfile, ConfigFileMcpDelivery
from diploid_agent.config import AgyMcpPolicyConfig, AgyMcpServerGrantConfig, EngineConfig
from diploid_agent.engine.acp import AcpEngine
from diploid_agent.engine.factory import build_engine


def _agy_test_profile(tmp_path: Path, **kwargs: Any) -> AgySubstrateProfile:
    values: dict[str, Any] = {
        "seat_root": tmp_path / "seat",
        "state_layout": "isolated-seat",
    }
    values.update(kwargs)
    return AgySubstrateProfile(**values)


def test_devin_profile_preserves_legacy_start_and_auth_shape(tmp_path: Path) -> None:
    agent_bin = tmp_path / "devin"
    agent_bin.write_text("#!/bin/sh\n")
    agent_bin.chmod(0o755)

    profile = DevinSubstrateProfile()
    client = AcpClient(agent_bin=agent_bin, api_key="test-key", model="swe-1.7", substrate=profile)

    assert client.substrate.name == "devin"
    assert client.model == "swe-1-7"
    assert client.start_args == ["acp", "--model", "swe-1-7"]
    assert profile.auth_environment("test-key") == {
        "WINDSURF_API_KEY": "test-key",
        "ACP_API_KEY": "test-key",
    }
    assert isinstance(profile.mcp_delivery, ConfigFileMcpDelivery)


def test_devin_profile_loads_model_context_windows(monkeypatch, tmp_path: Path) -> None:
    agent_bin = tmp_path / "devin"
    agent_bin.write_text("#!/bin/sh\n")
    agent_bin.chmod(0o755)
    payload = (
        '{"families":[{"variants":['
        '{"model_uid":"swe-2-high","max_context_tokens":200000},'
        '{"model_uid":"swe-1-7","max_context_tokens":128000}'
        "]}]}"
    )

    class Proc:
        returncode = 0
        stdout = payload
        stderr = ""

    monkeypatch.setattr(
        "diploid_agent.acp_client.substrate.subprocess.run",
        lambda *args, **kwargs: Proc(),
    )

    windows = DevinSubstrateProfile().load_model_context_windows(agent_bin)

    assert windows["swe-2-high"] == 200000
    assert windows["swe-1-7"] == 128000


def test_devin_profile_preserves_engine_credential_precedence(monkeypatch, tmp_path: Path) -> None:
    creds = tmp_path / ".local" / "share" / "devin" / "credentials.toml"
    creds.parent.mkdir(parents=True, exist_ok=True)
    creds.write_text('windsurf_api_key = "creds-key"')
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("WINDSURF_API_KEY", "env-key")

    profile = DevinSubstrateProfile()

    assert profile.load_engine_api_key() == "creds-key"
    assert profile.load_api_key() == "env-key"


def test_acp_engine_preserves_devin_dotted_model_start_args(tmp_path: Path) -> None:
    agent_bin = tmp_path / "devin"
    agent_bin.write_text("#!/bin/sh\n")
    agent_bin.chmod(0o755)
    config = EngineConfig(kind="acp", bin=str(agent_bin), model="swe-1.7")

    engine = AcpEngine(config, api_key="test-key")

    assert engine._client.start_args == ["acp", "--model", "swe-1-7"]


class InlineDelivery:
    restart_on_drift = False

    def normalize(self, sandbox: Any, servers: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
        return list(servers or [])

    def prepare_transport(self, sandbox: Any, servers: list[dict[str, Any]]) -> None:
        return None

    def rewrite_before_session(self, sandbox: Any, servers: list[dict[str, Any]] | None) -> None:
        return None

    def new_payload(self, servers: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return list(servers)

    def resume_payload(self, servers: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return list(servers)


class InlineSubstrate:
    name = "inline-test"
    default_agent_bin = "unused"

    def __init__(self) -> None:
        self.mcp_delivery = InlineDelivery()

    def resolve_agent_bin(self, agent_bin: str | Path) -> Path:
        return Path(agent_bin)

    def default_start_args(self, model: str) -> list[str]:
        return ["acp", "--provider-model", self.normalize_model(model)]

    def pre_subcommand_args(self) -> list[str]:
        return []

    def normalize_model(self, model: str) -> str:
        return model.upper()

    def load_api_key(self) -> str | None:
        return None

    def load_engine_api_key(self) -> str | None:
        return None

    def auth_environment(self, api_key: str | None) -> dict[str, str]:
        return {}

    def requires_api_key(self) -> bool:
        return False

    def load_model_context_windows(self, agent_bin: str | Path) -> dict[str, int | None]:
        return {"custom-model": 64000}

    def session_mode(self, permission_mode: str) -> str:
        return "default"

    def scrub_environment(self, env: dict[str, str]) -> dict[str, str]:
        return env

    def expose_control_channel(self) -> bool:
        return True

    def isolate_data_home(self) -> bool:
        return False

    def validate_start_args(self, start_args: list[str]) -> None:
        return None

    def validate_agent_info(self, agent_info: dict[str, Any]) -> None:
        return None

    def validate_thought_level(
        self, thought_level: str, advertised_thoughts: list[str] | None = None
    ) -> None:
        return None

    def requires_observed_thought_readback(self) -> bool:
        return False

    def decompose_model_thought(
        self,
        model: str,
        advertised_models: list[str] | None = None,
        advertised_thoughts: list[str] | None = None,
    ) -> tuple[str, str | None]:
        return model, None

    def permission_decision(self, params: dict[str, Any]) -> dict[str, Any]:
        return {"outcome": {"outcome": "selected", "optionId": "allow"}}


def test_custom_substrate_controls_model_mcp_payload_and_key_requirement(
    monkeypatch, tmp_path: Path
) -> None:
    agent_bin = tmp_path / "agent"
    agent_bin.write_text("#!/bin/sh\n")
    substrate = InlineSubstrate()
    client = AcpClient(agent_bin=agent_bin, model="custom-model", substrate=substrate)
    client._loop = asyncio.new_event_loop()
    calls: list[tuple[str, Any]] = []

    async def fake_call(method: str, params: Any, timeout: float | None = None) -> Any:
        calls.append((method, params))
        if method == "session/new":
            return {"sessionId": "s-1", "configOptions": []}
        return {}

    async def fake_prompt(*args: Any, **kwargs: Any) -> AcpPromptResult:
        return AcpPromptResult(reply="ok")

    monkeypatch.setattr(client, "_call", fake_call)
    monkeypatch.setattr(client, "_prompt", fake_prompt)

    servers = [{"name": "inline", "command": "cmd", "args": [], "env": []}]
    result = client._loop.run_until_complete(client._create_session("hi", mcp_servers=servers))

    assert result.reply == "ok"
    assert client.model == "CUSTOM-MODEL"
    assert client.start_args == ["acp", "--provider-model", "CUSTOM-MODEL"]
    assert calls[0][1]["mcpServers"] == servers


def test_inline_mcp_drift_does_not_restart_transport(monkeypatch, tmp_path: Path) -> None:
    agent_bin = tmp_path / "agent"
    agent_bin.write_text("#!/bin/sh\n")
    substrate = InlineSubstrate()
    client = AcpClient(agent_bin=agent_bin, model="custom-model", substrate=substrate)

    class Proc:
        returncode = None
        pid = 12345

        def kill(self) -> None:
            self.returncode = -9

        def terminate(self) -> None:
            self.returncode = -15

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    client._loop = loop
    client._thread = thread
    client._proc = Proc()
    client._initialized = True
    client._transport_healthy = True
    client._mcp_servers = []
    monkeypatch.setattr(client._control, "ensure_listening", lambda: None)
    monkeypatch.setattr(client._watchdog, "start", lambda: None)
    monkeypatch.setattr(client, "close", lambda: (_ for _ in ()).throw(AssertionError("restart")))

    try:
        changed = [{"name": "new-inline", "type": "http", "url": "https://mcp.example.test"}]
        client._ensure_started(changed)

        assert client._mcp_servers == changed
        assert client._initialized is True
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=2)
        loop.close()


def test_agy_inline_mcp_drift_reconciles_removed_bridge_before_returning(
    monkeypatch, tmp_path: Path
) -> None:
    agent_bin = tmp_path / "agy"
    agent_bin.write_text("#!/bin/sh\n")
    agent_bin.chmod(0o755)
    fixture = Path(__file__).parents[1] / "probes" / "synthetic_mcp_server.py"
    policy = AgyMcpPolicyConfig(
        trust_class="t2-trusted-persistent",
        grants=[
            AgyMcpServerGrantConfig(
                name="fixture",
                purpose="inline drift regression fixture",
                capability_classes=["local-read"],
                command_pin=sys.executable,
                args_pin=[str(fixture)],
                accept_unsandboxed_child=True,
                child_containment={"backend": "none"},
                tools=["probe.echo"],
            )
        ],
    )
    substrate = _agy_test_profile(tmp_path, mcp_policy=policy)
    client = AcpClient(
        agent_bin=agent_bin,
        model="gemini-4-neon",
        permission_mode="default",
        substrate=substrate,
    )
    delivery = substrate.mcp_delivery

    normalized = delivery.normalize(
        client._sandbox,
        [
            {
                "name": "fixture",
                "command": sys.executable,
                "args": [str(fixture)],
                "env": [],
            }
        ],
    )
    delivery.prepare_transport(client._sandbox, normalized)
    assert delivery._bridge_manager.child_count() == 1

    class Proc:
        returncode = None
        pid = 12345

        def kill(self) -> None:
            self.returncode = -9

        def terminate(self) -> None:
            self.returncode = -15

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    client._loop = loop
    client._thread = thread
    client._proc = Proc()
    client._initialized = True
    client._transport_healthy = True
    client._mcp_servers = normalized
    monkeypatch.setattr(client._control, "ensure_listening", lambda: None)
    monkeypatch.setattr(client._watchdog, "start", lambda: None)
    monkeypatch.setattr(client, "close", lambda: (_ for _ in ()).throw(AssertionError("restart")))

    try:
        client._ensure_started([])

        assert client._mcp_servers == []
        assert delivery._bridge_manager.child_count() == 0
    finally:
        delivery.close()
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=2)
        loop.close()


def test_acp_engine_delegates_default_start_args_and_context_windows(tmp_path: Path) -> None:
    agent_bin = tmp_path / "agent"
    agent_bin.write_text("#!/bin/sh\n")
    agent_bin.chmod(0o755)
    substrate = InlineSubstrate()
    config = EngineConfig(kind="acp", bin=str(agent_bin), model="custom-model")

    engine = AcpEngine(config, substrate=substrate)

    assert engine._client.start_args == ["acp", "--provider-model", "CUSTOM-MODEL"]
    assert engine.model_context_window("custom-model") == 64000


def test_agy_profile_start_args_auth_and_fail_closed_modes(tmp_path: Path) -> None:
    agent_bin = tmp_path / "agy"
    agent_bin.write_text("#!/bin/sh\n")
    agent_bin.chmod(0o755)
    profile = _agy_test_profile(tmp_path)

    client = AcpClient(
        agent_bin=agent_bin,
        model="gemini-4-neon",
        permission_mode="default",
        substrate=profile,
    )

    assert client.start_args == [
        "acp",
        "--process-per-session",
        "--sandbox",
        "--disable-telemetry",
        "--include-default-customizations=false",
    ]
    assert client.acp_mode == "default"
    assert client._api_key is None

    normal_client = AcpClient(
        agent_bin=agent_bin,
        model="gemini-4-neon",
        permission_mode="normal",
        substrate=profile,
    )
    assert normal_client.acp_mode == "default"

    accept_client = AcpClient(
        agent_bin=agent_bin,
        model="gemini-4-neon",
        permission_mode="accept-edits",
        substrate=profile,
    )
    assert accept_client.acp_mode == "accept-edits"

    for blocked_mode in ("auto", "plan", "smart", "dangerous", "bypass"):
        with pytest.raises(ValueError, match="unsupported agy permission_mode"):
            AcpClient(agent_bin=agent_bin, permission_mode=blocked_mode, substrate=profile)


def test_agy_provider_selects_profile_without_changing_devin_default(tmp_path: Path) -> None:
    agent_bin = tmp_path / "agy"
    agent_bin.write_text("#!/bin/sh\n")
    agent_bin.chmod(0o755)
    config = EngineConfig(
        kind="acp",
        bin=str(agent_bin),
        model="gemini-4-neon",
        permission_mode="default",
        substrate={"kind": "agy", "seat_root": tmp_path / "seat", "state_layout": "isolated-seat"},
    )

    engine = AcpEngine(config)

    assert engine.substrate.name == "agy"
    assert engine._client.start_args == [
        "acp",
        "--process-per-session",
        "--sandbox",
        "--disable-telemetry",
        "--include-default-customizations=false",
    ]


def test_agy_model_decomposition_requires_server_advertised_base(tmp_path: Path) -> None:
    profile = _agy_test_profile(tmp_path)
    advertised = ["gemini-4-neon", "gemini-4-hydrogen", "gemini-pro-orchestrator"]

    thoughts = ["low", "medium", "high", "xhigh"]
    assert profile.decompose_model_thought("gemini-4-neon-high", advertised, thoughts) == (
        "gemini-4-neon",
        "high",
    )
    assert profile.decompose_model_thought("gemini-pro-orchestrator", advertised, thoughts) == (
        "gemini-pro-orchestrator",
        None,
    )
    with pytest.raises(ValueError, match="not server-advertised"):
        profile.decompose_model_thought("claude-opus-5-5-low", advertised, thoughts)


def test_agy_mcp_rejects_unnormalized_wire_entries(tmp_path: Path) -> None:
    delivery = _agy_test_profile(tmp_path).mcp_delivery
    servers = [{"name": "s", "command": "cmd"}]

    assert delivery.new_payload([]) == []
    with pytest.raises(RuntimeError, match="only normalized HTTP entries"):
        delivery.new_payload(servers)


def test_agy_create_session_sends_only_http_mcp_wire(monkeypatch, tmp_path: Path) -> None:
    agent_bin = tmp_path / "agy"
    agent_bin.write_text("#!/bin/sh\n")
    agent_bin.chmod(0o755)
    http_policy = AgyMcpPolicyConfig(
        trust_class="t2-trusted-persistent",
        grants=[
            AgyMcpServerGrantConfig(
                name="fixture-http",
                purpose="offline direct HTTP substrate test",
                transport="http",
                capability_classes=["local-read"],
                allow_unfiltered_http=True,
            )
        ],
    )
    client = AcpClient(
        agent_bin=agent_bin,
        model="gemini-4-neon",
        permission_mode="default",
        substrate=_agy_test_profile(tmp_path, mcp_policy=http_policy),
    )
    client._loop = asyncio.new_event_loop()
    calls: list[tuple[str, Any]] = []

    async def fake_call(method: str, params: Any, timeout: float | None = None) -> Any:
        calls.append((method, params))
        if method == "session/new":
            return {"sessionId": "s-1", "configOptions": []}
        return {}

    async def fake_apply(*args: Any, **kwargs: Any) -> tuple[str, str | None]:
        return "gemini-4-neon", None

    async def fake_prompt(*args: Any, **kwargs: Any) -> AcpPromptResult:
        return AcpPromptResult(reply="ok")

    monkeypatch.setattr(client, "_call", fake_call)
    monkeypatch.setattr(client, "_apply_session_config", fake_apply)
    monkeypatch.setattr(client, "_prompt", fake_prompt)

    servers = [
        {
            "type": "http",
            "name": "fixture-http",
            "url": "http://127.0.0.1:8123/mcp",
            "headers": [{"name": "X-Probe", "value": "nonsecret"}],
        }
    ]
    try:
        result = client._loop.run_until_complete(client._create_session("hi", mcp_servers=servers))
    finally:
        client.substrate.mcp_delivery.close()

    assert result.reply == "ok"
    wire = calls[0][1]["mcpServers"]
    assert wire == servers
    assert "_diploid_bridge" not in wire[0]


def test_agy_create_session_decomposes_model_against_server_truth(
    monkeypatch, tmp_path: Path
) -> None:
    agent_bin = tmp_path / "agy"
    agent_bin.write_text("#!/bin/sh\n")
    agent_bin.chmod(0o755)
    client = AcpClient(
        agent_bin=agent_bin,
        model="gemini-4-neon-high",
        permission_mode="default",
        substrate=_agy_test_profile(tmp_path),
    )
    client._loop = asyncio.new_event_loop()
    calls: list[tuple[str, Any]] = []

    async def fake_call(method: str, params: Any, timeout: float | None = None) -> Any:
        calls.append((method, params))
        if method == "session/new":
            return {
                "sessionId": "s-1",
                "configOptions": [
                    {
                        "id": "model",
                        "currentValue": "gemini-4-neon",
                        "options": [{"value": "gemini-4-neon"}],
                    },
                    {
                        "id": "thought_level",
                        "currentValue": "high",
                        "options": [{"value": "low"}, {"value": "high"}],
                    },
                ],
            }
        if params.get("configId") == "thought_level":
            return {
                "configOptions": [
                    {"id": "thought_level", "currentValue": params["value"]},
                ]
            }
        return {}

    async def fake_prompt(*args: Any, **kwargs: Any) -> AcpPromptResult:
        return AcpPromptResult(reply="ok")

    monkeypatch.setattr(client, "_call", fake_call)
    monkeypatch.setattr(client, "_prompt", fake_prompt)

    result = client._loop.run_until_complete(client._create_session("hi"))

    assert result.reply == "ok"
    config_calls = [params for method, params in calls if method == "session/set_config_option"]
    assert {"sessionId": "s-1", "configId": "model", "value": "gemini-4-neon"} in config_calls
    assert {"sessionId": "s-1", "configId": "thought_level", "value": "high"} in config_calls


def test_agy_selection_requires_substrate_kind_and_explicit_defaults(tmp_path: Path) -> None:
    agent_bin = tmp_path / "agy"
    agent_bin.write_text("#!/bin/sh\n")
    agent_bin.chmod(0o755)

    with pytest.raises(ValueError, match="unknown engine provider"):
        build_engine(EngineConfig(provider="agy", kind="acp"))

    with pytest.raises(ValueError, match="explicit agy model"):
        AcpEngine(
            EngineConfig(
                kind="acp",
                bin=str(agent_bin),
                permission_mode="default",
                substrate={
                    "kind": "agy",
                    "seat_root": tmp_path / "seat",
                    "state_layout": "isolated-seat",
                },
            )
        )


def test_agy_rejects_start_args_missing_required_safety_flags(tmp_path: Path) -> None:
    agent_bin = tmp_path / "agy"
    agent_bin.write_text("#!/bin/sh\n")
    agent_bin.chmod(0o755)
    config = EngineConfig(
        kind="acp",
        bin=str(agent_bin),
        model="gemini-4-neon",
        permission_mode="default",
        substrate={"kind": "agy", "seat_root": tmp_path / "seat", "state_layout": "isolated-seat"},
        start_args=["acp"],
    )

    with pytest.raises(ValueError, match="missing required safety flags"):
        AcpEngine(config)


def test_agy_start_args_are_structurally_validated(tmp_path: Path) -> None:
    agent_bin = tmp_path / "agy"
    agent_bin.write_text("#!/bin/sh\n")
    agent_bin.chmod(0o755)
    base = {
        "kind": "acp",
        "bin": str(agent_bin),
        "model": "gemini-4-neon",
        "permission_mode": "default",
        "substrate": {
            "kind": "agy",
            "seat_root": tmp_path / "seat",
            "state_layout": "isolated-seat",
        },
    }
    valid = [
        "acp",
        "--process-per-session",
        "--sandbox",
        "--disable-telemetry",
        "--include-default-customizations=false",
    ]

    AcpEngine(EngineConfig(**base, start_args=valid))

    invalid_shapes = [
        [
            "--process-per-session",
            "--sandbox",
            "--disable-telemetry",
            "--include-default-customizations=false",
        ],
        [*valid, "--sandbox=false"],
        [*valid, "--disable_telemetry=false"],
        [*valid, "--process-per-session=false"],
        [*valid, "--include-default-customizations"],
        [*valid, "--include-default-customizations=true"],
        [*valid, "--sandbox"],
        [*valid, "false"],
        [arg for arg in valid if arg != "--sandbox"],
    ]
    for start_args in invalid_shapes:
        with pytest.raises(ValueError, match="agy start_args|customizations|safety flag"):
            AcpEngine(EngineConfig(**base, start_args=start_args))


def test_agy_rejects_expanded_devin_default_path(monkeypatch, tmp_path: Path) -> None:
    home = tmp_path / "home"
    devin = home / ".local" / "bin" / "devin"
    devin.parent.mkdir(parents=True)
    devin.write_text("#!/bin/sh\n")
    devin.chmod(0o755)
    monkeypatch.setattr("diploid_agent.engine.acp._operator_home", lambda: home)

    with pytest.raises(ValueError, match="distinct from the Devin default"):
        AcpEngine(
            EngineConfig(
                kind="acp",
                bin=str(devin),
                model="gemini-4-neon",
                permission_mode="default",
                substrate={
                    "kind": "agy",
                    "seat_root": tmp_path / "seat",
                    "state_layout": "isolated-seat",
                },
            )
        )


def test_agy_agent_info_validation_requires_antigravity_identity(tmp_path: Path) -> None:
    profile = _agy_test_profile(tmp_path)

    profile.validate_agent_info({"name": "Antigravity ACP Server", "version": "1.6.0"})
    with pytest.raises(ValueError, match="unexpected agent identity"):
        profile.validate_agent_info({"title": "Devin", "version": "3000.11.205"})


def test_agy_explicit_thought_requires_server_truth(tmp_path: Path) -> None:
    profile = _agy_test_profile(tmp_path)

    profile.validate_thought_level("low", ["low", "high"])
    with pytest.raises(ValueError, match="not server-advertised"):
        profile.validate_thought_level("max", ["low", "high"])
    with pytest.raises(ValueError, match="requires server-advertised"):
        profile.validate_thought_level("low", [])


def test_agy_environment_scrubs_provider_conflicting_credentials(tmp_path: Path) -> None:
    env = {
        "WINDSURF_API_KEY": "x",
        "ACP_API_KEY": "x",
        "DEVIN_API_KEY": "x",
        "ANTHROPIC_API_KEY": "x",
        "OPENAI_API_KEY": "x",
        "GEMINI_API_KEY": "x",
        "GOOGLE_APPLICATION_CREDENTIALS": "x",
        "DIPLOID_CONTROL_TOKEN": "x",
        "DIPLOID_PRIVATE_IDENTITY_PATHS": "1",
        "HOME": "/tmp/test-home",
        "PATH": "/bin",
    }

    clean = _agy_test_profile(tmp_path).scrub_environment(env)

    assert clean == {"HOME": "/tmp/test-home", "PATH": "/bin"}


def test_agy_provider_direct_construction_is_rejected(tmp_path: Path) -> None:
    agent_bin = tmp_path / "agy"
    agent_bin.write_text("#!/bin/sh\n")
    agent_bin.chmod(0o755)

    with pytest.raises(ValueError, match="provider=agy is not a substrate selector"):
        AcpEngine(
            EngineConfig(
                provider="agy",
                kind="acp",
                bin=str(agent_bin),
                model="gemini-4-neon",
                permission_mode="default",
                substrate={
                    "kind": "agy",
                    "seat_root": tmp_path / "seat",
                    "state_layout": "isolated-seat",
                },
            )
        )


def test_agy_model_selection_fails_closed_without_or_outside_server_truth(tmp_path: Path) -> None:
    profile = _agy_test_profile(tmp_path)
    thoughts = ["low", "medium", "high", "xhigh"]

    with pytest.raises(ValueError, match="requires server-advertised"):
        profile.decompose_model_thought("gemini-4-neon", [], thoughts)
    with pytest.raises(ValueError, match="not server-advertised"):
        profile.decompose_model_thought("gemini-4-carbon", ["gemini-4-neon"], thoughts)


def test_agy_mcp_prepares_explicit_isolated_seat_home(tmp_path: Path) -> None:
    from diploid_agent.acp_client.sandbox import AcpSandbox

    sandbox = AcpSandbox()
    _agy_test_profile(tmp_path).mcp_delivery.prepare_transport(sandbox, [])

    assert sandbox.devin_home is not None
    assert sandbox.devin_home.exists()
    assert not (sandbox.devin_home / ".config" / "devin").exists()
    assert not (sandbox.devin_home / ".codeium" / "windsurf").exists()
    assert not (sandbox.devin_home / ".local" / "bin").exists()
    assert _agy_test_profile(tmp_path).expose_control_channel() is False


def test_agy_rejects_auth_bypass_workspace_and_control_start_flags(tmp_path: Path) -> None:
    agent_bin = tmp_path / "agy"
    agent_bin.write_text("#!/bin/sh\n")
    agent_bin.chmod(0o755)
    base_args = [
        "acp",
        "--process-per-session",
        "--sandbox",
        "--disable-telemetry",
        "--include-default-customizations=false",
    ]
    for denied in (
        "--dangerously-skip-permissions",
        "--login",
        "--gemini-dir",
        "--app-data-dir",
        "--add-dir",
        "--worker",
        "--ide-mcp-port",
    ):
        config = EngineConfig(
            kind="acp",
            bin=str(agent_bin),
            model="gemini-4-neon",
            permission_mode="default",
            substrate={
                "kind": "agy",
                "seat_root": tmp_path / "seat",
                "state_layout": "isolated-seat",
            },
            start_args=[*base_args, denied],
        )
        with pytest.raises(ValueError, match="unapproved early-pilot flag"):
            AcpEngine(config)


def _agy_client_for_session_tests(tmp_path: Path, thought_level: str | None = None) -> AcpClient:
    agent_bin = tmp_path / "agy"
    agent_bin.write_text("#!/bin/sh\n")
    agent_bin.chmod(0o755)
    client = AcpClient(
        agent_bin=agent_bin,
        model="gemini-4-neon",
        thought_level=thought_level,
        permission_mode="default",
        substrate=_agy_test_profile(tmp_path),
    )
    client._loop = asyncio.new_event_loop()
    return client


def test_agy_explicit_thought_fails_before_session_config_mutation(
    monkeypatch, tmp_path: Path
) -> None:
    client = _agy_client_for_session_tests(tmp_path, thought_level="max")
    calls: list[tuple[str, Any]] = []

    async def fake_call(method: str, params: Any, timeout: float | None = None) -> Any:
        calls.append((method, params))
        return {}

    monkeypatch.setattr(client, "_call", fake_call)
    session_result = {
        "configOptions": [
            {"id": "model", "options": [{"value": "gemini-4-neon"}]},
            {"id": "thought_level", "options": [{"value": "low"}, {"value": "high"}]},
        ]
    }

    with pytest.raises(ValueError, match="thought_level 'max' is not server-advertised"):
        client._loop.run_until_complete(
            client._apply_session_config("s-1", "gemini-4-neon", session_result=session_result)
        )
    assert calls == []


def test_agy_live_suffixed_model_requires_exact_thought_readback(
    monkeypatch, tmp_path: Path
) -> None:
    client = _agy_client_for_session_tests(tmp_path)
    client._state._model_options = ["gemini-4-neon"]
    client._state._thought_options = ["low", "high"]
    client._state._session_models["s-1"] = "gemini-4-hydrogen"

    async def fake_call(method: str, params: Any, timeout: float | None = None) -> Any:
        if params.get("configId") == "thought_level":
            return {"configOptions": []}
        return {}

    monkeypatch.setattr(client, "_call", fake_call)

    with pytest.raises(ValueError, match="thought_level application was not server-observed"):
        client._loop.run_until_complete(client._set_session_model("s-1", "gemini-4-neon-low"))
    assert "s-1" not in client._state._session_models or (
        client._state._session_models["s-1"] == "gemini-4-hydrogen"
    )


def test_agy_live_suffixed_model_accepts_exact_thought_readback(
    monkeypatch, tmp_path: Path
) -> None:
    client = _agy_client_for_session_tests(tmp_path)
    client._state._model_options = ["gemini-4-neon"]
    client._state._thought_options = ["low", "high"]
    client._state._session_models["s-1"] = "gemini-4-hydrogen"

    async def fake_call(method: str, params: Any, timeout: float | None = None) -> Any:
        if params.get("configId") == "thought_level":
            return {
                "configOptions": [
                    {"id": "thought_level", "currentValue": params["value"]},
                ]
            }
        return {}

    monkeypatch.setattr(client, "_call", fake_call)

    applied = client._loop.run_until_complete(client._set_session_model("s-1", "gemini-4-neon-low"))
    assert applied == "gemini-4-neon"
    assert client._state._session_models["s-1"] == "gemini-4-neon"
    assert client._state._session_efforts["s-1"] == "low"


def test_acp_engine_wires_agy_mcp_policy_and_update_wrapper(tmp_path: Path) -> None:
    agent_bin = tmp_path / "agy"
    agent_bin.write_text("#!/bin/sh\n")
    agent_bin.chmod(0o755)
    policy = AgyMcpPolicyConfig(
        trust_class="t2-trusted-persistent",
        grants=[
            AgyMcpServerGrantConfig(
                name="fixture",
                purpose="engine wiring fixture",
                capability_classes=["local-read"],
                command_pin=sys.executable,
                args_pin=[str(Path(__file__).parents[1] / "probes" / "synthetic_mcp_server.py")],
                accept_unsandboxed_child=True,
                child_containment={"backend": "none"},
                tools=["probe.echo"],
            )
        ],
    )
    config = EngineConfig(
        kind="acp",
        bin=str(agent_bin),
        model="gemini-4-neon",
        permission_mode="default",
        substrate={
            "kind": "agy",
            "seat_root": tmp_path / "seat",
            "state_layout": "isolated-seat",
            "mcp_policy": policy,
        },
    )

    engine = AcpEngine(config)

    assert engine.substrate.mcp_delivery.policy.grants[0].name == "fixture"
    engine.update_mcp_policy(AgyMcpPolicyConfig())
    assert engine.substrate.mcp_delivery.policy.grants == []
    engine.substrate.mcp_delivery.close()


def test_devin_engine_mcp_policy_update_fails_cleanly(tmp_path: Path) -> None:
    agent_bin = tmp_path / "devin"
    agent_bin.write_text("#!/bin/sh\n")
    agent_bin.chmod(0o755)
    engine = AcpEngine(
        EngineConfig(kind="acp", bin=str(agent_bin), model="swe-1.7"),
        api_key="test-key",
    )

    with pytest.raises(RuntimeError, match="supported only for the agy substrate"):
        engine.update_mcp_policy(AgyMcpPolicyConfig())


def test_agy_mcp_update_policy_object_path_rechecks_expiry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    start = datetime.now(UTC)
    expiry = start + timedelta(hours=1)
    grant = AgyMcpServerGrantConfig(
        name="fixture",
        purpose="offline lifecycle object-path test",
        capability_classes=["local-read"],
        command_pin="/bin/fixture",
        args_pin=["--fixture"],
        granted_at=start,
        expires_at=expiry,
    )
    monkeypatch.setattr(config_module, "_agy_mcp_now", lambda: start)
    expiring_policy = AgyMcpPolicyConfig(
        trust_class="t1-persistent-provisional",
        grants=[grant],
    )
    profile = _agy_test_profile(tmp_path, mcp_policy=AgyMcpPolicyConfig())
    assert profile.mcp_delivery.policy.grants == []

    monkeypatch.setattr(config_module, "_agy_mcp_now", lambda: expiry)
    with pytest.raises(ValueError, match="expired grant"):
        profile.update_mcp_policy(expiring_policy)
    assert profile.mcp_delivery.policy.grants == []
    assert profile.mcp_delivery._grant_for(expiring_policy, "fixture", "stdio") is None


def test_agy_mcp_expired_grant_reconciles_child_out_and_fails_payload(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    start = datetime.now(UTC)
    expiry = start + timedelta(hours=1)
    monkeypatch.setattr(config_module, "_agy_mcp_now", lambda: start)
    fixture = str(Path(__file__).parents[1] / "probes" / "synthetic_mcp_server.py")
    grant = AgyMcpServerGrantConfig(
        name="fixture",
        purpose="offline lifecycle reconcile fixture",
        capability_classes=["local-read"],
        command_pin=sys.executable,
        args_pin=[fixture],
        accept_unsandboxed_child=True,
        child_containment={"backend": "none"},
        methods=["tools/list", "tools/call"],
        tools=["probe.echo"],
        granted_at=start,
        expires_at=expiry,
    )
    policy = AgyMcpPolicyConfig(trust_class="t2-trusted-persistent", grants=[grant])
    profile = _agy_test_profile(tmp_path, mcp_policy=policy)
    delivery = profile.mcp_delivery
    sandbox = AcpSandbox()
    normalized = delivery.normalize(
        sandbox,
        [
            {
                "name": "fixture",
                "command": sys.executable,
                "args": [fixture],
                "env": [],
            }
        ],
    )
    try:
        delivery.prepare_transport(sandbox, normalized)
        assert delivery._bridge_manager.child_count() == 1
        assert delivery.new_payload(normalized)[0]["name"] == "fixture"

        monkeypatch.setattr(config_module, "_agy_mcp_now", lambda: expiry)
        with pytest.raises(RuntimeError, match="not granted"):
            delivery.new_payload(normalized)
        delivery.rewrite_before_session(sandbox, normalized)
        assert delivery._bridge_manager.child_count() == 0
    finally:
        delivery.close()


def test_devin_permission_decision_preserves_legacy_behavior() -> None:
    profile = DevinSubstrateProfile()
    assert profile.permission_decision({"options": [{"optionId": "allow-once"}]}) == {
        "outcome": {"outcome": "selected", "optionId": "allow-once"}
    }
    assert profile.permission_decision({"options": []}) == {
        "outcome": {"outcome": "selected", "optionId": "allow"}
    }
    assert profile.permission_decision({"options": ["invalid"]}) == {
        "outcome": {"outcome": "cancelled"}
    }
    assert profile.permission_decision({}) == {
        "outcome": {"outcome": "selected", "optionId": "allow"}
    }


def test_agy_permission_decision_fails_closed(tmp_path: Path) -> None:
    profile = _agy_test_profile(tmp_path)
    # Prefers reject_once over reject_always and allow options.
    params = {
        "options": [
            {"optionId": "opt-allow", "kind": "allow_once"},
            {"optionId": "opt-reject-always", "kind": "reject_always"},
            {"optionId": "opt-reject-once", "kind": "reject_once"},
        ]
    }
    assert profile.permission_decision(params) == {
        "outcome": {"outcome": "selected", "optionId": "opt-reject-once"}
    }
    # Falls back to reject_always when reject_once is absent.
    assert profile.permission_decision(
        {
            "options": [
                {"optionId": "opt-allow", "kind": "allow_once"},
                {"optionId": "opt-reject-always", "kind": "reject_always"},
            ]
        }
    ) == {"outcome": {"outcome": "selected", "optionId": "opt-reject-always"}}
    # Recognizes clearly named deny/reject optionId when kind is omitted.
    assert profile.permission_decision(
        {"options": [{"optionId": "allow"}, {"optionId": "deny_once"}]}
    ) == {"outcome": {"outcome": "selected", "optionId": "deny_once"}}
    # Never auto-approves when only allow or ambiguous options are present.
    assert profile.permission_decision(
        {"options": [{"optionId": "allow_once", "kind": "allow_once"}]}
    ) == {"outcome": {"outcome": "cancelled"}}
    assert profile.permission_decision({"options": [{"optionId": "allow_without_reject"}]}) == {
        "outcome": {"outcome": "cancelled"}
    }
    assert profile.permission_decision({}) == {"outcome": {"outcome": "cancelled"}}


def _read_permission_params(
    path: Path,
    *,
    kind: str = "read",
    name: str | None = "read_file",
    location: Path | None = None,
    options: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    tool_call: dict[str, Any] = {
        "toolCallId": "call-1",
        "kind": kind,
        "rawInput": {"Path": json.dumps(str(path))},
        "locations": [{"path": str(location if location is not None else path)}],
    }
    if name is not None:
        tool_call["name"] = name
    return {
        "sessionId": "s-1",
        "toolCall": tool_call,
        "options": options
        or [
            {"optionId": "allow-once", "kind": "allow_once"},
            {"optionId": "reject-once", "kind": "reject_once"},
        ],
    }


def test_agy_scoped_read_allowlist_allows_exact_read_once(tmp_path: Path) -> None:
    allowed = tmp_path / "persona" / "SOUL.md"
    allowed.parent.mkdir()
    allowed.write_text("soul\n", encoding="utf-8")
    profile = _agy_test_profile(tmp_path, read_file_allowlist=[allowed])

    decision = profile.permission_decision(_read_permission_params(allowed))

    assert decision == {"outcome": {"outcome": "selected", "optionId": "allow-once"}}


@pytest.mark.parametrize(
    ("relative_path", "option_id"),
    [
        ("inbox/nested/attachment.txt", "allow-once"),
        ("inbox", "allow-once"),
        ("inbox-archive/attachment.txt", "reject-once"),
        (".", "reject-once"),
        ("private.txt", "reject-once"),
        ("inbox/link.txt", "reject-once"),
    ],
)
def test_agy_scoped_read_allowlist_directory_boundaries(
    tmp_path: Path, relative_path: str, option_id: str
) -> None:
    inbox = tmp_path / "inbox"
    (inbox / "nested").mkdir(parents=True)
    (inbox / "nested" / "attachment.txt").touch()
    (tmp_path / "inbox-archive").mkdir()
    (tmp_path / "inbox-archive" / "attachment.txt").touch()
    private = tmp_path / "private.txt"
    private.touch()
    (inbox / "link.txt").symlink_to(private)
    profile = _agy_test_profile(tmp_path, read_file_allowlist=[inbox])

    decision = profile.permission_decision(_read_permission_params(tmp_path / relative_path))

    assert decision == {"outcome": {"outcome": "selected", "optionId": option_id}}


def test_agy_scoped_read_allowlist_allows_child_of_lazily_created_directory(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    profile = _agy_test_profile(tmp_path, read_file_allowlist=[inbox])
    inbox.mkdir()
    attachment = inbox / "attachment.txt"
    attachment.touch()

    decision = profile.permission_decision(_read_permission_params(attachment))

    assert decision == {"outcome": {"outcome": "selected", "optionId": "allow-once"}}


def test_agy_scoped_read_allowlist_resolves_lexical_alias_but_not_sibling(tmp_path: Path) -> None:
    persona = tmp_path / "persona"
    persona.mkdir()
    allowed = persona / "SOUL.md"
    allowed.write_text("soul\n", encoding="utf-8")
    outside = persona / "AGENTS.md"
    outside.write_text("rules\n", encoding="utf-8")
    profile = _agy_test_profile(tmp_path, read_file_allowlist=[allowed])
    alias = persona / ".." / "persona" / "SOUL.md"

    assert profile.permission_decision(_read_permission_params(alias)) == {
        "outcome": {"outcome": "selected", "optionId": "allow-once"}
    }
    assert profile.permission_decision(_read_permission_params(outside)) == {
        "outcome": {"outcome": "selected", "optionId": "reject-once"}
    }


def test_agy_scoped_read_allowlist_never_implies_write_or_ambiguous_read(tmp_path: Path) -> None:
    allowed = tmp_path / "persona" / "SOUL.md"
    allowed.parent.mkdir()
    allowed.write_text("soul\n", encoding="utf-8")
    other = tmp_path / "persona" / "OTHER.md"
    profile = _agy_test_profile(tmp_path, read_file_allowlist=[allowed])

    assert profile.permission_decision(_read_permission_params(allowed, kind="edit")) == {
        "outcome": {"outcome": "selected", "optionId": "reject-once"}
    }
    assert profile.permission_decision(_read_permission_params(allowed, location=other)) == {
        "outcome": {"outcome": "selected", "optionId": "reject-once"}
    }
    assert profile.permission_decision(_read_permission_params(allowed, name="run_command")) == {
        "outcome": {"outcome": "selected", "optionId": "reject-once"}
    }


def test_agy_scoped_read_allowlist_requires_allow_once_not_allow_always(tmp_path: Path) -> None:
    allowed = tmp_path / "persona" / "SOUL.md"
    allowed.parent.mkdir()
    allowed.write_text("soul\n", encoding="utf-8")
    profile = _agy_test_profile(tmp_path, read_file_allowlist=[allowed])
    options = [
        {"optionId": "allow-always", "kind": "allow_always"},
        {"optionId": "reject-once", "kind": "reject_once"},
    ]

    assert profile.permission_decision(_read_permission_params(allowed, options=options)) == {
        "outcome": {"outcome": "cancelled"}
    }


def test_agy_scoped_write_allowlist_allows_exact_write_once(tmp_path: Path) -> None:
    allowed = tmp_path / "persona" / "journal"
    profile = _agy_test_profile(tmp_path, write_file_allowlist=[allowed])
    target = allowed / "2026-12-31.md"

    decision = profile.permission_decision(_write_permission_params(target))

    assert decision == {"outcome": {"outcome": "selected", "optionId": "allow-once"}}


def test_agy_scoped_write_allowlist_directory_boundaries(tmp_path: Path) -> None:
    persona = tmp_path / "persona"
    profile = _agy_test_profile(tmp_path, write_file_allowlist=[persona])

    for relative, option_id in (
        ("persona/notes/x.md", "allow-once"),
        ("persona", "allow-once"),
        ("persona-evil/x.md", "reject-once"),
        (".", "reject-once"),
    ):
        decision = profile.permission_decision(_write_permission_params(tmp_path / relative))
        assert decision == {"outcome": {"outcome": "selected", "optionId": option_id}}


def test_agy_scoped_write_allowlist_never_implies_read_or_ambiguous_write(
    tmp_path: Path,
) -> None:
    allowed = tmp_path / "persona"
    profile = _agy_test_profile(tmp_path, write_file_allowlist=[allowed])
    target = allowed / "SOUL.md"

    assert profile.permission_decision(
        _write_permission_params(target, kind="read", name="read_file")
    ) == {"outcome": {"outcome": "selected", "optionId": "reject-once"}}
    assert profile.permission_decision(_write_permission_params(target, name="run_command")) == {
        "outcome": {"outcome": "selected", "optionId": "reject-once"}
    }


def test_agy_write_allowlist_rejects_symlink_entry(tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.mkdir()
    link = tmp_path / "linked-target"
    link.symlink_to(target, target_is_directory=True)

    with pytest.raises(ValueError, match="write_file_allowlist.*must not be symlinks"):
        _agy_test_profile(tmp_path, write_file_allowlist=[link])


def test_agy_scoped_write_allowlist_renders_seatbelt_subpaths(tmp_path: Path) -> None:
    persona = tmp_path / "persona"
    home = _agy_test_profile(tmp_path, write_file_allowlist=[persona]).substrate_home

    profile_text = home.profile_text()

    assert f"(subpath {json.dumps(str(persona.resolve()))})" in profile_text


def _write_permission_params(
    path: Path,
    *,
    kind: str = "edit",
    name: str | None = "write_file",
) -> dict[str, Any]:
    return _read_permission_params(path, kind=kind, name=name)


def _mcp_permission_params(
    server: str | None,
    tool: str | None,
    *,
    options: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    raw_input: dict[str, Any] = {}
    if server is not None:
        raw_input["serverName"] = server
    if tool is not None:
        raw_input["toolName"] = tool
    return {
        "sessionId": "s-1",
        "toolCall": {
            "toolCallId": "call-1",
            "kind": "execute",
            "name": "call_mcp_tool",
            "rawInput": raw_input,
        },
        "options": options
        or [
            {"optionId": "allow-once", "kind": "allow_once"},
            {"optionId": "reject-once", "kind": "reject_once"},
        ],
    }


def _mcp_policy_with(tool_names: list[str]) -> AgyMcpPolicyConfig:
    fixture = Path(__file__).parents[1] / "probes" / "synthetic_mcp_server.py"
    return AgyMcpPolicyConfig(
        trust_class="t3-high-trust-persistent",
        grants=[
            AgyMcpServerGrantConfig(
                name="diploid-memory",
                purpose="permission mediation fixture",
                capability_classes=["memory-read"],
                command_pin=sys.executable,
                args_pin=[str(fixture)],
                accept_provider_data_exposure=True,
                child_containment={"backend": "seatbelt", "python_runtime": True},
                tools=tool_names,
            )
        ],
    )


def test_agy_permission_decision_allows_granted_mcp_call(tmp_path: Path) -> None:
    profile = _agy_test_profile(
        tmp_path, mcp_policy=_mcp_policy_with(["memory_status", "memory_recall"])
    )

    decision = profile.permission_decision(
        _mcp_permission_params("diploid-memory", "memory_status")
    )

    assert decision == {"outcome": {"outcome": "selected", "optionId": "allow-once"}}


def test_agy_permission_decision_rejects_ungranted_mcp_tool(tmp_path: Path) -> None:
    profile = _agy_test_profile(tmp_path, mcp_policy=_mcp_policy_with(["memory_status"]))

    decision = profile.permission_decision(
        _mcp_permission_params("diploid-memory", "memory_retain")
    )

    assert decision == {"outcome": {"outcome": "selected", "optionId": "reject-once"}}


def test_agy_permission_decision_rejects_ungranted_mcp_server(tmp_path: Path) -> None:
    profile = _agy_test_profile(tmp_path, mcp_policy=_mcp_policy_with(["memory_status"]))

    decision = profile.permission_decision(_mcp_permission_params("diploid-mesh", "mesh_send"))

    assert decision == {"outcome": {"outcome": "selected", "optionId": "reject-once"}}


def test_agy_permission_decision_rejects_expired_mcp_grant(tmp_path: Path) -> None:
    policy = _mcp_policy_with(["memory_status"])
    policy.grants[0].expires_at = datetime.now(UTC) - timedelta(hours=1)
    with pytest.raises(ValueError, match="expired"):
        _agy_test_profile(tmp_path, mcp_policy=policy)


def test_agy_permission_decision_rejects_mcp_call_without_allow_once(tmp_path: Path) -> None:
    profile = _agy_test_profile(tmp_path, mcp_policy=_mcp_policy_with(["memory_status"]))
    params = _mcp_permission_params(
        "diploid-memory",
        "memory_status",
        options=[
            {"optionId": "allow-always", "kind": "allow_always"},
            {"optionId": "reject-once", "kind": "reject_once"},
        ],
    )

    assert profile.permission_decision(params) == {
        "outcome": {"outcome": "selected", "optionId": "reject-once"}
    }


def test_agy_permission_decision_rejects_unparseable_mcp_call(tmp_path: Path) -> None:
    profile = _agy_test_profile(tmp_path, mcp_policy=_mcp_policy_with(["memory_status"]))

    decision = profile.permission_decision(_mcp_permission_params("diploid-memory", None))

    assert decision == {"outcome": {"outcome": "selected", "optionId": "reject-once"}}


def test_agy_permission_decision_allows_mcp_display_name_form(tmp_path: Path) -> None:
    profile = _agy_test_profile(tmp_path, mcp_policy=_mcp_policy_with(["memory_status"]))
    params = _mcp_permission_params(None, None)
    params["toolCall"]["name"] = "mcp(diploid-memory/memory_status)"
    params["toolCall"]["rawInput"] = {}

    decision = profile.permission_decision(params)

    assert decision == {"outcome": {"outcome": "selected", "optionId": "allow-once"}}


def test_agy_permission_decision_allows_pascal_case_mcp_args(tmp_path: Path) -> None:
    profile = _agy_test_profile(tmp_path, mcp_policy=_mcp_policy_with(["memory_status"]))
    params = _mcp_permission_params(None, None)
    params["toolCall"]["rawInput"] = {
        "ServerName": "diploid-memory",
        "ToolName": "memory_status",
        "Arguments": {},
    }

    decision = profile.permission_decision(params)

    assert decision == {"outcome": {"outcome": "selected", "optionId": "allow-once"}}


def test_acp_engine_wires_agy_read_file_allowlist(tmp_path: Path) -> None:
    agent_bin = tmp_path / "agy"
    agent_bin.write_text("#!/bin/sh\n")
    agent_bin.chmod(0o755)
    allowed = tmp_path / "persona" / "SOUL.md"
    config = EngineConfig(
        kind="acp",
        bin=str(agent_bin),
        model="gemini-4-neon",
        permission_mode="default",
        substrate={
            "kind": "agy",
            "seat_root": tmp_path / "seat",
            "state_layout": "isolated-seat",
            "read_file_allowlist": [allowed],
        },
    )

    engine = AcpEngine(config)

    assert engine.substrate.read_file_allowlist == frozenset({allowed.resolve()})
    engine.substrate.mcp_delivery.close()


def test_acp_engine_wires_agy_write_file_allowlist(tmp_path: Path) -> None:
    agent_bin = tmp_path / "agy"
    agent_bin.write_text("#!/bin/sh\n")
    agent_bin.chmod(0o755)
    allowed = tmp_path / "persona"
    config = EngineConfig(
        kind="acp",
        bin=str(agent_bin),
        model="gemini-4-neon",
        permission_mode="default",
        substrate={
            "kind": "agy",
            "seat_root": tmp_path / "seat",
            "state_layout": "isolated-seat",
            "write_file_allowlist": [allowed],
        },
    )

    engine = AcpEngine(config)

    assert engine.substrate.write_file_allowlist == frozenset({allowed.resolve()})
    assert engine.substrate.substrate_home.extra_writable_paths == (allowed.resolve(),)
    engine.substrate.mcp_delivery.close()


def test_reconcile_bridges_and_update_policy_log_warning_on_error(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    fixture = str(Path(__file__).parents[1] / "probes" / "synthetic_mcp_server.py")
    grant = AgyMcpServerGrantConfig(
        name="fixture",
        purpose="offline warning log test",
        capability_classes=["local-read"],
        command_pin=sys.executable,
        args_pin=[fixture],
        accept_unsandboxed_child=True,
        child_containment={"backend": "none"},
        methods=["tools/list", "tools/call"],
        tools=["probe.echo"],
    )
    policy = AgyMcpPolicyConfig(trust_class="t2-trusted-persistent", grants=[grant])
    profile = _agy_test_profile(tmp_path, mcp_policy=policy)
    delivery = profile.mcp_delivery
    sandbox = AcpSandbox()
    try:
        normalized = delivery.normalize(
            sandbox,
            [{"name": "fixture", "command": sys.executable, "args": [fixture], "env": []}],
        )
        delivery.prepare_transport(sandbox, normalized)
        assert delivery._bridge_manager.child_count() == 1

        # Trigger mismatch in _reconcile_bridges via tampered bridge spec.
        tampered = [dict(normalized[0])]
        tampered[0]["_diploid_bridge"] = dict(
            normalized[0]["_diploid_bridge"], command="/bin/wrong"
        )
        with caplog.at_level("WARNING", logger="diploid_agent.acp_client.substrate"):
            delivery.rewrite_before_session(sandbox, tampered)
        assert any(
            "Failed to reconcile bridged MCP server fixture" in rec.message
            for rec in caplog.records
        )

        # Trigger mismatch in update_policy via repinned grant.
        caplog.clear()
        delivery.prepare_transport(sandbox, normalized)
        repinned = AgyMcpPolicyConfig(
            trust_class="t2-trusted-persistent",
            grants=[grant.model_copy(update={"command_pin": "/bin/other"})],
        )
        with caplog.at_level("WARNING", logger="diploid_agent.acp_client.substrate"):
            delivery.update_policy(repinned)
        assert any(
            "Failed to reconcile bridged MCP server fixture" in rec.message
            for rec in caplog.records
        )
    finally:
        delivery.close()
