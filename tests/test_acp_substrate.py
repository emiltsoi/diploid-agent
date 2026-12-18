"""Characterization tests for the WO A substrate seam."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from diploid_agent.acp_client import AcpClient, AcpPromptResult, DevinSubstrateProfile
from diploid_agent.acp_client.substrate import AgySubstrateProfile, ConfigFileMcpDelivery
from diploid_agent.config import EngineConfig
from diploid_agent.engine.acp import AcpEngine
from diploid_agent.engine.factory import build_engine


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

    def decompose_model_thought(
        self,
        model: str,
        advertised_models: list[str] | None = None,
        advertised_thoughts: list[str] | None = None,
    ) -> tuple[str, str | None]:
        return model, None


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
    profile = AgySubstrateProfile()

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
    with pytest.raises(ValueError, match="unsupported agy permission_mode"):
        AcpClient(agent_bin=agent_bin, permission_mode="dangerous", substrate=profile)


def test_agy_provider_selects_profile_without_changing_devin_default(tmp_path: Path) -> None:
    agent_bin = tmp_path / "agy"
    agent_bin.write_text("#!/bin/sh\n")
    agent_bin.chmod(0o755)
    config = EngineConfig(
        kind="acp",
        bin=str(agent_bin),
        model="gemini-4-neon",
        permission_mode="default",
        substrate={"kind": "agy"},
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


def test_agy_model_decomposition_requires_server_advertised_base() -> None:
    profile = AgySubstrateProfile()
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


def test_agy_mcp_is_fail_closed_until_c4() -> None:
    delivery = AgySubstrateProfile().mcp_delivery
    servers = [{"name": "s", "command": "cmd"}]

    assert delivery.new_payload([]) == []
    with pytest.raises(RuntimeError, match="not enabled before C4"):
        delivery.new_payload(servers)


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
        substrate=AgySubstrateProfile(),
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
                substrate={"kind": "agy"},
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
        substrate={"kind": "agy"},
        start_args=["acp"],
    )

    with pytest.raises(ValueError, match="missing required safety flags"):
        AcpEngine(config)


def test_agy_environment_scrubs_provider_conflicting_credentials() -> None:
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

    clean = AgySubstrateProfile().scrub_environment(env)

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
                substrate={"kind": "agy"},
            )
        )


def test_agy_model_selection_fails_closed_without_or_outside_server_truth() -> None:
    profile = AgySubstrateProfile()
    thoughts = ["low", "medium", "high", "xhigh"]

    with pytest.raises(ValueError, match="requires server-advertised"):
        profile.decompose_model_thought("gemini-4-neon", [], thoughts)
    with pytest.raises(ValueError, match="not server-advertised"):
        profile.decompose_model_thought("gemini-4-carbon", ["gemini-4-neon"], thoughts)


def test_agy_unsupported_mcp_prepares_generic_isolated_home(tmp_path: Path) -> None:
    from diploid_agent.acp_client.sandbox import AcpSandbox

    sandbox = AcpSandbox()
    AgySubstrateProfile().mcp_delivery.prepare_transport(sandbox, [])

    assert sandbox.devin_home is not None
    assert sandbox.devin_home.exists()
    assert not (sandbox.devin_home / ".config" / "devin").exists()
    assert not (sandbox.devin_home / ".codeium" / "windsurf").exists()
    assert not (sandbox.devin_home / ".local" / "bin").exists()
    assert AgySubstrateProfile().expose_control_channel() is False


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
            substrate={"kind": "agy"},
            start_args=[*base_args, denied],
        )
        with pytest.raises(ValueError, match="denied early-pilot flag"):
            AcpEngine(config)
