"""Characterization tests for the WO A substrate seam."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from diploid_agent.acp_client import AcpClient, AcpPromptResult, DevinSubstrateProfile
from diploid_agent.acp_client.substrate import ConfigFileMcpDelivery
from diploid_agent.config import EngineConfig
from diploid_agent.engine.acp import AcpEngine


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
