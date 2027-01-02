"""Structured per-seat agy ``--settings`` + terminal-sandbox policy tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from diploid_agent.acp_client.client import AcpClient
from diploid_agent.acp_client.substrate import AgySubstrateProfile
from diploid_agent.config import (
    AgyPermissionRulesConfig,
    AgySettingsConfig,
    EngineConfig,
    SubstrateConfig,
)
from diploid_agent.engine.acp import AcpEngine
from diploid_agent.runtime.continuation_runner import (
    continuation_child_engine_config,
    continuation_child_start_args,
)

_THEIA_SETTINGS = {
    "agentMode": "accept-edits",
    "toolPermission": "always-proceed",
    "enableTerminalSandbox": False,
    "allowNonWorkspaceAccess": True,
    "permissions": {
        "allow": [
            "command(*)",
            "read_file(*)",
            "write_file(/fleet/seats/theia/seat)",
            "write_file(/fleet/repos/diploid-agent)",
        ],
        "deny": [
            "write_file(/fleet/repos/diploid-agent-stable)",
            "read_file(/operator-state/.mesh)",
            "write_file(/operator-state/.ssh)",
        ],
    },
}


def _profile(tmp_path: Path, **kwargs: Any) -> AgySubstrateProfile:
    return AgySubstrateProfile(
        seat_root=tmp_path / "seat",
        state_layout="isolated-seat",
        **kwargs,
    )


def _substrate(tmp_path: Path, **kwargs: Any) -> SubstrateConfig:
    return SubstrateConfig.model_validate(
        {
            "kind": "agy",
            "seat_root": tmp_path / "seat",
            "state_layout": "isolated-seat",
            **kwargs,
        }
    )


def _engine_config(
    tmp_path: Path,
    start_args: list[str] | None = None,
    **substrate_kwargs: Any,
) -> EngineConfig:
    agent_bin = tmp_path / "agy"
    agent_bin.write_text("#!/bin/sh\n")
    agent_bin.chmod(0o755)
    return EngineConfig(
        kind="acp",
        bin=str(agent_bin),
        model="gemini-4-neon",
        permission_mode="accept-edits",
        start_args=start_args,
        substrate={
            "kind": "agy",
            "seat_root": tmp_path / "seat",
            "state_layout": "isolated-seat",
            **substrate_kwargs,
        },
    )


def test_settings_reject_unknown_and_secret_capable_keys() -> None:
    for payload in (
        {"sandboxProxy": "http://127.0.0.1:1"},
        {"statusLine": "echo hi"},
        {"hooks": {"pre": "x"}},
        {"model": "gemini"},
        {"mcpServers": {"x": {}}},
        {"title": "x"},
        {"unknownFutureKey": 1},
    ):
        with pytest.raises(ValidationError):
            AgySettingsConfig.model_validate(payload)


def test_settings_block_auto_and_plan_modes() -> None:
    for mode in ("auto", "plan"):
        with pytest.raises(ValidationError):
            AgySettingsConfig.model_validate({"agentMode": mode})
    assert (
        AgySettingsConfig.model_validate({"agentMode": "accept-edits"}).agentMode == "accept-edits"
    )


def test_permission_rules_reject_malformed_and_secret_looking() -> None:
    for rule in (
        "read_file",
        "()",
        "read_file(",
        "read_file()",
        "read file(*)",
        "read_file(\x00*)",
        "write_file(/x/" + "a" * 300 + ")",
        "command(curl -H 'token=" + "ghp_" + "a" * 24 + "')",
        "command(cat /key " + "-----BEGIN " + "RSA PRIVATE KEY-----)",
    ):
        with pytest.raises(ValidationError):
            AgyPermissionRulesConfig.model_validate({"allow": [rule]})


def test_permission_rules_reject_duplicates_and_overlap() -> None:
    with pytest.raises(ValidationError, match="duplicate"):
        AgyPermissionRulesConfig.model_validate({"allow": ["command(*)", "command(*)"]})
    with pytest.raises(ValidationError, match="multiple lists"):
        AgyPermissionRulesConfig.model_validate(
            {"allow": ["read_file(*)"], "deny": ["read_file(*)"]}
        )
    with pytest.raises(ValidationError, match="exceeds"):
        AgyPermissionRulesConfig.model_validate({"allow": ["read_file(*)"] * 65})


def test_canonical_json_is_sorted_compact_and_omits_unset() -> None:
    settings = AgySettingsConfig.model_validate(
        {
            "toolPermission": "always-proceed",
            "agentMode": "accept-edits",
            "enableTerminalSandbox": False,
        }
    )
    rendered = settings.canonical_json()
    payload = json.loads(rendered)
    assert list(payload) == sorted(payload)
    assert ": " not in rendered
    assert payload == {
        "agentMode": "accept-edits",
        "enableTerminalSandbox": False,
        "toolPermission": "always-proceed",
    }


def test_settings_fields_require_agy_kind() -> None:
    with pytest.raises(ValidationError, match="kind='agy'"):
        SubstrateConfig.model_validate(
            {"kind": "devin", "agy_settings": {"agentMode": "accept-edits"}}
        )
    with pytest.raises(ValidationError, match="kind='agy'"):
        SubstrateConfig.model_validate({"kind": "devin", "agy_terminal_sandbox": False})


def test_sandbox_pairing_validation(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="requires"):
        _substrate(tmp_path, agy_terminal_sandbox=False)
    with pytest.raises(ValidationError, match="requires"):
        _substrate(
            tmp_path,
            agy_terminal_sandbox=False,
            agy_settings={"enableTerminalSandbox": True},
        )
    with pytest.raises(ValidationError, match="conflicts"):
        _substrate(
            tmp_path,
            agy_terminal_sandbox=True,
            agy_settings={"enableTerminalSandbox": False},
        )
    ok = _substrate(
        tmp_path,
        agy_terminal_sandbox=False,
        agy_settings=_THEIA_SETTINGS,
    )
    assert ok.agy_terminal_sandbox is False
    assert ok.agy_settings.enableTerminalSandbox is False


def test_default_profile_keeps_sandboxed_shape(tmp_path: Path) -> None:
    profile = _profile(tmp_path)
    args = profile.default_start_args("m")
    assert args[:2] == ["acp", "--process-per-session"]
    assert "--sandbox" in args
    assert "--disable-telemetry" in args
    assert "--include-default-customizations=false" in args
    assert profile.pre_subcommand_args() == []


def test_unsandboxed_profile_omits_sandbox_flag(tmp_path: Path) -> None:
    profile = _profile(
        tmp_path,
        agy_terminal_sandbox=False,
        agy_settings=_THEIA_SETTINGS,
    )
    args = profile.default_start_args("m")
    assert "--sandbox" not in args
    for required in (
        "--process-per-session",
        "--disable-telemetry",
        "--include-default-customizations=false",
    ):
        assert required in args


def test_settings_render_as_single_canonical_pre_subcommand_arg(tmp_path: Path) -> None:
    profile = _profile(
        tmp_path,
        agy_terminal_sandbox=False,
        agy_settings=_THEIA_SETTINGS,
    )
    prefix = profile.pre_subcommand_args()
    assert len(prefix) == 1
    assert prefix[0].startswith("--settings=")
    payload = json.loads(prefix[0].partition("=")[2])
    assert payload["agentMode"] == "accept-edits"
    assert payload["enableTerminalSandbox"] is False
    assert payload["permissions"]["deny"] == _THEIA_SETTINGS["permissions"]["deny"]

    agent_bin = tmp_path / "agy"
    agent_bin.write_text("#!/bin/sh\n")
    agent_bin.chmod(0o755)
    client = AcpClient(
        model="gemini-4-neon",
        permission_mode="accept-edits",
        agent_bin=agent_bin,
        substrate=profile,
    )
    assert client.start_args[0] == prefix[0]
    assert client.start_args[1] == "acp"
    assert "--sandbox" not in client.start_args


def test_raw_settings_arg_rejected_in_start_args(tmp_path: Path) -> None:
    profile = _profile(tmp_path)
    tail = [
        "--process-per-session",
        "--sandbox",
        "--disable-telemetry",
        "--include-default-customizations=false",
    ]
    for bad in (
        ["--settings={}", "acp", *tail],
        ["acp", "--settings={}", *tail],
        ["acp", *tail, "--settings", "{}"],
    ):
        with pytest.raises(ValueError, match="--settings|acp subcommand|positional"):
            profile.validate_start_args(bad)


def test_start_args_sandbox_policy(tmp_path: Path) -> None:
    profile = _profile(
        tmp_path,
        agy_terminal_sandbox=False,
        agy_settings={"enableTerminalSandbox": False},
    )
    unsandboxed = [
        "acp",
        "--process-per-session",
        "--disable-telemetry",
        "--include-default-customizations=false",
    ]
    profile.validate_start_args(unsandboxed)
    with pytest.raises(ValueError, match="must not carry --sandbox"):
        profile.validate_start_args(["acp", "--process-per-session", "--sandbox", *unsandboxed[2:]])
    profile.validate_start_args([*unsandboxed, "--stdio"])

    sandboxed = _profile(tmp_path)
    with pytest.raises(ValueError, match="missing required safety flags"):
        sandboxed.validate_start_args(unsandboxed)


def test_engine_builds_unsandboxed_argv_with_settings(tmp_path: Path) -> None:
    config = _engine_config(
        tmp_path,
        agy_terminal_sandbox=False,
        agy_settings=_THEIA_SETTINGS,
    )
    engine = AcpEngine(config)
    args = engine._client.start_args
    assert args[0].startswith("--settings=")
    assert args[1] == "acp"
    assert "--sandbox" not in args
    for required in (
        "--process-per-session",
        "--disable-telemetry",
        "--include-default-customizations=false",
    ):
        assert required in args


def test_engine_rejects_raw_settings_in_configured_start_args(tmp_path: Path) -> None:
    config = _engine_config(
        tmp_path,
        agy_terminal_sandbox=False,
        agy_settings=_THEIA_SETTINGS,
        start_args=[
            "acp",
            "--process-per-session",
            "--disable-telemetry",
            "--include-default-customizations=false",
            "--settings={}",
        ],
    )
    with pytest.raises(ValueError, match="--settings"):
        AcpEngine(config)


def test_continuation_child_derives_sandbox_policy(tmp_path: Path) -> None:
    assert "--sandbox" in continuation_child_start_args("m", substrate_kind="agy")
    unsandboxed = continuation_child_start_args(
        "m", substrate_kind="agy", agy_terminal_sandbox=False
    )
    assert "--sandbox" not in unsandboxed
    assert unsandboxed[:2] == ["acp", "--process-per-session"]


def test_continuation_child_unsandboxed_keeps_minimal_settings(tmp_path: Path) -> None:
    config = _engine_config(
        tmp_path,
        agy_terminal_sandbox=False,
        agy_settings=_THEIA_SETTINGS,
    )
    child = continuation_child_engine_config(config)
    assert "--sandbox" not in child.start_args
    child_settings = child.substrate.agy_settings
    assert child_settings is not None
    assert child_settings.enableTerminalSandbox is False
    # Operator autonomy keys must not inherit into the constrained child.
    assert child_settings.agentMode is None
    assert child_settings.toolPermission is None
    assert child_settings.permissions is None

    profile = AgySubstrateProfile(
        seat_root=tmp_path / "child-seat",
        state_layout="isolated-seat",
        agy_terminal_sandbox=child.substrate.agy_terminal_sandbox,
        agy_settings=child.substrate.agy_settings,
    )
    profile.validate_start_args(child.start_args)
    prefix = profile.pre_subcommand_args()
    assert len(prefix) == 1
    assert json.loads(prefix[0].partition("=")[2]) == {"enableTerminalSandbox": False}


def test_continuation_child_sandboxed_strips_settings(tmp_path: Path) -> None:
    config = _engine_config(
        tmp_path,
        agy_settings={"agentMode": "accept-edits"},
    )
    child = continuation_child_engine_config(config)
    assert "--sandbox" in child.start_args
    assert child.substrate.agy_settings is None
