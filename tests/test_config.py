"""Tests for configuration loading."""

import json
import os
import shutil
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import yaml

import diploid_agent.config as config_module
from diploid_agent.config import (
    AgyMcpPolicyConfig,
    AgyMcpServerGrantConfig,
    Config,
    OperatorPermissionsConfig,
    PersonaConfig,
    SubstrateConfig,
    TelegramConfig,
)


def test_config_loads_windsurf_api_key(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.delenv("WINDSURF_API_KEY", raising=False)
    config_path = tmp_path / "config.yaml"
    secrets_path = tmp_path / "secrets.env"
    secrets_path.write_text("WINDSURF_API_KEY='test-key'\n")
    config_path.write_text(
        yaml.safe_dump(
            {
                "diploid": {"bin": "/bin/devin"},
                "persona": {
                    "name": "test-pilot",
                    "profile_root": "/tmp/profile",
                },
            }
        )
    )
    config = Config.load(config_path, secrets_path)
    assert config.secrets
    assert config.secrets.windsurf_api_key == "test-key"


def test_skill_config_parses() -> None:
    from diploid_agent.config import Config

    data = {
        "persona": {"name": "test-pilot", "profile_root": "/tmp"},
        "harness": {
            "skills": {
                "shared_root": "/tmp/shared",
                "default_enabled": ["review"],
            }
        },
    }
    config = Config(**data)
    assert config.harness.skills.default_enabled == ["review"]
    assert config.harness.skills.shared_root == Path("/tmp/shared")


def test_mcp_config_parses() -> None:
    from diploid_agent.config import Config

    data = {
        "persona": {
            "name": "test-pilot",
            "profile_root": "/tmp",
        },
        "harness": {
            "mcp": {
                "servers": [
                    {
                        "name": "github",
                        "command": "npx",
                        "args": ["-y", "@modelcontextprotocol/server-github"],
                        "env": [],
                    }
                ],
                "default_enabled": ["github"],
            }
        },
    }
    config = Config(**data)
    assert len(config.harness.mcp.servers) == 1
    assert config.harness.mcp.servers[0].name == "github"
    assert config.harness.mcp.default_enabled == ["github"]


def test_config_loads_acp_backend(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    config_path = tmp_path / "config.yaml"
    secrets_path = tmp_path / "secrets.env"
    secrets_path.write_text("TELEGRAM_BOT_TOKEN=tok\n")
    config_path.write_text(
        yaml.safe_dump(
            {
                "diploid": {"bin": "/bin/devin", "model": "swe-1-7"},
                "persona": {
                    "name": "test-pilot",
                    "profile_root": "/tmp/profile",
                    "fleet_root": "/tmp/fleet",
                },
                "harness": {"sessions_root": "/tmp/sessions"},
            }
        )
    )
    config = Config.load(config_path, secrets_path)
    assert config.engine.model == "swe-1-7"
    assert config.engine.bin == "/bin/devin"
    assert config.persona.name == "test-pilot"
    assert config.harness.telegram.token == "tok"


def test_persona_config_expands_paths() -> None:
    p = PersonaConfig(
        name="test",
        profile_root=Path("~/tmp/profile"),
        fleet_root=Path("~/tmp/fleet"),
    )
    assert p.profile_root == Path.home() / "tmp" / "profile"
    assert p.fleet_root == Path.home() / "tmp" / "fleet"


def test_persona_config_fleet_root_is_optional(tmp_path: Path) -> None:
    p = PersonaConfig(
        name="test",
        profile_root=tmp_path / "profile",
    )
    assert p.fleet_root is None


def test_telegram_config_message_format_defaults_to_plain() -> None:
    assert TelegramConfig().message_format == "plain"


def test_memory_config_recall_on_follow_up_defaults_to_false() -> None:
    from diploid_agent.config import MemoryConfig

    assert MemoryConfig().recall_on_follow_up is False


def test_memory_config_small_mode_recall_bounds_default_off() -> None:
    from diploid_agent.config import MemoryConfig

    cfg = MemoryConfig()
    assert cfg.recall_small_mode_chars is None
    assert cfg.recall_floor_chars == 0


def _write_identity_config(
    tmp_path: Path,
    *,
    profile_root: str,
    fleet_root: str | None,
    shared_root: str,
) -> Path:
    persona: dict[str, str] = {"name": "test-pilot", "profile_root": profile_root}
    if fleet_root is not None:
        persona["fleet_root"] = fleet_root
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "persona": persona,
                "harness": {"skills": {"shared_root": shared_root}},
            }
        )
    )
    return config_path


def test_private_identity_validation_disabled_allows_relative_paths(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.delenv("DIPLOID_PRIVATE_IDENTITY_PATHS", raising=False)
    config_path = _write_identity_config(
        tmp_path,
        profile_root="profile",
        fleet_root="personas",
        shared_root="personas/shared",
    )

    config = Config.load(config_path)

    assert config.persona.fleet_root == Path("personas")


def test_private_identity_validation_rejects_relative_fleet_root(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.setenv("DIPLOID_PRIVATE_IDENTITY_PATHS", "1")
    config_path = _write_identity_config(
        tmp_path,
        profile_root=str(tmp_path / "profile"),
        fleet_root="personas",
        shared_root=str(tmp_path / "shared"),
    )

    with pytest.raises(ValueError, match="persona.fleet_root must be absolute"):
        Config.load(config_path)


def test_private_identity_validation_rejects_relative_shared_root(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.setenv("DIPLOID_PRIVATE_IDENTITY_PATHS", "1")
    config_path = _write_identity_config(
        tmp_path,
        profile_root=str(tmp_path / "profile"),
        fleet_root=str(tmp_path / "fleet"),
        shared_root="personas/shared",
    )

    with pytest.raises(ValueError, match="harness.skills.shared_root must be absolute"):
        Config.load(config_path)


def test_private_identity_validation_rejects_missing_fleet_root(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.setenv("DIPLOID_PRIVATE_IDENTITY_PATHS", "1")
    config_path = _write_identity_config(
        tmp_path,
        profile_root=str(tmp_path / "profile"),
        fleet_root=None,
        shared_root=str(tmp_path / "shared"),
    )

    with pytest.raises(ValueError, match="persona.fleet_root must be configured"):
        Config.load(config_path)


def test_private_identity_validation_rejects_identity_inside_product_root(
    tmp_path: Path, monkeypatch: Any
) -> None:
    product_root = tmp_path / "product"
    (product_root / ".git").mkdir(parents=True)
    monkeypatch.setenv("DIPLOID_PRIVATE_IDENTITY_PATHS", "1")
    monkeypatch.setenv("DIPLOID_PRODUCT_ROOT", str(product_root))
    config_path = _write_identity_config(
        tmp_path,
        profile_root=str(tmp_path / "profile"),
        fleet_root=str(product_root / "personas"),
        shared_root=str(tmp_path / "shared"),
    )

    with pytest.raises(ValueError, match="persona.fleet_root must not resolve inside"):
        Config.load(config_path)


def test_private_identity_validation_rejects_symlinked_product_root_spelling(
    tmp_path: Path, monkeypatch: Any
) -> None:
    product_root = tmp_path / "product"
    (product_root / ".git").mkdir(parents=True)
    symlinked_product = tmp_path / "product-link"
    symlinked_product.symlink_to(product_root, target_is_directory=True)
    monkeypatch.setenv("DIPLOID_PRIVATE_IDENTITY_PATHS", "1")
    monkeypatch.setenv("DIPLOID_PRODUCT_ROOT", str(product_root))
    config_path = _write_identity_config(
        tmp_path,
        profile_root=str(tmp_path / "profile"),
        fleet_root=str(symlinked_product / "personas"),
        shared_root=str(tmp_path / "shared"),
    )

    with pytest.raises(ValueError, match="persona.fleet_root must not resolve inside"):
        Config.load(config_path)


def test_private_identity_validation_accepts_private_absolute_paths(
    tmp_path: Path, monkeypatch: Any
) -> None:
    product_root = tmp_path / "product"
    (product_root / ".git").mkdir(parents=True)
    private_root = tmp_path / "private"
    monkeypatch.setenv("DIPLOID_PRIVATE_IDENTITY_PATHS", "1")
    monkeypatch.setenv("DIPLOID_PRODUCT_ROOT", str(product_root))
    config_path = _write_identity_config(
        tmp_path,
        profile_root=str(private_root / "profile"),
        fleet_root=str(private_root / "fleet"),
        shared_root=str(private_root / "fleet" / "shared"),
    )

    config = Config.load(config_path)

    assert config.persona.fleet_root == private_root / "fleet"


def _stdio_grant_kwargs(**overrides: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "name": "fixture",
        "purpose": "offline containment test",
        "capability_classes": ["local-read"],
        "command_pin": "/bin/fixture",
        "args_pin": ["--fixture"],
        "accept_unsandboxed_child": True,
        "child_containment": {"backend": "none"},
    }
    values.update(overrides)
    return values


def test_agy_mcp_policy_defaults_and_valid_stdio_grant_shape() -> None:
    policy = AgyMcpPolicyConfig()

    assert policy.default_request_timeout_s == 30.0
    assert policy.grants == []

    grant = AgyMcpServerGrantConfig(**_stdio_grant_kwargs())
    assert grant.transport == "stdio"
    assert grant.methods == ["tools/list", "tools/call"]
    assert grant.tools == []
    assert grant.env_allowlist == []
    assert grant.allow_harness_url is False
    assert grant.allow_harness_api_key is False
    assert grant.command_pin == "/bin/fixture"
    assert grant.args_pin == ["--fixture"]
    assert grant.cwd_pin is None


def test_agy_mcp_substrate_policy_defaults_empty_and_devin_rejects_explicit(tmp_path: Path) -> None:
    agy = SubstrateConfig(
        kind="agy",
        seat_root=tmp_path / "seat",
        state_layout="isolated-seat",
    )
    assert agy.mcp_policy is not None
    assert agy.mcp_policy.grants == []

    with pytest.raises(ValueError, match="require substrate.kind='agy'"):
        SubstrateConfig(mcp_policy={})
    with pytest.raises(ValueError, match="require substrate.kind='agy'"):
        SubstrateConfig(mcp_policy=None)


def test_agy_read_file_allowlist_validation_and_devin_rejects_explicit(tmp_path: Path) -> None:
    allowed = tmp_path / "SOUL.md"
    agy = SubstrateConfig(
        kind="agy",
        seat_root=tmp_path / "seat",
        state_layout="isolated-seat",
        read_file_allowlist=[allowed],
    )
    assert agy.read_file_allowlist == [allowed]

    with pytest.raises(ValueError, match="read_file_allowlist paths must be absolute"):
        SubstrateConfig(
            kind="agy",
            seat_root=tmp_path / "seat",
            state_layout="isolated-seat",
            read_file_allowlist=[Path("SOUL.md")],
        )
    with pytest.raises(ValueError, match="read_file_allowlist must not contain duplicates"):
        SubstrateConfig(
            kind="agy",
            seat_root=tmp_path / "seat",
            state_layout="isolated-seat",
            read_file_allowlist=[allowed, allowed],
        )
    with pytest.raises(ValueError, match="require substrate.kind='agy'"):
        SubstrateConfig(read_file_allowlist=[allowed])


def test_agy_mcp_policy_rejects_duplicate_grant_names() -> None:
    grant = _stdio_grant_kwargs()
    with pytest.raises(ValueError, match="grant names must not contain duplicates"):
        AgyMcpPolicyConfig(
            trust_class="t2-trusted-persistent",
            grants=[
                AgyMcpServerGrantConfig(**grant),
                AgyMcpServerGrantConfig(**grant),
            ],
        )


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("methods", ["tools/list", "tools/list"], "methods must not contain duplicates"),
        ("tools", ["one", "one"], "tools must not contain duplicates"),
        ("env_allowlist", ["SAFE_VALUE", "SAFE_VALUE"], "env_allowlist.*duplicates"),
    ],
)
def test_agy_mcp_grant_rejects_duplicate_exact_entries(
    field: str, value: list[str], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        AgyMcpServerGrantConfig(**_stdio_grant_kwargs(**{field: value}))


def test_agy_mcp_grant_rejects_wildcard_mixed_with_exact_tools() -> None:
    with pytest.raises(ValueError, match="wildcard tool grant cannot mix"):
        AgyMcpServerGrantConfig(**_stdio_grant_kwargs(tools=["*", "probe.echo"]))


def test_agy_mcp_grant_rejects_method_wildcard() -> None:
    with pytest.raises(ValueError, match="methods must be exact"):
        AgyMcpServerGrantConfig(**_stdio_grant_kwargs(methods=["*"]))


@pytest.mark.parametrize("key", ["HARNESS_URL", "HARNESS_API_KEY"])
def test_agy_mcp_grant_rejects_harness_keys_in_env_allowlist(key: str) -> None:
    with pytest.raises(ValueError, match="harness env keys"):
        AgyMcpServerGrantConfig(**_stdio_grant_kwargs(env_allowlist=[key]))


@pytest.mark.parametrize("key", ["1BAD", "BAD-KEY", ""])
def test_agy_mcp_grant_rejects_non_shell_env_key_names(key: str) -> None:
    with pytest.raises(ValueError, match="shell-style identifiers"):
        AgyMcpServerGrantConfig(**_stdio_grant_kwargs(env_allowlist=[key]))


@pytest.mark.parametrize("timeout", [0.0, -1.0, float("inf"), float("nan")])
def test_agy_mcp_timeouts_must_be_positive_finite(timeout: float) -> None:
    with pytest.raises(ValueError, match="positive finite"):
        AgyMcpServerGrantConfig(**_stdio_grant_kwargs(request_timeout_s=timeout))
    with pytest.raises(ValueError, match="positive finite"):
        AgyMcpServerGrantConfig(**_stdio_grant_kwargs(tool_timeouts={"probe.echo": timeout}))
    with pytest.raises(ValueError, match="positive finite"):
        AgyMcpPolicyConfig(default_request_timeout_s=timeout)


@pytest.mark.parametrize("field", ["name", "purpose"])
def test_agy_mcp_grant_requires_nonempty_name_and_purpose(field: str) -> None:
    with pytest.raises(ValueError, match="name and purpose must be nonempty"):
        AgyMcpServerGrantConfig(**_stdio_grant_kwargs(**{field: "  "}))


def test_agy_mcp_stdio_grant_defaults_to_seatbelt_containment() -> None:
    grant = AgyMcpServerGrantConfig(
        name="fixture",
        purpose="offline containment test",
        capability_classes=["local-read"],
        command_pin="/bin/fixture",
        args_pin=["--fixture"],
    )
    assert grant.accept_unsandboxed_child is False
    assert grant.child_containment.backend == "seatbelt"
    assert grant.child_containment.profile == "strict-v1"
    assert grant.child_containment.network == "none"


def test_agy_mcp_stdio_grant_legacy_bare_unsandboxed_acceptance_hard_errors() -> None:
    values = _stdio_grant_kwargs()
    values.pop("child_containment")
    with pytest.raises(ValueError, match="bare accept_unsandboxed_child"):
        AgyMcpServerGrantConfig(**values)


def test_agy_mcp_stdio_grant_backend_none_requires_explicit_unsandboxed_acceptance() -> None:
    with pytest.raises(ValueError, match="requires accept_unsandboxed_child=true"):
        AgyMcpServerGrantConfig(
            name="fixture",
            purpose="offline containment test",
            capability_classes=["local-read"],
            command_pin="/bin/fixture",
            args_pin=["--fixture"],
            child_containment={"backend": "none"},
        )


def test_agy_mcp_stdio_grant_seatbelt_rejects_unsandboxed_acceptance() -> None:
    with pytest.raises(ValueError, match="cannot also accept an unsandboxed child"):
        AgyMcpServerGrantConfig(
            name="fixture",
            purpose="offline containment test",
            capability_classes=["local-read"],
            command_pin="/bin/fixture",
            args_pin=["--fixture"],
            accept_unsandboxed_child=True,
            child_containment={"backend": "seatbelt"},
        )


@pytest.mark.parametrize(
    "containment",
    [
        {"backend": "none", "network": "endpoints", "endpoints": ["localhost:8900"]},
        {"backend": "none", "network": "endpoints", "peer_endpoints": ["192.0.2.10:4003"]},
        {"backend": "none", "read_roots": ["/tmp"]},
        {"backend": "none", "write_roots": ["/tmp"]},
        {"backend": "none", "python_runtime": True},
        {"backend": "none", "additional_executables": ["/bin/sh"]},
    ],
)
def test_agy_mcp_stdio_grant_backend_none_rejects_containment_restrictions(
    containment: dict[str, Any],
) -> None:
    with pytest.raises(ValueError, match="cannot carry containment restrictions"):
        AgyMcpServerGrantConfig(
            name="fixture",
            purpose="offline containment test",
            capability_classes=["local-read"],
            command_pin="/bin/fixture",
            args_pin=["--fixture"],
            accept_unsandboxed_child=True,
            child_containment=containment,
        )


def test_agy_mcp_stdio_grant_https_outbound_requires_grant_level_acknowledgement() -> None:
    with pytest.raises(ValueError, match="allow_child_https_outbound"):
        AgyMcpServerGrantConfig(
            name="fixture",
            purpose="offline containment test",
            capability_classes=["external-remote"],
            accept_external_data_egress=True,
            accept_exceptional_external=True,
            command_pin="/bin/fixture",
            args_pin=["--fixture"],
            child_containment={"backend": "seatbelt", "network": "https-outbound"},
        )

    grant = AgyMcpServerGrantConfig(
        name="fixture",
        purpose="offline containment test",
        capability_classes=["external-remote"],
        accept_external_data_egress=True,
        accept_exceptional_external=True,
        command_pin="/bin/fixture",
        args_pin=["--fixture"],
        allow_child_https_outbound=True,
        child_containment={"backend": "seatbelt", "network": "https-outbound"},
    )
    assert grant.child_containment.network == "https-outbound"


def test_agy_mcp_stdio_grant_https_outbound_acknowledgement_is_inert_elsewhere() -> None:
    with pytest.raises(ValueError, match="meaningful only with network=https-outbound"):
        AgyMcpServerGrantConfig(
            name="fixture",
            purpose="offline containment test",
            capability_classes=["local-read"],
            command_pin="/bin/fixture",
            args_pin=["--fixture"],
            allow_child_https_outbound=True,
            child_containment={"backend": "seatbelt", "network": "none"},
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"child_containment": {"backend": "seatbelt"}},
        {"allow_child_https_outbound": True},
    ],
)
def test_agy_mcp_http_grant_rejects_stdio_child_containment(overrides: dict[str, Any]) -> None:
    values: dict[str, Any] = {
        "name": "remote",
        "purpose": "test",
        "transport": "http",
        "capability_classes": ["local-read"],
        "allow_unfiltered_http": True,
    }
    values.update(overrides)
    with pytest.raises(ValueError, match="stdio child containment"):
        AgyMcpServerGrantConfig(**values)


def test_agy_mcp_http_grant_requires_unfiltered_acceptance() -> None:
    with pytest.raises(ValueError, match="allow_unfiltered_http"):
        AgyMcpServerGrantConfig(
            name="remote", purpose="test", transport="http", capability_classes=["local-read"]
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"allow_unfiltered_http": True},
        {"allow_remote_http": True},
    ],
)
def test_agy_mcp_stdio_grant_rejects_http_only_flags(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="HTTP-only"):
        AgyMcpServerGrantConfig(**_stdio_grant_kwargs(**overrides))


@pytest.mark.parametrize(
    "overrides",
    [
        {"accept_unsandboxed_child": True},
        {"command_pin": "/bin/fixture"},
        {"args_pin": ["--fixture"]},
        {"cwd_pin": "/tmp"},
    ],
)
def test_agy_mcp_http_grant_rejects_stdio_only_launch_decisions(
    overrides: dict[str, Any],
) -> None:
    values: dict[str, Any] = {
        "name": "remote",
        "purpose": "test",
        "transport": "http",
        "capability_classes": ["local-read"],
        "allow_unfiltered_http": True,
    }
    values.update(overrides)
    with pytest.raises(ValueError, match="stdio|unsandboxed"):
        AgyMcpServerGrantConfig(**values)


def test_agy_mcp_args_pin_may_contain_duplicate_argv_entries() -> None:
    grant = AgyMcpServerGrantConfig(**_stdio_grant_kwargs(args_pin=["--repeat", "--repeat"]))
    assert grant.args_pin == ["--repeat", "--repeat"]


def test_agy_mcp_policy_models_forbid_extra_fields() -> None:
    with pytest.raises(ValueError, match="extra_forbidden|Extra inputs are not permitted"):
        AgyMcpServerGrantConfig(**_stdio_grant_kwargs(unknown=True))
    with pytest.raises(ValueError, match="extra_forbidden|Extra inputs are not permitted"):
        AgyMcpPolicyConfig(grants=[], unknown=True)


def _seatbelt_stdio_grant_kwargs(**overrides: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "name": "fixture",
        "purpose": "offline trust/capability test",
        "capability_classes": ["local-read"],
        "command_pin": "/bin/fixture",
        "args_pin": ["--fixture"],
    }
    values.update(overrides)
    return values


def test_agy_mcp_grant_requires_explicit_capability_classes() -> None:
    values = _seatbelt_stdio_grant_kwargs()
    values.pop("capability_classes")
    with pytest.raises(ValueError, match="required|capability_classes must be nonempty"):
        AgyMcpServerGrantConfig(**values)


def test_agy_mcp_t0_policy_rejects_grants() -> None:
    grant = AgyMcpServerGrantConfig(**_seatbelt_stdio_grant_kwargs())
    with pytest.raises(ValueError, match="t0-ephemeral.*cannot carry grants"):
        AgyMcpPolicyConfig(grants=[grant])


def test_agy_mcp_t1_accepts_only_contained_stdio_local_read() -> None:
    grant = AgyMcpServerGrantConfig(**_seatbelt_stdio_grant_kwargs())
    policy = AgyMcpPolicyConfig(
        trust_class="t1-persistent-provisional",
        grants=[grant],
    )
    assert policy.grants[0].capability_classes == ["local-read"]

    http_grant = AgyMcpServerGrantConfig(
        name="remote",
        purpose="offline trust/capability test",
        transport="http",
        capability_classes=["local-read"],
        allow_unfiltered_http=True,
    )
    with pytest.raises(ValueError, match="t1 agy MCP grants"):
        AgyMcpPolicyConfig(trust_class="t1-persistent-provisional", grants=[http_grant])


@pytest.mark.parametrize(
    "overrides",
    [
        {"child_containment": {"backend": "none"}, "accept_unsandboxed_child": True},
        {"child_containment": {"network": "endpoints", "endpoints": ["localhost:8900"]}},
        {
            "child_containment": {
                "network": "endpoints",
                "peer_endpoints": ["192.0.2.10:4003"],
            }
        },
        {"child_containment": {"write_roots": ["/tmp"]}, "capability_classes": ["local-write"]},
        {"allow_harness_api_key": True},
    ],
)
def test_agy_mcp_t1_rejects_broader_child_or_secret_posture(overrides: dict[str, Any]) -> None:
    grant = AgyMcpServerGrantConfig(**_seatbelt_stdio_grant_kwargs(**overrides))
    with pytest.raises(ValueError, match="t1"):
        AgyMcpPolicyConfig(trust_class="t1-persistent-provisional", grants=[grant])


def test_agy_mcp_trust_ceiling_matrix_is_enforced() -> None:
    memory_read = AgyMcpServerGrantConfig(
        **_seatbelt_stdio_grant_kwargs(
            capability_classes=["memory-read"],
            accept_provider_data_exposure=True,
        )
    )
    policy = AgyMcpPolicyConfig(
        trust_class="t2-trusted-persistent",
        grants=[memory_read],
    )
    assert policy.trust_class == "t2-trusted-persistent"

    memory_write = AgyMcpServerGrantConfig(
        **_seatbelt_stdio_grant_kwargs(
            capability_classes=["memory-write"],
            accept_provider_data_exposure=True,
            accept_memory_write_risk=True,
        )
    )
    with pytest.raises(ValueError, match="exceeds t2-trusted-persistent"):
        AgyMcpPolicyConfig(trust_class="t2-trusted-persistent", grants=[memory_write])

    policy = AgyMcpPolicyConfig(
        trust_class="t3-high-trust-persistent",
        grants=[memory_write],
    )
    assert policy.grants[0].accept_memory_write_risk is True


@pytest.mark.parametrize(
    ("capability", "ack_field", "overrides"),
    [
        ("memory-read", "accept_provider_data_exposure", {}),
        ("memory-write", "accept_memory_write_risk", {"accept_provider_data_exposure": True}),
        ("mesh", "accept_external_side_effects", {}),
        ("body", "accept_high_impact_local_mutation", {}),
        (
            "external-remote",
            "accept_exceptional_external",
            {
                "accept_external_data_egress": True,
                "allow_child_https_outbound": True,
                "child_containment": {"network": "https-outbound"},
            },
        ),
    ],
)
def test_agy_mcp_capability_acknowledgements_are_required(
    capability: str, ack_field: str, overrides: dict[str, Any]
) -> None:
    values = _seatbelt_stdio_grant_kwargs(capability_classes=[capability], **overrides)
    with pytest.raises(ValueError, match=f"requires {ack_field}=true"):
        AgyMcpServerGrantConfig(**values)


def test_agy_mcp_inert_acknowledgement_is_rejected() -> None:
    with pytest.raises(ValueError, match="inert accept_provider_data_exposure"):
        AgyMcpServerGrantConfig(**_seatbelt_stdio_grant_kwargs(accept_provider_data_exposure=True))


def test_agy_mcp_stdio_mutating_capability_requires_seatbelt() -> None:
    with pytest.raises(ValueError, match="require seatbelt child containment"):
        AgyMcpServerGrantConfig(
            **_seatbelt_stdio_grant_kwargs(
                capability_classes=["local-write"],
                accept_unsandboxed_child=True,
                child_containment={"backend": "none"},
            )
        )


def test_agy_mcp_stdio_external_remote_requires_exact_outbound_posture() -> None:
    base = {
        "capability_classes": ["external-remote"],
        "accept_external_data_egress": True,
        "accept_exceptional_external": True,
    }
    with pytest.raises(ValueError, match="network=https-outbound"):
        AgyMcpServerGrantConfig(**_seatbelt_stdio_grant_kwargs(**base))

    grant = AgyMcpServerGrantConfig(
        **_seatbelt_stdio_grant_kwargs(
            **base,
            allow_child_https_outbound=True,
            child_containment={"network": "https-outbound"},
        )
    )
    assert grant.child_containment.network == "https-outbound"


def test_agy_mcp_direct_http_capability_restrictions() -> None:
    with pytest.raises(ValueError, match="may declare only local-read or external-remote"):
        AgyMcpServerGrantConfig(
            name="remote",
            purpose="offline trust/capability test",
            transport="http",
            capability_classes=["memory-read"],
            accept_provider_data_exposure=True,
            allow_unfiltered_http=True,
        )

    grant = AgyMcpServerGrantConfig(
        name="remote",
        purpose="offline trust/capability test",
        transport="http",
        capability_classes=["external-remote"],
        accept_external_data_egress=True,
        accept_exceptional_external=True,
        allow_unfiltered_http=True,
    )
    assert grant.transport == "http"


def test_agy_mcp_policy_evidence_summary_counts_peer_endpoints() -> None:
    grant = AgyMcpServerGrantConfig(
        **_seatbelt_stdio_grant_kwargs(
            child_containment={
                "network": "endpoints",
                "endpoints": ["localhost:4005"],
                "peer_endpoints": ["192.0.2.10:4003"],
            }
        )
    )
    policy = AgyMcpPolicyConfig(trust_class="t3-high-trust-persistent", grants=[grant])

    containment = policy.evidence_summary()["grants"][0]["child_containment"]

    assert containment["endpoint_count"] == 1
    assert containment["peer_endpoint_count"] == 1


def test_agy_mcp_policy_digest_and_evidence_summary_are_privacy_minimized() -> None:
    secretish_purpose = "operator private purpose text"
    grant = AgyMcpServerGrantConfig(
        **_seatbelt_stdio_grant_kwargs(
            purpose=secretish_purpose,
            capability_classes=["memory-read", "local-write"],
            accept_provider_data_exposure=True,
            grant_ref="operator-decision-ref",
            profile_label="private-profile-name",
            tools=["probe.memory_read"],
            env_allowlist=["SAFE_VALUE"],
            child_containment={"read_roots": ["/tmp"], "write_roots": ["/tmp"]},
        )
    )
    policy = AgyMcpPolicyConfig(
        trust_class="t2-trusted-persistent",
        grants=[grant],
        default_request_timeout_s=12.0,
    )
    same = AgyMcpPolicyConfig(
        trust_class="t2-trusted-persistent",
        grants=[grant],
        default_request_timeout_s=12.0,
    )
    assert policy.policy_digest() == same.policy_digest()

    summary = policy.evidence_summary()
    encoded = json.dumps(summary, sort_keys=True)
    assert summary["schema"] == "agy-mcp-policy-evidence/v2"
    assert summary["policy_sha256"] == policy.policy_digest()
    assert summary["grant_count"] == 1
    evidence_grant = summary["grants"][0]
    assert evidence_grant["name"] == "fixture"
    assert evidence_grant["capability_enforcement"] == "stdio-tool-mediated"
    assert evidence_grant["capability_classes"] == ["local-write", "memory-read"]
    assert evidence_grant["grant_ref_present"] is True
    assert evidence_grant["profile_label_present"] is True
    assert evidence_grant["tools_count"] == 1
    assert evidence_grant["child_containment"]["read_root_count"] == 1

    forbidden = [
        secretish_purpose,
        "operator-decision-ref",
        "private-profile-name",
        "probe.memory_read",
        "SAFE_VALUE",
        "/bin/fixture",
        "/tmp",
    ]
    for value in forbidden:
        assert value not in encoded


def test_agy_mcp_direct_http_evidence_marks_declared_only_capability() -> None:
    grant = AgyMcpServerGrantConfig(
        name="remote",
        purpose="offline evidence test",
        transport="http",
        capability_classes=["local-read"],
        allow_unfiltered_http=True,
    )
    policy = AgyMcpPolicyConfig(trust_class="t2-trusted-persistent", grants=[grant])
    assert policy.evidence_summary()["grants"][0]["capability_enforcement"] == "http-declared-only"


def test_agy_mcp_remote_http_requires_external_remote_capability() -> None:
    with pytest.raises(ValueError, match="remote HTTP.*external-remote"):
        AgyMcpServerGrantConfig(
            name="remote",
            purpose="offline trust/capability test",
            transport="http",
            capability_classes=["local-read"],
            allow_unfiltered_http=True,
            allow_remote_http=True,
        )


def _lifecycle_grant_kwargs(**overrides: Any) -> dict[str, Any]:
    now = datetime.now(UTC)
    values = _seatbelt_stdio_grant_kwargs(
        granted_at=now,
        review_after=now + timedelta(hours=1),
        expires_at=now + timedelta(days=1),
    )
    values.update(overrides)
    return values


def test_agy_mcp_lifecycle_fields_accepted_and_visible_in_evidence() -> None:
    now = datetime.now(UTC)
    grant = AgyMcpServerGrantConfig(
        **_lifecycle_grant_kwargs(
            granted_at=now,
            review_after=now + timedelta(hours=2),
            expires_at=now + timedelta(days=2),
            renewal_of="prior-decision",
        )
    )
    policy = AgyMcpPolicyConfig(trust_class="t1-persistent-provisional", grants=[grant])
    summary = policy.evidence_summary(now=now)
    lifecycle = summary["grants"][0]["lifecycle"]
    assert summary["schema"] == "agy-mcp-policy-evidence/v2"
    assert summary["lifecycle_evaluated_at"] == now.isoformat()
    assert lifecycle["granted_at"] == now.isoformat()
    assert lifecycle["review_due"] is False
    assert lifecycle["expired"] is False
    assert lifecycle["expiry_enforcement"] == "mediated-stdio"
    assert lifecycle["renewal_of_present"] is True
    assert "prior-decision" not in json.dumps(summary)


@pytest.mark.parametrize("field", ["granted_at", "review_after", "expires_at"])
def test_agy_mcp_lifecycle_rejects_naive_datetimes(field: str) -> None:
    values = _lifecycle_grant_kwargs(**{field: datetime.fromisoformat("2026-01-01T00:00:00")})
    with pytest.raises(ValueError, match="timezone-aware"):
        AgyMcpServerGrantConfig(**values)


@pytest.mark.parametrize(
    "field,value",
    [
        ("review_after", datetime.now(UTC) + timedelta(hours=1)),
        ("expires_at", datetime.now(UTC) + timedelta(hours=1)),
        ("renewal_of", "prior-decision"),
    ],
)
def test_agy_mcp_any_lifecycle_field_requires_granted_at(field: str, value: Any) -> None:
    values = _seatbelt_stdio_grant_kwargs(**{field: value})
    with pytest.raises(ValueError, match="requires granted_at"):
        AgyMcpServerGrantConfig(**values)


def test_agy_mcp_lifecycle_chronology_is_coherent() -> None:
    now = datetime.now(UTC)
    with pytest.raises(ValueError, match="review_after must not precede granted_at"):
        AgyMcpServerGrantConfig(
            **_seatbelt_stdio_grant_kwargs(
                granted_at=now,
                review_after=now - timedelta(seconds=1),
            )
        )
    with pytest.raises(ValueError, match="expires_at must not precede granted_at"):
        AgyMcpServerGrantConfig(
            **_seatbelt_stdio_grant_kwargs(
                granted_at=now,
                expires_at=now - timedelta(seconds=1),
            )
        )
    with pytest.raises(ValueError, match="expires_at must not precede review_after"):
        AgyMcpServerGrantConfig(
            **_seatbelt_stdio_grant_kwargs(
                granted_at=now,
                review_after=now + timedelta(hours=2),
                expires_at=now + timedelta(hours=1),
            )
        )


def test_agy_mcp_direct_http_lifecycle_metadata_shape() -> None:
    now = datetime.now(UTC)
    base = {
        "name": "remote",
        "purpose": "offline lifecycle test",
        "transport": "http",
        "capability_classes": ["local-read"],
        "allow_unfiltered_http": True,
        "granted_at": now,
        "review_after": now + timedelta(days=1),
        "renewal_of": "prior-decision",
    }
    grant = AgyMcpServerGrantConfig(**base)
    assert grant.review_after is not None
    with pytest.raises(ValueError, match="cannot carry enforceable expires_at"):
        AgyMcpServerGrantConfig(**base, expires_at=now + timedelta(days=2))


def test_agy_mcp_expired_policy_rejected_at_construction() -> None:
    now = datetime.now(UTC)
    grant = AgyMcpServerGrantConfig(
        **_seatbelt_stdio_grant_kwargs(
            granted_at=now - timedelta(days=2),
            expires_at=now - timedelta(seconds=1),
        )
    )
    with pytest.raises(ValueError, match="expired grant"):
        AgyMcpPolicyConfig(trust_class="t1-persistent-provisional", grants=[grant])


def test_agy_mcp_expiry_boundary_is_inclusive_and_aged_evidence_remains_legible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    start = datetime.now(UTC)
    expiry = start + timedelta(hours=1)
    grant = AgyMcpServerGrantConfig(
        **_seatbelt_stdio_grant_kwargs(granted_at=start, expires_at=expiry)
    )
    monkeypatch.setattr(config_module, "_agy_mcp_now", lambda: start)
    policy = AgyMcpPolicyConfig(trust_class="t1-persistent-provisional", grants=[grant])

    monkeypatch.setattr(config_module, "_agy_mcp_now", lambda: expiry)
    summary = policy.evidence_summary()
    assert summary["grants"][0]["lifecycle"]["expired"] is True
    with pytest.raises(ValueError, match="expired grant"):
        AgyMcpPolicyConfig(trust_class="t1-persistent-provisional", grants=[grant])


def test_agy_mcp_review_due_is_non_denying() -> None:
    now = datetime.now(UTC)
    grant = AgyMcpServerGrantConfig(
        **_seatbelt_stdio_grant_kwargs(
            granted_at=now - timedelta(days=2),
            review_after=now - timedelta(seconds=1),
        )
    )
    policy = AgyMcpPolicyConfig(trust_class="t1-persistent-provisional", grants=[grant])
    lifecycle = policy.evidence_summary()["grants"][0]["lifecycle"]
    assert lifecycle["review_due"] is True
    assert lifecycle["expired"] is False


def test_config_env_overrides_secrets_env(tmp_path: Path, monkeypatch: Any) -> None:
    config_path = tmp_path / "config.yaml"
    secrets_path = tmp_path / "secrets.env"
    secrets_path.write_text(
        "WINDSURF_API_KEY=from-file-ws\nHARNESS_API_KEY=from-file-hk\nACP_API_KEY=from-file-acp\n"
    )
    config_path.write_text(
        yaml.safe_dump(
            {
                "persona": {"name": "test-pilot", "profile_root": str(tmp_path / "profile")},
                "harness": None,
            }
        )
    )
    monkeypatch.setenv("WINDSURF_API_KEY", "from-env-ws")
    monkeypatch.setenv("HARNESS_API_KEY", "from-env-hk")
    monkeypatch.setenv("ACP_API_KEY", "from-env-acp")

    cfg = Config.load(config_path, secrets_path)
    assert cfg.secrets is not None
    assert cfg.secrets.windsurf_api_key == "from-env-ws"
    assert cfg.secrets.harness_api_key == "from-env-hk"
    assert cfg.secrets.acp_api_key == "from-env-acp"


def test_config_load_handles_null_yaml_sections(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "env-tg-tok")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "persona:\n  name: test-pilot\n  profile_root: /tmp/profile\nharness:\n  telegram: null\n"
    )
    cfg = Config.load(config_path, tmp_path / "missing.env")
    assert cfg.harness.telegram.token == "env-tg-tok"


def test_secret_fields_have_repr_false() -> None:
    from diploid_agent.config import HindsightConfig

    tg = TelegramConfig(token="super-secret-tg", webhook_secret="super-secret-wh")
    hs = HindsightConfig(api_key="super-secret-hs")
    assert "super-secret-tg" not in repr(tg)
    assert "super-secret-wh" not in repr(tg)
    assert "super-secret-hs" not in repr(hs)


@pytest.mark.parametrize(
    "bad_state_file",
    ["../escape.json", "/abs/file.json", "sub/file.json", "sub\\file.json", "a..b.json", ".", ""],
)
def test_plugin_config_rejects_traversal_state_file(bad_state_file: str) -> None:
    from diploid_agent.config import PluginConfig

    with pytest.raises(ValueError, match="bare filename"):
        PluginConfig(name="p", state_file=bad_state_file)


def test_config_numeric_bounds() -> None:
    from diploid_agent.config import CronCallSpec, CronScheduleSpec, HarnessConfig

    assert HarnessConfig(listen_port=8080, instance_ttl_seconds=10.0).listen_port == 8080
    for bad_port in (0, -1, 65536):
        with pytest.raises(ValueError):
            HarnessConfig(listen_port=bad_port)
    for bad_ttl in (0.0, -5.0, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            HarnessConfig(instance_ttl_seconds=bad_ttl)
    for bad_every in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            CronScheduleSpec(every_seconds=bad_every)
    for bad_timeout in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            CronCallSpec(type="script", command="echo ok", timeout_seconds=bad_timeout)


def test_skills_index_bounds_defaults() -> None:
    from diploid_agent.config import HarnessConfig

    cfg = HarnessConfig()
    assert cfg.skills_index_desc_chars == 60
    assert cfg.skills_index_max_chars == 1400
    assert HarnessConfig(skills_index_desc_chars=0).skills_index_desc_chars == 0
    assert HarnessConfig(skills_index_max_chars=0).skills_index_max_chars == 0
    for bad in (-1, -120):
        with pytest.raises(ValueError):
            HarnessConfig(skills_index_desc_chars=bad)
        with pytest.raises(ValueError):
            HarnessConfig(skills_index_max_chars=bad)


def test_engine_config_timeout_ordering_validation() -> None:
    from diploid_agent.config import EngineConfig

    # Explicit soft_timeout >= timeout (explicit or default) is rejected.
    with pytest.raises(ValueError, match="soft_timeout must be strictly less than timeout"):
        EngineConfig(timeout=10.0, soft_timeout=10.0)
    with pytest.raises(ValueError, match="soft_timeout must be strictly less than timeout"):
        EngineConfig(timeout=10.0, soft_timeout=20.0)
    with pytest.raises(ValueError, match="soft_timeout must be strictly less than timeout"):
        EngineConfig(soft_timeout=900.0)

    # Valid combinations remain accepted.
    assert EngineConfig(timeout=10.0, soft_timeout=5.0).soft_timeout == 5.0
    assert EngineConfig(timeout=None, soft_timeout=1200.0).soft_timeout == 1200.0
    assert EngineConfig(timeout=10.0, soft_timeout=None).soft_timeout is None
    # Only timeout set below default soft_timeout keeps backward compatibility.
    assert EngineConfig(timeout=10.0).timeout == 10.0


@pytest.mark.parametrize(
    "bad_name",
    [
        "../MEMORY.md",
        "/abs/MEMORY.md",
        "sub/MEMORY.md",
        "sub\\MEMORY.md",
        "a..b.md",
        ".",
        "",
        "a\x00b",
    ],
)
def test_persona_config_rejects_invalid_memory_filename(bad_name: str) -> None:
    with pytest.raises(ValueError, match="bare filename"):
        PersonaConfig(name="test", profile_root=Path("/tmp/profile"), memory_filename=bad_name)


def test_load_dotenv_strips_keys_export_and_matching_quotes(tmp_path: Path) -> None:
    env_file = tmp_path / "secrets.env"
    env_file.write_text(
        "  FOO  =  'bar'  \n"
        'export BAZ = "qux"\n'
        "exported_key=plain\n"
        "MISMATCH=\"abc'\n"
        "EMPTY_EXPORT_PREFIX=   \n"
        "  =skip_empty_key\n"
        "  # comment=ignored\n",
        encoding="utf-8",
    )
    parsed = config_module._load_dotenv(env_file)
    assert parsed["FOO"] == "bar"
    assert parsed["BAZ"] == "qux"
    assert parsed["exported_key"] == "plain"
    assert parsed["MISMATCH"] == "\"abc'"
    assert parsed["EMPTY_EXPORT_PREFIX"] == ""
    assert "" not in parsed


@pytest.mark.parametrize(
    "payload,match",
    [
        ({"persona": {"name": "p", "profile_root": "/tmp/p"}, "harness": ["bad"]}, "harness"),
        (
            {
                "persona": {"name": "p", "profile_root": "/tmp/p"},
                "harness": {"telegram": "bad"},
            },
            "harness.telegram",
        ),
    ],
)
def test_config_load_rejects_non_dict_harness_or_telegram(
    tmp_path: Path, payload: dict[str, Any], match: str
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        Config.load(config_path)


def _write_operator_permissions_config(
    tmp_path: Path,
    monkeypatch: Any,
    operator_permissions: dict[str, Any] | None,
    *,
    secrets_text: str | None = None,
    harness_overrides: dict[str, Any] | None = None,
    engine_overrides: dict[str, Any] | None = None,
) -> Path:
    for key in ("WINDSURF_API_KEY", "HARNESS_API_KEY", "ACP_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    if secrets_text is not None:
        (tmp_path / "secrets.env").write_text(secrets_text, encoding="utf-8")

    harness_data: dict[str, Any] = {
        "sessions_root": str(tmp_path / "sessions"),
        "session_store_path": str(tmp_path / "sessions.jsonl"),
    }
    harness_data.update(harness_overrides or {})
    if operator_permissions is not None:
        harness_data["operator_permissions"] = operator_permissions
    engine_data: dict[str, Any] = {
        "bin": "/bin/devin",
        "substrate": {
            "kind": "agy",
            "seat_root": str(tmp_path / "seat"),
            "state_layout": "isolated-seat",
        },
    }
    engine_data.update(engine_overrides or {})

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "diploid": engine_data,
                "persona": {"name": "test-pilot", "profile_root": str(tmp_path / "profile")},
                "harness": harness_data,
            }
        ),
        encoding="utf-8",
    )
    return config_path


def test_operator_permissions_defaults_disabled_and_store_adjacent(
    tmp_path: Path, monkeypatch: Any
) -> None:
    config_path = _write_operator_permissions_config(tmp_path, monkeypatch, None)

    config = Config.load(config_path)
    operator_permissions = config.harness.operator_permissions

    assert operator_permissions.enabled is False
    assert operator_permissions.backend == "telegram"
    assert operator_permissions.request_ttl_seconds == 180.0
    assert operator_permissions.max_pending_per_chat == 1
    assert operator_permissions.repeat_suppression_seconds == 600.0
    assert operator_permissions.dynamic_read_file is False
    assert operator_permissions.operator_chat_id == 0
    assert operator_permissions.operator_user_id == 0
    assert operator_permissions.protected_paths == []
    assert operator_permissions.audit_path == tmp_path / "permission-events.jsonl"
    assert not operator_permissions.audit_path.exists()


def test_operator_permissions_disabled_skips_operator_and_audit_validation(
    tmp_path: Path, monkeypatch: Any
) -> None:
    audit_path = tmp_path / "missing-parent" / "permission-events.jsonl"
    config_path = _write_operator_permissions_config(
        tmp_path,
        monkeypatch,
        {
            "enabled": False,
            "operator_chat_id": 0,
            "operator_user_id": 0,
            "audit_path": str(audit_path),
            "protected_paths": ["relative-path"],
        },
    )

    config = Config.load(config_path)

    assert config.harness.operator_permissions.operator_chat_id == 0
    assert config.harness.operator_permissions.protected_paths == ["relative-path"]
    assert not audit_path.parent.exists()


def test_operator_identity_lives_in_merged_harness_config_slice(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Runtime and poller share Config.load(...).harness.operator_permissions."""
    config_path = _write_operator_permissions_config(
        tmp_path,
        monkeypatch,
        {
            "enabled": True,
            "operator_chat_id": 111,
            "operator_user_id": 222,
        },
        secrets_text="HARNESS_API_KEY=test-key\n",
    )

    config = Config.load(config_path)

    assert config.harness.operator_permissions.operator_chat_id == 111
    assert config.harness.operator_permissions.operator_user_id == 222
    assert config.secrets is not None
    assert config.secrets.harness_api_key == "test-key"
    assert (
        config.harness.operator_permissions.audit_path
        == (tmp_path / "permission-events.jsonl").resolve()
    )


@pytest.mark.parametrize("zero_field", ["operator_chat_id", "operator_user_id"])
def test_operator_permissions_enabled_rejects_zero_operator_ids(
    tmp_path: Path, monkeypatch: Any, zero_field: str
) -> None:
    operator_permissions = {
        "enabled": True,
        "operator_chat_id": 111,
        "operator_user_id": 222,
    }
    operator_permissions[zero_field] = 0
    config_path = _write_operator_permissions_config(
        tmp_path,
        monkeypatch,
        operator_permissions,
        secrets_text="HARNESS_API_KEY=test-key\n",
    )

    with pytest.raises(ValueError, match=f"{zero_field} must be nonzero"):
        Config.load(config_path)


@pytest.mark.parametrize(
    "secrets_text",
    [None, "", "HARNESS_API_KEY=   \n"],
)
def test_operator_permissions_enabled_rejects_missing_or_empty_api_key(
    tmp_path: Path, monkeypatch: Any, secrets_text: str | None
) -> None:
    config_path = _write_operator_permissions_config(
        tmp_path,
        monkeypatch,
        {
            "enabled": True,
            "operator_chat_id": 111,
            "operator_user_id": 222,
        },
        secrets_text=secrets_text,
    )

    with pytest.raises(ValueError, match="non-empty HARNESS_API_KEY"):
        Config.load(config_path)


def test_operator_permissions_validation_error_does_not_echo_secrets(
    tmp_path: Path, monkeypatch: Any
) -> None:
    secret = "operator-permissions-test-canary"
    config_path = _write_operator_permissions_config(
        tmp_path,
        monkeypatch,
        {
            "enabled": True,
            "operator_chat_id": 0,
            "operator_user_id": 222,
        },
        secrets_text=f"HARNESS_API_KEY={secret}\n",
    )

    with pytest.raises(ValueError, match="operator_chat_id must be nonzero") as excinfo:
        Config.load(config_path)
    assert secret not in str(excinfo.value)


def test_operator_permissions_enabled_rejects_audit_path_inside_agent_writable_root(
    tmp_path: Path, monkeypatch: Any
) -> None:
    seat_root = tmp_path / "seat"
    config_path = _write_operator_permissions_config(
        tmp_path,
        monkeypatch,
        {
            "enabled": True,
            "operator_chat_id": 111,
            "operator_user_id": 222,
            "audit_path": str(seat_root / "workspace" / "permission-events.jsonl"),
        },
        secrets_text="HARNESS_API_KEY=test-key\n",
        engine_overrides={
            "substrate": {
                "kind": "agy",
                "seat_root": str(seat_root),
                "state_layout": "isolated-seat",
            }
        },
    )

    with pytest.raises(ValueError, match="outside agent-writable roots"):
        Config.load(config_path)


def _require_system_volumes_tmp_alias() -> Path:
    alias = Path("/") / "System" / "Volumes" / "Data" / "private" / "tmp"
    try:
        if os.path.samefile(Path("/tmp"), alias):
            return alias
    except OSError:
        pass
    pytest.skip("macOS /tmp firmlink alias is unavailable on this host")


def _firmlink_test_base() -> str:
    return f"diploid-opperm-{uuid.uuid4().hex}"


def test_operator_permissions_enabled_rejects_audit_path_inside_write_file_allowlist(
    tmp_path: Path, monkeypatch: Any
) -> None:
    write_root = tmp_path / "theia-writable"
    config_path = _write_operator_permissions_config(
        tmp_path,
        monkeypatch,
        {
            "enabled": True,
            "operator_chat_id": 111,
            "operator_user_id": 222,
            "audit_path": str(write_root / "permission-events.jsonl"),
        },
        secrets_text="HARNESS_API_KEY=test-key\n",
        engine_overrides={
            "substrate": {
                "kind": "agy",
                "seat_root": str(tmp_path / "seat"),
                "state_layout": "isolated-seat",
                "write_file_allowlist": [str(write_root)],
            }
        },
    )

    with pytest.raises(ValueError, match="outside agent-writable roots"):
        Config.load(config_path)


@pytest.mark.parametrize("reverse", [False, True])
def test_operator_permissions_enabled_rejects_firmlink_alias_audit_path(
    tmp_path: Path, monkeypatch: Any, reverse: bool
) -> None:
    system_tmp = _require_system_volumes_tmp_alias()
    base = _firmlink_test_base()
    tmp_base = Path("/tmp") / base
    data_base = system_tmp / base
    if reverse:
        seat_root = data_base / "seat"
        audit_path = tmp_base / "seat" / "workspace" / "permission-events.jsonl"
    else:
        seat_root = tmp_base / "seat"
        audit_path = data_base / "seat" / "workspace" / "permission-events.jsonl"
    config_path = _write_operator_permissions_config(
        tmp_path,
        monkeypatch,
        {
            "enabled": True,
            "operator_chat_id": 111,
            "operator_user_id": 222,
            "audit_path": str(audit_path),
        },
        secrets_text="HARNESS_API_KEY=test-key\n",
        engine_overrides={
            "substrate": {
                "kind": "agy",
                "seat_root": str(seat_root),
                "state_layout": "isolated-seat",
            }
        },
    )

    try:
        with pytest.raises(ValueError, match="outside agent-writable roots"):
            Config.load(config_path)
    finally:
        shutil.rmtree(tmp_base, ignore_errors=True)


@pytest.mark.parametrize("reverse", [False, True])
def test_operator_permissions_enabled_rejects_firmlink_alias_protected_paths(
    tmp_path: Path, monkeypatch: Any, reverse: bool
) -> None:
    system_tmp = _require_system_volumes_tmp_alias()
    base = _firmlink_test_base()
    first = Path("/tmp") / base / "protected.txt"
    second = system_tmp / base / "protected.txt"
    protected_paths = [str(second), str(first)] if reverse else [str(first), str(second)]
    config_path = _write_operator_permissions_config(
        tmp_path,
        monkeypatch,
        {
            "enabled": True,
            "operator_chat_id": 111,
            "operator_user_id": 222,
            "protected_paths": protected_paths,
        },
        secrets_text="HARNESS_API_KEY=test-key\n",
    )

    with pytest.raises(ValueError, match="protected_paths must resolve distinctly"):
        Config.load(config_path)


def test_operator_permissions_enabled_rejects_firmlink_alias_mcp_write_root(
    tmp_path: Path, monkeypatch: Any
) -> None:
    system_tmp = _require_system_volumes_tmp_alias()
    base = _firmlink_test_base()
    tmp_base = Path("/tmp") / base
    write_root = tmp_base / "mcp-write"
    audit_path = system_tmp / base / "mcp-write" / "permission-events.jsonl"
    grant = {
        "name": "fixture",
        "purpose": "offline containment test",
        "capability_classes": ["local-write"],
        "command_pin": "/bin/fixture",
        "args_pin": ["--fixture"],
        "child_containment": {"write_roots": [str(write_root)]},
    }
    substrate = _operator_mcp_policy(grant)
    substrate["seat_root"] = str(tmp_path / "seat")
    config_path = _write_operator_permissions_config(
        tmp_path,
        monkeypatch,
        {
            "enabled": True,
            "operator_chat_id": 111,
            "operator_user_id": 222,
            "audit_path": str(audit_path),
        },
        secrets_text="HARNESS_API_KEY=test-key\n",
        engine_overrides={"substrate": substrate},
    )

    try:
        with pytest.raises(ValueError, match="outside agent-writable roots"):
            Config.load(config_path)
    finally:
        shutil.rmtree(tmp_base, ignore_errors=True)


def test_operator_permissions_enabled_rejects_firmlink_alias_mcp_child_runtime(
    tmp_path: Path, monkeypatch: Any
) -> None:
    system_tmp = _require_system_volumes_tmp_alias()
    base = _firmlink_test_base()
    tmp_base = Path("/tmp") / base
    child_root = tmp_base / "mcp-child-runtime"
    monkeypatch.setenv("DIPLOID_AGY_MCP_CHILD_ROOT", str(child_root))
    audit_path = system_tmp / base / "mcp-child-runtime" / "seat" / "permission-events.jsonl"
    grant = {
        "name": "fixture",
        "purpose": "offline containment test",
        "capability_classes": ["local-read"],
        "command_pin": "/bin/fixture",
        "args_pin": ["--fixture"],
    }
    substrate = _operator_mcp_policy(grant)
    substrate["seat_root"] = str(tmp_path / "seat")
    config_path = _write_operator_permissions_config(
        tmp_path,
        monkeypatch,
        {
            "enabled": True,
            "operator_chat_id": 111,
            "operator_user_id": 222,
            "audit_path": str(audit_path),
        },
        secrets_text="HARNESS_API_KEY=test-key\n",
        engine_overrides={"substrate": substrate},
    )

    try:
        with pytest.raises(ValueError, match="outside agent-writable roots"):
            Config.load(config_path)
    finally:
        shutil.rmtree(tmp_base, ignore_errors=True)


def test_operator_permissions_enabled_rejects_firmlink_alias_shared_operator_gemini(
    tmp_path: Path, monkeypatch: Any
) -> None:
    import pwd

    system_tmp = _require_system_volumes_tmp_alias()
    base = _firmlink_test_base()
    tmp_base = Path("/tmp") / base
    operator_home = tmp_base / "operator-home"

    class _PasswdEntry:
        pw_dir = str(operator_home)

    monkeypatch.setattr(pwd, "getpwuid", lambda _uid: _PasswdEntry())
    audit_path = system_tmp / base / "operator-home" / ".gemini" / "permission-events.jsonl"
    config_path = _write_operator_permissions_config(
        tmp_path,
        monkeypatch,
        {
            "enabled": True,
            "operator_chat_id": 111,
            "operator_user_id": 222,
            "audit_path": str(audit_path),
        },
        secrets_text="HARNESS_API_KEY=test-key\n",
        engine_overrides={
            "substrate": {
                "kind": "agy",
                "seat_root": str(tmp_path / "seat"),
                "state_layout": "shared-operator",
            }
        },
    )

    try:
        with pytest.raises(ValueError, match="outside agent-writable roots"):
            Config.load(config_path)
    finally:
        shutil.rmtree(tmp_base, ignore_errors=True)


def test_operator_permissions_enabled_rejects_hard_linked_audit_file(
    tmp_path: Path, monkeypatch: Any
) -> None:
    audit_path = tmp_path / "permission-events.jsonl"
    audit_path.write_text("", encoding="utf-8")
    os.link(audit_path, tmp_path / "permission-events-link.jsonl")
    config_path = _write_operator_permissions_config(
        tmp_path,
        monkeypatch,
        {
            "enabled": True,
            "operator_chat_id": 111,
            "operator_user_id": 222,
        },
        secrets_text="HARNESS_API_KEY=test-key\n",
    )

    with pytest.raises(ValueError, match="must not be hard-linked"):
        Config.load(config_path)


def test_operator_permissions_enabled_rejects_case_variant_audit_path_inside_writable_root(
    tmp_path: Path, monkeypatch: Any
) -> None:
    seat_root = tmp_path / "SeatRootCase"
    variant_root = Path(str(seat_root).replace("SeatRootCase", "seatrootcase"))
    config_path = _write_operator_permissions_config(
        tmp_path,
        monkeypatch,
        {
            "enabled": True,
            "operator_chat_id": 111,
            "operator_user_id": 222,
            "audit_path": str(variant_root / "workspace" / "permission-events.jsonl"),
        },
        secrets_text="HARNESS_API_KEY=test-key\n",
        engine_overrides={
            "substrate": {
                "kind": "agy",
                "seat_root": str(seat_root),
                "state_layout": "isolated-seat",
            }
        },
    )

    with pytest.raises(ValueError, match="outside agent-writable roots"):
        Config.load(config_path)


@pytest.mark.parametrize(
    "substrate",
    [
        {"kind": "devin"},
        {
            "kind": "agy",
            "seat_root": "SEAT_ROOT",
            "state_layout": "isolated-seat",
            "containment": "none",
        },
    ],
)
def test_operator_permissions_enabled_rejects_uncontained_or_nonagy_substrate(
    tmp_path: Path, monkeypatch: Any, substrate: dict[str, Any]
) -> None:
    if substrate.get("seat_root") == "SEAT_ROOT":
        substrate = {**substrate, "seat_root": str(tmp_path / "seat")}
    config_path = _write_operator_permissions_config(
        tmp_path,
        monkeypatch,
        {
            "enabled": True,
            "operator_chat_id": 111,
            "operator_user_id": 222,
        },
        secrets_text="HARNESS_API_KEY=test-key\n",
        engine_overrides={"substrate": substrate},
    )

    with pytest.raises(ValueError, match="containment='sandbox-exec'"):
        Config.load(config_path)


def _operator_mcp_policy(grant: dict[str, Any]) -> dict[str, Any]:
    return {
        "kind": "agy",
        "seat_root": "SEAT_ROOT",
        "state_layout": "isolated-seat",
        "mcp_policy": {
            "trust_class": "t2-trusted-persistent",
            "grants": [grant],
        },
    }


@pytest.mark.parametrize("enabled", [True, False])
def test_operator_permissions_enabled_rejects_unsandboxed_stdio_mcp_child(
    tmp_path: Path, monkeypatch: Any, enabled: bool
) -> None:
    grant = {
        "name": "fixture",
        "purpose": "offline containment test",
        "capability_classes": ["local-read"],
        "command_pin": "/bin/fixture",
        "args_pin": ["--fixture"],
        "accept_unsandboxed_child": True,
        "child_containment": {"backend": "none"},
    }
    substrate = _operator_mcp_policy(grant)
    substrate["seat_root"] = str(tmp_path / "seat")
    config_path = _write_operator_permissions_config(
        tmp_path,
        monkeypatch,
        {
            "enabled": enabled,
            "operator_chat_id": 111 if enabled else 0,
            "operator_user_id": 222 if enabled else 0,
        },
        secrets_text="HARNESS_API_KEY=test-key\n",
        engine_overrides={"substrate": substrate},
    )

    if enabled:
        with pytest.raises(ValueError, match="seatbelt child containment"):
            Config.load(config_path)
    else:
        Config.load(config_path)


@pytest.mark.parametrize("enabled", [True, False])
def test_operator_permissions_enabled_rejects_harness_api_key_injection(
    tmp_path: Path, monkeypatch: Any, enabled: bool
) -> None:
    grant = {
        "name": "fixture",
        "purpose": "offline containment test",
        "capability_classes": ["local-read"],
        "command_pin": "/bin/fixture",
        "args_pin": ["--fixture"],
        "allow_harness_url": True,
        "allow_harness_api_key": True,
        "child_containment": {"network": "harness"},
    }
    substrate = _operator_mcp_policy(grant)
    substrate["seat_root"] = str(tmp_path / "seat")
    config_path = _write_operator_permissions_config(
        tmp_path,
        monkeypatch,
        {
            "enabled": enabled,
            "operator_chat_id": 111 if enabled else 0,
            "operator_user_id": 222 if enabled else 0,
        },
        secrets_text="HARNESS_API_KEY=test-key\n",
        engine_overrides={"substrate": substrate},
    )

    if enabled:
        with pytest.raises(ValueError, match="forbids HARNESS_API_KEY injection"):
            Config.load(config_path)
    else:
        Config.load(config_path)


@pytest.mark.parametrize("enabled", [True, False])
def test_operator_permissions_enabled_rejects_direct_http_mcp_grants(
    tmp_path: Path, monkeypatch: Any, enabled: bool
) -> None:
    grant = {
        "name": "remote",
        "purpose": "offline trust boundary test",
        "transport": "http",
        "capability_classes": ["local-read"],
        "allow_unfiltered_http": True,
    }
    substrate = _operator_mcp_policy(grant)
    substrate["seat_root"] = str(tmp_path / "seat")
    config_path = _write_operator_permissions_config(
        tmp_path,
        monkeypatch,
        {
            "enabled": enabled,
            "operator_chat_id": 111 if enabled else 0,
            "operator_user_id": 222 if enabled else 0,
        },
        secrets_text="HARNESS_API_KEY=test-key\n",
        engine_overrides={"substrate": substrate},
    )

    if enabled:
        with pytest.raises(ValueError, match="direct HTTP MCP"):
            Config.load(config_path)
    else:
        Config.load(config_path)


def test_operator_permissions_enabled_rejects_audit_path_inside_mcp_child_runtime(
    tmp_path: Path, monkeypatch: Any
) -> None:
    child_root = tmp_path / "agy-mcp-children"
    monkeypatch.setenv("DIPLOID_AGY_MCP_CHILD_ROOT", str(child_root))
    grant = {
        "name": "fixture",
        "purpose": "offline containment test",
        "capability_classes": ["local-read"],
        "command_pin": "/bin/fixture",
        "args_pin": ["--fixture"],
    }
    substrate = _operator_mcp_policy(grant)
    substrate["seat_root"] = str(tmp_path / "seat")
    config_path = _write_operator_permissions_config(
        tmp_path,
        monkeypatch,
        {
            "enabled": True,
            "operator_chat_id": 111,
            "operator_user_id": 222,
            "audit_path": str(child_root / "seat" / "permission-events.jsonl"),
        },
        secrets_text="HARNESS_API_KEY=test-key\n",
        engine_overrides={"substrate": substrate},
    )

    with pytest.raises(ValueError, match="outside agent-writable roots"):
        Config.load(config_path)


def test_operator_permissions_malformed_typed_secret_does_not_echo_value(
    tmp_path: Path, monkeypatch: Any
) -> None:
    config_path = _write_operator_permissions_config(
        tmp_path,
        monkeypatch,
        {
            "enabled": True,
            "operator_chat_id": 111,
            "operator_user_id": 222,
        },
    )
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data["secrets"] = {"HARNESS_API_KEY": 123456789}
    config_path.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(TypeError, match="must be a string") as excinfo:
        Config.load(config_path)
    assert "123456789" not in str(excinfo.value)


@pytest.mark.parametrize("bad_value", [123456789, ["canary-list-secret"]])
def test_operator_permissions_direct_config_malformed_secret_does_not_echo_value(
    bad_value: Any,
) -> None:
    with pytest.raises(TypeError, match="secret values must be strings") as excinfo:
        Config(
            persona={"name": "test-pilot", "profile_root": "/tmp/profile"},
            secrets={"HARNESS_API_KEY": bad_value},
        )
    assert "123456789" not in str(excinfo.value)
    assert "canary-list-secret" not in str(excinfo.value)


def test_operator_permissions_enabled_rejects_unusable_audit_parent(
    tmp_path: Path, monkeypatch: Any
) -> None:
    blocker = tmp_path / "blocked"
    blocker.write_text("not a directory", encoding="utf-8")
    config_path = _write_operator_permissions_config(
        tmp_path,
        monkeypatch,
        {
            "enabled": True,
            "operator_chat_id": 111,
            "operator_user_id": 222,
            "audit_path": str(blocker / "permission-events.jsonl"),
        },
        secrets_text="HARNESS_API_KEY=test-key\n",
    )

    with pytest.raises(ValueError, match="parent cannot be created/used"):
        Config.load(config_path)


def test_operator_permissions_enabled_normalizes_protected_paths(
    tmp_path: Path, monkeypatch: Any
) -> None:
    target = tmp_path / "protected" / "secret.txt"
    target.parent.mkdir()
    target.write_text("probe", encoding="utf-8")
    (target.parent / "nested").mkdir()
    lexical = target.parent / "nested" / ".." / "secret.txt"
    config_path = _write_operator_permissions_config(
        tmp_path,
        monkeypatch,
        {
            "enabled": True,
            "operator_chat_id": 111,
            "operator_user_id": 222,
            "protected_paths": [str(lexical)],
        },
        secrets_text="HARNESS_API_KEY=test-key\n",
    )

    config = Config.load(config_path)

    assert config.harness.operator_permissions.protected_paths == [str(target.resolve())]


def test_operator_permissions_enabled_rejects_case_variant_duplicate_protected_paths(
    tmp_path: Path, monkeypatch: Any
) -> None:
    target = tmp_path / "ProtectedSecret.txt"
    variant = tmp_path / "protectedsecret.txt"
    config_path = _write_operator_permissions_config(
        tmp_path,
        monkeypatch,
        {
            "enabled": True,
            "operator_chat_id": 111,
            "operator_user_id": 222,
            "protected_paths": [str(target), str(variant)],
        },
        secrets_text="HARNESS_API_KEY=test-key\n",
    )

    with pytest.raises(ValueError, match="protected_paths must resolve distinctly"):
        Config.load(config_path)


def test_operator_permissions_enabled_rejects_relative_protected_path(
    tmp_path: Path, monkeypatch: Any
) -> None:
    config_path = _write_operator_permissions_config(
        tmp_path,
        monkeypatch,
        {
            "enabled": True,
            "operator_chat_id": 111,
            "operator_user_id": 222,
            "protected_paths": ["relative-secret"],
        },
        secrets_text="HARNESS_API_KEY=test-key\n",
    )

    with pytest.raises(ValueError, match="protected_paths entries must be absolute"):
        Config.load(config_path)


def test_operator_permissions_enabled_rejects_duplicate_resolved_protected_paths(
    tmp_path: Path, monkeypatch: Any
) -> None:
    target = tmp_path / "protected" / "secret.txt"
    target.parent.mkdir()
    target.write_text("probe", encoding="utf-8")
    lexical = target.parent / ".." / "protected" / "secret.txt"
    config_path = _write_operator_permissions_config(
        tmp_path,
        monkeypatch,
        {
            "enabled": True,
            "operator_chat_id": 111,
            "operator_user_id": 222,
            "protected_paths": [str(target), str(lexical)],
        },
        secrets_text="HARNESS_API_KEY=test-key\n",
    )

    with pytest.raises(ValueError, match="protected_paths must resolve distinctly"):
        Config.load(config_path)


def test_operator_permissions_config_is_extra_forbid() -> None:
    with pytest.raises(ValueError):
        OperatorPermissionsConfig(unknown_field=True)


def test_operator_permissions_numeric_bounds() -> None:
    for bad_ttl in (0.0, -1.0, float("inf"), float("nan"), 3600.1):
        with pytest.raises(ValueError):
            OperatorPermissionsConfig(request_ttl_seconds=bad_ttl)
    for bad_suppression in (0.0, -1.0, float("inf"), float("nan"), 86400.1):
        with pytest.raises(ValueError):
            OperatorPermissionsConfig(repeat_suppression_seconds=bad_suppression)
    for bad_pending in (0, -1, 2, 17):
        with pytest.raises(ValueError):
            OperatorPermissionsConfig(max_pending_per_chat=bad_pending)


def test_agy_mcp_grant_rejects_broker_token_in_env_allowlist() -> None:
    with pytest.raises(ValueError, match="harness env keys"):
        AgyMcpServerGrantConfig(
            **_stdio_grant_kwargs(env_allowlist=["DIPLOID_HARNESS_BROKER_TOKEN"])
        )


def test_agy_mcp_credential_scope_requires_single_seatbelt_stdio_scope() -> None:
    base = _seatbelt_stdio_grant_kwargs(
        capability_classes=["memory-read", "memory-write"],
        accept_provider_data_exposure=True,
        accept_memory_write_risk=True,
    )
    grant = AgyMcpServerGrantConfig(**base, harness_credential_scopes=["memory"])
    assert grant.harness_credential_scopes == ["memory"]

    with pytest.raises(ValueError, match="at most one harness credential scope"):
        AgyMcpServerGrantConfig(**base, harness_credential_scopes=["memory", "mesh-runtime"])
    with pytest.raises(ValueError, match="seatbelt-backed stdio"):
        AgyMcpServerGrantConfig(**_stdio_grant_kwargs(), harness_credential_scopes=["memory"])


def test_agy_mesh_runtime_scope_uses_positive_tool_allowlist() -> None:
    base = _seatbelt_stdio_grant_kwargs(
        capability_classes=["mesh"],
        accept_external_side_effects=True,
    )
    grant = AgyMcpServerGrantConfig(
        **base,
        tools=["mesh_send", "mesh_status", "mesh_list", "mesh_thread"],
        harness_credential_scopes=["mesh-runtime"],
    )
    assert grant.tools == ["mesh_send", "mesh_status", "mesh_list", "mesh_thread"]

    for tools in ([], ["mesh_send", "mesh_register"], ["mesh_health"]):
        with pytest.raises(ValueError, match="mesh-runtime credential grants"):
            AgyMcpServerGrantConfig(
                **base,
                tools=tools,
                harness_credential_scopes=["mesh-runtime"],
            )


def test_operator_permissions_scoped_broker_requires_loopback_transport(
    tmp_path: Path, monkeypatch: Any
) -> None:
    grant = {
        "name": "diploid-memory",
        "purpose": "memory broker test",
        "transport": "stdio",
        "capability_classes": ["memory-read", "memory-write"],
        "command_pin": "/bin/python",
        "args_pin": ["-m", "diploid_agent.memory_mcp"],
        "tools": ["memory_recall", "memory_retain", "memory_promote", "memory_status"],
        "accept_provider_data_exposure": True,
        "accept_memory_write_risk": True,
        "harness_credential_scopes": ["memory"],
        "child_containment": {"backend": "seatbelt"},
    }
    engine_overrides = {
        "substrate": {
            "kind": "agy",
            "seat_root": str(tmp_path / "seat"),
            "state_layout": "isolated-seat",
            "mcp_policy": {"trust_class": "t3-high-trust-persistent", "grants": [grant]},
        }
    }
    config_path = _write_operator_permissions_config(
        tmp_path,
        monkeypatch,
        {"enabled": True, "operator_chat_id": 111, "operator_user_id": 222},
        secrets_text="HARNESS_API_KEY=test-key\n",
        harness_overrides={"listen_host": "0.0.0.0"},
        engine_overrides=engine_overrides,
    )
    with pytest.raises(ValueError, match="scoped broker credentials require loopback"):
        Config.load(config_path)

    (tmp_path / "loopback").mkdir(exist_ok=True)
    config_path = _write_operator_permissions_config(
        tmp_path / "loopback",
        monkeypatch,
        {"enabled": True, "operator_chat_id": 111, "operator_user_id": 222},
        secrets_text="HARNESS_API_KEY=test-key\n",
        harness_overrides={"listen_host": "127.0.0.1"},
        engine_overrides=engine_overrides,
    )
    Config.load(config_path)
