"""Tests for configuration loading."""

import json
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
