"""Tests for configuration loading."""

from pathlib import Path
from typing import Any

import pytest
import yaml

from diploid_agent.config import (
    AgyMcpPolicyConfig,
    AgyMcpServerGrantConfig,
    Config,
    PersonaConfig,
    SubstrateConfig,
    TelegramConfig,
)


def test_config_loads_windsurf_api_key(tmp_path: Path) -> None:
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
    assert grant.command_pin is None
    assert grant.args_pin is None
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


def test_agy_mcp_policy_rejects_duplicate_grant_names() -> None:
    grant = _stdio_grant_kwargs()
    with pytest.raises(ValueError, match="grant names must not contain duplicates"):
        AgyMcpPolicyConfig(
            grants=[
                AgyMcpServerGrantConfig(**grant),
                AgyMcpServerGrantConfig(**grant),
            ]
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
    grant = AgyMcpServerGrantConfig(name="fixture", purpose="offline containment test")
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
            child_containment={"backend": "none"},
        )


def test_agy_mcp_stdio_grant_seatbelt_rejects_unsandboxed_acceptance() -> None:
    with pytest.raises(ValueError, match="cannot also accept an unsandboxed child"):
        AgyMcpServerGrantConfig(
            name="fixture",
            purpose="offline containment test",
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
            accept_unsandboxed_child=True,
            child_containment=containment,
        )


def test_agy_mcp_stdio_grant_https_outbound_requires_grant_level_acknowledgement() -> None:
    with pytest.raises(ValueError, match="requires grant-level allow_child_https_outbound"):
        AgyMcpServerGrantConfig(
            name="fixture",
            purpose="offline containment test",
            child_containment={"backend": "seatbelt", "network": "https-outbound"},
        )

    grant = AgyMcpServerGrantConfig(
        name="fixture",
        purpose="offline containment test",
        allow_child_https_outbound=True,
        child_containment={"backend": "seatbelt", "network": "https-outbound"},
    )
    assert grant.child_containment.network == "https-outbound"


def test_agy_mcp_stdio_grant_https_outbound_acknowledgement_is_inert_elsewhere() -> None:
    with pytest.raises(ValueError, match="meaningful only with network=https-outbound"):
        AgyMcpServerGrantConfig(
            name="fixture",
            purpose="offline containment test",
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
        "allow_unfiltered_http": True,
    }
    values.update(overrides)
    with pytest.raises(ValueError, match="stdio child containment"):
        AgyMcpServerGrantConfig(**values)


def test_agy_mcp_http_grant_requires_unfiltered_acceptance() -> None:
    with pytest.raises(ValueError, match="allow_unfiltered_http"):
        AgyMcpServerGrantConfig(name="remote", purpose="test", transport="http")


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
