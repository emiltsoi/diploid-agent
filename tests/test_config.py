"""Tests for configuration loading."""

from pathlib import Path
from typing import Any

import pytest
import yaml

from diploid_agent.config import Config, PersonaConfig, TelegramConfig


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
