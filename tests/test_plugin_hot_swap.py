"""Tests for plugin hot-swap operations."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml

from diploid_agent.config import (
    Config,
    DiploidConfig,
    HarnessConfig,
    McpServerConfig,
    MemoryConfig,
    PersonaConfig,
    PlanConfig,
    PluginConfig,
    Secrets,
    TimerConfig,
)
from diploid_agent.engine import TurnResult
from diploid_agent.models import SessionRecord
from diploid_agent.runtime.agent_runtime import AgentRuntime


class FakeEngine:
    """Stand-in engine that avoids real Devin calls during tests."""

    def prompt(self, *a, **k):
        return TurnResult(reply="ok", session_id="s1")

    def list_models(self):
        return ["m1"]

    def restart(self):
        pass

    def is_stale_session_error(self, exc):
        return False

    def close(self):
        pass


def _make_runtime(tmp_path: Path) -> AgentRuntime:
    profile_root = tmp_path / "persona"
    profile_root.mkdir(parents=True, exist_ok=True)
    config = Config(
        diploid=DiploidConfig(bin="/bin/echo", model="swe-1-7"),
        persona=PersonaConfig(name="test", profile_root=profile_root),
        harness=HarnessConfig(
            sessions_root=tmp_path / "sessions",
            session_store_path=tmp_path / "sessions.jsonl",
            session_prune_enabled=False,
            plan=PlanConfig(root=tmp_path / "plans"),
            memory=MemoryConfig(backend="file"),
            timer=TimerConfig(enabled=False),
            plugins=[
                PluginConfig(
                    name="continuity",
                    enabled=True,
                    module="diploid_plugins.continuity",
                ),
            ],
        ),
        secrets=Secrets(WINDSURF_API_KEY="test-key"),
    )
    runtime = AgentRuntime(config)
    runtime.engine = FakeEngine()
    return runtime


def test_add_plugin(tmp_path: Path) -> None:
    runtime = _make_runtime(tmp_path)
    cfg = PluginConfig(
        name="self_state",
        enabled=True,
        module="diploid_plugins.self_state",
        prompt_slot="self_state",
        state_file="chat_self_state.md",
    )
    result = runtime.plugin_add(cfg)
    assert "added" in result.reply
    names = {p.name for p in runtime.config.harness.plugins}
    assert "self_state" in names


def test_remove_plugin(tmp_path: Path) -> None:
    runtime = _make_runtime(tmp_path)
    result = runtime.plugin_remove("continuity")
    assert "removed" in result.reply
    names = {p.name for p in runtime.config.harness.plugins}
    assert "continuity" not in names


def test_toggle_plugin(tmp_path: Path) -> None:
    runtime = _make_runtime(tmp_path)
    result = runtime.plugin_toggle("continuity", enabled=False)
    assert "disabled" in result.reply
    cfg = next(p for p in runtime.config.harness.plugins if p.name == "continuity")
    assert cfg.enabled is False


def test_rollback(tmp_path: Path) -> None:
    runtime = _make_runtime(tmp_path)
    runtime.plugin_add(
        PluginConfig(
            name="planner",
            enabled=True,
            module="diploid_plugins.planner",
        )
    )
    runtime.plugin_add(
        PluginConfig(
            name="self_state",
            enabled=True,
            module="diploid_plugins.self_state",
            prompt_slot="self_state",
        )
    )
    runtime.plugin_rollback(1)
    names = {p.name for p in runtime.config.harness.plugins}
    assert "self_state" not in names
    assert "planner" in names
    runtime.plugin_rollback(1)
    names = {p.name for p in runtime.config.harness.plugins}
    assert "planner" not in names
    assert "continuity" in names


def test_rollback_names_masking_chat_overrides(tmp_path: Path) -> None:
    """A chat-level override that masks the restored state is named in the reply."""
    runtime = _make_runtime(tmp_path)
    record = SessionRecord(
        chat_id="chat-1",
        session_number=1,
        session_id="s1",
        model="swe-1-7",
        persona="test",
        cwd=str(tmp_path),
        created_at=time.time(),
        updated_at=time.time(),
    )
    record.plugin_overrides = {"continuity": False}
    runtime.active_record = lambda chat_id: record if chat_id == "chat-1" else None  # type: ignore[attr-defined,method-assign]
    runtime._plugins._instances["chat-1"]["continuity"] = MagicMock()

    runtime.plugin_toggle("continuity", enabled=False)
    result = runtime.plugin_rollback(1)

    cfg = next(p for p in runtime.config.harness.plugins if p.name == "continuity")
    assert cfg.enabled is True
    assert "chat-1" in result.reply
    assert "continuity" in result.reply
    assert record.plugin_overrides == {"continuity": False}


def test_rollback_silent_when_overrides_match(tmp_path: Path) -> None:
    """An override matching the restored state does not trigger the notice."""
    runtime = _make_runtime(tmp_path)
    record = SessionRecord(
        chat_id="chat-1",
        session_number=1,
        session_id="s1",
        model="swe-1-7",
        persona="test",
        cwd=str(tmp_path),
        created_at=time.time(),
        updated_at=time.time(),
    )
    record.plugin_overrides = {"continuity": False}
    runtime.active_record = lambda chat_id: record if chat_id == "chat-1" else None  # type: ignore[attr-defined,method-assign]
    runtime._plugins._instances["chat-1"]["continuity"] = MagicMock()

    # Roll back to the snapshot where continuity is globally disabled —
    # the chat override agrees with the restored state, so no notice.
    runtime.plugin_toggle("continuity", enabled=False)
    runtime.plugin_toggle("continuity", enabled=True)
    result = runtime.plugin_rollback(1)

    cfg = next(p for p in runtime.config.harness.plugins if p.name == "continuity")
    assert cfg.enabled is False
    assert "overrides still active" not in result.reply


def test_persisted_to_runtime_overrides(tmp_path: Path) -> None:
    runtime = _make_runtime(tmp_path)
    runtime.plugin_add(
        PluginConfig(
            name="self_state",
            enabled=True,
            module="diploid_plugins.self_state",
            prompt_slot="self_state",
        )
    )
    overrides_path = runtime._runtime_overrides_path
    assert overrides_path.exists()
    data = yaml.safe_load(overrides_path.read_text())
    names = {p["name"] for p in data["plugins"]}
    assert "self_state" in names


def test_stop_all_calls_stop(tmp_path: Path) -> None:
    runtime = _make_runtime(tmp_path)
    fake = MagicMock()
    runtime._plugins._load_plugin = lambda _config, _chat_id: fake

    runtime._plugins._get_or_create("chat-1", PluginConfig(name="tracker", enabled=True))
    assert fake.start.called, "start() should be called when the instance is created"

    runtime._plugins.stop_all()
    assert fake.stop.called, "stop() should be called by stop_all()"


def test_reconfigure_stops_removed_plugin(tmp_path: Path) -> None:
    runtime = _make_runtime(tmp_path)
    fake = MagicMock()
    runtime._plugins._instances["chat-1"]["tracker"] = fake

    before_snapshots = len(runtime._plugins._config_history)
    runtime._plugins.reconfigure(
        [PluginConfig(name="continuity", enabled=True, module="diploid_plugins.continuity")]
    )

    assert fake.stop.called, "reconfigure() should stop a plugin no longer in the new list"
    assert "chat-1" not in runtime._plugins._instances
    assert len(runtime._plugins._config_history) > before_snapshots


def test_add_plugin_rejects_empty_name_and_duplicates(tmp_path: Path) -> None:
    runtime = _make_runtime(tmp_path)
    with pytest.raises(ValueError, match="Plugin must have a name"):
        runtime.plugin_add(PluginConfig(name="", enabled=True))

    with pytest.raises(ValueError, match="already exists"):
        runtime.plugin_add(
            PluginConfig(
                name="continuity",
                enabled=True,
                module="diploid_plugins.continuity",
            )
        )


def test_toggle_unknown_plugin_raises(tmp_path: Path) -> None:
    runtime = _make_runtime(tmp_path)
    with pytest.raises(ValueError, match="Unknown plugin"):
        runtime.plugin_toggle("unknown", enabled=False)


def test_rollback_bounds(tmp_path: Path) -> None:
    runtime = _make_runtime(tmp_path)
    with pytest.raises(ValueError, match="steps must be >= 1"):
        runtime.plugin_rollback(0)
    with pytest.raises(ValueError, match="No earlier configuration"):
        runtime.plugin_rollback(100)


def test_persisted_plugins_loaded_on_new_runtime(tmp_path: Path) -> None:
    runtime = _make_runtime(tmp_path)
    runtime.plugin_add(
        PluginConfig(
            name="self_state",
            enabled=True,
            module="diploid_plugins.self_state",
            prompt_slot="self_state",
        )
    )

    fresh = _make_runtime(tmp_path)
    names = {p.name for p in fresh.config.harness.plugins}
    assert "self_state" in names
    assert "continuity" in names


def _write_overrides(tmp_path: Path, plugins: list[dict]) -> None:
    (tmp_path / "runtime-overrides.yaml").write_text(
        yaml.safe_dump({"plugins": plugins}), encoding="utf-8"
    )


def _mesh_plugin(env: list[str]) -> dict:
    return {
        "name": "mesh",
        "enabled": True,
        "module": "diploid_mesh",
        "mcp_server": {"name": "diploid-mesh", "command": "python", "env": env},
    }


def test_overrides_warn_when_plugin_env_dropped(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A stale snapshot that drops yaml-declared env vars must warn at load."""
    runtime = _make_runtime(tmp_path)
    runtime.config.harness.plugins = [
        PluginConfig(
            name="mesh",
            enabled=True,
            module="diploid_mesh",
            mcp_server=McpServerConfig(
                name="diploid-mesh",
                command="python",
                env=["MESH_VAULT_PATH=/v", "MESH_ALLOW_LOOPBACK=1"],
            ),
        )
    ]
    _write_overrides(tmp_path, [_mesh_plugin(["MESH_VAULT_PATH=/v"])])

    with caplog.at_level(logging.WARNING):
        runtime._config_manager._load_runtime_overrides()

    assert "'mesh' drop mcp_server env var(s) ['MESH_ALLOW_LOOPBACK']" in caplog.text


def test_overrides_warn_when_plugin_omitted(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A yaml plugin absent from the snapshot is shadowed entirely — warn."""
    runtime = _make_runtime(tmp_path)
    runtime.config.harness.plugins = [
        PluginConfig(name="mesh", enabled=True, module="diploid_mesh"),
        PluginConfig(name="continuity", enabled=True, module="diploid_plugins.continuity"),
    ]
    _write_overrides(tmp_path, [_mesh_plugin([])])

    with caplog.at_level(logging.WARNING):
        runtime._config_manager._load_runtime_overrides()

    assert "omits 'continuity' declared in harness.yaml" in caplog.text


def test_overrides_silent_when_plugin_env_matches(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """No warning when the snapshot carries everything yaml declares."""
    runtime = _make_runtime(tmp_path)
    runtime.config.harness.plugins = [
        PluginConfig(
            name="mesh",
            enabled=True,
            module="diploid_mesh",
            mcp_server=McpServerConfig(
                name="diploid-mesh",
                command="python",
                env=["MESH_VAULT_PATH=/v", "MESH_ALLOW_LOOPBACK=1"],
            ),
        )
    ]
    _write_overrides(tmp_path, [_mesh_plugin(["MESH_VAULT_PATH=/v", "MESH_ALLOW_LOOPBACK=1"])])

    with caplog.at_level(logging.WARNING):
        runtime._config_manager._load_runtime_overrides()

    assert "shadow" not in caplog.text
    assert "drop mcp_server env" not in caplog.text


def test_generation_bumps_on_add_remove_toggle_and_cache_clears(tmp_path: Path) -> None:
    from diploid_agent.plugins.manager import PluginManager

    pm = PluginManager(
        plugins=[],
        sessions_root=tmp_path,
        instance_id="i1",
        instance_started_at=0.0,
    )
    gen0 = pm._generation
    pm.add_plugin(PluginConfig(name="p1", enabled=True))
    gen1 = pm._generation
    assert gen1 > gen0

    pm._plugins_for("c1")
    assert "c1" in pm._hooks._enabled_cache

    pm.toggle_plugin("p1", False)
    gen2 = pm._generation
    assert gen2 > gen1

    pm.remove_plugin("p1")
    gen3 = pm._generation
    assert gen3 > gen2

    pm.stop_all()
    assert pm._hooks._enabled_cache == {}


def test_rollback_recycles_instance_on_config_change(tmp_path: Path) -> None:
    from diploid_agent.plugins.manager import PluginManager

    cfg_v1 = PluginConfig(name="p1", enabled=True, state_file="v1.json")
    cfg_v2 = PluginConfig(name="p1", enabled=True, state_file="v2.json")
    pm = PluginManager(
        plugins=[cfg_v1],
        sessions_root=tmp_path,
        instance_id="i1",
        instance_started_at=0.0,
    )
    fake = MagicMock()
    pm._instances["c1"]["p1"] = fake
    pm.reconfigure([cfg_v2])
    fake_v2 = MagicMock()
    pm._instances["c1"]["p1"] = fake_v2

    pm.rollback(1)
    assert fake_v2.stop.called
    assert "p1" not in pm._instances.get("c1", {})


def test_get_or_create_calls_stop_when_start_fails(tmp_path: Path) -> None:
    from diploid_agent.plugins.broken import FailedPlugin
    from diploid_agent.plugins.manager import PluginManager

    cfg = PluginConfig(name="flaky", enabled=True)
    pm = PluginManager(
        plugins=[cfg],
        sessions_root=tmp_path,
        instance_id="i1",
        instance_started_at=0.0,
    )
    fake = MagicMock()
    fake.start.side_effect = RuntimeError("partial start failure")
    pm._load_plugin = lambda _cfg, _cid: fake  # type: ignore[method-assign]

    instance = pm._get_or_create("c1", cfg)
    assert isinstance(instance, FailedPlugin)
    fake.stop.assert_called_once()
    assert "partial start failure" in instance.error
