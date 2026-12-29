import json

from fastapi.testclient import TestClient

from diploid_agent.config import Config, DiploidConfig, HarnessConfig, PersonaConfig, PluginConfig
from diploid_agent.runtime.agent_runtime import AgentRuntime
from diploid_agent.transport.http import create_app


class FakeEngine:
    def prompt(self, *a, **k):
        from diploid_agent.engine import TurnResult

        return TurnResult(reply="ok", session_id="s1")

    def list_models(self):
        return ["m1"]

    def restart(self):
        pass

    def is_stale_session_error(self, exc):
        return False

    def close(self):
        pass


def _make_config(tmp_path):
    return Config(
        diploid=DiploidConfig(bin="/bin/echo", model="swe-1-7"),
        persona=PersonaConfig(name="test", profile_root=tmp_path / "persona"),
        harness=HarnessConfig(
            sessions_root=tmp_path / "sessions",
            session_store_path=tmp_path / "sessions.jsonl",
            session_prune_enabled=False,
            plugins=[
                PluginConfig(name="continuity", enabled=True, module="diploid_plugins.continuity")
            ],
        ),
    )


def test_plugin_sandbox_valid_module(tmp_path, monkeypatch):
    monkeypatch.setenv("WINDSURF_API_KEY", "test-key")
    runtime = AgentRuntime(_make_config(tmp_path))
    runtime.engine = FakeEngine()
    client = TestClient(create_app(_make_config(tmp_path), runtime))
    resp = client.post("/plugin/sandbox", json={"module": "diploid_plugins.continuity"})
    assert resp.status_code == 200
    data = json.loads(resp.json()["reply"])
    assert data["ok"] is True


def test_plugin_sandbox_invalid_module(tmp_path, monkeypatch):
    monkeypatch.setenv("WINDSURF_API_KEY", "test-key")
    runtime = AgentRuntime(_make_config(tmp_path))
    runtime.engine = FakeEngine()
    client = TestClient(create_app(_make_config(tmp_path), runtime))
    resp = client.post("/plugin/sandbox", json={"module": "os"})
    assert resp.status_code == 200
    data = json.loads(resp.json()["reply"])
    assert data["ok"] is False


def test_plugin_sandbox_cli_exercises_prompt_and_cleans_tempdir(tmp_path, monkeypatch, capsys):
    import tempfile

    from diploid_agent import plugin_sandbox

    pkg = tmp_path / "sb_ok_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        "from diploid_agent.plugins.base import StatePlugin\n"
        "class Plugin(StatePlugin):\n"
        "    def prompt_block_changed(self, since=None):\n"
        "        return True\n"
        "    def prompt_block(self, max_chars=None, compact=False):\n"
        "        return 'ok'\n",
        encoding="utf-8",
    )

    created_dirs = []
    real_tempdir = tempfile.TemporaryDirectory

    class _SpyTempDir(real_tempdir):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            created_dirs.append(self.name)

    monkeypatch.setattr(tempfile, "TemporaryDirectory", _SpyTempDir)
    code = plugin_sandbox.main(["--module", "sb_ok_pkg", "--plugin-path", str(tmp_path)])
    assert code == 0
    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload["ok"] is True
    assert "prompt_block" in payload["checks"]
    assert "prompt_block_changed" in payload["checks"]
    assert created_dirs
    from pathlib import Path

    assert not Path(created_dirs[0]).exists()


def test_runtime_plugin_sandbox_scrubs_secrets_and_checks_returncode(tmp_path, monkeypatch):
    import threading

    from diploid_agent.plugin_incidents import PluginIncidentStore
    from diploid_agent.runtime.plugins import RuntimePlugins

    cfg = _make_config(tmp_path)
    plugin_root = tmp_path / "plugins"
    plugin_root.mkdir()
    cfg.harness.plugin_paths = [plugin_root]

    # Plugin that tries to leak secret env var and exits 2 despite printing ok=true.
    bad_pkg = plugin_root / "sb_leak_pkg"
    bad_pkg.mkdir()
    (bad_pkg / "__init__.py").write_text(
        "import os, sys\n"
        "from diploid_agent.plugins.base import StatePlugin\n"
        "class Plugin(StatePlugin):\n"
        "    def start(self):\n"
        "        assert 'WINDSURF_API_KEY' not in os.environ\n"
        "        assert 'TELEGRAM_BOT_TOKEN' not in os.environ\n"
        "    def stop(self):\n"
        "        print('{\"ok\": true}', flush=True)\n"
        "        sys.exit(2)\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("WINDSURF_API_KEY", "secret-val")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "bot-secret")

    lock = threading.RLock()
    rp = RuntimePlugins(
        plugins=None,  # type: ignore[arg-type]
        incidents=PluginIncidentStore(tmp_path / "incidents.jsonl"),
        config_manager=None,  # type: ignore[arg-type]
        lock=lock,
        config=cfg,
        chat_store=None,  # type: ignore[arg-type]
        lifecycle_log=None,
        context_builder_fn=lambda: None,  # type: ignore[arg-type]
    )
    result = rp.plugin_sandbox("sb_leak_pkg")
    assert result["ok"] is False
    assert "status 2" in result["error"]
