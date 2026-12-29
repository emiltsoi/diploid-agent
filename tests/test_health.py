"""Tests for the enriched /health endpoint."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from diploid_agent.config import (
    Config,
    DiploidConfig,
    HarnessConfig,
    PersonaConfig,
    PluginConfig,
    Secrets,
)
from diploid_agent.transport.http import create_app


def _test_config(tmp_path: Path) -> Config:
    return Config(
        diploid=DiploidConfig(bin="/bin/echo", model="swe-1-7"),
        persona=PersonaConfig(
            name="test-pilot",
            profile_root=Path(__file__).parent / "fixtures" / "test-pilot",
            fleet_root=Path(__file__).parent / "fixtures" / "fleet",
        ),
        harness=HarnessConfig(
            sessions_root=tmp_path / "test-sessions",
            session_store_path=tmp_path / "test-sessions.jsonl",
            memory={"backend": "file"},  # type: ignore[arg-type]
            skills={"shared_root": str(tmp_path / "shared")},  # type: ignore[arg-type]
            plugins=[
                PluginConfig(
                    name="curriculum",
                    module="diploid_plugins.curriculum",
                    prompt_slot="self_state",
                    state_file="chat_curriculum.json",
                    max_prompt_chars=1024,
                ),
            ],  # type: ignore[arg-type]
        ),
        secrets=Secrets(WINDSURF_API_KEY="test-key"),
    )


class _FakeEngine:
    def health(self) -> bool:
        return True

    def list_models(self) -> list[str]:
        return ["swe-1-7"]


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    app = create_app(_test_config(tmp_path))
    app.state.harness.client = _FakeEngine()  # type: ignore[assignment]
    return TestClient(app)


def test_health_returns_components(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["uptime_seconds"] >= 0
    assert "components" in data
    for name in ("acp", "hindsight", "telegram"):
        assert data["components"][name]["healthy"] is True
    assert data["pending_restart"] is None


class _IdleEngine(_FakeEngine):
    """A lazily-started transport that has not been asked to work yet."""

    def health(self) -> bool:
        return False

    def transport_started(self) -> bool:
        return False


class _FailedEngine(_FakeEngine):
    """A transport that started and then went unhealthy."""

    def health(self) -> bool:
        return False

    def transport_started(self) -> bool:
        return True


def test_health_acp_not_started_reports_idle(tmp_path: Path) -> None:
    """A fresh instance's unstarted transport is idle, not an error."""
    app = create_app(_test_config(tmp_path))
    app.state.harness.client = _IdleEngine()  # type: ignore[assignment]
    data = TestClient(app).get("/health").json()
    assert data["components"]["acp"]["status"] == "idle"
    assert data["components"]["acp"]["healthy"] is True
    assert data["status"] == "ok"


def test_health_acp_started_failure_still_errors(tmp_path: Path) -> None:
    """A started-then-unhealthy transport still reports degraded."""
    app = create_app(_test_config(tmp_path))
    app.state.harness.client = _FailedEngine()  # type: ignore[assignment]
    data = TestClient(app).get("/health").json()
    assert data["components"]["acp"]["status"] == "error"
    assert data["components"]["acp"]["healthy"] is False
    assert data["status"] == "degraded"


def test_health_reports_pending_restart(tmp_path: Path) -> None:
    """A draining restart surfaces service/reason metadata via /health."""
    app = create_app(_test_config(tmp_path))
    app.state.harness.client = _FakeEngine()  # type: ignore[assignment]
    runtime = app.state.harness
    runtime._state.pending_restart = {
        "service": "test-pilot.service",
        "reason": "maintenance",
        "chat_id": "chat-1",
        "draining_since": 123.0,
    }
    runtime._state.restart_draining.set()
    data = TestClient(app).get("/health").json()
    pending = data["pending_restart"]
    assert pending["service"] == "test-pilot.service"
    assert pending["reason"] == "maintenance"
    assert pending["chat_id"] == "chat-1"
    assert pending["active_turns"] == 0
    assert pending["session_ops_pending"] is False


def test_plugin_health_exception_and_invalid_payload(tmp_path: Path) -> None:
    from diploid_agent.plugin_incidents import PluginIncidentStore
    from diploid_agent.plugins.base import StatePlugin
    from diploid_agent.plugins.manager import PluginManager

    class BoomHealthPlugin(StatePlugin):
        def health(self):
            raise RuntimeError("db exploded")

    class WeirdHealthPlugin(StatePlugin):
        def health(self):
            return "not-a-dict"  # type: ignore[return-value]

    incidents = PluginIncidentStore(tmp_path / "incidents.jsonl")
    c_boom = PluginConfig(name="boom", enabled=True)
    c_weird = PluginConfig(name="weird", enabled=True)
    pm = PluginManager(
        plugins=[c_boom, c_weird],
        sessions_root=tmp_path,
        instance_id="i1",
        instance_started_at=0.0,
        incident_store=incidents,
    )
    pm._instances["c1"]["boom"] = BoomHealthPlugin(c_boom, "c1", tmp_path)
    pm._instances["c1"]["weird"] = WeirdHealthPlugin(c_weird, "c1", tmp_path)

    rows = {r["name"]: r for r in pm.plugin_health("c1")}
    assert rows["boom"]["healthy"] is False
    assert rows["boom"]["details"]["error"] == "db exploded"
    assert "Traceback" not in str(rows["boom"])
    assert any("Traceback" in i["error"] for i in incidents.recent())

    assert rows["weird"]["healthy"] is False
    assert rows["weird"]["details"]["error"] == "invalid health payload"


def test_plugin_health_summary_aggregates_all_chats(tmp_path: Path) -> None:
    from diploid_agent.plugins.base import StatePlugin
    from diploid_agent.plugins.broken import FailedPlugin
    from diploid_agent.plugins.manager import PluginManager

    class OkPlugin(StatePlugin):
        def health(self):
            return {"healthy": True}

    c_ok = PluginConfig(name="ok", enabled=True)
    c_mix = PluginConfig(name="mix", enabled=True)
    c_idle = PluginConfig(name="idle", enabled=True)
    pm = PluginManager(
        plugins=[c_ok, c_mix, c_idle],
        sessions_root=tmp_path,
        instance_id="i1",
        instance_started_at=0.0,
    )
    pm._instances["c1"]["ok"] = OkPlugin(c_ok, "c1", tmp_path)
    pm._instances["c2"]["ok"] = OkPlugin(c_ok, "c2", tmp_path)
    pm._instances["c1"]["mix"] = OkPlugin(c_mix, "c1", tmp_path)
    pm._instances["c2"]["mix"] = FailedPlugin(
        c_mix, "c2", tmp_path, error="Traceback (most recent call last):\nValueError: bad init"
    )

    summary = {r["name"]: r for r in pm.plugin_health_summary()}
    assert summary["ok"] == {
        "name": "ok",
        "healthy": True,
        "details": {"status": "running", "active_chats": 2},
    }
    assert summary["idle"]["healthy"] is True
    assert summary["idle"]["details"]["status"] == "not_started"
    assert summary["mix"]["healthy"] is False
    assert summary["mix"]["details"]["active_chats"] == 2
    assert summary["mix"]["details"]["unhealthy_chats"] == 1
    assert summary["mix"]["details"]["failed_chats"] == 1
    assert summary["mix"]["error"] == "ValueError: bad init"
    assert "Traceback" not in str(summary["mix"])


def test_runtime_metrics_health_uses_summary_and_caches(tmp_path: Path) -> None:
    import threading

    from diploid_agent.metrics import MetricsCollector
    from diploid_agent.runtime.metrics import RuntimeMetrics

    calls = 0

    class _FakePlugins:
        def plugin_health_summary(self):
            nonlocal calls
            calls += 1
            return [
                {
                    "name": "p1",
                    "healthy": False,
                    "error": "Traceback (most recent call last):\nRuntimeError: boom",
                    "details": {"status": "degraded"},
                }
            ]

    class _FakeOk:
        def health(self) -> bool:
            return True

    rm = RuntimeMetrics(
        metrics=MetricsCollector(),
        store={},
        lock=threading.RLock(),
        config=_test_config(tmp_path),
        engine_fn=lambda: _FakeOk(),
        instance_started_at=0.0,
        plugins_fn=lambda: _FakePlugins(),
        context_builder_fn=lambda: None,
        notifier_fn=lambda: _FakeOk(),
        health_cache_ttl=10.0,
    )
    fake_engine = _FakeOk()
    fake_plugins = _FakePlugins()
    fake_notifier = _FakeOk()
    rm._engine_fn = lambda: fake_engine
    rm._plugins_fn = lambda: fake_plugins
    rm._notifier_fn = lambda: fake_notifier

    first = rm.health()
    second = rm.health()
    assert calls == 1
    assert first["status"] == "degraded"
    assert first["components"]["plugins"]["details"][0]["error"] == "RuntimeError: boom"
    assert "Traceback" not in str(second)

    rm.health(refresh=True)
    assert calls == 2


def test_health_isolates_hindsight_and_plugin_exceptions(tmp_path: Path) -> None:
    import threading

    from diploid_agent.metrics import MetricsCollector
    from diploid_agent.runtime.metrics import RuntimeMetrics

    class _ExplodingPlugins:
        def plugin_health_summary(self):
            raise RuntimeError("plugin registry broken token=secret123")

    class _FakeOk:
        def health(self) -> bool:
            return True

    cfg = _test_config(tmp_path)
    cfg.harness.memory.backend = "hindsight"
    rm = RuntimeMetrics(
        metrics=MetricsCollector(),
        store={},
        lock=threading.RLock(),
        config=cfg,
        engine_fn=lambda: _FakeOk(),
        instance_started_at=0.0,
        plugins_fn=lambda: _ExplodingPlugins(),
        context_builder_fn=lambda: None,
        notifier_fn=lambda: _FakeOk(),
        health_cache_ttl=0.0,
    )

    def _boom_hindsight() -> bool:
        raise RuntimeError("hindsight down Bearer abcdefgh")

    rm._hindsight_health = _boom_hindsight  # type: ignore[method-assign]

    data = rm.health()
    assert data["status"] == "degraded"
    assert data["components"]["acp"]["healthy"] is True
    assert data["components"]["telegram"]["healthy"] is True
    assert data["components"]["hindsight"]["healthy"] is False
    assert data["components"]["hindsight"]["status"] == "error"
    assert "abcdefgh" not in data["components"]["hindsight"]["error"]
    assert "Bearer <REDACTED>" in data["components"]["hindsight"]["error"]
    assert data["components"]["plugins"]["healthy"] is False
    assert data["components"]["plugins"]["status"] == "error"
    assert "secret123" not in data["components"]["plugins"]["error"]
    assert "token=<REDACTED>" in data["components"]["plugins"]["error"]


def test_health_acp_unhealthy_surfaces_redacted_error_detail(tmp_path: Path) -> None:
    import threading

    from diploid_agent.metrics import MetricsCollector
    from diploid_agent.runtime.metrics import RuntimeMetrics

    class _FakeOk:
        def health(self) -> bool:
            return True

    class _FakeProc:
        returncode = 137

    class _FakeTransport:
        _terminated = False
        _proc = _FakeProc()
        _transport_healthy = False
        _initialized = True

    class _FakeClient:
        _transport = _FakeTransport()

    class _ExitedEngine:
        _client = _FakeClient()

        def health(self) -> bool:
            return False

        def transport_started(self) -> bool:
            return True

    class _RaisingEngine:
        def health(self) -> bool:
            raise RuntimeError("boom api_key=supersecret")

    class _EmptyPlugins:
        def plugin_health_summary(self):
            return []

    rm = RuntimeMetrics(
        metrics=MetricsCollector(),
        store={},
        lock=threading.RLock(),
        config=_test_config(tmp_path),
        engine_fn=lambda: _ExitedEngine(),
        instance_started_at=0.0,
        plugins_fn=lambda: _EmptyPlugins(),
        context_builder_fn=lambda: None,
        notifier_fn=lambda: _FakeOk(),
        health_cache_ttl=0.0,
    )
    data = rm.health()
    assert data["components"]["acp"]["healthy"] is False
    assert data["components"]["acp"]["error"] == "transport exited with code 137"

    rm._engine_fn = lambda: _RaisingEngine()
    data2 = rm.health()
    assert data2["components"]["acp"]["healthy"] is False
    assert "supersecret" not in data2["components"]["acp"]["error"]
    assert "api_key=<REDACTED>" in data2["components"]["acp"]["error"]
