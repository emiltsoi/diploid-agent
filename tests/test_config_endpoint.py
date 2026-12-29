"""Tests for the live /config endpoint."""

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
    TelegramConfig,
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
            memory={"backend": "file", "hindsight": {"api_key": "hindsight-secret"}},  # type: ignore[arg-type]
            skills={"shared_root": str(tmp_path / "shared")},  # type: ignore[arg-type]
            plugins=[
                PluginConfig(
                    name="curriculum",
                    module="diploid_plugins.curriculum",
                    prompt_slot="self_state",
                    state_file="chat_curriculum.json",
                    max_prompt_chars=1024,
                    config={"api_key": "plugin-secret"},
                ),
            ],  # type: ignore[arg-type]
            telegram=TelegramConfig(enabled=False, token="dummy-token"),
        ),
        secrets=Secrets(WINDSURF_API_KEY="test-key", HARNESS_API_KEY="harness-secret"),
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


def test_config_get_excludes_secrets(client: TestClient) -> None:
    response = client.get("/config", headers={"X-API-Key": "harness-secret"})
    assert response.status_code == 200
    data = response.json()
    assert "secrets" not in data
    assert data["harness"]["telegram"]["enabled"] is False
    assert data["harness"]["telegram"]["token"] == "***"
    assert data["harness"]["memory"]["hindsight"]["api_key"] == "***"
    assert data["harness"]["plugins"][0]["name"] == "curriculum"
    # Secret-looking fields are redacted structurally at any depth.
    assert data["harness"]["plugins"][0]["config"]["api_key"] == "***"


def test_config_patch_telegram(client: TestClient) -> None:
    response = client.patch(
        "/config",
        json={
            "telegram": {
                "enabled": True,
                "stream_thoughts": True,
                "stream_chunk_interval": 0.5,
            }
        },
        headers={"X-API-Key": "harness-secret"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["harness"]["telegram"]["enabled"] is True
    assert data["harness"]["telegram"]["stream_thoughts"] is True
    assert data["harness"]["telegram"]["stream_chunk_interval"] == 0.5

    # Change should persist in memory.
    response = client.get("/config", headers={"X-API-Key": "harness-secret"})
    assert response.json()["harness"]["telegram"]["enabled"] is True


def test_config_patch_plugins(client: TestClient) -> None:
    response = client.patch(
        "/config",
        json={
            "plugins": [
                {
                    "name": "curriculum",
                    "enabled": False,
                    "config": {"foo": "bar"},
                }
            ]
        },
        headers={"X-API-Key": "harness-secret"},
    )
    assert response.status_code == 200
    data = response.json()
    plugin = data["harness"]["plugins"][0]
    assert plugin["enabled"] is False
    assert plugin["config"] == {"foo": "bar"}


def test_config_patch_validation_error_returns_422(client: TestClient) -> None:
    resp = client.patch(
        "/config",
        json={"plugins": [{"name": "curriculum", "state_file": "../escape.json"}]},
        headers={"X-API-Key": "harness-secret"},
    )
    assert resp.status_code == 422


def test_config_patch_blocks_live_stt_tts_command_mutation(client: TestClient) -> None:
    resp = client.patch(
        "/config",
        json={"telegram": {"stt_command": "/bin/evil"}},
        headers={"X-API-Key": "harness-secret"},
    )
    assert resp.status_code == 403

    resp = client.patch(
        "/config",
        json={"telegram": {"tts_command": "/bin/evil"}},
        headers={"X-API-Key": "harness-secret"},
    )
    assert resp.status_code == 403

    # Unchanged value is allowed.
    resp = client.patch(
        "/config",
        json={"telegram": {"stt_command": "", "tts_command": ""}},
        headers={"X-API-Key": "harness-secret"},
    )
    assert resp.status_code == 200


def test_timer_self_wake_policy_and_durable_interval(tmp_path: Path) -> None:
    import time

    cfg = _test_config(tmp_path)
    cfg.harness.plugins = [
        PluginConfig(
            name="authorship",
            enabled=True,
            config={"self_wake_enabled": True},
        )
    ]
    cfg.harness.timer.self_wake_min_interval_seconds = 300.0
    cfg.harness.timer.self_wake_max_delay_seconds = 3600.0
    app = create_app(cfg)
    app.state.harness.client = _FakeEngine()  # type: ignore[assignment]
    client = TestClient(app)
    headers = {"X-API-Key": "harness-secret"}
    now = time.time()

    # Non-finite or past scheduled_at rejected with 422.
    assert (
        client.post(
            "/timer/self",
            json={"chat_id": "c1", "reason": "check", "scheduled_at": now - 60},
            headers=headers,
        ).status_code
        == 422
    )

    # Valid self-wake succeeds and records durable last-armed timestamp.
    first = client.post(
        "/timer/self",
        json={"chat_id": "c1", "reason": "check", "scheduled_at": now + 60},
        headers=headers,
    )
    assert first.status_code == 200
    event_id = first.json()["event_id"]

    # Complete/remove the pending event so pending() is empty.
    app.state.runtime.wake_queue.complete(event_id)
    assert app.state.runtime.wake_queue.pending(chat_id="c1") == []

    # Second self-wake inside min_interval_seconds is still rejected with 429.
    second = client.post(
        "/timer/self",
        json={"chat_id": "c1", "reason": "check2", "scheduled_at": now + 120},
        headers=headers,
    )
    assert second.status_code == 429


def test_timer_self_wake_disabled_enforced_for_prefix_variants(tmp_path: Path) -> None:
    import time

    cfg = _test_config(tmp_path)
    app = create_app(cfg)
    app.state.harness.client = _FakeEngine()  # type: ignore[assignment]
    client = TestClient(app)
    headers = {"X-API-Key": "harness-secret"}
    future = time.time() + 60

    for reason in ("self_wake", " self_wake:foo", "SELF_WAKE:bar", "cron:job"):
        resp = client.post(
            "/timer",
            json={"chat_id": "c1", "reason": reason, "scheduled_at": future},
            headers=headers,
        )
        assert resp.status_code == 403, (
            f"expected 403 for reason={reason!r}, got {resp.status_code}"
        )


def test_state_rejects_reserved_param_keys(client: TestClient) -> None:
    for bad_key in ("method", "catch", "http_path", "http_method", "plugin", "event"):
        resp = client.post(
            "/state",
            json={
                "chat_id": "c1",
                "plugin": "curriculum",
                "event": "ping",
                "params": {bad_key: "override"},
            },
            headers={"X-API-Key": "harness-secret"},
        )
        assert resp.status_code == 422


def test_webhook_validates_chat_id_allowlist_and_secret(tmp_path: Path) -> None:
    from diploid_agent.models import ChatResult

    cfg = _test_config(tmp_path)
    cfg.harness.telegram.allowed_chats = [12345]
    cfg.harness.telegram.webhook_secret = "wh-secret"
    app = create_app(cfg)
    app.state.harness.client = _FakeEngine()  # type: ignore[assignment]
    app.state.runtime.process = lambda *a, **k: ChatResult(reply="ok")  # type: ignore[method-assign]
    client = TestClient(app)
    base_headers = {"X-API-Key": "harness-secret"}

    # Missing/wrong Telegram secret token -> 403.
    resp = client.post(
        "/webhook",
        json={"message": {"chat": {"id": 12345}, "text": "hi"}},
        headers=base_headers,
    )
    assert resp.status_code == 403

    good_headers = {**base_headers, "X-Telegram-Bot-Api-Secret-Token": "wh-secret"}

    # Missing chat.id must not become "None".
    resp = client.post(
        "/webhook", json={"message": {"chat": {}, "text": "hi"}}, headers=good_headers
    )
    assert resp.status_code == 200
    assert resp.json()["ok"] is False

    # Disallowed chat blocked.
    resp = client.post(
        "/webhook",
        json={"message": {"chat": {"id": 99999}, "text": "hi"}},
        headers=good_headers,
    )
    assert resp.status_code == 200
    assert resp.json() == {"ok": False, "error": "chat not allowed"}

    # Allowed chat succeeds.
    resp = client.post(
        "/webhook",
        json={"message": {"chat": {"id": 12345}, "text": "hi"}},
        headers=good_headers,
    )
    assert resp.status_code == 200
    assert resp.json()["ok"] is True


def test_subagent_rejects_invalid_cwd(client: TestClient) -> None:
    headers = {"X-API-Key": "harness-secret"}
    for bad_cwd in ("/tmp/has\x00nul", "../escape", "/etc"):
        resp = client.post(
            "/subagent",
            json={"chat_id": "c1", "prompt": "do work", "cwd": bad_cwd},
            headers=headers,
        )
        assert resp.status_code == 422, f"expected 422 for cwd={bad_cwd!r}, got {resp.status_code}"


def test_runtime_overrides_preserve_explicit_none_on_reload(tmp_path: Path) -> None:
    import sys

    import yaml

    from diploid_agent.config import NotificationsConfig, TaskConfig
    from diploid_agent.runtime import AgentRuntime

    base = _test_config(tmp_path)
    base.engine.bin = sys.executable
    base.harness.task.acp_model = "base-model"
    base.harness.task.acp_timeout = 120.0
    base.harness.notifications.webhook_url = "https://example.com/base"
    base.harness.telegram.token = "secret-token"

    runtime = AgentRuntime(base)
    runtime.update_task_config(TaskConfig(acp_model=None, acp_timeout=None))
    runtime.update_notifications_config(NotificationsConfig(webhook_url=None))

    overrides_path = tmp_path / "runtime-overrides.yaml"
    data = yaml.safe_load(overrides_path.read_text(encoding="utf-8"))
    assert "acp_model" in data["task"] and data["task"]["acp_model"] is None
    assert "acp_timeout" in data["task"] and data["task"]["acp_timeout"] is None
    assert "webhook_url" in data["notifications"] and data["notifications"]["webhook_url"] is None
    assert "token" not in data["telegram"]

    fresh_cfg = _test_config(tmp_path)
    fresh_cfg.engine.bin = sys.executable
    fresh_cfg.harness.task.acp_model = "base-model"
    fresh_cfg.harness.task.acp_timeout = 120.0
    fresh_cfg.harness.notifications.webhook_url = "https://example.com/base"
    fresh = AgentRuntime(fresh_cfg)
    assert fresh.get_task_config().acp_model is None
    assert fresh.get_task_config().acp_timeout is None
    assert fresh.get_notifications_config().webhook_url is None


def test_update_config_section_rolls_back_on_persistence_failure(tmp_path: Path) -> None:
    import sys

    from diploid_agent.config import ConfigPersistenceError, TaskConfig
    from diploid_agent.runtime import AgentRuntime

    cfg = _test_config(tmp_path)
    cfg.engine.bin = sys.executable
    runtime = AgentRuntime(cfg)
    cm = runtime._config_manager
    original_workers = runtime.get_task_config().workers
    seen_workers: list[int] = []

    def _post() -> None:
        seen_workers.append(runtime.get_task_config().workers)

    cm._save_overrides_fn = lambda: False

    with pytest.raises(ConfigPersistenceError, match="persistence failed"):
        cm._update_config_section(
            runtime.get_task_config(),
            TaskConfig(workers=original_workers + 3),
            success="ok",
            post=_post,
            error="Task config persistence failed",
        )

    assert runtime.get_task_config().workers == original_workers
    assert seen_workers == [original_workers + 3, original_workers]

    # Even if rollback post() raises, ConfigPersistenceError still propagates.
    calls = 0

    def _flaky_post() -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("post rollback boom")

    with pytest.raises(ConfigPersistenceError, match="persistence failed"):
        cm._update_config_section(
            runtime.get_task_config(),
            TaskConfig(workers=original_workers + 5),
            success="ok",
            post=_flaky_post,
            error="Task config persistence failed",
        )

    assert runtime.get_task_config().workers == original_workers
