"""Tests for the runtime daemon HTTP endpoints."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

from diploid_agent.config import (
    Config,
    DiploidConfig,
    HarnessConfig,
    NotificationsConfig,
    PersonaConfig,
    PlanConfig,
    PluginConfig,
    Secrets,
    TaskConfig,
    TimerConfig,
    WakerConfig,
)
from diploid_agent.models import ChatResult, WakeEvent
from diploid_agent.runtime.agent_runtime import AgentRuntime
from diploid_agent.transport.http import create_app


def _fixture_root() -> Path:
    return Path(__file__).parent / "fixtures" / "test-pilot"


def _make_config(tmp_path: Path) -> Config:
    return Config(
        diploid=DiploidConfig(bin="/bin/echo", model="swe-1-7"),
        persona=PersonaConfig(
            name="test-pilot",
            profile_root=_fixture_root(),
        ),
        harness=HarnessConfig(
            sessions_root=tmp_path / "sessions",
            session_store_path=tmp_path / "sessions.jsonl",
            plan=PlanConfig(root=tmp_path / "plans"),
            memory={"backend": "file"},  # type: ignore[arg-type]
            timer=TimerConfig(enabled=True, interval_seconds=0.1),
            plugins=[
                PluginConfig(
                    name="authorship",
                    enabled=True,
                    module="diploid_agent.plugins.authorship",
                    config={"self_wake_enabled": True},
                )
            ],
        ),
        secrets=Secrets(WINDSURF_API_KEY="test-key"),
    )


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


@pytest.fixture
def client(tmp_path: Path):
    runtime = AgentRuntime(_make_config(tmp_path))
    runtime.engine = FakeEngine()
    with TestClient(create_app(_make_config(tmp_path), runtime)) as client:
        yield client


def test_runtime_status_returns_daemon_state(client: TestClient) -> None:
    resp = client.get("/runtime/status")
    assert resp.status_code == 200
    body = resp.json()
    assert body["event_bus_running"] is True
    assert body["timer_running"] is True
    assert body["active_chat_count"] == 0


def test_timer_endpoint_creates_scheduled_wake(client: TestClient, monkeypatch) -> None:
    scheduled_at = time.time() + 3600
    resp = client.post(
        "/timer",
        json={
            "chat_id": "chat-1",
            "reason": "test",
            "scheduled_at": scheduled_at,
            "payload": {"foo": "bar"},
            "silent": True,
            "priority": 2,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "event_id" in data

    # WakeQueue is on the runtime behind the ConversationHarness wrapper.
    runtime = client.app.state.runtime
    event = runtime.wake_queue.get(data["event_id"])
    assert event is not None
    assert event.chat_id == "chat-1"
    assert event.reason == "test"
    assert event.scheduled_at == scheduled_at
    assert event.payload == {"foo": "bar"}
    assert event.silent is True
    assert event.priority == 2


def test_runtime_stop_and_start_are_idempotent(client: TestClient) -> None:
    assert client.post("/runtime/stop").json() == {"ok": True}
    status = client.get("/runtime/status").json()
    assert status["timer_running"] is False

    assert client.post("/runtime/start").json() == {"ok": True}
    status = client.get("/runtime/status").json()
    assert status["event_bus_running"] is True
    assert status["timer_running"] is True


def test_task_config_get_and_update(client: TestClient) -> None:
    # The default config should be returned.
    resp = client.get("/task/config")
    assert resp.status_code == 200
    body = resp.json()
    assert body["workers"] == 4
    assert body["shell_timeout"] == 60.0
    assert body["enabled_types"] == ["shell", "noop", "acp", "subagent"]

    # Update workers and enabled types.
    resp = client.post(
        "/task/config",
        json={
            "workers": 2,
            "shell_timeout": 30.0,
            "enabled_types": ["shell", "noop"],
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["workers"] == 2
    assert body["shell_timeout"] == 30.0
    assert body["enabled_types"] == ["shell", "noop"]

    # The runtime's TaskEngine should see the same object.
    runtime = client.app.state.runtime
    assert runtime.get_task_config().workers == 2
    assert "acp" not in runtime.get_task_config().enabled_types


def test_task_config_persists_and_reloads(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    runtime = AgentRuntime(config)
    runtime.engine = FakeEngine()
    runtime.update_task_config(
        TaskConfig(workers=2, shell_timeout=30.0, enabled_types=["shell", "noop"])
    )

    override_path = tmp_path / "sessions.jsonl"  # session_store_path parent
    # session_store_path is tmp_path/sessions.jsonl, so runtime-overrides.yaml is in tmp_path
    overrides_file = override_path.parent / "runtime-overrides.yaml"
    assert overrides_file.exists()

    # A fresh runtime with the same config should load the persisted task config.
    fresh = AgentRuntime(config)
    fresh.engine = FakeEngine()
    assert fresh.get_task_config().workers == 2
    assert fresh.get_task_config().shell_timeout == 30.0
    assert fresh.get_task_config().enabled_types == ["shell", "noop"]


def test_telegram_token_not_persisted_in_overrides(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    config.harness.telegram.enabled = True
    config.harness.telegram.token = "super-secret-token"
    runtime = AgentRuntime(config)
    runtime.engine = FakeEngine()
    runtime.update_task_config(
        TaskConfig(workers=2, shell_timeout=30.0, enabled_types=["shell", "noop"])
    )

    overrides_file = tmp_path / "runtime-overrides.yaml"
    raw = overrides_file.read_text(encoding="utf-8")
    assert "super-secret-token" not in raw
    assert "token" not in yaml.safe_load(raw)["telegram"]

    # Reload still resolves the token from the base config (secrets/env).
    fresh = AgentRuntime(config)
    fresh.engine = FakeEngine()
    assert fresh.config.harness.telegram.token == "super-secret-token"


def test_task_config_persistence_is_optional(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    fresh = AgentRuntime(config)
    fresh.engine = FakeEngine()
    assert fresh.get_task_config().workers == 4
    assert fresh.get_task_config().enabled_types == ["shell", "noop", "acp", "subagent"]


@pytest.mark.parametrize(
    "content",
    [
        "not yaml : [",  # invalid YAML
        "task: []",  # task is not a dict
        "task:\n  workers: not_a_number",  # invalid field value
    ],
)
def test_task_config_persistence_skips_malformed_overrides(tmp_path: Path, content: str) -> None:
    config = _make_config(tmp_path)
    overrides_file = tmp_path / "runtime-overrides.yaml"
    overrides_file.write_text(content)
    fresh = AgentRuntime(config)
    fresh.engine = FakeEngine()
    assert fresh.get_task_config().workers == 4
    assert fresh.get_task_config().enabled_types == ["shell", "noop", "acp", "subagent"]


def test_task_config_update_rejects_invalid_workers(client: TestClient) -> None:
    resp = client.post(
        "/task/config",
        json={
            "workers": 0,
            "shell_timeout": 30.0,
            "enabled_types": ["shell"],
        },
    )
    assert resp.status_code == 422


def test_task_config_update_rejects_invalid_timeout(client: TestClient) -> None:
    resp = client.post(
        "/task/config",
        json={
            "workers": 2,
            "shell_timeout": -1.0,
            "enabled_types": ["shell"],
        },
    )
    assert resp.status_code == 422


def test_task_config_update_rejects_invalid_types(client: TestClient) -> None:
    resp = client.post(
        "/task/config",
        json={
            "workers": 2,
            "shell_timeout": 30.0,
            "enabled_types": ["shell", "bad"],
        },
    )
    assert resp.status_code == 422


def _make_config_with_outbox(tmp_path: Path) -> Config:
    config = _make_config(tmp_path)
    config.harness.notifications = NotificationsConfig(enabled=True, outbox_delivery=True)
    return config


@pytest.fixture
def outbox_client(tmp_path: Path):
    config = _make_config_with_outbox(tmp_path)
    runtime = AgentRuntime(config)
    runtime.engine = FakeEngine()
    with TestClient(create_app(config, runtime)) as client:
        yield client


def test_outbox_endpoint_long_polls_result(outbox_client: TestClient) -> None:
    runtime = outbox_client.app.state.runtime
    runtime._enqueue_outbox("chat-1", ChatResult(reply="outbox reply", turn_number=1))

    resp = outbox_client.get("/outbox/chat-1", params={"wait": 2.0})
    assert resp.status_code == 200
    data = resp.json()
    assert data["chat_id"] == "chat-1"
    assert data["result"] is not None
    assert data["result"]["reply"] == "outbox reply"


def test_outbox_endpoint_returns_null_when_empty(outbox_client: TestClient) -> None:
    resp = outbox_client.get("/outbox/chat-1", params={"wait": 0.1})
    assert resp.status_code == 200
    data = resp.json()
    assert data["chat_id"] == "chat-1"
    assert data["result"] is None


def test_outbox_endpoint_enqueues_during_long_poll(outbox_client: TestClient) -> None:
    import threading

    runtime = outbox_client.app.state.runtime

    def _enqueue_later() -> None:
        time.sleep(0.1)
        runtime._enqueue_outbox("chat-1", ChatResult(reply="delayed reply", turn_number=2))

    threading.Thread(target=_enqueue_later, daemon=True).start()

    resp = outbox_client.get("/outbox/chat-1", params={"wait": 2.0})
    assert resp.status_code == 200
    data = resp.json()
    assert data["result"]["reply"] == "delayed reply"


def test_outbox_endpoint_serializes_turn_marker(outbox_client: TestClient) -> None:
    """A turn_started marker serializes with kind and a null result."""
    runtime = outbox_client.app.state.runtime
    runtime._outbox.emit_turn_started("chat-1")

    resp = outbox_client.get("/outbox/chat-1", params={"wait": 0.5})
    assert resp.status_code == 200
    data = resp.json()
    assert data["chat_id"] == "chat-1"
    assert data["kind"] == "turn_started"
    assert data["result"] is None


def test_outbox_global_serializes_turn_marker(outbox_client: TestClient) -> None:
    """The global outbox carries the marker's chat_id through."""
    runtime = outbox_client.app.state.runtime
    runtime._outbox.emit_turn_started("chat-1")

    resp = outbox_client.get("/outbox", params={"wait": 0.5})
    assert resp.status_code == 200
    data = resp.json()
    assert data["chat_id"] == "chat-1"
    assert data["kind"] == "turn_started"
    assert data["result"] is None


def test_outbox_result_defaults_kind_to_result(outbox_client: TestClient) -> None:
    """Normal outbox items keep the default kind so pollers can branch."""
    runtime = outbox_client.app.state.runtime
    runtime._enqueue_outbox("chat-1", ChatResult(reply="plain", turn_number=1))

    resp = outbox_client.get("/outbox/chat-1", params={"wait": 0.5})
    data = resp.json()
    assert data["kind"] == "result"
    assert data["result"]["reply"] == "plain"
    assert data["result"]["transient"] is False


def test_outbox_result_serializes_transient(outbox_client: TestClient) -> None:
    """A transient flag survives the wire so pollers never route it to a
    live wake display's finish()."""
    runtime = outbox_client.app.state.runtime
    runtime._enqueue_outbox(
        "chat-1", ChatResult(reply="⏳ Still thinking... (30s)", transient=True)
    )

    resp = outbox_client.get("/outbox/chat-1", params={"wait": 0.5})
    data = resp.json()
    assert data["kind"] == "result"
    assert data["result"]["transient"] is True


def test_agent_runtime_update_task_config_validates_in_place(client: TestClient) -> None:
    runtime = client.app.state.runtime
    cfg = runtime.get_task_config()
    with pytest.raises(ValueError):
        cfg.workers = 0


def test_task_config_validates_enabled_types_at_assignment(client: TestClient) -> None:
    cfg = client.app.state.runtime.get_task_config()
    with pytest.raises(ValueError):
        cfg.enabled_types = ["shell", "bad"]


def test_task_config_partial_update_preserves_other_fields(client: TestClient) -> None:
    client.post(
        "/task/config",
        json={
            "workers": 2,
            "shell_timeout": 30.0,
            "enabled_types": ["shell", "noop"],
            "acp_model": "custom-model",
            "acp_timeout": 120.0,
        },
    )

    resp = client.post("/task/config", json={"workers": 6})
    assert resp.status_code == 200
    body = resp.json()
    assert body["workers"] == 6
    assert body["shell_timeout"] == 30.0
    assert body["enabled_types"] == ["shell", "noop"]
    assert body["acp_model"] == "custom-model"
    assert body["acp_timeout"] == 120.0


def test_task_config_update_rejects_empty_acp_model(client: TestClient) -> None:
    resp = client.post(
        "/task/config",
        json={
            "workers": 2,
            "shell_timeout": 30.0,
            "enabled_types": ["shell"],
            "acp_model": "   ",
        },
    )
    assert resp.status_code == 422


def test_waker_config_get_and_update(client: TestClient) -> None:
    resp = client.get("/waker/config")
    assert resp.status_code == 200
    body = resp.json()
    assert body["enabled"] is False
    assert body["retry_after"] == 30.0

    resp = client.post(
        "/waker/config",
        json={"enabled": True, "retry_after": 60.0},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["enabled"] is True
    assert body["retry_after"] == 60.0

    # Partial update should preserve other waker fields.
    resp = client.post("/waker/config", json={"retry_after": 90.0})
    assert resp.status_code == 200
    body = resp.json()
    assert body["enabled"] is True
    assert body["retry_after"] == 90.0


def test_restart_endpoint_calls_runtime_restart(client: TestClient, monkeypatch) -> None:
    called: list[str] = []

    def fake_restart(chat_id: str) -> ChatResult:
        called.append(chat_id)
        return ChatResult(reply="Restarted")

    monkeypatch.setattr(client.app.state.runtime, "restart", fake_restart)

    resp = client.post("/restart", json={"chat_id": "12345"})
    assert resp.status_code == 200
    assert resp.json()["reply"] == "Restarted"
    assert called == ["12345"]


def test_graceful_restart_endpoint_calls_runtime_graceful_restart(
    client: TestClient, monkeypatch
) -> None:
    called: list[tuple[str, str, str]] = []

    def fake_graceful_restart(chat_id: str, service: str, reason: str = "") -> ChatResult:
        called.append((chat_id, service, reason))
        return ChatResult(reply=f"Restarting {service}")

    monkeypatch.setattr(client.app.state.runtime, "graceful_service_restart", fake_graceful_restart)

    resp = client.post(
        "/graceful-restart",
        json={"chat_id": "12345", "service": "agent.service", "reason": "telegram"},
    )
    assert resp.status_code == 200
    assert resp.json()["reply"] == "Restarting agent.service"
    assert called == [("12345", "agent.service", "telegram")]


def test_graceful_restart_endpoint_passes_continuation_decision(
    client: TestClient, monkeypatch
) -> None:
    called: list[dict[str, object]] = []

    def fake_graceful_restart(
        chat_id: str,
        service: str,
        reason: str = "",
        *,
        continuation: dict | None = None,
    ) -> ChatResult:
        called.append(
            {
                "chat_id": chat_id,
                "service": service,
                "reason": reason,
                "continuation": continuation,
            }
        )
        return ChatResult(reply=f"Restarting {service}")

    monkeypatch.setattr(client.app.state.runtime, "graceful_service_restart", fake_graceful_restart)

    continuation_intent = {"probes": ["service_active", "health_endpoint"]}
    resp = client.post(
        "/graceful-restart",
        json={
            "chat_id": "12345",
            "service": "agent.service",
            "reason": "operator",
            "intent": continuation_intent,
        },
    )
    assert resp.status_code == 200
    assert called == [
        {
            "chat_id": "12345",
            "service": "agent.service",
            "reason": "operator",
            "continuation": {"intent": continuation_intent},
        }
    ]

    called.clear()
    resp = client.post(
        "/graceful-restart",
        json={"chat_id": "12345", "reason": "operator", "no_continuation": True},
    )
    assert resp.status_code == 200
    assert called[0]["continuation"] == {"no_continuation": True}


def test_waker_config_persists_and_reloads(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    runtime = AgentRuntime(config)
    runtime.engine = FakeEngine()
    runtime.update_waker_config(WakerConfig(enabled=True, retry_after=45.0))

    fresh = AgentRuntime(config)
    fresh.engine = FakeEngine()
    assert fresh.get_waker_config().enabled is True
    assert fresh.get_waker_config().retry_after == 45.0


def test_timer_config_get_and_update(client: TestClient) -> None:
    resp = client.get("/timer/config")
    assert resp.status_code == 200
    body = resp.json()
    assert body["enabled"] is True
    assert body["interval_seconds"] == 0.1

    resp = client.post(
        "/timer/config",
        json={"enabled": False, "interval_seconds": 10.0},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["enabled"] is False
    assert body["interval_seconds"] == 10.0

    # Partial update should preserve other timer fields.
    resp = client.post("/timer/config", json={"interval_seconds": 15.0})
    assert resp.status_code == 200
    body = resp.json()
    assert body["enabled"] is False
    assert body["interval_seconds"] == 15.0


def test_timer_config_persists_and_reloads(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    runtime = AgentRuntime(config)
    runtime.engine = FakeEngine()
    runtime.update_timer_config(TimerConfig(enabled=False, interval_seconds=7.0))

    fresh = AgentRuntime(config)
    fresh.engine = FakeEngine()
    assert fresh.get_timer_config().enabled is False
    assert fresh.get_timer_config().interval_seconds == 7.0


def test_notifications_config_get_and_update(client: TestClient) -> None:
    resp = client.get("/notifications/config")
    assert resp.status_code == 200
    body = resp.json()
    assert body["enabled"] is True
    assert body["webhook_url"] is None

    resp = client.post(
        "/notifications/config",
        json={"enabled": False, "webhook_url": "https://example.com/hook"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["enabled"] is False
    assert body["webhook_url"] == "https://example.com/hook"

    # Partial update should preserve other notifications fields.
    resp = client.post("/notifications/config", json={"enabled": True})
    assert resp.status_code == 200
    body = resp.json()
    assert body["enabled"] is True
    assert body["webhook_url"] == "https://example.com/hook"


def test_notifications_config_persists_and_reloads(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    runtime = AgentRuntime(config)
    runtime.engine = FakeEngine()
    old_notifier = runtime.notifier
    runtime.update_notifications_config(
        NotificationsConfig(enabled=False, webhook_url="https://example.com/hook")
    )

    assert runtime.notifier is not old_notifier
    fresh = AgentRuntime(config)
    fresh.engine = FakeEngine()
    assert fresh.get_notifications_config().enabled is False
    assert fresh.get_notifications_config().webhook_url == "https://example.com/hook"


def test_notifications_webhook_url_normalizes_empty_string(client: TestClient) -> None:
    resp = client.post(
        "/notifications/config",
        json={"webhook_url": ""},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["webhook_url"] is None


def test_task_config_update_returns_503_on_persistence_failure(
    client: TestClient, monkeypatch
) -> None:
    def _bad_save() -> bool:
        return False

    client.app.state.runtime._save_runtime_overrides = _bad_save

    resp = client.post(
        "/task/config",
        json={"workers": 2},
    )
    assert resp.status_code == 503
    assert "persistence failed" in resp.json()["detail"]


def test_task_config_update_rejects_zero_acp_timeout(client: TestClient) -> None:
    resp = client.post(
        "/task/config",
        json={
            "workers": 2,
            "shell_timeout": 30.0,
            "enabled_types": ["shell"],
            "acp_timeout": 0,
        },
    )
    assert resp.status_code == 422


def test_subagents_endpoint_returns_status(client: TestClient, monkeypatch) -> None:
    def fake_subagent_status(chat_id: str) -> dict[str, Any]:
        return {
            "chat_id": chat_id,
            "subagents": [
                {
                    "dispatch_id": "dispatch-1",
                    "status": "running",
                    "summary": "Working on it",
                    "started_at": 0.0,
                    "finished_at": None,
                }
            ],
        }

    monkeypatch.setattr(client.app.state.runtime, "subagent_status", fake_subagent_status)

    resp = client.get("/subagents/chat-1")
    assert resp.status_code == 200
    body = resp.json()
    assert body["chat_id"] == "chat-1"
    assert len(body["subagents"]) == 1
    assert body["subagents"][0]["dispatch_id"] == "dispatch-1"
    assert body["subagents"][0]["status"] == "running"


def _make_budgeted_config(tmp_path: Path, **timer_kwargs: Any) -> Config:
    cfg = _make_config(tmp_path)
    for key, value in timer_kwargs.items():
        setattr(cfg.harness.timer, key, value)
    return cfg


def _budgeted_client(tmp_path: Path, **timer_kwargs: Any):
    config = _make_budgeted_config(tmp_path, **timer_kwargs)
    runtime = AgentRuntime(config)
    runtime.engine = FakeEngine()
    return TestClient(create_app(config, runtime)), runtime


def test_timer_self_wake_min_interval(client: TestClient) -> None:
    body = {
        "chat_id": "chat-1",
        "reason": "self_wake",
        "scheduled_at": time.time() + 3600,
    }
    assert client.post("/timer", json=body).status_code == 200
    resp = client.post("/timer", json=body)
    assert resp.status_code == 429
    assert "rate limit" in resp.json()["detail"]


def test_timer_self_wake_max_pending(tmp_path: Path) -> None:
    client, _ = _budgeted_client(
        tmp_path,
        self_wake_min_interval_seconds=0.0,
        self_wake_max_pending=2,
    )
    body = {
        "chat_id": "chat-1",
        "reason": "self_wake",
        "scheduled_at": time.time() + 3600,
    }
    assert client.post("/timer", json=body).status_code == 200
    assert client.post("/timer", json=body).status_code == 200
    resp = client.post("/timer", json=body)
    assert resp.status_code == 429
    assert "budget" in resp.json()["detail"]


def test_timer_self_wake_horizon(tmp_path: Path) -> None:
    client, _ = _budgeted_client(tmp_path, self_wake_max_delay_seconds=3600.0)
    resp = client.post(
        "/timer",
        json={
            "chat_id": "chat-1",
            "reason": "self_wake",
            "scheduled_at": time.time() + 7200,
        },
    )
    assert resp.status_code == 422
    assert "too far out" in resp.json()["detail"]


def test_timer_cron_wakes_share_self_wake_budget(tmp_path: Path) -> None:
    """A pending cron turn-delivery occupies the same pool a self-wake arm
    draws on — one accounting number in both directions."""
    client, runtime = _budgeted_client(
        tmp_path,
        self_wake_min_interval_seconds=0.0,
        self_wake_max_pending=1,
    )
    runtime.wake_queue.enqueue(
        WakeEvent(
            id="",
            chat_id="chat-1",
            reason="cron:tidy",
            priority=1,
            scheduled_at=time.time(),
            payload={},
            created_at=time.time(),
            ready=True,
        )
    )
    resp = client.post(
        "/timer",
        json={
            "chat_id": "chat-1",
            "reason": "self_wake",
            "scheduled_at": time.time() + 3600,
        },
    )
    assert resp.status_code == 429
    assert "budget" in resp.json()["detail"]


def test_timer_non_self_wake_reasons_are_not_gated(client: TestClient) -> None:
    body = {
        "chat_id": "chat-1",
        "reason": "plan_task_update",
        "scheduled_at": time.time() + 3600,
    }
    for _ in range(4):
        assert client.post("/timer", json=body).status_code == 200


def test_timer_pending_lists_and_filters(client: TestClient) -> None:
    runtime = client.app.state.runtime
    for reason in ("self_wake", "other"):
        client.post(
            "/timer",
            json={
                "chat_id": "chat-1",
                "reason": reason,
                "scheduled_at": time.time() + 3600,
                "payload": {"user_message": "secret prompt"},
            },
        )

    resp = client.get("/timer/pending", params={"chat_id": "chat-1"})
    assert resp.status_code == 200
    events = resp.json()["events"]
    assert {e["reason"] for e in events} == {"self_wake", "other"}
    assert all("payload" not in e for e in events)

    resp = client.get("/timer/pending", params={"chat_id": "chat-1", "reason": "self_wake"})
    events = resp.json()["events"]
    assert len(events) == 1
    assert events[0]["reason"] == "self_wake"
    # Other chats see nothing.
    resp = client.get("/timer/pending", params={"chat_id": "chat-2"})
    assert resp.json()["events"] == []
    assert runtime.wake_queue.pending_count() == 2


def test_timer_cancel(client: TestClient) -> None:
    resp = client.post(
        "/timer",
        json={
            "chat_id": "chat-1",
            "reason": "self_wake",
            "scheduled_at": time.time() + 3600,
        },
    )
    event_id = resp.json()["event_id"]

    # Wrong chat cannot retract it.
    resp = client.post("/timer/cancel", json={"chat_id": "chat-2", "event_id": event_id})
    assert resp.status_code == 404

    resp = client.post("/timer/cancel", json={"chat_id": "chat-1", "event_id": event_id})
    assert resp.status_code == 200
    assert resp.json()["ok"] is True

    resp = client.post("/timer/cancel", json={"chat_id": "chat-1", "event_id": event_id})
    assert resp.status_code == 404


def test_timer_self_wake_requires_authorship_toggle(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    config.harness.plugins[0].config["self_wake_enabled"] = False
    runtime = AgentRuntime(config)
    runtime.engine = FakeEngine()
    client = TestClient(create_app(config, runtime))

    resp = client.post(
        "/timer",
        json={
            "chat_id": "chat-1",
            "reason": "self_wake",
            "scheduled_at": time.time() + 3600,
        },
    )
    assert resp.status_code == 403
    assert "authorship" in resp.json()["detail"]


def test_timer_self_door_applies_budget_to_any_reason(tmp_path: Path) -> None:
    """The agent door enforces budgets regardless of the reason string —
    a non-self_wake label cannot slip past the bounds."""
    client, _ = _budgeted_client(tmp_path, self_wake_min_interval_seconds=60.0)
    body = {
        "chat_id": "chat-1",
        "reason": "reminder",
        "scheduled_at": time.time() + 3600,
    }
    assert client.post("/timer/self", json=body).status_code == 200
    resp = client.post("/timer/self", json=body)
    assert resp.status_code == 429
    assert "rate limit" in resp.json()["detail"]


def test_timer_self_door_normalizes_reason(tmp_path: Path) -> None:
    """Agent-door wakes get a budget prefix so they count toward the same
    budgets they were checked against."""
    client, runtime = _budgeted_client(tmp_path, self_wake_min_interval_seconds=0.0)
    resp = client.post(
        "/timer/self",
        json={
            "chat_id": "chat-1",
            "reason": "reminder",
            "scheduled_at": time.time() + 3600,
        },
    )
    assert resp.status_code == 200
    pending = runtime.wake_queue.pending(chat_id="chat-1")
    assert pending[0].reason == "self_wake:reminder"


def test_timer_self_door_requires_toggle(tmp_path: Path) -> None:
    """The agent door enforces the authorship toggle unconditionally."""
    config = _make_config(tmp_path)
    config.harness.plugins[0].config["self_wake_enabled"] = False
    runtime = AgentRuntime(config)
    runtime.engine = FakeEngine()
    client = TestClient(create_app(config, runtime))
    resp = client.post(
        "/timer/self",
        json={
            "chat_id": "chat-1",
            "reason": "anything",
            "scheduled_at": time.time() + 3600,
        },
    )
    assert resp.status_code == 403


def test_recall_kind_filters_to_class(client: TestClient) -> None:
    client.post(
        "/retain",
        json={
            "chat_id": "chat-1",
            "content": "decided on Postgres for storage",
            "tags": ["decision"],
        },
    )
    client.post(
        "/retain",
        json={
            "chat_id": "chat-1",
            "content": "prefer tea over coffee",
            "tags": ["preference"],
        },
    )
    resp = client.post(
        "/recall",
        json={"chat_id": "chat-1", "query": "Postgres", "kind": "decision"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert "Postgres" in body["reply"]
    assert "tea" not in body["reply"]


def test_recall_unknown_kind_is_rejected_loudly(client: TestClient) -> None:
    resp = client.post(
        "/recall",
        json={"chat_id": "chat-1", "query": "anything", "kind": "decison"},
    )
    assert resp.status_code == 200
    reply = resp.json()["reply"]
    assert "Unknown memory kind 'decison'" in reply
    assert "decision" in reply


def test_access_log_noise_filter() -> None:
    import logging

    from diploid_agent.transport.http.app import _AccessLogNoiseFilter

    flt = _AccessLogNoiseFilter()

    def make_record(method: str, path: str, status_code: int) -> logging.LogRecord:
        return logging.LogRecord(
            name="uvicorn.access",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg='%s - "%s %s HTTP/%s" %d',
            args=("127.0.0.1:1234", method, path, "1.1", status_code),
            exc_info=None,
        )

    assert flt.filter(make_record("GET", "/outbox?wait=25", 200)) is False
    assert flt.filter(make_record("GET", "/outbox/chat-1?wait=25", 200)) is False
    assert flt.filter(make_record("GET", "/turn/chat-1?wait=25", 200)) is False
    assert flt.filter(make_record("GET", "/events/chat-1?since=0", 200)) is False
    assert flt.filter(make_record("GET", "/health", 200)) is False

    # Errors and mutations remain visible.
    assert flt.filter(make_record("GET", "/health", 500)) is True
    assert flt.filter(make_record("GET", "/turn/chat-1", 403)) is True
    assert flt.filter(make_record("POST", "/chat", 200)) is True


class _StubAppRuntime:
    def start(self) -> None:
        pass

    def shutdown(self) -> None:
        pass

    def list_models(self) -> list[str]:
        return ["m1"]


def test_openapi_docs_disabled_by_default(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    with TestClient(create_app(config, _StubAppRuntime())) as test_client:  # type: ignore[arg-type]
        assert test_client.get("/docs").status_code == 404
        assert test_client.get("/redoc").status_code == 404
        assert test_client.get("/openapi.json").status_code == 404


def test_ui_security_headers(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    with TestClient(create_app(config, _StubAppRuntime())) as test_client:  # type: ignore[arg-type]
        resp = test_client.get("/ui")
        assert resp.status_code == 200
        assert resp.headers.get("X-Content-Type-Options") == "nosniff"
        assert resp.headers.get("X-Frame-Options") == "DENY"


def test_empty_api_key_treated_as_unset(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    config.secrets = Secrets(WINDSURF_API_KEY="test-key", HARNESS_API_KEY="")
    with TestClient(create_app(config, _StubAppRuntime())) as test_client:  # type: ignore[arg-type]
        assert test_client.get("/models").status_code == 200
        assert test_client.get("/models", headers={"X-API-Key": ""}).status_code == 200


def test_non_loopback_without_api_key_warns(tmp_path: Path, caplog) -> None:
    config = _make_config(tmp_path)
    config.harness.listen_host = "0.0.0.0"
    config.secrets = Secrets(WINDSURF_API_KEY="test-key", HARNESS_API_KEY=None)
    with caplog.at_level("WARNING"):
        create_app(config, _StubAppRuntime())  # type: ignore[arg-type]
    assert "non-loopback" in caplog.text
    assert "HARNESS_API_KEY" in caplog.text


def test_all_http_routes_require_api_key_or_explicit_open_allowlist(tmp_path: Path) -> None:
    from fastapi.routing import APIRoute

    open_routes = frozenset(
        {
            ("GET", "/health"),
            ("GET", "/ui"),
            ("POST", "/ingress/{protocol}"),
            ("POST", "/mesh/receive"),
            ("POST", "/mesh/receipt"),
            ("POST", "/plugins/openclaw-mesh/webhook"),
        }
    )
    # Broker routes intentionally reject the generic harness key and enforce
    # exact per-(server, chat, scope) ephemeral bearer credentials internally.
    broker_routes = frozenset(
        {
            ("POST", "/broker/memory/recall"),
            ("POST", "/broker/memory/retain"),
            ("POST", "/broker/memory/promote"),
            ("GET", "/broker/memory/status/{chat_id}"),
            ("GET", "/broker/mesh/turn-state/{chat_id}"),
            ("POST", "/broker/mesh/notify/{chat_id}"),
        }
    )

    def _dep_names(dependant: Any) -> set[str]:
        names: set[str] = set()
        for dep in getattr(dependant, "dependencies", ()):
            call_name = getattr(dep.call, "__name__", None)
            if call_name:
                names.add(call_name)
            names.update(_dep_names(dep))
        return names

    config = _make_config(tmp_path)
    config.secrets = Secrets(WINDSURF_API_KEY="test-key", HARNESS_API_KEY="test-api-key")
    app = create_app(config, _StubAppRuntime())  # type: ignore[arg-type]

    unprotected: set[tuple[str, str]] = set()
    seen_open: set[tuple[str, str]] = set()
    seen_broker: set[tuple[str, str]] = set()
    for route in app.routes:
        if not isinstance(route, APIRoute):
            continue
        has_api_key = "_require_api_key" in _dep_names(route.dependant)
        for method in sorted(route.methods - {"HEAD", "OPTIONS"}):
            key = (method, route.path)
            if key in open_routes:
                seen_open.add(key)
            elif key in broker_routes:
                seen_broker.add(key)
                if has_api_key:
                    unprotected.add(key)
            elif not has_api_key:
                unprotected.add(key)

    assert not unprotected, f"HTTP routes missing _require_api_key: {sorted(unprotected)}"
    assert seen_broker == broker_routes
    assert seen_open == open_routes, (
        f"OPEN_ROUTES allowlist drift: missing={sorted(open_routes - seen_open)}"
    )

    with TestClient(app) as test_client:
        assert test_client.get("/models").status_code == 403
        assert test_client.get("/models", headers={"X-API-Key": "wrong"}).status_code == 403
        assert test_client.get("/models", headers={"X-API-Key": "test-api-key"}).status_code == 200


def test_non_ascii_api_key_returns_403(tmp_path: Path) -> None:
    import sys

    config = _make_config(tmp_path)
    config.engine.bin = sys.executable
    config.secrets = Secrets(WINDSURF_API_KEY="test-key", HARNESS_API_KEY="test-api-key")
    with TestClient(create_app(config, _StubAppRuntime())) as test_client:  # type: ignore[arg-type]
        resp = test_client.get("/models", headers=[(b"x-api-key", b"caf\xe9")])
        assert resp.status_code == 403


def test_http_transport_main_port_override(tmp_path: Path, monkeypatch) -> None:
    import sys

    from diploid_agent.transport.http import app as http_app

    cfg = _make_config(tmp_path)
    cfg.harness.listen_port = 4003
    captured: dict[str, Any] = {}

    monkeypatch.setattr(http_app.Config, "load", classmethod(lambda cls, _p: cfg))

    class _FakeTransport:
        def __init__(self, config: Config) -> None:
            captured["port"] = config.harness.listen_port

        def start(self) -> None:
            captured["started"] = True

    monkeypatch.setattr(http_app, "HttpTransport", _FakeTransport)
    monkeypatch.setattr(
        sys, "argv", ["telegram_ingress", "--config", str(tmp_path / "h.yaml"), "--port", "4999"]
    )
    assert http_app.main() == 0
    assert captured == {"port": 4999, "started": True}
