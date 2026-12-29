"""Tests for the POST /wake HTTP endpoint."""

from pathlib import Path

from fastapi.testclient import TestClient

from diploid_agent.config import Config, DiploidConfig, HarnessConfig, PersonaConfig, Secrets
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
            memory={"backend": "file"},  # type: ignore[arg-type]
        ),
        secrets=Secrets(WINDSURF_API_KEY="test-key"),
    )


class FakeEngine:
    def prompt(self, *a, **k):
        from diploid_agent.engine import TurnResult

        return TurnResult(reply="woken", session_id="s1")

    def list_models(self):
        return ["m1"]

    def restart(self):
        pass

    def is_stale_session_error(self, exc):
        return False

    def close(self):
        pass


def test_post_wake(tmp_path: Path, monkeypatch) -> None:
    runtime = AgentRuntime(_make_config(tmp_path))
    runtime.engine = FakeEngine()
    app = create_app(_make_config(tmp_path), runtime)
    client = TestClient(app)

    from diploid_agent.models import WakeEvent

    e = runtime.wake_queue.enqueue(
        WakeEvent(
            id="w1",
            chat_id="chat-1",
            reason="timer",
            priority=1,
            scheduled_at=0.0,
            created_at=0.0,
            silent=False,
            ready=True,
        )
    )

    resp = client.post("/wake", json={"chat_id": "chat-1", "reason": "timer", "event_id": e.id})
    assert resp.status_code == 200
    assert resp.json()["reply"] == "woken"
    assert runtime.wake_queue.get(e.id) is None


def test_post_wake_silent_does_not_notify(tmp_path: Path, monkeypatch) -> None:
    runtime = AgentRuntime(_make_config(tmp_path))
    runtime.engine = FakeEngine()
    sent = []
    monkeypatch.setattr(runtime.notifier, "send", lambda *a, **k: sent.append(a))
    app = create_app(_make_config(tmp_path), runtime)
    client = TestClient(app)

    from diploid_agent.models import WakeEvent

    e = runtime.wake_queue.enqueue(
        WakeEvent(
            id="w2",
            chat_id="chat-1",
            reason="timer",
            priority=1,
            scheduled_at=0.0,
            created_at=0.0,
            silent=True,
            ready=True,
        )
    )

    resp = client.post(
        "/wake", json={"chat_id": "chat-1", "reason": "timer", "event_id": e.id, "silent": True}
    )
    assert resp.status_code == 200
    assert not sent
    assert runtime.wake_queue.get(e.id) is None


def test_get_wake_quarantine(tmp_path: Path, monkeypatch) -> None:
    runtime = AgentRuntime(_make_config(tmp_path))
    runtime.engine = FakeEngine()
    app = create_app(_make_config(tmp_path), runtime)
    client = TestClient(app)

    resp = client.get("/wake/quarantine")
    assert resp.status_code == 200
    assert resp.json() == {"quarantined": []}

    from diploid_agent.models import WakeEvent

    e = runtime.wake_queue.enqueue(
        WakeEvent(
            id="wq1",
            chat_id="chat-1",
            reason="timer",
            priority=1,
            scheduled_at=0.0,
            created_at=0.0,
            ready=True,
        )
    )
    runtime.wake_queue.fail(e.id, retry_after=30.0, max_retries=0, last_error="poison")

    resp = client.get("/wake/quarantine")
    assert resp.status_code == 200
    rows = resp.json()["quarantined"]
    assert len(rows) == 1
    assert rows[0]["id"] == "wq1"
    assert rows[0]["last_error"] == "poison"
    assert runtime.wake_queue.get(e.id) is None


def test_post_wake_draining_and_retry_replies_return_503_and_keep_event(
    tmp_path: Path, monkeypatch
) -> None:
    from diploid_agent.models import ChatResult, WakeEvent
    from diploid_agent.runtime.lifecycle import _WAKE_RETRY_REPLIES

    runtime = AgentRuntime(_make_config(tmp_path))
    runtime.engine = FakeEngine()
    app = create_app(_make_config(tmp_path), runtime)
    client = TestClient(app)

    draining_reply = (
        "The service is draining for a restart; please send your message again in a moment."
    )
    for idx, reply in enumerate([draining_reply, *sorted(_WAKE_RETRY_REPLIES)]):
        event = runtime.wake_queue.enqueue(
            WakeEvent(
                id=f"wr-{idx}",
                chat_id="chat-1",
                reason="timer",
                priority=1,
                scheduled_at=0.0,
                created_at=0.0,
                ready=True,
            )
        )
        monkeypatch.setattr(runtime, "wake", lambda *a, _r=reply, **k: ChatResult(reply=_r))
        resp = client.post(
            "/wake", json={"chat_id": "chat-1", "reason": "timer", "event_id": event.id}
        )
        assert resp.status_code == 503
        assert runtime.wake_queue.get(event.id) is not None
