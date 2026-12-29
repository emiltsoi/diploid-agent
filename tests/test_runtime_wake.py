"""Tests for AgentRuntime wake queue and wake() integration."""

from pathlib import Path

from diploid_agent.config import Config, DiploidConfig, HarnessConfig, PersonaConfig, Secrets
from diploid_agent.runtime.agent_runtime import AgentRuntime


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


def test_agent_runtime_has_wake_queue_and_instance_manager(tmp_path: Path) -> None:
    runtime = AgentRuntime(_make_config(tmp_path))
    assert runtime.wake_queue is not None
    assert runtime.instance_manager is not None


def test_record_mesh_message_persists_without_turn(tmp_path: Path) -> None:
    runtime = AgentRuntime(_make_config(tmp_path))
    runtime.record_mesh_message(
        "mesh:hermes",
        "[hermes] delivery status",
        {"sender": "hermes", "reply": "no", "message_id": "m-1"},
    )
    assert "mesh:hermes" not in runtime._active_turns
    mm = runtime._memory_manager("mesh:hermes")
    transcript = mm._load_transcript()
    assert any("[hermes] delivery status" in e.get("content", "") for e in transcript)


def test_wake_silent_does_not_notify(tmp_path: Path, monkeypatch) -> None:
    runtime = AgentRuntime(_make_config(tmp_path))
    sent = []
    monkeypatch.setattr(runtime.notifier, "send", lambda *a, **k: sent.append(a))

    from diploid_agent.models import WakeEvent

    e = runtime.wake_queue.enqueue(
        WakeEvent(
            id="w1",
            chat_id="chat-1",
            reason="timer",
            priority=1,
            scheduled_at=0.0,
            created_at=0.0,
            silent=True,
            ready=True,
        )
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

    runtime.engine = FakeEngine()
    result = runtime.wake("chat-1", event_id=e.id)
    assert result.reply
    assert not sent


def test_record_mesh_message_runs_under_actions_lock() -> None:
    """The only RuntimeActions mutator must not skip the runtime lock."""
    from diploid_agent.runtime.actions import RuntimeActions

    assert hasattr(RuntimeActions.record_mesh_message, "__wrapped__")


def test_recall_enforces_chat_scope_and_releases_lock(tmp_path: Path) -> None:
    runtime = AgentRuntime(_make_config(tmp_path))
    seen: dict = {}

    class _FakeBackend:
        def recall(self, query, *, tags=None, kind=None, max_tokens=None):
            seen["query"] = query
            seen["tags"] = tags
            seen["lock_held"] = runtime._lock._is_owned()
            return "scoped memory"

    mm = runtime._memory_manager("chat-a")
    mm.backend = _FakeBackend()  # type: ignore[assignment]

    res = runtime.recall(
        "chat-a",
        "secret?",
        tags=["topic:work", "chat:chat-b", " CHAT:chat-c ", "topic:work"],
    )
    assert res.reply == "scoped memory"
    assert seen["tags"] == ["topic:work", "chat:chat-a"]
    assert seen["lock_held"] is False


def test_retain_runs_memory_write_outside_lock(tmp_path: Path) -> None:
    runtime = AgentRuntime(_make_config(tmp_path))
    seen: dict = {}

    mm = runtime._memory_manager("chat-a")

    def fake_retain(content, *, tags=None, context=None):
        seen["content"] = content
        seen["lock_held"] = runtime._lock._is_owned()

    mm.retain = fake_retain  # type: ignore[method-assign]
    res = runtime.retain("chat-a", "hello")
    assert res.reply == "Retained."
    assert seen["content"] == "hello"
    assert seen["lock_held"] is False
