"""Tests for WakeQueue integration in dispatch and continue_turn."""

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


class FakeEngine:
    def prompt(self, *a, **k):
        from diploid_agent.engine import TurnResult

        return TurnResult(reply="done", session_id="s1")

    def list_models(self):
        return ["m1"]

    def restart(self):
        pass

    def is_stale_session_error(self, exc):
        return False

    def close(self):
        pass


def test_dispatch_creates_pending_wake_event(tmp_path: Path) -> None:
    runtime = AgentRuntime(_make_config(tmp_path))
    runtime.engine = FakeEngine()
    runtime.new_session("chat-1")
    result = runtime.dispatch("chat-1", context="do work")
    dispatch_id = result.dispatch_id
    assert dispatch_id
    event = next(iter(runtime.wake_queue.pending(chat_id="chat-1")))
    assert event.payload["dispatch_id"] == dispatch_id
    assert event.ready is False

    # Complete the dispatch
    runtime.continue_turn(dispatch_id, "work done")
    assert runtime.wake_queue.get(event.id) is None


def _make_portable_config(tmp_path: Path) -> Config:
    import sys

    return Config(
        diploid=DiploidConfig(bin=sys.executable, model="swe-1-7"),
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


class _PortableFakeEngine(FakeEngine):
    def is_transport_error(self, exc):
        return False

    def is_acp_error(self, exc):
        return False

    def is_fatal_acp_error(self, exc):
        return False

    def session_alive(self, session_id):
        return False


def test_continue_turn_checks_busy_before_mutating_dispatch(tmp_path: Path, monkeypatch) -> None:
    from diploid_agent.models import ActiveTurn

    runtime = AgentRuntime(_make_portable_config(tmp_path))
    runtime.engine = _PortableFakeEngine()
    try:
        runtime.new_session("chat-busy")
        dispatch_id = runtime.dispatch("chat-busy", context="work").dispatch_id
        assert dispatch_id is not None
        dispatch = runtime.dispatch_store.get(dispatch_id)
        assert dispatch is not None

        hook_calls: list[str] = []
        persisted: list[str] = []
        monkeypatch.setattr(
            runtime._plugins,
            "before_dispatch_continue",
            lambda cid, ctx: hook_calls.append(cid) or ctx,
        )
        monkeypatch.setattr(
            runtime,
            "_persist_subagent_result",
            lambda d, res: persisted.append(res),
        )

        # Simulate active turn gate.
        runtime._active_turns["chat-busy"] = ActiveTurn("chat-busy", "s1", "hi", 0.0)
        res = runtime.continue_turn(dispatch_id, "new result")
        assert "already in progress" in res.reply
        assert dispatch.result is None
        assert hook_calls == []
        assert persisted == []
        runtime._active_turns.pop("chat-busy", None)

        # Simulate draining gate.
        runtime._restart_draining.set()
        res_drain = runtime.continue_turn(dispatch_id, "new result")
        assert "draining" in res_drain.reply
        assert dispatch.result is None
        assert hook_calls == []
        assert persisted == []
    finally:
        runtime.shutdown()


def test_continue_turn_cleans_active_turn_on_append_failure_and_keeps_result_on_error(
    tmp_path: Path, monkeypatch
) -> None:
    import pytest

    from diploid_agent.acp_client import AcpModelError

    runtime = AgentRuntime(_make_portable_config(tmp_path))
    engine = _PortableFakeEngine()
    runtime.engine = engine
    try:
        runtime.new_session("chat-clean")
        dispatch_id = runtime.dispatch("chat-clean", context="work").dispatch_id
        assert dispatch_id is not None
        dispatch = runtime.dispatch_store.get(dispatch_id)
        assert dispatch is not None

        # append_record failure must still clean up _active_turns.
        orig_append = runtime.append_record
        monkeypatch.setattr(
            runtime,
            "append_record",
            lambda rec: (_ for _ in ()).throw(OSError("disk full")),
        )
        with pytest.raises(OSError, match="disk full"):
            runtime.continue_turn(dispatch_id, "result-1")
        assert "chat-clean" not in runtime._active_turns
        assert dispatch.result is None

        # Early ACP error must not leave dispatch.result mutated.
        monkeypatch.setattr(runtime, "append_record", orig_append)
        monkeypatch.setattr(engine, "is_acp_error", lambda exc: True)
        monkeypatch.setattr(
            engine,
            "prompt",
            lambda *a, **k: (_ for _ in ()).throw(
                AcpModelError("session/prompt", {"code": -32002, "message": "bad model"})
            ),
        )
        res = runtime.continue_turn(dispatch_id, "result-2")
        assert "Could not continue" in res.reply
        assert dispatch.result is None
        assert "chat-clean" not in runtime._active_turns
    finally:
        runtime.shutdown()
