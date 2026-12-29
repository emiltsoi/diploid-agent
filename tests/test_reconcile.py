"""Post-resume external-turn reconciliation tests."""

from __future__ import annotations

import json
import logging
import threading

from diploid_agent.memory_backends import HindsightMemoryBackend
from diploid_agent.models import SessionRecord
from diploid_agent.turn.reconcile import ExternalTurn, TurnReconcile


def _update(kind: str, text: str) -> dict:
    return {"sessionUpdate": kind, "content": [{"type": "text", "text": text}]}


def test_reconstruct_turns_pairs_chunks() -> None:
    updates = [
        _update("user_message_chunk", "hello "),
        _update("user_message_chunk", "world"),
        _update("agent_thought_chunk", "thinking"),
        _update("agent_message_chunk", "hi "),
        _update("agent_message_chunk", "there"),
        _update("tool_call", "ignored"),
        _update("user_message_chunk", "next"),
        _update("agent_message_chunk", "reply2"),
    ]
    turns = TurnReconcile.reconstruct_turns(updates)
    assert [(t.user, t.assistant) for t in turns] == [
        ("hello world", "hi there"),
        ("next", "reply2"),
    ]


def test_reconstruct_turns_keeps_unanswered_tail() -> None:
    updates = [
        _update("user_message_chunk", "q1"),
        _update("agent_message_chunk", "a1"),
        _update("user_message_chunk", "interrupted"),
    ]
    turns = TurnReconcile.reconstruct_turns(updates)
    assert len(turns) == 2
    assert turns[1] == ExternalTurn(user="interrupted", assistant="")


class _FakeBackend:
    def __init__(self, entries=None):
        self.entries = entries or []
        self.appended = []

    def load_transcript(self):
        return list(self.entries)

    def append_transcript(self, user_message, assistant_reply, *, external=False):
        self.appended.append((user_message, assistant_reply, external))
        self.entries.append({"role": "user", "content": user_message})
        self.entries.append({"role": "assistant", "content": assistant_reply})


class _FakeEngine:
    def __init__(self, updates):
        self._updates = updates

    def drain_session_replay(self, session_id):
        out, self._updates = self._updates, []
        return out


class _FakePlugins:
    def __init__(self):
        self.external = []

    def on_external_turns(self, chat_id, turns):
        self.external.append(turns)


class _FakeRuntime:
    def __init__(self, backend, updates):
        self.engine = _FakeEngine(updates)
        self._backend = backend
        self._plugins = _FakePlugins()
        self.lifecycle_log = None
        self._lock = threading.RLock()

    def call_engine_unlocked(self, fn, *args, **kwargs):
        return fn(*args, **kwargs)

    def _memory_manager(self, chat_id):
        return type("MM", (), {"backend": self._backend})()


class _FakeController:
    def __init__(self, runtime):
        self.runtime = runtime


def _record() -> SessionRecord:
    return SessionRecord(
        chat_id="peer:devin",
        session_number=1,
        session_id="liberating-sulfur",
        model="swe-2-high",
        persona="peer",
        cwd=".",
        created_at=0.0,
        updated_at=0.0,
        turn_number=6,
    )


def test_reconcile_adopts_foreign_turns() -> None:
    backend = _FakeBackend(
        entries=[
            {"role": "user", "content": "t1"},
            {"role": "assistant", "content": "a1"},
        ]
    )
    updates = [
        _update("user_message_chunk", "t1"),
        _update("agent_message_chunk", "a1"),
        _update("user_message_chunk", "desktop says hi"),
        _update("agent_message_chunk", "desktop reply"),
    ]
    runtime = _FakeRuntime(backend, updates)
    recon = TurnReconcile(_FakeController(runtime))

    report = recon.reconcile_after_resume("peer:devin", "liberating-sulfur", _record())

    assert report is not None and report.count == 1
    assert backend.appended == [("desktop says hi", "desktop reply", True)]
    assert runtime._plugins.external == [
        [{"user": "desktop says hi", "assistant": "desktop reply"}]
    ]

    # Second drain with nothing new — idempotent, no double-append.
    report2 = recon.reconcile_after_resume("peer:devin", "liberating-sulfur", _record())
    assert report2 is None
    assert len(backend.appended) == 1


def test_reconcile_count_fallback_when_tail_unmatched() -> None:
    backend = _FakeBackend(
        entries=[
            {"role": "user", "content": "edited-or-truncated"},
            {"role": "assistant", "content": "a1"},
        ]
    )
    updates = [
        _update("user_message_chunk", "t1"),
        _update("agent_message_chunk", "a1"),
        _update("user_message_chunk", "foreign"),
        _update("agent_message_chunk", "freply"),
        _update("user_message_chunk", "foreign2"),
        _update("agent_message_chunk", "freply2"),
    ]
    runtime = _FakeRuntime(backend, updates)
    recon = TurnReconcile(_FakeController(runtime))

    report = recon.reconcile_after_resume("peer:devin", "liberating-sulfur", _record())

    assert report is not None and report.count == 2
    assert report.aligned is False


def test_reconcile_no_replay_returns_none() -> None:
    runtime = _FakeRuntime(_FakeBackend(), [])
    recon = TurnReconcile(_FakeController(runtime))
    assert recon.reconcile_after_resume("peer:devin", "s", _record()) is None


def test_reconcile_hindsight_backend_appends_external_turn(tmp_path, caplog) -> None:
    """Hindsight-backed chats use the same transcript mirror without AttributeError."""
    backend = HindsightMemoryBackend(
        base_url="http://127.0.0.1:1",
        bank="test",
        chat_id="peer:devin",
        sessions_root=tmp_path,
        spool_path=tmp_path / "spool.jsonl",
    )
    backend._transcript_store.append_transcript("t1", "a1")
    updates = [
        _update("user_message_chunk", "t1"),
        _update("agent_message_chunk", "a1"),
        _update("user_message_chunk", "foreign"),
        _update("agent_message_chunk", "freply"),
    ]
    runtime = _FakeRuntime(backend, updates)
    recon = TurnReconcile(_FakeController(runtime))

    with caplog.at_level(logging.ERROR):
        report = recon.reconcile_after_resume("peer:devin", "liberating-sulfur", _record())

    assert report is not None and report.count == 1
    assert "append_transcript" not in caplog.text
    transcript = tmp_path / "peer:devin" / "chat_transcript.jsonl"
    entries = [json.loads(line) for line in transcript.read_text().splitlines()]
    assert entries[-2:] == [
        {"role": "user", "content": "foreign", "external": True},
        {"role": "assistant", "content": "freply", "external": True},
    ]

    spooled = [json.loads(line) for line in (tmp_path / "spool.jsonl").read_text().splitlines()]
    assert len(spooled) == 1
    assert "foreign" in spooled[0]["content"]
    assert "freply" in spooled[0]["content"]
    assert "turn" in spooled[0]["tags"]
    assert "external" in spooled[0]["tags"]
    assert spooled[0]["metadata"]["external"] == "True"


class _FakeLifecycle:
    def __init__(self):
        self.events = []

    def write(self, event, **kw):
        self.events.append((event, kw))


def test_reconcile_logs_unaccounted_prefix() -> None:
    """Duplicate user text ("continue"-style) must not silently drop a foreign
    turn sandwiched before it — the divergence has to surface."""
    backend = _FakeBackend(
        entries=[
            {"role": "user", "content": "continue"},
            {"role": "assistant", "content": "a1"},
        ]
    )
    updates = [
        _update("user_message_chunk", "continue"),
        _update("agent_message_chunk", "a1"),
        _update("user_message_chunk", "foreign turn"),
        _update("agent_message_chunk", "foreign reply"),
        _update("user_message_chunk", "continue"),
        _update("agent_message_chunk", "a2"),
    ]
    runtime = _FakeRuntime(backend, updates)
    runtime.lifecycle_log = _FakeLifecycle()
    recon = TurnReconcile(_FakeController(runtime))

    report = recon.reconcile_after_resume("peer:devin", "liberating-sulfur", _record())

    # Tail-alignment matches the second "continue" — nothing after it is
    # external, but the skipped prefix turn must be logged.
    assert report is not None
    diverged = [e for e in runtime.lifecycle_log.events if e[0] == "reconcile.diverged"]
    assert len(diverged) == 1
    assert diverged[0][1]["detail"]["reason"] == "unaccounted_prefix"
    assert diverged[0][1]["detail"]["skipped_users"] == ["foreign turn"]


def test_reconstruct_turns_handles_non_chunk_kinds_and_guards_content() -> None:
    updates = [
        {
            "sessionUpdate": "user_message",
            "content": [{"type": "text", "text": "hi "}, "bad", {"type": "image", "text": "skip"}],
        },
        {"sessionUpdate": "user_message_chunk", "content": {"type": "text", "text": None}},
        {"sessionUpdate": "user_message_chunk", "content": {"text": "there"}},
        {"sessionUpdate": "agent_message", "content": {"type": "text", "text": "ok "}},
        {"sessionUpdate": "agent_message_chunk", "content": {"text": None}},
        {"sessionUpdate": "agent_message_chunk", "content": [{"type": "text", "text": "done"}]},
    ]
    turns = TurnReconcile.reconstruct_turns(updates)
    assert [(t.user, t.assistant) for t in turns] == [("hi there", "ok done")]


def test_reconcile_matches_diploid_wrapped_and_reply_quoted_prompts() -> None:
    anchor = "You are pilot. Your full identity is in:\n- SOUL.md\nFollow them."
    wrapped_1 = f"{anchor}\n\n## Current memory (MEMORY.md)\n\nfacts\n\nfirst question"
    wrapped_2 = (
        f"{anchor}\n\n[In reply to the assistant's earlier message:]\nprior\n\n"
        "[Your new message:]\nsecond question"
    )
    backend = _FakeBackend(
        entries=[
            {"role": "user", "content": "first question"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "second question"},
            {"role": "assistant", "content": "a2"},
        ]
    )
    updates = [
        _update("user_message_chunk", wrapped_1),
        _update("agent_message_chunk", "a1"),
        _update("user_message_chunk", wrapped_2),
        _update("agent_message_chunk", "a2"),
        _update("user_message_chunk", "gui follow-up"),
        _update("agent_message_chunk", "gui reply"),
    ]
    runtime = _FakeRuntime(backend, updates)
    runtime.lifecycle_log = _FakeLifecycle()
    appended_records: list[SessionRecord] = []
    runtime.append_record = appended_records.append  # type: ignore[attr-defined]
    recon = TurnReconcile(_FakeController(runtime))
    rec = _record()

    report = recon.reconcile_after_resume("peer:devin", "liberating-sulfur", rec)

    assert report is not None
    assert report.aligned is True
    assert [(t.user, t.assistant) for t in report.external_turns] == [
        ("gui follow-up", "gui reply")
    ]
    assert rec.external_turns == 1
    assert appended_records == [rec]
    assert [e for e in runtime.lifecycle_log.events if e[0] == "reconcile.diverged"] == []


def test_reconcile_fallback_skips_diploid_wrapped_prompts() -> None:
    anchor = "You are pilot. Your full identity is in:\n- SOUL.md\nFollow them."
    backend = _FakeBackend(
        entries=[
            {"role": "user", "content": "unmatched-old"},
            {"role": "assistant", "content": "a1"},
        ]
    )
    updates = [
        _update("user_message_chunk", f"{anchor}\n\nturn one"),
        _update("agent_message_chunk", "a1"),
        _update("user_message_chunk", f"{anchor}\n\nturn two"),
        _update("agent_message_chunk", "a2"),
        _update("user_message_chunk", "real external turn"),
        _update("agent_message_chunk", "ext reply"),
    ]
    runtime = _FakeRuntime(backend, updates)
    runtime.lifecycle_log = _FakeLifecycle()
    recon = TurnReconcile(_FakeController(runtime))

    report = recon.reconcile_after_resume("peer:devin", "liberating-sulfur", _record())

    assert report is not None
    assert [(t.user, t.assistant) for t in report.external_turns] == [
        ("real external turn", "ext reply")
    ]
    assert backend.appended == [("real external turn", "ext reply", True)]
    diverged = [e for e in runtime.lifecycle_log.events if e[0] == "reconcile.diverged"]
    assert len(diverged) == 1
    assert diverged[0][1]["detail"]["skipped_diploid"] == 1


def test_reconcile_scopes_known_users_by_session_metadata() -> None:
    backend = _FakeBackend(
        entries=[
            {"role": "user", "content": "old-s1", "session_number": 1},
            {"role": "assistant", "content": "a0", "session_number": 1},
            {"role": "user", "content": "s2-turn", "session_number": 2},
            {"role": "assistant", "content": "a1", "session_number": 2},
        ]
    )
    rec = _record()
    rec.session_number = 2
    rec.session_id = "sess-2"
    known = TurnReconcile._known_users("chat-1", backend, record=rec)
    assert known == ["s2-turn"]
