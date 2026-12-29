"""Tests for the Milestone 5 dataclasses."""

from dataclasses import fields

from diploid_agent.models import ActiveTurn, PartialTurn, WakeEvent
from diploid_agent.plugins.contexts import IdleContext


def test_wake_event_defaults() -> None:
    e = WakeEvent(
        id="wake-1",
        chat_id="chat-1",
        reason="dispatch",
        priority=1,
        scheduled_at=0.0,
        created_at=0.0,
    )
    assert e.silent is True
    assert e.ready is False
    assert e.attempts == 0
    assert e.leased_until is None


def test_wake_event_roundtrip() -> None:
    e = WakeEvent(
        id="wake-1",
        chat_id="chat-1",
        reason="dispatch",
        priority=1,
        scheduled_at=0.0,
        created_at=0.0,
        leased_until=123.0,
    )
    restored = WakeEvent.from_dict(e.to_dict())
    assert restored == e


def test_partial_turn_fields() -> None:
    p = PartialTurn(
        chat_id="chat-1",
        session_number=1,
        turn_number=2,
        user_message="hello",
        message_text="partial reply",
        thought_text="partial thought",
        updated_at=1.0,
    )
    assert p.message_text == "partial reply"
    assert p.thought_text == "partial thought"


def test_active_turn_current_intent_defaults_to_first_line() -> None:
    a = ActiveTurn(
        chat_id="chat-1",
        session_id="s1",
        user_message="  First line of the task.\nSecond line is detail.",
        start_time=1.0,
    )
    assert a.current_intent == "First line of the task."
    assert a.last_side_effect == ""


def test_active_turn_current_intent_truncates() -> None:
    a = ActiveTurn(
        chat_id="chat-1",
        session_id=None,
        user_message="x" * 500,
        start_time=1.0,
    )
    assert len(a.current_intent) == 200


def test_idle_context_fields() -> None:
    c = IdleContext(chat_id="chat-1", now=1.0, instance_id="i-1")
    assert c.now == 1.0
    assert "record" in {f.name for f in fields(IdleContext)}


def test_active_turn_sticky_thought_prefix_prevents_leak_past_cap() -> None:
    from diploid_agent.models import MAX_THOUGHT_TEXT_CHARS

    a = ActiveTurn(chat_id="chat-1", session_id="s1", user_message="hi", start_time=1.0)
    # Feed matching thought + message chunks beyond MAX_THOUGHT_TEXT_CHARS.
    chunk = "t" * 5000
    for _ in range(5):
        a.append_thought_text(chunk)
        a.append_full_text(chunk)
        a.recompute_message_text()

    assert a.thought_total == 25000
    assert a.thought_total > MAX_THOUGHT_TEXT_CHARS
    assert a.message_text == ""

    # Actual answer after the long thought should appear cleanly.
    a.append_full_text("FINAL ANSWER")
    a.recompute_message_text()
    assert a.message_text == "FINAL ANSWER"

    a.reset_stream_buffers()
    assert a.message_text == ""
    assert a.thought_text == ""
    assert a.thought_total == 0
    assert a.full_text_offset == 0


def test_partial_turn_from_active_copies_side_effects() -> None:
    a = ActiveTurn(chat_id="chat-1", session_id="s1", user_message="hi", start_time=1.0)
    a.side_effects.append({"title": "exec", "status": "running", "at": 1.0})
    partial = PartialTurn.from_active(a, None)
    a.side_effects.append({"title": "edit", "status": "done", "at": 2.0})
    assert len(partial.side_effects) == 1


def test_partial_turn_from_persisted_filters_non_dict_side_effects() -> None:
    partial = PartialTurn.from_persisted(
        "chat-1",
        {
            "user_message": "hi",
            "session_number": 1,
            "turn_number": 2,
            "side_effects": [{"title": "ok"}, "bad", 123, None],
        },
        "hi",
    )
    assert partial is not None
    assert partial.side_effects == [{"title": "ok"}]


def test_active_turn_whitespace_only_user_message_does_not_crash() -> None:
    for msg in ("", "   ", "\n\t\r\n"):
        turn = ActiveTurn(chat_id="chat-ws", session_id="s1", user_message=msg, start_time=1.0)
        assert turn.current_intent == ""
