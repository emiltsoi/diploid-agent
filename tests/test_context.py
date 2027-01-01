"""Tests for the ContextBuilder prompt-assembly module."""

import json
import os
import time
from pathlib import Path
from typing import Any

from diploid_agent.acp_client.lifecycle import AcpLifecycleLog
from diploid_agent.config import Config, DiploidConfig, HarnessConfig, PersonaConfig, PluginConfig
from diploid_agent.context import ContextBuilder
from diploid_agent.dispatch import Dispatch, DispatchStatus, DispatchStore
from diploid_agent.engine.fake import FakeAgentEngine
from diploid_agent.memory import MemoryItem, MemoryManager, RecallResult
from diploid_agent.models import PartialTurn, SessionRecord
from diploid_agent.plugins import PluginManager
from diploid_agent.plugins.contexts import PromptContext, RehydrationReason
from diploid_agent.skills import SkillManager


def _fixture_root() -> Path:
    return Path(__file__).parent / "fixtures" / "test-pilot"


def _make_builder_with_plugins(
    tmp_path: Path, plugin_configs: list[PluginConfig]
) -> ContextBuilder:
    """Return a ContextBuilder with additional plugin configs."""
    config = _make_config(tmp_path)
    if plugin_configs:
        config.harness.plugins.extend(plugin_configs)
    sessions_root = tmp_path / "sessions"
    plugin_manager = PluginManager(
        plugins=list(config.harness.plugins),
        sessions_root=sessions_root,
        instance_id="test-instance",
        instance_started_at=time.time(),
        dispatch_store=DispatchStore(tmp_path / "dispatch.jsonl"),
    )
    engine = FakeAgentEngine()

    def memory_factory(chat_id: str) -> MemoryManager:
        return MemoryManager(
            config=config.harness.memory,
            persona=config.persona,
            sessions_root=sessions_root,
            chat_id=chat_id,
            devin_client=engine,
        )

    return ContextBuilder(config, plugin_manager, memory_factory)


def _make_builder_with_profile_root(tmp_path: Path, profile_root: Path) -> ContextBuilder:
    """Return a ContextBuilder that uses a custom persona profile root."""
    config = Config(
        diploid=DiploidConfig(bin="/bin/echo", model="swe-1-7"),
        persona=PersonaConfig(
            name="test-pilot",
            profile_root=profile_root,
        ),
        harness=HarnessConfig(
            sessions_root=tmp_path / "sessions",
            session_store_path=tmp_path / "sessions.jsonl",
            memory={"backend": "file"},  # type: ignore[arg-type]
            # Tests below assert the direct rebuild path; the handoff turn
            # gets its own coverage in test_build_follow_up_pressure_handoff_*.
            pressure_handoff_enabled=False,
        ),
    )
    sessions_root = tmp_path / "sessions"
    plugin_manager = PluginManager(
        plugins=list(config.harness.plugins),
        sessions_root=sessions_root,
        instance_id="test-instance",
        instance_started_at=time.time(),
        dispatch_store=DispatchStore(tmp_path / "dispatch.jsonl"),
    )
    engine = FakeAgentEngine()

    def memory_factory(chat_id: str) -> MemoryManager:
        return MemoryManager(
            config=config.harness.memory,
            persona=config.persona,
            sessions_root=sessions_root,
            chat_id=chat_id,
            devin_client=engine,
        )

    return ContextBuilder(config, plugin_manager, memory_factory)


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
            pressure_handoff_enabled=False,
        ),
    )


def _make_builder(tmp_path: Path) -> ContextBuilder:
    config = _make_config(tmp_path)
    sessions_root = tmp_path / "sessions"
    plugin_manager = PluginManager(
        plugins=list(config.harness.plugins),
        sessions_root=sessions_root,
        instance_id="test-instance",
        instance_started_at=time.time(),
        dispatch_store=DispatchStore(tmp_path / "dispatch.jsonl"),
    )
    engine = FakeAgentEngine()

    def memory_factory(chat_id: str) -> MemoryManager:
        return MemoryManager(
            config=config.harness.memory,
            persona=config.persona,
            sessions_root=sessions_root,
            chat_id=chat_id,
            devin_client=engine,
        )

    return ContextBuilder(config, plugin_manager, memory_factory)


def test_build_first_prompt_for_new_chat(tmp_path: Path) -> None:
    """A first-turn prompt contains identity, user message, and empty memory flags."""
    builder = _make_builder(tmp_path)

    pctx = builder.build_first("chat-1", "Hello, can you help me?", record=None)

    assert "Hello, can you help me?" in pctx.prompt
    assert pctx.notice is None
    assert pctx.memory_flags == {
        "persona_memory_exceeded": False,
        "chat_memory_exceeded": False,
    }
    assert pctx.slots.get("user") == ["Hello, can you help me?"]
    # The `persona_state` slot has been split into three dedicated slots.
    assert "body" in pctx.slots
    assert "self_state" in pctx.slots
    assert "mesh" in pctx.slots
    assert "persona_state" not in pctx.slots
    # The fixture has a SOUL.md and AGENTS.md identity file.
    assert "## SOUL" in pctx.prompt or "## AGENTS" in pctx.prompt


def test_build_follow_up_for_existing_chat(tmp_path: Path) -> None:
    """A follow-up prompt uses a short, linked identity anchor and the user message."""
    builder = _make_builder(tmp_path)

    pctx = builder.build_follow_up("chat-1", "What about the second item?", record=None)

    assert "What about the second item?" in pctx.prompt
    # The follow-up uses the linked identity anchor, not the full SOUL/AGENTS text.
    assert "You are test-pilot" in pctx.prompt
    assert str(_fixture_root() / "SOUL.md") in pctx.prompt
    assert str(_fixture_root() / "AGENTS.md") in pctx.prompt
    assert "I am **Test Pilot**" not in pctx.prompt
    assert pctx.notice is None
    assert pctx.memory_flags == {
        "persona_memory_exceeded": False,
        "chat_memory_exceeded": False,
    }
    assert "identity" in pctx.slots
    assert "user" in pctx.slots
    # The `persona_state` slot has been split into three dedicated slots.
    assert "body" in pctx.slots
    assert "self_state" in pctx.slots
    assert "mesh" in pctx.slots
    assert "persona_state" not in pctx.slots


def _fake_recall_result() -> RecallResult:
    return RecallResult(
        text="RECALL",
        truncated=False,
        memory_path=None,
        limit=100,
        loaded=6,
        total=6,
    )


def test_build_follow_up_skips_recall_when_disabled(tmp_path: Path, monkeypatch) -> None:
    """Hindsight recall is skipped on follow-ups when recall_on_follow_up is False."""
    builder = _make_builder(tmp_path)
    calls: list[str] = []

    def fake_recall(_self, user_message: str, model: str | None = None) -> RecallResult:
        calls.append(user_message)
        return _fake_recall_result()

    monkeypatch.setattr(MemoryManager, "recall_context", fake_recall)
    pctx = builder.build_follow_up("chat-1", "What about the second item?", record=None)

    assert not calls
    assert "RECALL" not in pctx.prompt
    assert pctx.slots.get("recall") == []


def test_build_follow_up_includes_recall_when_enabled(tmp_path: Path, monkeypatch) -> None:
    """Hindsight recall is run on follow-ups when recall_on_follow_up is True."""
    builder = _make_builder(tmp_path)
    builder.config.harness.memory.recall_on_follow_up = True
    calls: list[str] = []
    kwargs_seen: list[dict[str, Any]] = []

    def fake_recall(
        _self, user_message: str, model: str | None = None, **kwargs: Any
    ) -> RecallResult:
        calls.append(user_message)
        kwargs_seen.append(kwargs)
        return _fake_recall_result()

    monkeypatch.setattr(MemoryManager, "recall_context", fake_recall)
    pctx = builder.build_follow_up("chat-1", "What about the second item?", record=None)

    assert calls
    assert "RECALL" in pctx.prompt
    assert pctx.slots.get("recall") == ["## Chat memory\n\n### Recalled\n\nRECALL"]
    assert "### Recalled" in pctx.prompt
    # Live follow-ups (RehydrationReason.NONE) already hold the transcript, so
    # short-term tail injection is skipped to avoid duplicating context.
    assert kwargs_seen[0].get("include_short_term") is False


def _small_mode_record(tmp_path: Path) -> SessionRecord:
    """A record that lands in "small" soul mode via the turn-budget fallback.

    With no context window configured, ``_soul_mode`` falls back to the
    ``reinject_soul_turns`` turn budget: turn 25 > 20 forces "small" without
    triggering a fresh session.
    """
    return SessionRecord(
        chat_id="chat-1",
        session_number=1,
        session_id="session-1",
        model="swe-1-7",
        persona="test-pilot",
        cwd=str(tmp_path),
        created_at=time.time(),
        updated_at=time.time(),
        turn_number=25,
    )


def test_build_follow_up_small_mode_caps_recall(tmp_path: Path, monkeypatch) -> None:
    """Small soul mode + recall_on_follow_up caps recall at recall_small_mode_chars."""
    builder = _make_builder(tmp_path)
    builder.config.harness.memory.recall_on_follow_up = True
    builder.config.harness.memory.recall_small_mode_chars = 123
    kwargs_seen: list[dict[str, Any]] = []

    def fake_recall(
        _self, user_message: str, model: str | None = None, **kwargs: Any
    ) -> RecallResult:
        kwargs_seen.append(kwargs)
        return _fake_recall_result()

    monkeypatch.setattr(MemoryManager, "recall_context", fake_recall)
    pctx = builder.build_follow_up("chat-1", "still there?", record=_small_mode_record(tmp_path))

    assert kwargs_seen
    assert kwargs_seen[0].get("max_chars") == 123
    assert "RECALL" in pctx.prompt
    assert pctx.slots.get("recall") == ["## Chat memory\n\n### Recalled\n\nRECALL"]


def test_build_follow_up_small_mode_recall_uncapped_by_default(tmp_path: Path, monkeypatch) -> None:
    """Small soul mode + recall_on_follow_up with no cap keeps full recall."""
    builder = _make_builder(tmp_path)
    builder.config.harness.memory.recall_on_follow_up = True
    # recall_small_mode_chars stays None → unbounded recall.
    kwargs_seen: list[dict[str, Any]] = []

    def fake_recall(
        _self, user_message: str, model: str | None = None, **kwargs: Any
    ) -> RecallResult:
        kwargs_seen.append(kwargs)
        return _fake_recall_result()

    monkeypatch.setattr(MemoryManager, "recall_context", fake_recall)
    pctx = builder.build_follow_up("chat-1", "still there?", record=_small_mode_record(tmp_path))

    assert kwargs_seen
    assert kwargs_seen[0].get("max_chars") is None
    assert kwargs_seen[0].get("include_short_term") is False
    assert "RECALL" in pctx.prompt


def test_build_follow_up_small_mode_floor_runs_bounded_recall(tmp_path: Path, monkeypatch) -> None:
    """Small soul mode with recall off still runs a bounded recall floor."""
    builder = _make_builder(tmp_path)
    # recall_on_follow_up stays False; recall_floor_chars > 0 lifts the floor.
    builder.config.harness.memory.recall_floor_chars = 77
    kwargs_seen: list[dict[str, Any]] = []

    def fake_recall(
        _self, user_message: str, model: str | None = None, **kwargs: Any
    ) -> RecallResult:
        kwargs_seen.append(kwargs)
        return _fake_recall_result()

    monkeypatch.setattr(MemoryManager, "recall_context", fake_recall)
    pctx = builder.build_follow_up("chat-1", "still there?", record=_small_mode_record(tmp_path))

    assert kwargs_seen
    assert kwargs_seen[0].get("max_chars") == 77
    assert kwargs_seen[0].get("include_short_term") is False
    assert kwargs_seen[0].get("max_tokens") == (
        builder.config.harness.memory.fresh_auto_recall_max_results * 150
    )
    assert "RECALL" in pctx.prompt
    assert pctx.slots.get("recall") == ["## Chat memory\n\n### Recalled\n\nRECALL"]
    # The floor injects no short-term tail — the live session holds it.
    assert "### Recent turns" not in pctx.prompt


def test_build_follow_up_small_mode_no_floor_skips_recall(tmp_path: Path, monkeypatch) -> None:
    """Small soul mode with recall off and floor=0 keeps the no-recall default."""
    builder = _make_builder(tmp_path)
    # Defaults: recall_on_follow_up False, recall_floor_chars 0.
    calls: list[str] = []

    def fake_recall(
        _self, user_message: str, model: str | None = None, **kwargs: Any
    ) -> RecallResult:
        calls.append(user_message)
        return _fake_recall_result()

    monkeypatch.setattr(MemoryManager, "recall_context", fake_recall)
    pctx = builder.build_follow_up("chat-1", "still there?", record=_small_mode_record(tmp_path))

    assert not calls
    assert pctx.slots.get("recall") == []


def test_build_follow_up_resumed_rehydration_skips_short_term_tail(
    tmp_path: Path, monkeypatch
) -> None:
    """A resumed ACP session already holds the transcript, so the tail is not re-sent."""
    builder = _make_builder(tmp_path)
    calls: list[tuple[str, dict[str, Any]]] = []

    def fake_recall_context(
        self, user_message: str, model: str | None = None, **kwargs: Any
    ) -> RecallResult:
        calls.append((user_message, kwargs))
        return RecallResult(
            text="LONG-TERM RECALL",
            truncated=False,
            memory_path=None,
            limit=0,
            loaded=16,
            total=16,
        )

    monkeypatch.setattr(MemoryManager, "recall_context", fake_recall_context)

    record = SessionRecord(
        chat_id="chat-1",
        session_number=1,
        session_id="session-1",
        model="swe-1-7",
        persona="test-pilot",
        cwd=str(tmp_path),
        created_at=time.time(),
        updated_at=time.time(),
        turn_number=1,
    )
    pctx = builder.build_follow_up(
        "chat-1",
        "next step?",
        record=record,
        rehydrated=True,
        rehydration_reason=RehydrationReason.RESUMED,
    )

    assert calls
    assert calls[0][1].get("include_short_term") is False
    # Long-term recall still runs; only the transcript tail is gated off.
    assert "LONG-TERM RECALL" in pctx.prompt


def test_build_follow_up_non_resumed_rehydration_keeps_short_term_tail(tmp_path: Path) -> None:
    """Non-RESUMED rehydration (a fresh child) still injects the transcript tail."""
    builder = _make_builder(tmp_path)
    mgr = builder.memory_factory("chat-1")
    mgr._append_transcript("earlier question about deploys", "earlier answer about deploys")

    record = SessionRecord(
        chat_id="chat-1",
        session_number=1,
        session_id="session-1",
        model="swe-1-7",
        persona="test-pilot",
        cwd=str(tmp_path),
        created_at=time.time(),
        updated_at=time.time(),
        turn_number=1,
    )
    pctx = builder.build_follow_up(
        "chat-1",
        "next step?",
        record=record,
        rehydrated=True,
        rehydration_reason=RehydrationReason.STALE,
    )

    assert "Recent conversation:" in pctx.prompt
    assert "earlier question about deploys" in pctx.prompt

    # The same transcript is withheld when the child resumed with its history.
    pctx_resumed = builder.build_follow_up(
        "chat-1",
        "next step?",
        record=record,
        rehydrated=True,
        rehydration_reason=RehydrationReason.RESUMED,
    )
    assert "Recent conversation:" not in pctx_resumed.prompt
    assert "earlier question about deploys" not in pctx_resumed.prompt


def test_build_first_prompt_trims_reply_quote_and_injects_continuation(tmp_path: Path) -> None:
    """A long reply-to quote is trimmed, and the continuation anchor is injected."""
    builder = _make_builder(tmp_path)

    long_quote = "word " * 600  # 3000 chars, above the 2048 default cap.
    anchor = "Please continue from the previous partial result."

    pctx = builder.build_first(
        "chat-1",
        "Please expand.",
        record=None,
        reply_to=long_quote,
        reply_to_is_bot=False,
        continuation_anchor=anchor,
    )

    assert "[In reply to your earlier message:]" in pctx.prompt
    assert "[Your new message:]" in pctx.prompt
    assert "Please expand." in pctx.prompt
    assert "[..." in pctx.prompt and "truncated" in pctx.prompt
    assert pctx.prompt.count("word ") < 500
    assert anchor in pctx.prompt
    assert "continuation" in pctx.slots and anchor in pctx.slots["continuation"]


def test_continuation_anchor_for_stopped_turn(tmp_path: Path) -> None:
    builder = _make_builder(tmp_path)
    record = SessionRecord(
        chat_id="chat-1",
        session_number=1,
        session_id="s1",
        model="m1",
        persona="test",
        cwd="/tmp",
        created_at=0.0,
        updated_at=0.0,
        last_stop_reason="stopped",
    )

    anchor = builder.continuation_anchor(record, "Continue")
    assert anchor is not None
    assert "stopped by the user" in anchor
    assert "Continue" in anchor


def test_continuation_anchor_for_cancelled_turn(tmp_path: Path) -> None:
    builder = _make_builder(tmp_path)
    record = SessionRecord(
        chat_id="chat-1",
        session_number=1,
        session_id="s1",
        model="m1",
        persona="test",
        cwd="/tmp",
        created_at=0.0,
        updated_at=0.0,
        last_stop_reason="cancelled",
    )

    anchor = builder.continuation_anchor(record, "Continue")
    assert anchor is not None
    assert "interrupted" in anchor


def test_build_first_rehydration_notice_is_in_prompt_not_user_notice(tmp_path: Path) -> None:
    """A rehydrated first turn injects a system notice into the prompt only."""
    builder = _make_builder(tmp_path)
    pctx = builder.build_first(
        "chat-1",
        "hello",
        record=None,
        rehydrated=True,
    )
    assert "rehydrated" in pctx.prompt.lower()
    assert "rehydrated" not in (pctx.notice or "").lower()


def test_build_first_includes_wake_narrative_from_lifecycle(tmp_path: Path) -> None:
    """A rehydrated first prompt includes a richer wake narrative from the lifecycle log."""
    builder = _make_builder(tmp_path)
    log = AcpLifecycleLog(tmp_path / "acp-lifecycle.jsonl")
    builder.lifecycle_log = log
    now = time.time()
    log.write(
        "rehydrate.timeout",
        chat_id="chat-1",
        reason="timeout",
        detail={"last_stop_reason": "timeout"},
    )

    record = SessionRecord(
        chat_id="chat-1",
        session_number=1,
        session_id="session-1",
        model="swe-1-7",
        persona="test-pilot",
        cwd=str(tmp_path),
        created_at=now - 600,
        updated_at=now - 120,
        turn_number=3,
        last_stop_reason="timeout",
    )

    pctx = builder.build_first(
        "chat-1",
        "hello",
        record=record,
        rehydrated=True,
    )
    assert "hard timeout" in pctx.prompt.lower()
    assert "silent for 2m" in pctx.prompt.lower()


def test_build_first_timeout_restart_uses_compact_prompt(tmp_path: Path) -> None:
    """Timeout, restart, and transport-error fresh sessions use compact prompts."""
    builder = _make_builder(tmp_path)

    record = SessionRecord(
        chat_id="chat-1",
        session_number=1,
        session_id="session-1",
        model="swe-1-7",
        persona="test-pilot",
        cwd=str(tmp_path),
        created_at=time.time() - 600,
        updated_at=time.time() - 120,
        turn_number=3,
        last_stop_reason="timeout",
        cumulative_metrics={"total_tokens": 950},
        last_turn_metrics={"input_tokens": 950},
    )
    builder.config.engine.context_window = 1000

    for reason in (
        RehydrationReason.TIMEOUT,
        RehydrationReason.RESTART,
        RehydrationReason.TRANSPORT_ERROR,
        RehydrationReason.FRESH,
    ):
        pctx = builder.build_first(
            "chat-1",
            "Continue.",
            record=record,
            rehydrated=True,
            rehydration_reason=reason,
        )
        assert pctx.compact, f"expected compact for {reason.value}"
        assert "## System notice" not in pctx.prompt, f"one-line notice for {reason.value}"
        assert "[Context" in pctx.prompt, f"context budget for {reason.value}"


def test_build_first_tiered_compact_uses_anchor_and_budget(tmp_path: Path) -> None:
    """When wake_context_token_budget is set, compact first prompts use a small identity anchor."""
    builder = _make_builder(tmp_path)
    builder.config.harness.wake_context_token_budget = 800

    record = SessionRecord(
        chat_id="chat-1",
        session_number=1,
        session_id="session-1",
        model="swe-1-7",
        persona="test-pilot",
        cwd=str(tmp_path),
        created_at=time.time() - 600,
        updated_at=time.time() - 120,
        turn_number=3,
        last_stop_reason="timeout",
    )

    pctx = builder.build_first(
        "chat-1",
        "Continue.",
        record=record,
        rehydrated=True,
        rehydration_reason=RehydrationReason.TIMEOUT,
    )
    assert pctx.compact
    # Identity is anchored, not the full SOUL/AGENTS text.
    assert "You are test-pilot" in pctx.prompt
    assert "I am **Test Pilot**" not in pctx.prompt
    # Wake context budget/pressure line is present.
    assert "[Wake context budget:" in pctx.prompt
    # Usage footer is omitted in tiered compact first prompts.
    assert "## Cumulative usage" not in pctx.prompt
    assert "[Cumulative usage" not in pctx.prompt


def test_build_first_stale_or_resumed_uses_full_prompt(tmp_path: Path) -> None:
    """Stale and resumed sessions still inject the full first-turn prompt."""
    builder = _make_builder(tmp_path)

    record = SessionRecord(
        chat_id="chat-1",
        session_number=1,
        session_id="session-1",
        model="swe-1-7",
        persona="test-pilot",
        cwd=str(tmp_path),
        created_at=time.time() - 600,
        updated_at=time.time() - 120,
        turn_number=3,
        last_stop_reason="timeout",
    )

    for reason in (RehydrationReason.STALE, RehydrationReason.RESUMED):
        pctx = builder.build_first(
            "chat-1",
            "hello",
            record=record,
            rehydrated=True,
            rehydration_reason=reason,
        )
        assert not pctx.compact, f"expected full prompt for {reason.value}"
        assert "## System notice" in pctx.prompt, f"full system notice for {reason.value}"


def test_build_follow_up_fresh_includes_wake_narrative(tmp_path: Path) -> None:
    """A fresh compact follow-up includes the last wake event in the soul notice."""
    builder = _make_builder(tmp_path)
    log = AcpLifecycleLog(tmp_path / "acp-lifecycle.jsonl")
    builder.lifecycle_log = log
    now = time.time()
    log.write(
        "session.resume.success",
        chat_id="chat-1",
        session_id="session-resumed",
        reason="stale",
    )

    record = SessionRecord(
        chat_id="chat-1",
        session_number=1,
        session_id="session-resumed",
        model="swe-1-7",
        persona="test-pilot",
        cwd=str(tmp_path),
        created_at=now - 600,
        updated_at=now - 90,
        turn_number=5,
        cumulative_metrics={"total_tokens": 950},
        last_turn_metrics={"input_tokens": 950},
    )
    builder.config.engine.context_window = 1000

    pctx = builder.build_follow_up("chat-1", "how are you?", record=record)
    assert "Fresh ACP session for context pressure" in pctx.prompt
    assert "resumed the previous session" in pctx.prompt.lower()
    assert "session-resumed" in pctx.prompt


def test_skill_context_is_compact_index_no_full_content(tmp_path: Path) -> None:
    """Only the skill index is injected when no trigger matches."""
    skills_root = tmp_path / "skills"
    skills_root.mkdir(parents=True)
    skill_dir = skills_root / "model-review"
    skill_dir.mkdir(parents=True)
    skill_dir.joinpath("SKILL.md").write_text(
        "---\nname: model-review\n---\n\nRun model review.\n", encoding="utf-8"
    )

    manager = SkillManager(
        personas_root=tmp_path / "personas",
        shared_root=tmp_path,
        chat_cwd_root=tmp_path,
    )

    builder = _make_builder(tmp_path)
    builder.skill_manager = manager
    builder.active_skill_names = lambda chat_id: {"model-review"}

    pctx = builder.build_first("chat-1", "Run a model review.", record=None)

    assert "## Available skills" in pctx.prompt
    assert "/model-review" in pctx.prompt
    assert "Say `/skills` for full descriptions." in pctx.prompt
    assert "Run model review." not in pctx.prompt


def test_skill_context_injects_full_content_when_triggered(tmp_path: Path) -> None:
    """If the user message matches a skill trigger, the full skill content is injected."""
    skills_root = tmp_path / "skills"
    skills_root.mkdir(parents=True)
    skill_dir = skills_root / "model-review"
    skill_dir.mkdir(parents=True)
    skill_dir.joinpath("SKILL.md").write_text(
        "---\nname: model-review\ntriggers:\n  - model review\n---\n\nRun model review.\n",
        encoding="utf-8",
    )

    manager = SkillManager(
        personas_root=tmp_path / "personas",
        shared_root=tmp_path,
        chat_cwd_root=tmp_path,
    )

    builder = _make_builder(tmp_path)
    builder.skill_manager = manager
    builder.active_skill_names = lambda chat_id: {"model-review"}

    pctx = builder.build_first("chat-1", "Run a model review.", record=None)

    assert "## Available skills" in pctx.prompt
    assert "/model-review" in pctx.prompt
    assert "Run model review." in pctx.prompt


def test_build_first_includes_chat_memory_block(tmp_path: Path) -> None:
    """A first-turn prompt loads the on-disk chat memory block."""
    builder = _make_builder(tmp_path)
    mgr = builder.memory_factory("chat-1")
    fb = mgr._file_backend
    assert fb is not None
    fb.retain([MemoryItem(content="We agreed on Postgres.", tags=["memory"])])
    pctx = builder.build_first("chat-1", "hello", record=None)
    assert "## Chat memory" in pctx.prompt
    assert "### On disk" in pctx.prompt
    assert "Postgres" in pctx.prompt


def test_build_follow_up_includes_chat_memory_anchor(tmp_path: Path) -> None:
    """A follow-up prompt loads the on-disk chat memory."""
    builder = _make_builder(tmp_path)
    mgr = builder.memory_factory("chat-1")
    fb = mgr._file_backend
    assert fb is not None
    fb.retain([MemoryItem(content="We agreed on Postgres.", tags=["memory"])])
    pctx = builder.build_follow_up("chat-1", "what next?", record=None)
    assert "## Chat memory" in pctx.prompt
    assert "### On disk" in pctx.prompt
    assert "Postgres" in pctx.prompt


def test_build_follow_up_skips_unchanged_chat_memory(tmp_path: Path) -> None:
    """A follow-up prompt skips the on-disk chat memory block if it has not changed."""
    builder = _make_builder(tmp_path)
    mgr = builder.memory_factory("chat-1")
    fb = mgr._file_backend
    assert fb is not None
    fb.retain([MemoryItem(content="We agreed on Postgres.", tags=["memory"])])

    pctx_first = builder.build_first("chat-1", "hello", record=None)
    assert "Postgres" in pctx_first.prompt

    pctx_follow = builder.build_follow_up("chat-1", "what next?", record=None)
    assert "## Chat memory" not in pctx_follow.prompt
    assert "Postgres" not in pctx_follow.prompt


def test_build_follow_up_includes_changed_chat_memory(tmp_path: Path) -> None:
    """A follow-up prompt re-injects on-disk chat memory when it changes."""
    builder = _make_builder(tmp_path)
    mgr = builder.memory_factory("chat-1")
    fb = mgr._file_backend
    assert fb is not None
    fb.retain([MemoryItem(content="We agreed on Postgres.", tags=["memory"])])

    pctx_first = builder.build_first("chat-1", "hello", record=None)
    assert "Postgres" in pctx_first.prompt

    fb.retain([MemoryItem(content="We agreed on SQLite.", tags=["memory"])])
    chat_path = mgr.chat_memory_path
    assert chat_path is not None
    last = builder._last_file_mtimes["chat-1"][str(chat_path)]
    os.utime(chat_path, (last + 1, last + 1))

    pctx_follow = builder.build_follow_up("chat-1", "what next?", record=None)
    assert "SQLite" in pctx_follow.prompt
    assert "Postgres" in pctx_follow.prompt


def test_build_follow_up_skips_unchanged_json_state_plugin(tmp_path: Path) -> None:
    """A follow-up prompt skips an unchanged JsonStatePlugin block."""
    cfg = PluginConfig(
        name="mood",
        enabled=True,
        state_file="mood.json",
        prompt_slot="body",
        prompt_template="Mood: {mood}",
    )
    builder = _make_builder_with_plugins(tmp_path, [cfg])
    chat_dir = tmp_path / "sessions" / "chat-1"
    chat_dir.mkdir(parents=True, exist_ok=True)
    (chat_dir / "mood.json").write_text(json.dumps({"mood": "calm"}))

    pctx_first = builder.build_first("chat-1", "hello", record=None)
    assert "Mood: calm" in pctx_first.prompt

    pctx_follow = builder.build_follow_up("chat-1", "how are you?", record=None)
    assert "Mood: calm" not in pctx_follow.prompt


def test_build_follow_up_includes_changed_json_state_plugin(tmp_path: Path) -> None:
    """A follow-up prompt re-injects a JsonStatePlugin block when its state file changes."""
    cfg = PluginConfig(
        name="mood",
        enabled=True,
        state_file="mood.json",
        prompt_slot="body",
        prompt_template="Mood: {mood}",
    )
    builder = _make_builder_with_plugins(tmp_path, [cfg])
    chat_dir = tmp_path / "sessions" / "chat-1"
    chat_dir.mkdir(parents=True, exist_ok=True)
    (chat_dir / "mood.json").write_text(json.dumps({"mood": "calm"}))

    pctx_first = builder.build_first("chat-1", "hello", record=None)
    assert "Mood: calm" in pctx_first.prompt

    (chat_dir / "mood.json").write_text(json.dumps({"mood": "happy"}))
    mood_path = chat_dir / "mood.json"
    last = mood_path.stat().st_mtime
    os.utime(mood_path, (last + 1, last + 1))

    pctx_follow = builder.build_follow_up("chat-1", "how are you?", record=None)
    assert "Mood: happy" in pctx_follow.prompt


def test_build_follow_up_skips_unchanged_persona_memory(tmp_path: Path) -> None:
    """A follow-up prompt skips the persona MEMORY.md if it has not changed."""
    profile_root = tmp_path / "profile"
    profile_root.mkdir()
    (profile_root / "SOUL.md").write_text("# SOUL")
    (profile_root / "AGENTS.md").write_text("# AGENTS")
    (profile_root / "MEMORY.md").write_text("We value kindness.")

    builder = _make_builder_with_profile_root(tmp_path, profile_root)
    pctx_first = builder.build_first("chat-1", "hello", record=None)
    assert "We value kindness." in pctx_first.prompt

    pctx_follow = builder.build_follow_up("chat-1", "how are you?", record=None)
    assert "We value kindness." not in pctx_follow.prompt


def test_build_dispatch_continuation_completed(tmp_path: Path) -> None:
    """A completed dispatch produces a structured result block."""
    builder = _make_builder(tmp_path)
    dispatch = Dispatch(
        id="dispatch-abc123",
        chat_id="chat-1",
        session_id="session-1",
        status=DispatchStatus.COMPLETED,
        result="full result",
        summary="Short summary",
        started_at=1000.0,
        finished_at=1030.0,
        full_result_path="/tmp/sessions/chat-1/subagent-results/subagent-dispatch-abc123.md",
    )
    text = builder.build_dispatch_continuation(dispatch)
    assert "## Subagent result" in text
    assert "- **status:** completed" in text
    assert "- **duration:** 30s" in text
    assert "- **summary:** Short summary" in text
    assert (
        "- **full_result_path:** /tmp/sessions/chat-1/subagent-results/subagent-dispatch-abc123.md"
        in text
    )
    assert "Please continue and present the result to the user." in text
    assert "stopped because" not in text


def test_build_dispatch_continuation_timeout(tmp_path: Path) -> None:
    """A timed-out dispatch reports timeout and partial summary."""
    builder = _make_builder(tmp_path)
    dispatch = Dispatch(
        id="dispatch-abc123",
        chat_id="chat-1",
        session_id="session-1",
        status=DispatchStatus.TIMEOUT,
        result="partial result",
        summary="Partial summary",
        started_at=1000.0,
        finished_at=1100.0,
        full_result_path="/tmp/sessions/chat-1/subagent-results/subagent-dispatch-abc123.md",
        stop_reason="timeout",
    )
    text = builder.build_dispatch_continuation(dispatch)
    assert "- **status:** timeout" in text
    assert "- **duration:** 1m 40s" in text
    assert "The subagent stopped because it ran out of time." in text
    assert "The summary below is partial." in text


def test_build_dispatch_continuation_cancelled(tmp_path: Path) -> None:
    """A cancelled dispatch reports cancellation."""
    builder = _make_builder(tmp_path)
    dispatch = Dispatch(
        id="dispatch-abc123",
        chat_id="chat-1",
        session_id="session-1",
        status=DispatchStatus.CANCELLED,
        result="partial result",
        summary="Partial summary",
        started_at=1000.0,
        finished_at=1005.0,
        full_result_path="/tmp/sessions/chat-1/subagent-results/subagent-dispatch-abc123.md",
    )
    text = builder.build_dispatch_continuation(dispatch)
    assert "- **status:** cancelled" in text
    assert "The subagent stopped because it was cancelled." in text


def test_build_dispatch_continuation_failed(tmp_path: Path) -> None:
    """A failed dispatch reports failed status without a partial warning."""
    builder = _make_builder(tmp_path)
    dispatch = Dispatch(
        id="dispatch-abc123",
        chat_id="chat-1",
        session_id="session-1",
        status=DispatchStatus.PENDING,
        result="error output",
        summary="Error summary",
        started_at=1000.0,
        finished_at=1020.0,
        stop_reason="failed",
    )
    text = builder.build_dispatch_continuation(dispatch)
    assert "- **status:** failed" in text
    assert "stopped because" not in text


def test_build_dispatch_continuation_running_fallback_path(tmp_path: Path) -> None:
    """A still-running dispatch reports running and falls back to a computed path."""
    builder = _make_builder(tmp_path)
    dispatch = Dispatch(
        id="dispatch-abc123",
        chat_id="chat-1",
        session_id="session-1",
        status=DispatchStatus.PENDING,
        started_at=time.time(),
    )
    text = builder.build_dispatch_continuation(dispatch)
    assert "- **status:** running" in text
    assert str(Path("subagent-results") / "subagent-dispatch-abc123.md") in text


def test_build_follow_up_reinjects_full_soul_on_rehydrated(tmp_path: Path) -> None:
    """A rehydrated follow-up loads full persona memory and chat memory."""
    profile_root = tmp_path / "profile"
    profile_root.mkdir()
    (profile_root / "SOUL.md").write_text("# SOUL")
    (profile_root / "AGENTS.md").write_text("# AGENTS")
    (profile_root / "MEMORY.md").write_text("We value kindness.")

    builder = _make_builder_with_profile_root(tmp_path, profile_root)
    mgr = builder.memory_factory("chat-1")
    fb = mgr._file_backend
    assert fb is not None
    fb.retain([MemoryItem(content="We agreed on Postgres.", tags=["memory"])])

    record = SessionRecord(
        chat_id="chat-1",
        session_number=1,
        session_id="session-1",
        model="swe-1-7",
        persona="test-pilot",
        cwd=str(tmp_path),
        created_at=time.time(),
        updated_at=time.time(),
        turn_number=5,
    )

    pctx = builder.build_follow_up("chat-1", "how are you?", record=record, rehydrated=True)
    assert "We value kindness." in pctx.prompt
    assert "## Chat memory" in pctx.prompt
    assert "### On disk" in pctx.prompt


def test_build_follow_up_small_soul_under_context_pressure(tmp_path: Path) -> None:
    """Under context pressure, cheap soul slots are forced into the prompt."""
    cfg = PluginConfig(
        name="mood",
        enabled=True,
        state_file="mood.json",
        prompt_slot="body",
        prompt_template="Mood: {mood}",
    )
    builder = _make_builder_with_plugins(tmp_path, [cfg])
    chat_dir = tmp_path / "sessions" / "chat-1"
    chat_dir.mkdir(parents=True, exist_ok=True)
    (chat_dir / "mood.json").write_text(json.dumps({"mood": "calm"}))

    pctx_first = builder.build_first("chat-1", "hello", record=None)
    assert "Mood: calm" in pctx_first.prompt

    # High input ratio, but still below the full/fresh threshold.
    record = SessionRecord(
        chat_id="chat-1",
        session_number=1,
        session_id="session-1",
        model="swe-1-7",
        persona="test-pilot",
        cwd=str(tmp_path),
        created_at=time.time(),
        updated_at=time.time(),
        turn_number=5,
        cumulative_metrics={"total_tokens": 100},
        last_turn_metrics={"input_tokens": 700},
    )
    builder.config.engine.context_window = 1000
    # Disable proactive fresh so this test stays in the small-soul regime.
    builder.config.harness.proactive_new_session_threshold = 5.0

    pctx_follow = builder.build_follow_up("chat-1", "how are you?", record=record)
    assert "Mood: calm" in pctx_follow.prompt
    assert "Context pressure is high" in pctx_follow.prompt
    assert not pctx_follow.force_new_session


def test_build_follow_up_fresh_record_without_metrics(tmp_path: Path) -> None:
    """A fresh record has no cumulative/last-turn metrics yet — must not crash.

    Regression: ``SessionRecord.cumulative_metrics`` is ``None`` until the first
    completed turn persists runtime metrics, so every follow-up turn on a new
    session crashed in ``context_pressure`` with ``AttributeError: 'NoneType'``.
    """
    builder = _make_builder_with_plugins(tmp_path, [])
    record = SessionRecord(
        chat_id="chat-1",
        session_number=1,
        session_id="session-1",
        model="swe-1-7",
        persona="test-pilot",
        cwd=str(tmp_path),
        created_at=time.time(),
        updated_at=time.time(),
        turn_number=1,
        cumulative_metrics=None,
        last_turn_metrics=None,
    )
    builder.config.engine.context_window = 1000
    builder.config.harness.proactive_new_session_threshold = 5.0

    pctx = builder.build_follow_up("chat-1", "hello again", record=record)
    assert not pctx.force_new_session


def test_build_follow_up_proactive_fresh_session(
    tmp_path: Path,
) -> None:
    """Proactive prompt sizing triggers a compact fresh session before overflow."""
    builder = _make_builder(tmp_path)
    record = SessionRecord(
        chat_id="chat-1",
        session_number=1,
        session_id="session-1",
        model="swe-1-7",
        persona="test-pilot",
        cwd=str(tmp_path),
        created_at=time.time(),
        updated_at=time.time(),
        turn_number=5,
        cumulative_metrics={"total_tokens": 500},
        last_turn_metrics={"input_tokens": 100},
    )
    builder.config.engine.context_window = 1000

    pctx = builder.build_follow_up("chat-1", "how are you?", record=record)
    assert "Fresh ACP session for context pressure" in pctx.prompt
    assert pctx.force_new_session


def test_build_follow_up_pressure_handoff_turn(tmp_path: Path) -> None:
    """First pressure trigger below 95% overflow grants a bounded handoff turn."""
    builder = _make_builder(tmp_path)
    builder.config.harness.pressure_handoff_enabled = True
    record = SessionRecord(
        chat_id="chat-1",
        session_number=1,
        session_id="session-1",
        model="swe-1-7",
        persona="test-pilot",
        cwd=str(tmp_path),
        created_at=time.time(),
        updated_at=time.time(),
        turn_number=5,
        cumulative_metrics={"total_tokens": 72_000},
        last_turn_metrics={"input_tokens": 72_000},
    )
    builder.config.engine.context_window = 100_000

    pctx = builder.build_follow_up("chat-1", "how are you?", record=record)
    assert not pctx.force_new_session
    assert not pctx.compact
    assert record.pressure_handoff_done
    assert "handoff turn" in pctx.prompt
    assert "next you" in pctx.prompt


def _pressure_record(tmp_path: Path, **overrides) -> SessionRecord:
    kwargs = {
        "chat_id": "chat-1",
        "session_number": 1,
        "session_id": "session-1",
        "model": "swe-1-7",
        "persona": "test-pilot",
        "cwd": str(tmp_path),
        "created_at": time.time(),
        "updated_at": time.time(),
        "turn_number": 5,
        "cumulative_metrics": {"total_tokens": 72_000},
        "last_turn_metrics": {"input_tokens": 72_000},
    }
    kwargs.update(overrides)
    return SessionRecord(**kwargs)


def test_pressure_handoff_grants_turn_and_writes_stub(tmp_path: Path) -> None:
    """The handoff-turn grant also writes the harness floor stub."""
    builder = _make_builder(tmp_path)
    builder.config.harness.pressure_handoff_enabled = True
    builder.config.engine.context_window = 100_000

    pctx = builder.build_follow_up("chat-1", "check the rollout", record=_pressure_record(tmp_path))
    assert "handoff turn" in pctx.prompt
    stub = tmp_path / "sessions" / "chat-1" / "chat_self_state.md"
    assert stub.exists()
    text = stub.read_text(encoding="utf-8")
    assert "## next-self" in text
    assert "<!-- harness-handoff -->" in text
    assert "check the rollout" in text


def test_pressure_fold_writes_stub_without_handoff_turn(tmp_path: Path) -> None:
    """A spent handoff flag still leaves the stub at the fold itself."""
    builder = _make_builder(tmp_path)
    builder.config.harness.pressure_handoff_enabled = True
    builder.config.engine.context_window = 100_000

    pctx = builder.build_follow_up(
        "chat-1",
        "how are you?",
        record=_pressure_record(tmp_path, pressure_handoff_done=True),
    )
    assert pctx.force_new_session
    stub = tmp_path / "sessions" / "chat-1" / "chat_self_state.md"
    assert stub.exists()
    assert "<!-- harness-handoff -->" in stub.read_text(encoding="utf-8")


def test_pressure_handoff_skipped_at_overflow_ceiling(tmp_path: Path) -> None:
    """At >= 95% occupancy, handoff_turn is skipped so the old session doesn't overflow."""
    builder = _make_builder(tmp_path)
    builder.config.harness.pressure_handoff_enabled = True
    builder.config.engine.context_window = 1000

    pctx = builder.build_follow_up(
        "chat-1",
        "too late for handoff",
        record=_pressure_record(
            tmp_path,
            cumulative_metrics={"total_tokens": 950},
            last_turn_metrics={"input_tokens": 950},
        ),
    )
    assert pctx.force_new_session
    assert "handoff turn" not in pctx.prompt


def test_pressure_handoff_stub_disabled_writes_nothing(tmp_path: Path) -> None:
    builder = _make_builder(tmp_path)
    builder.config.harness.pressure_handoff_enabled = True
    builder.config.harness.pressure_handoff_stub_enabled = False
    builder.config.engine.context_window = 100_000

    builder.build_follow_up("chat-1", "hi", record=_pressure_record(tmp_path))
    assert not (tmp_path / "sessions" / "chat-1" / "chat_self_state.md").exists()


def test_pressure_stub_does_not_shadow_model_handoff(tmp_path: Path) -> None:
    """A model-authored ## next-self is never overwritten by the stub."""
    builder = _make_builder(tmp_path)
    builder.config.harness.pressure_handoff_enabled = True
    builder.config.engine.context_window = 100_000
    stub = tmp_path / "sessions" / "chat-1" / "chat_self_state.md"
    stub.parent.mkdir(parents=True)
    original = "# self state\n\n## next-self\n\nI wrote this myself.\n"
    stub.write_text(original)

    builder.build_follow_up("chat-1", "hi", record=_pressure_record(tmp_path))
    assert stub.read_text(encoding="utf-8") == original


def test_build_follow_up_pressure_handoff_one_shot(tmp_path: Path) -> None:
    """Once the handoff turn is spent, the next pressure trigger rebuilds."""
    builder = _make_builder(tmp_path)
    builder.config.harness.pressure_handoff_enabled = True
    record = SessionRecord(
        chat_id="chat-1",
        session_number=1,
        session_id="session-1",
        model="swe-1-7",
        persona="test-pilot",
        cwd=str(tmp_path),
        created_at=time.time(),
        updated_at=time.time(),
        turn_number=5,
        cumulative_metrics={"total_tokens": 72_000},
        last_turn_metrics={"input_tokens": 72_000},
        pressure_handoff_done=True,
    )
    builder.config.engine.context_window = 100_000

    pctx = builder.build_follow_up("chat-1", "how are you?", record=record)
    assert pctx.force_new_session
    assert "handoff turn" not in pctx.prompt


def test_build_follow_up_pressure_handoff_flag_persists(tmp_path: Path) -> None:
    """The one-shot flag round-trips through SessionRecord serialization."""
    record = SessionRecord(
        chat_id="chat-1",
        session_number=1,
        session_id="session-1",
        model="swe-1-7",
        persona="test-pilot",
        cwd=str(tmp_path),
        created_at=time.time(),
        updated_at=time.time(),
        pressure_handoff_done=True,
    )
    assert SessionRecord.from_dict(record.to_dict()).pressure_handoff_done


def test_build_follow_up_no_fresh_on_lifetime_tokens(tmp_path: Path) -> None:
    """Lifetime cumulative tokens must not force a fresh session.

    Regression: ``cumulative_metrics`` counts every token the chat has ever
    used and never resets, so it can only grow past the full-soul threshold and
    permanently pin the chat into fresh sessions.  Only the *current* session's
    occupancy (last-turn input tokens / window) may trigger it.
    """
    builder = _make_builder(tmp_path)
    record = SessionRecord(
        chat_id="chat-1",
        session_number=1,
        session_id="session-1",
        model="swe-1-7",
        persona="test-pilot",
        cwd=str(tmp_path),
        created_at=time.time(),
        updated_at=time.time(),
        turn_number=700,
        cumulative_metrics={"total_tokens": 50_000_000},
        last_turn_metrics={"input_tokens": 100, "prompt_chars": 400},
    )
    builder.config.engine.context_window = 100_000
    # Keep the proactive estimate out of the way so this isolates the pressure
    # signal.
    builder.config.harness.proactive_new_session_threshold = 50.0

    pctx = builder.build_follow_up("chat-1", "how are you?", record=record)
    assert not pctx.force_new_session


def test_build_follow_up_fresh_carries_session_tail(tmp_path: Path) -> None:
    """A forced fresh session prompt carries a real tail of the previous session.

    The recent-turns block must not be starved to the 512-char compact cap —
    the new session starts with an empty context window and can afford a real
    tail (``new_session_tail_max_chars``).
    """
    builder = _make_builder(tmp_path)
    chat_dir = tmp_path / "sessions" / "chat-1"
    chat_dir.mkdir(parents=True, exist_ok=True)
    tail_text = "the previous session tail must survive this reset " * 30
    transcript = chat_dir / "chat_transcript.jsonl"
    transcript.write_text(
        json.dumps({"role": "user", "content": tail_text})
        + "\n"
        + json.dumps({"role": "assistant", "content": tail_text})
        + "\n"
    )

    record = SessionRecord(
        chat_id="chat-1",
        session_number=1,
        session_id="session-1",
        model="swe-1-7",
        persona="test-pilot",
        cwd=str(tmp_path),
        created_at=time.time(),
        updated_at=time.time(),
        turn_number=5,
        cumulative_metrics={"total_tokens": 950},
        last_turn_metrics={"input_tokens": 950},
    )
    builder.config.engine.context_window = 1000

    pctx = builder.build_follow_up("chat-1", "continue", record=record)
    assert pctx.force_new_session
    assert "### Recent turns" in pctx.prompt
    # More than the old 512-char compact cap must survive into the prompt.
    assert tail_text[:600] in pctx.prompt


def test_build_follow_up_fresh_soul_at_high_pressure(
    tmp_path: Path,
) -> None:
    """At very high context pressure, a compact fresh soul is loaded and a new ACP session is requested."""
    profile_root = tmp_path / "profile"
    profile_root.mkdir()
    (profile_root / "SOUL.md").write_text("# SOUL")
    (profile_root / "AGENTS.md").write_text("# AGENTS")
    (profile_root / "MEMORY.md").write_text("We value kindness.")

    builder = _make_builder_with_profile_root(tmp_path, profile_root)
    mgr = builder.memory_factory("chat-1")
    fb = mgr._file_backend
    assert fb is not None
    fb.retain([MemoryItem(content="We agreed on Postgres.", tags=["memory"])])

    record = SessionRecord(
        chat_id="chat-1",
        session_number=1,
        session_id="session-1",
        model="swe-1-7",
        persona="test-pilot",
        cwd=str(tmp_path),
        created_at=time.time(),
        updated_at=time.time(),
        turn_number=5,
        cumulative_metrics={"total_tokens": 950},
        last_turn_metrics={"input_tokens": 950},
    )
    builder.config.engine.context_window = 1000

    pctx = builder.build_follow_up("chat-1", "how are you?", record=record)
    assert "We value kindness." in pctx.prompt
    assert "## Chat memory" in pctx.prompt
    assert "### On disk" in pctx.prompt
    assert pctx.force_new_session


def test_build_follow_up_fresh_uses_compact_prompt_parts(tmp_path: Path) -> None:
    """Fresh compact prompts use one-line notices, capped on-disk chat memory, and compact skills."""
    skills_root = tmp_path / "skills"
    skills_root.mkdir(parents=True)
    skill_dir = skills_root / "model-review"
    skill_dir.mkdir(parents=True)
    skill_dir.joinpath("SKILL.md").write_text(
        "---\nname: model-review\n---\n\nRun model review.\n", encoding="utf-8"
    )

    manager = SkillManager(
        personas_root=tmp_path / "personas",
        shared_root=tmp_path,
        chat_cwd_root=tmp_path,
    )

    builder = _make_builder(tmp_path)
    builder.skill_manager = manager
    builder.active_skill_names = lambda chat_id: {"model-review"}

    mgr = builder.memory_factory("chat-1")
    fb = mgr._file_backend
    assert fb is not None
    fb.retain([MemoryItem(content="We agreed on Postgres.", tags=["memory"])])

    record = SessionRecord(
        chat_id="chat-1",
        session_number=1,
        session_id="session-1",
        model="swe-1-7",
        persona="test-pilot",
        cwd=str(tmp_path),
        created_at=time.time(),
        updated_at=time.time(),
        turn_number=5,
        cumulative_metrics={"total_tokens": 950},
        last_turn_metrics={"input_tokens": 950},
    )
    builder.config.engine.context_window = 1000

    pctx = builder.build_follow_up("chat-1", "how are you?", record=record)
    assert pctx.force_new_session
    assert pctx.compact
    # System notice is a one-liner, not a section.
    assert "Fresh ACP session for context pressure" in pctx.prompt
    assert "## System notice" not in pctx.prompt
    assert "[Context budget:" in pctx.prompt
    # Chat memory is still present but compact.
    assert "## Chat memory" in pctx.prompt
    assert "### On disk" in pctx.prompt
    assert "Postgres" in pctx.prompt
    # Skill index is a compact tag list.
    assert "## Available skills" in pctx.prompt
    assert "/model-review" in pctx.prompt
    assert "Run model review." not in pctx.prompt


def test_build_follow_up_fresh_recalls_on_memory_triggers(tmp_path: Path, monkeypatch) -> None:
    """Fresh compact mode still runs a capped recall when the user asks a memory question."""
    profile_root = tmp_path / "profile"
    profile_root.mkdir()
    (profile_root / "SOUL.md").write_text("# SOUL")
    (profile_root / "AGENTS.md").write_text("# AGENTS")
    (profile_root / "MEMORY.md").write_text("We value kindness.")

    builder = _make_builder_with_profile_root(tmp_path, profile_root)
    mgr = builder.memory_factory("chat-1")
    fb = mgr._file_backend
    assert fb is not None
    fb.retain([MemoryItem(content="We agreed on Postgres.", tags=["memory"])])

    record = SessionRecord(
        chat_id="chat-1",
        session_number=1,
        session_id="session-1",
        model="swe-1-7",
        persona="test-pilot",
        cwd=str(tmp_path),
        created_at=time.time(),
        updated_at=time.time(),
        turn_number=5,
        cumulative_metrics={"total_tokens": 950},
        last_turn_metrics={"input_tokens": 950},
    )
    builder.config.engine.context_window = 1000

    calls: list[tuple[str, dict[str, Any]]] = []

    def fake_recall_context(
        self, user_message: str, model: str | None = None, **kwargs: Any
    ) -> RecallResult:
        calls.append((user_message, kwargs))
        return RecallResult(
            text="## Recalled\n\nWe agreed on Postgres.",
            truncated=False,
            memory_path=None,
            limit=0,
            loaded=20,
            total=20,
        )

    monkeypatch.setattr(MemoryManager, "recall_context", fake_recall_context)

    pctx = builder.build_follow_up(
        "chat-1", "do you remember what we decided about the database?", record=record
    )
    assert pctx.force_new_session
    assert "## Recalled" in pctx.prompt
    assert calls
    assert calls[0][1].get("max_chars") == builder.config.harness.memory.fresh_recall_max_chars


def test_build_follow_up_fresh_runs_tiny_recall_without_trigger(
    tmp_path: Path, monkeypatch
) -> None:
    """Fresh compact mode runs a tiny capped recall for ordinary follow-ups."""
    profile_root = tmp_path / "profile"
    profile_root.mkdir()
    (profile_root / "SOUL.md").write_text("# SOUL")
    (profile_root / "AGENTS.md").write_text("# AGENTS")
    (profile_root / "MEMORY.md").write_text("We value kindness.")

    builder = _make_builder_with_profile_root(tmp_path, profile_root)

    record = SessionRecord(
        chat_id="chat-1",
        session_number=1,
        session_id="session-1",
        model="swe-1-7",
        persona="test-pilot",
        cwd=str(tmp_path),
        created_at=time.time(),
        updated_at=time.time(),
        turn_number=5,
        cumulative_metrics={"total_tokens": 950},
        last_turn_metrics={"input_tokens": 950},
    )
    builder.config.engine.context_window = 1000

    calls: list[tuple[str, dict[str, Any]]] = []

    def fake_recall_context(
        self, user_message: str, model: str | None = None, **kwargs: Any
    ) -> RecallResult:
        calls.append((user_message, kwargs))
        return RecallResult(text="", truncated=False, memory_path=None, limit=0, loaded=0, total=0)

    monkeypatch.setattr(MemoryManager, "recall_context", fake_recall_context)

    pctx = builder.build_follow_up("chat-1", "how are you?", record=record)
    assert pctx.force_new_session
    assert "## Recalled" not in pctx.prompt
    assert calls
    assert calls[0][1].get("max_chars") == builder.config.harness.memory.fresh_auto_recall_max_chars
    assert calls[0][1].get("include_short_term") is False


def test_build_follow_up_fresh_ignores_small_mode_recall_knobs(tmp_path: Path, monkeypatch) -> None:
    """Fresh compact mode keeps its own auto-recall cap; small-mode knobs don't apply."""
    profile_root = tmp_path / "profile"
    profile_root.mkdir()
    (profile_root / "SOUL.md").write_text("# SOUL")
    (profile_root / "AGENTS.md").write_text("# AGENTS")
    (profile_root / "MEMORY.md").write_text("We value kindness.")

    builder = _make_builder_with_profile_root(tmp_path, profile_root)
    builder.config.harness.memory.recall_small_mode_chars = 33
    builder.config.harness.memory.recall_floor_chars = 77

    record = SessionRecord(
        chat_id="chat-1",
        session_number=1,
        session_id="session-1",
        model="swe-1-7",
        persona="test-pilot",
        cwd=str(tmp_path),
        created_at=time.time(),
        updated_at=time.time(),
        turn_number=5,
        cumulative_metrics={"total_tokens": 950},
        last_turn_metrics={"input_tokens": 950},
    )
    builder.config.engine.context_window = 1000

    calls: list[tuple[str, dict[str, Any]]] = []

    def fake_recall_context(
        self, user_message: str, model: str | None = None, **kwargs: Any
    ) -> RecallResult:
        calls.append((user_message, kwargs))
        return RecallResult(text="", truncated=False, memory_path=None, limit=0, loaded=0, total=0)

    monkeypatch.setattr(MemoryManager, "recall_context", fake_recall_context)

    pctx = builder.build_follow_up("chat-1", "how are you?", record=record)
    assert pctx.force_new_session
    assert calls
    assert calls[0][1].get("max_chars") == builder.config.harness.memory.fresh_auto_recall_max_chars
    assert calls[0][1].get("include_short_term") is False


def test_build_follow_up_fresh_recalls_on_indirect_question(tmp_path: Path, monkeypatch) -> None:
    """Fresh compact mode also runs a capped recall for indirect memory questions."""
    profile_root = tmp_path / "profile"
    profile_root.mkdir()
    (profile_root / "SOUL.md").write_text("# SOUL")
    (profile_root / "AGENTS.md").write_text("# AGENTS")
    (profile_root / "MEMORY.md").write_text("We value kindness.")

    builder = _make_builder_with_profile_root(tmp_path, profile_root)
    mgr = builder.memory_factory("chat-1")
    fb = mgr._file_backend
    assert fb is not None
    fb.retain([MemoryItem(content="We agreed on Postgres.", tags=["memory"])])

    record = SessionRecord(
        chat_id="chat-1",
        session_number=1,
        session_id="session-1",
        model="swe-1-7",
        persona="test-pilot",
        cwd=str(tmp_path),
        created_at=time.time(),
        updated_at=time.time(),
        turn_number=5,
        cumulative_metrics={"total_tokens": 950},
        last_turn_metrics={"input_tokens": 950},
    )
    builder.config.engine.context_window = 1000

    calls: list[tuple[str, dict[str, Any]]] = []

    def fake_recall_context(
        self, user_message: str, model: str | None = None, **kwargs: Any
    ) -> RecallResult:
        calls.append((user_message, kwargs))
        return RecallResult(
            text="## Recalled\n\nWe agreed on Postgres.",
            truncated=False,
            memory_path=None,
            limit=0,
            loaded=20,
            total=20,
        )

    monkeypatch.setattr(MemoryManager, "recall_context", fake_recall_context)

    pctx = builder.build_follow_up("chat-1", "where were we on the database?", record=record)
    assert pctx.force_new_session
    assert "## Recalled" in pctx.prompt
    assert "memory_recall(query, tags)" in pctx.prompt
    assert calls
    assert calls[0][1].get("max_chars") == builder.config.harness.memory.fresh_recall_max_chars


def test_chars_per_token_prefers_live_calibration(tmp_path: Path) -> None:
    """_chars_per_token calibrates from last-turn prompt_chars / input_tokens."""
    builder = _make_builder(tmp_path)
    record = SessionRecord(
        chat_id="chat-1",
        session_number=1,
        session_id="session-1",
        model="swe-1-7",
        persona="test-pilot",
        cwd=str(tmp_path),
        created_at=time.time(),
        updated_at=time.time(),
        turn_number=1,
        last_turn_metrics={"input_tokens": 1000, "prompt_chars": 3500},
    )
    assert builder._chars_per_token("swe-1-7", record) == 3.5

    # Below the minimum prompt length, the hand table is used instead.
    record.last_turn_metrics = {"input_tokens": 1000, "prompt_chars": 50}
    assert builder._chars_per_token("swe-1-7", record) == 3.5

    # Unknown model with calibration data uses the calibrated ratio.
    record.last_turn_metrics = {"input_tokens": 1000, "prompt_chars": 4000}
    assert builder._chars_per_token("custom-model-v1", record) == 4.0

    # Calibration disabled falls back to the table/fallback.
    builder.config.harness.proactive_calibration_enabled = False
    record.last_turn_metrics = {"input_tokens": 1000, "prompt_chars": 4000}
    assert builder._chars_per_token("swe-1-7", record) == 3.5


def test_chars_per_token_prefers_first_turn_metrics(tmp_path: Path) -> None:
    """_chars_per_token prefers the session's first-turn calibration sample."""
    builder = _make_builder(tmp_path)
    record = SessionRecord(
        chat_id="chat-1",
        session_number=1,
        session_id="session-1",
        model="swe-1-7",
        persona="test-pilot",
        cwd=str(tmp_path),
        created_at=time.time(),
        updated_at=time.time(),
        turn_number=3,
        first_turn_metrics={"input_tokens": 1000, "prompt_chars": 5000},
        # A later turn on an established session: input_tokens has accumulated
        # history, so the ratio collapses below the trusted range.
        last_turn_metrics={"input_tokens": 40000, "prompt_chars": 4000},
    )
    assert builder._chars_per_token("swe-1-7", record) == 5.0

    # When the first-turn sample is unusable, a valid last-turn sample wins.
    record.first_turn_metrics = {"input_tokens": 1000, "prompt_chars": 50}
    record.last_turn_metrics = {"input_tokens": 1000, "prompt_chars": 2000}
    assert builder._chars_per_token("swe-1-7", record) == 2.0


def test_proactive_sizing_uses_calibrated_chars_per_token(tmp_path: Path) -> None:
    """_estimate_next_prompt_tokens uses the live-calibrated ratio."""
    builder = _make_builder(tmp_path)
    record = SessionRecord(
        chat_id="chat-1",
        session_number=1,
        session_id="session-1",
        model="swe-1-7",
        persona="test-pilot",
        cwd=str(tmp_path),
        created_at=time.time(),
        updated_at=time.time(),
        turn_number=1,
        last_turn_metrics={"input_tokens": 1000, "prompt_chars": 4000, "output_tokens": 0},
    )
    estimate = builder._estimate_next_prompt_tokens("chat-1", record, "hello")
    assert estimate["chars_per_token"] == 4.0
    assert estimate["short_term"] == int(builder.config.harness.memory.max_short_term_chars / 4.0)
    assert estimate["last_total"] == 1000


def test_prompt_chars_recorded_in_turn_metrics(tmp_path: Path) -> None:
    """Turn metrics include the length of the prompt sent to the engine."""
    import threading

    from diploid_agent.config import Config, DiploidConfig, PersonaConfig
    from diploid_agent.metrics import MetricsCollector
    from diploid_agent.runtime.metrics import RuntimeMetrics

    metrics = RuntimeMetrics(
        metrics=MetricsCollector(),
        store={},
        lock=threading.RLock(),
        config=Config(
            diploid=DiploidConfig(bin="/bin/echo"),
            persona=PersonaConfig(name="test", profile_root=tmp_path),
            harness=HarnessConfig(session_store_path=tmp_path / "sessions.jsonl"),
        ),
        engine_fn=lambda: None,
        instance_started_at=0.0,
        plugins_fn=lambda: None,
        context_builder_fn=lambda: None,
        notifier_fn=lambda: None,
    )
    result = metrics._record_turn_metrics(
        "chat-1", 1, "swe-1-7", {"input_tokens": 100}, 0.5, prompt_chars=350
    )
    assert result["prompt_chars"] == 350


def test_build_first_compact_uses_identity_anchor_without_budget(tmp_path: Path) -> None:
    """Compact first prompts use the linked identity anchor even without a wake budget."""
    builder = _make_builder(tmp_path)
    builder.config.harness.wake_context_token_budget = 0

    record = SessionRecord(
        chat_id="chat-1",
        session_number=1,
        session_id="session-1",
        model="swe-1-7",
        persona="test-pilot",
        cwd=str(tmp_path),
        created_at=time.time() - 600,
        updated_at=time.time() - 120,
        turn_number=3,
        last_stop_reason="timeout",
    )

    pctx = builder.build_first(
        "chat-1",
        "Continue.",
        record=record,
        rehydrated=True,
        rehydration_reason=RehydrationReason.TIMEOUT,
    )
    assert pctx.compact
    assert "You are test-pilot" in pctx.prompt
    assert "I am **Test Pilot**" not in pctx.prompt


def test_prompt_blocks_deny_slot(tmp_path: Path) -> None:
    """A prompt_blocks denylist suppresses non-required slots."""
    builder = _make_builder(tmp_path)
    builder.metrics["chat-1"] = {
        "cumulative": {
            "turns": 5,
            "total_tokens": 1000,
            "input_tokens": 600,
            "output_tokens": 400,
            "latency_seconds": 10.0,
        }
    }
    builder.config.harness.metrics.expose_in_prompt = True
    builder.config.harness.prompt_blocks.deny = ["metrics"]

    pctx = builder.build_first("chat-1", "hello", record=None)
    assert "Cumulative usage" not in pctx.prompt
    assert "## Cumulative usage" not in pctx.prompt
    assert not pctx.slots.get("metrics")


def test_trim_slots_drops_only_listed_steps(tmp_path: Path) -> None:
    """Tiered trim clears each step's slots but never touches protected slots."""
    builder = _make_builder(tmp_path)
    slots = {
        "identity": ["id"],
        "system_notice": ["notice"],
        "user": ["hello"],
        "metrics": ["m"],
        "memory": ["mem " * 2000],
        "recall": ["recall " * 2000],
        "working_memory": ["wm"],
        "self_narrative": ["soul"],
        "body": ["body"],
    }
    budget = 50  # fits once memory+recall are gone, soul slots untouched

    trimmed, _prompt = builder._trim_slots_to_budget(slots, None, budget)

    assert trimmed["metrics"] == []
    assert trimmed["memory"] == []
    assert trimmed["recall"] == []
    # protected soul slots survive every tier
    assert trimmed["self_narrative"] == ["soul"]
    assert trimmed["body"] == ["body"]


def test_trim_slots_last_resort_sweeps_soul_slots(tmp_path: Path) -> None:
    """When protected slots alone exceed the budget, non-required slots are swept."""
    builder = _make_builder(tmp_path)
    slots = {
        "identity": ["id"],
        "system_notice": ["notice"],
        "user": ["hello"],
        "self_narrative": ["soul " * 5000],
        "body": ["body " * 5000],
        "metrics": ["m"],
        "memory": ["mem"],
    }

    trimmed, prompt = builder._trim_slots_to_budget(slots, None, 10)

    assert trimmed["self_narrative"] == []
    assert trimmed["body"] == []
    assert trimmed["metrics"] == []
    assert trimmed["memory"] == []
    # PROMPT_REQUIRED slots always survive, even at last resort
    assert trimmed["identity"] == ["id"]
    assert trimmed["system_notice"] == ["notice"]
    assert trimmed["user"] == ["hello"]
    assert "soul" not in prompt


_SLOT_TIERS_BASELINE = Path(__file__).parent / "fixtures" / "slot_tiers_baseline.json"


def test_slot_tiers_derive_legacy_constants() -> None:
    """Derived constants match the pre-unification hardcoded values.

    The baseline was captured from the old SOUL_SLOTS / PROMPT_REQUIRED_SLOTS /
    PROTECTED_SLOTS / WAKE_TRIM_STEPS before the SLOT_TIERS refactor. The only
    approved delta: ``working_memory`` is promoted to never-shed T0, so it
    leaves trim step 3 and joins PROTECTED_SLOTS.
    """
    baseline = json.loads(_SLOT_TIERS_BASELINE.read_text())

    assert ContextBuilder.SOUL_SLOTS == frozenset(baseline["SOUL_SLOTS"])
    assert ContextBuilder.PROMPT_REQUIRED_SLOTS == frozenset(baseline["PROMPT_REQUIRED_SLOTS"])
    assert ContextBuilder.WAKE_TRIM_STEPS == [
        frozenset(slot for slot in step if slot != "working_memory")
        for step in baseline["WAKE_TRIM_STEPS"]
    ]
    assert ContextBuilder.PROTECTED_SLOTS == frozenset(baseline["PROTECTED_SLOTS"]) | {
        "working_memory"
    }


def test_slot_tiers_table_matches_legacy_classification() -> None:
    """Every slot's table entry matches its legacy tier/force_inject/required flags."""
    baseline = json.loads(_SLOT_TIERS_BASELINE.read_text())

    legacy_tier: dict[str, int] = {slot: 0 for slot in baseline["PROTECTED_SLOTS"]}
    for tier, step in enumerate(baseline["WAKE_TRIM_STEPS"], start=1):
        for slot in step:
            legacy_tier[slot] = tier
    # The one approved behavior change.
    legacy_tier["working_memory"] = 0

    assert set(ContextBuilder.SLOT_TIERS) == set(legacy_tier)
    for slot, spec in ContextBuilder.SLOT_TIERS.items():
        assert spec.tier == legacy_tier[slot]
        assert spec.force_inject == (slot in baseline["SOUL_SLOTS"])
        assert spec.required == (slot in baseline["PROMPT_REQUIRED_SLOTS"])


def test_every_rendered_slot_has_a_tier() -> None:
    """Every slot in PROMPT_SLOT_ORDER has a SLOT_TIERS entry."""
    assert set(ContextBuilder.PROMPT_SLOT_ORDER) <= set(ContextBuilder.SLOT_TIERS)


def test_working_memory_is_never_shed() -> None:
    """working_memory is T0/protected but not force-injected."""
    assert ContextBuilder.SLOT_TIERS["working_memory"].tier == 0
    assert "working_memory" in ContextBuilder.PROTECTED_SLOTS
    assert "working_memory" not in ContextBuilder.SOUL_SLOTS
    assert all("working_memory" not in step for step in ContextBuilder.WAKE_TRIM_STEPS)


def test_trim_slots_preserves_working_memory(tmp_path: Path) -> None:
    """working_memory survives every tiered trim step."""
    builder = _make_builder(tmp_path)
    slots = {
        "identity": ["id"],
        "system_notice": ["notice"],
        "user": ["hello"],
        "metrics": ["m"],
        "memory": ["mem " * 2000],
        "recall": ["recall " * 2000],
        "working_memory": ["wm"],
    }

    trimmed, _prompt = builder._trim_slots_to_budget(slots, None, 50)

    assert trimmed["metrics"] == []
    assert trimmed["memory"] == []
    assert trimmed["recall"] == []
    assert trimmed["working_memory"] == ["wm"]


def test_trim_slots_last_resort_still_sweeps_working_memory(tmp_path: Path) -> None:
    """T0-but-not-required slots are swept when protected slots alone exceed the budget."""
    builder = _make_builder(tmp_path)
    slots = {
        "identity": ["id"],
        "system_notice": ["notice"],
        "user": ["hello"],
        "self_narrative": ["soul " * 5000],
        "working_memory": ["wm"],
    }

    trimmed, _prompt = builder._trim_slots_to_budget(slots, None, 10)

    assert trimmed["working_memory"] == []
    assert trimmed["self_narrative"] == []
    assert trimmed["identity"] == ["id"]
    assert trimmed["user"] == ["hello"]


def test_prompt_blocks_caps_slot(tmp_path: Path) -> None:
    """A prompt_blocks cap trims an over-long slot."""
    profile_root = tmp_path / "profile"
    profile_root.mkdir()
    (profile_root / "SOUL.md").write_text("# SOUL")
    (profile_root / "AGENTS.md").write_text("# AGENTS")
    (profile_root / "MEMORY.md").write_text(
        "We value kindness.\n\n"
        "This is a much longer paragraph that should be trimmed by the prompt_blocks cap."
    )

    builder = _make_builder_with_profile_root(tmp_path, profile_root)
    builder.config.harness.prompt_blocks.caps = {"memory": 60}

    pctx = builder.build_first("chat-1", "hello", record=None)
    # The memory slot is capped; the long tail is gone.
    assert "should be trimmed" not in pctx.prompt
    assert "We value kindness" in pctx.prompt


def test_prompt_budget_caps_matching_slot(tmp_path: Path) -> None:
    """A prompt_budget entry truncates the matching slot to the cap."""
    builder = _make_builder(tmp_path)
    builder.config.harness.prompt_budget = {"memory": 10}
    slots = {
        "identity": ["id"],
        "memory": ["x" * 100],
        "user": ["hello"],
    }

    out = builder._apply_prompt_blocks(slots, False)

    # A single unbroken word has no boundary to cut on; the marker still
    # records that the slot was trimmed.
    assert out["memory"] == ["x" * 9 + "…"]
    assert len(out["memory"][0]) <= 10
    # Uncapped slots are untouched.
    assert out["identity"] == ["id"]
    assert out["user"] == ["hello"]


def test_prompt_budget_cut_prefers_word_boundary(tmp_path: Path) -> None:
    """Budget trims never slice mid-word; the tail shows a marker."""
    builder = _make_builder(tmp_path)
    builder.config.harness.prompt_budget = {"memory": 30}
    slots = {"memory": ["alpha beta gamma delta epsilon zeta"]}

    out = builder._apply_prompt_blocks(slots, False)

    assert out["memory"] == ["alpha beta gamma delta…"]


def test_prompt_budget_cut_prefers_line_boundary(tmp_path: Path) -> None:
    """A boundary cut uses the last newline when the tail has no word break."""
    builder = _make_builder(tmp_path)
    builder.config.harness.prompt_budget = {"memory": 40}
    slots = {"memory": ["line one\nline two\n" + "x" * 30]}

    out = builder._apply_prompt_blocks(slots, False)

    assert out["memory"] == ["line one\nline two…"]


def test_prompt_budget_empty_default_leaves_slots_untouched(tmp_path: Path) -> None:
    """The default empty prompt_budget preserves current behavior."""
    builder = _make_builder(tmp_path)
    slots = {"memory": ["x" * 100], "user": ["hello"]}

    out = builder._apply_prompt_blocks({k: list(v) for k, v in slots.items()}, False)

    assert out == slots


def test_prompt_budget_ignores_unknown_slot_names(tmp_path: Path) -> None:
    """Budget entries for unknown/absent slots are ignored silently."""
    builder = _make_builder(tmp_path)
    builder.config.harness.prompt_budget = {"nonexistent_slot": 5}
    slots = {"memory": ["x" * 100], "user": ["hello"]}

    out = builder._apply_prompt_blocks(slots, False)

    assert out["memory"] == ["x" * 100]
    assert out["user"] == ["hello"]


def test_prompt_budget_deny_still_wins(tmp_path: Path) -> None:
    """A prompt_blocks deny removes the slot even when prompt_budget caps it."""
    builder = _make_builder(tmp_path)
    builder.config.harness.prompt_blocks.deny = ["metrics"]
    builder.config.harness.prompt_budget = {"metrics": 10, "memory": 10}
    slots = {
        "identity": ["id"],
        "metrics": ["m" * 100],
        "memory": ["x" * 100],
        "user": ["hello"],
    }

    out = builder._apply_prompt_blocks(slots, False)

    assert "metrics" not in out
    assert out["memory"] == ["x" * 9 + "…"]


def test_prompt_budget_min_with_plugin_max_prompt_chars(tmp_path: Path) -> None:
    """The tighter of prompt_budget and the plugin's max_prompt_chars wins."""
    cfg = PluginConfig(
        name="mood",
        enabled=True,
        state_file="mood.json",
        prompt_slot="body",
        prompt_template="Mood: {mood}",
        max_prompt_chars=60,
    )
    builder = _make_builder_with_plugins(tmp_path, [cfg])
    chat_dir = tmp_path / "sessions" / "chat-1"
    chat_dir.mkdir(parents=True, exist_ok=True)
    (chat_dir / "mood.json").write_text(json.dumps({"mood": "x" * 500}))

    # Budget tighter than the plugin cap: the budget truncates the slot on
    # the last word boundary inside the window and marks the cut.
    builder.config.harness.prompt_budget = {"body": 30}
    pctx = builder.build_first("chat-1", "hello", record=None)
    assert pctx.slots.get("body") == ["Mood:…"]

    # Plugin cap tighter than the budget: the plugin cap still binds.
    builder.config.harness.prompt_budget = {"body": 400}
    pctx = builder.build_first("chat-1", "hello", record=None)
    assert pctx.slots.get("body") == ["Mood:…"]


def test_interrupted_turn_anchor_skips_empty_partial() -> None:
    """An empty partial turn produces no interrupted-turn anchor."""
    assert ContextBuilder.interrupted_turn_anchor(None, None) is None


def test_interrupted_turn_anchor_format(tmp_path: Path) -> None:
    """The interrupted-turn anchor carries intent, side effect, and partial text."""
    builder = _make_builder(tmp_path)
    partial = PartialTurn(
        chat_id="chat-1",
        session_number=1,
        turn_number=5,
        user_message="Sort the list by date",
        message_text="Here is the sorted list:\n\n- 2024-01-01",
        thought_text="I should sort by date",
        current_intent="Sort the list by date",
        last_side_effect="list_files (running)",
        last_side_effect_at=time.time(),
    )

    anchor = builder.interrupted_turn_anchor(partial, RehydrationReason.STALE)
    assert anchor is not None
    assert "interrupted" in anchor.lower()
    assert "(stale)" in anchor
    assert "Current intent: Sort the list by date" in anchor
    assert "Last activity: list_files (running)" in anchor
    assert "Here is the sorted list:" in anchor
    assert "I should sort by date" in anchor


def test_interrupted_turn_anchor_shows_tool_trace(tmp_path: Path) -> None:
    """The anchor renders the side-effect trace without arguments or outputs."""
    builder = _make_builder(tmp_path)
    partial = PartialTurn(
        chat_id="chat-1",
        session_number=1,
        turn_number=5,
        user_message="Sort the list by date",
        message_text="Here is the sorted list:",
        current_intent="Sort the list by date",
        side_effects=[
            {"title": "list_files", "status": "completed", "at": time.time() - 10},
            {"title": "sort_items", "status": "running", "at": time.time() - 2},
        ],
    )

    anchor = builder.interrupted_turn_anchor(partial, RehydrationReason.STALE)
    assert anchor is not None
    assert "Tool trace before interruption:" in anchor
    assert "list_files (completed)" in anchor
    assert "sort_items (running)" in anchor


def test_interrupted_turn_anchor_caps_long_message(tmp_path: Path) -> None:
    """A very long partial message is capped to the configured limit."""
    builder = _make_builder(tmp_path)
    builder.config.harness.interrupted_turn_message_cap = 20
    partial = PartialTurn(
        chat_id="chat-1",
        session_number=1,
        turn_number=5,
        user_message="Write a long story",
        message_text="word " * 100,
        current_intent="Write a long story",
    )

    anchor = builder.interrupted_turn_anchor(partial, RehydrationReason.TIMEOUT)
    assert anchor is not None
    assert "word word word" in anchor
    assert "[... truncated ...]" in anchor
    assert len(anchor) < len(partial.message_text)


def test_build_first_includes_interrupted_turn(tmp_path: Path) -> None:
    """A rehydrated first prompt injects the interrupted-turn anchor."""
    builder = _make_builder(tmp_path)
    partial = PartialTurn(
        chat_id="chat-1",
        session_number=1,
        turn_number=5,
        user_message="Continue the plan",
        message_text="We need to finish the design",
        current_intent="Continue the plan",
        last_side_effect="subagent dispatch (completed)",
        last_side_effect_at=time.time(),
    )
    interrupted = builder.interrupted_turn_anchor(partial, RehydrationReason.STALE)
    assert interrupted is not None

    pctx = builder.build_first(
        "chat-1",
        "Continue.",
        record=None,
        rehydrated=True,
        interrupted_turn=interrupted,
    )

    assert interrupted in pctx.prompt
    assert pctx.slots.get("continuation")
    assert any(interrupted in part for part in pctx.slots["continuation"])


def test_build_first_appends_interrupted_turn_to_continuation_anchor(tmp_path: Path) -> None:
    """Both the continuation anchor and the interrupted-turn anchor appear in order."""
    builder = _make_builder(tmp_path)
    partial = PartialTurn(
        chat_id="chat-1",
        session_number=1,
        turn_number=5,
        user_message="Implement the fix",
        message_text="I have started the fix",
        current_intent="Implement the fix",
    )
    interrupted = builder.interrupted_turn_anchor(partial, RehydrationReason.TRANSPORT_ERROR)
    continuation = "The user said Continue."

    pctx = builder.build_first(
        "chat-1",
        "Continue.",
        record=None,
        rehydrated=True,
        continuation_anchor=continuation,
        interrupted_turn=interrupted,
    )

    assert pctx.slots.get("continuation") == [continuation, interrupted]
    assert continuation in pctx.prompt
    assert interrupted in pctx.prompt


def test_build_follow_up_fresh_resets_cache_dedups_notice_and_applies_wake_budget(
    tmp_path: Path,
) -> None:
    """A forced fresh follow-up reloads persona MEMORY.md, deduplicates the notice, and applies wake_budget."""
    profile_root = tmp_path / "profile"
    profile_root.mkdir()
    (profile_root / "SOUL.md").write_text("# SOUL")
    (profile_root / "AGENTS.md").write_text("# AGENTS")
    (profile_root / "MEMORY.md").write_text("Durable persona fact.")

    builder = _make_builder_with_profile_root(tmp_path, profile_root)
    builder.config.harness.wake_context_token_budget = 500
    builder.config.engine.context_window = 1000

    # Prime mtime cache via an initial turn.
    first = builder.build_first("chat-1", "hello", record=None)
    assert "Durable persona fact." in first.prompt

    record = SessionRecord(
        chat_id="chat-1",
        session_number=1,
        session_id="session-1",
        model="swe-1-7",
        persona="test-pilot",
        cwd=str(tmp_path),
        created_at=time.time(),
        updated_at=time.time(),
        turn_number=5,
        cumulative_metrics={"total_tokens": 950},
        last_turn_metrics={"input_tokens": 950},
    )
    pctx = builder.build_follow_up("chat-1", "next question", record=record)
    assert pctx.force_new_session
    assert pctx.prompt.count("Fresh ACP session for context pressure.") == 1
    assert "[Wake context budget:" in pctx.prompt
    assert "Durable persona fact." in pctx.prompt


def test_trim_slots_drops_skills_and_cron_before_soul_slots(tmp_path: Path) -> None:
    builder = _make_builder(tmp_path)
    slots = {
        "identity": ["id"],
        "system_notice": ["notice"],
        "user": ["hello"],
        "metrics": ["m"],
        "memory": ["mem"],
        "recall": ["rec"],
        "skills": ["skill " * 2000],
        "cron": ["cron " * 2000],
        "self_narrative": ["soul"],
        "body": ["body"],
    }
    trimmed, _prompt = builder._trim_slots_to_budget(slots, None, 50)
    assert trimmed["skills"] == []
    assert trimmed["cron"] == []
    assert trimmed["self_narrative"] == ["soul"]
    assert trimmed["body"] == ["body"]


def test_wake_budget_preserves_plugin_system_notices(tmp_path: Path, monkeypatch) -> None:
    builder = _make_builder(tmp_path)
    builder.config.harness.wake_context_token_budget = 800
    orig_fill = builder.plugin_manager.fill_prompt_slots

    def fake_fill(chat_id, slots, **kwargs):
        orig_fill(chat_id, slots, **kwargs)
        slots["system_notice"].append("[Plugin notice: keep me]")

    monkeypatch.setattr(builder.plugin_manager, "fill_prompt_slots", fake_fill)

    record = SessionRecord(
        chat_id="chat-1",
        session_number=1,
        session_id="session-1",
        model="swe-1-7",
        persona="test-pilot",
        cwd=str(tmp_path),
        created_at=time.time(),
        updated_at=time.time(),
        turn_number=3,
    )
    pctx = builder.build_first(
        "chat-1",
        "hello",
        record=record,
        rehydrated=True,
        rehydration_reason=RehydrationReason.TIMEOUT,
    )
    assert "[Wake context budget:" in pctx.prompt
    assert "[Plugin notice: keep me]" in pctx.prompt


def test_token_estimator_prefers_fresh_server_used(tmp_path: Path) -> None:
    from diploid_agent.context.token_estimator import TokenEstimator
    from diploid_agent.context_window import ContextWindowResolution

    config = _make_config(tmp_path)
    res = ContextWindowResolution(
        model="swe-1-7",
        session_id="s1",
        tokens=100_000,
        source="server",
        server_usage={"used": 42_000, "size": 100_000},
        server_usage_state="fresh",
        server_usage_fresh=True,
        server_used=42_000,
    )
    est = TokenEstimator(config, context_window_resolver=lambda _rec: res)
    record = SessionRecord(
        chat_id="chat-1",
        session_number=1,
        session_id="s1",
        model="swe-1-7",
        persona="test-pilot",
        cwd=str(tmp_path),
        created_at=0.0,
        updated_at=0.0,
        last_turn_metrics={"input_tokens": 500, "output_tokens": 100},
    )
    out = est.estimate_next_prompt_tokens(record, "hello")
    assert out["last_total"] == 42_000


def test_reply_quote_small_limit_stays_within_budget(tmp_path: Path) -> None:
    builder = _make_builder(tmp_path)
    trimmed = builder.trim_reply_quote_to("a" * 100, 15)
    assert trimmed == "a" * 15
    assert len(trimmed) == 15
    assert builder.trim_reply_quote_to("a" * 100, 0) == ""
    assert builder.trim_reply_quote_to("a" * 100, -5) == ""


# --------------------------------------------------------------- render matrix
#
# The injection-dedup wave's safety case: in every soul mode, no byte-class
# the design guarantees may be absent from the rendered prompt, flag-enabled
# dedup keeps shared content single-rendered, and prompt_budget caps bind.
# These tests drive the real soul plugins (diploid_plugins) against fixture
# session files, so the assertions cover the full plugin → slot → prompt path.

_MATRIX_SELF_STATE_PERSONAL = "I am resuming mid-matrix, holding the dedup thread."
_MATRIX_NEXT_SELF = "Resume the render-matrix assertions next wake."
_MATRIX_WM_INTENT = "finish the render matrix"
_MATRIX_WM_BUDGET = 70
_MATRIX_RECALL_TEXT = "MATRIX RECALL TEXT"
_MATRIX_CHAT_MEMORY = "We agreed on the matrix."


def _matrix_session_files(tmp_path: Path) -> Path:
    """Write the per-chat session files the soul slots render from.

    The surface's ``## Personal`` section and ``- Next self:`` trailer echo
    ``chat_self_state.md`` — exactly what ``BridgeManager.write_handoff``
    produces — so the self_state_pointer dedup is measurable by counting.
    """
    chat_dir = tmp_path / "sessions" / "chat-1"
    chat_dir.mkdir(parents=True, exist_ok=True)
    (chat_dir / "chat_self_state.md").write_text(
        f"{_MATRIX_SELF_STATE_PERSONAL}\n\n## next-self\n\n{_MATRIX_NEXT_SELF}\n",
        encoding="utf-8",
    )
    (chat_dir / "chat_surface.md").write_text(
        "# SURFACE — 2026-12-30\n\n"
        "## Personal\n\n"
        f"{_MATRIX_SELF_STATE_PERSONAL}\n\n"
        "## Where We Left Off\n\n"
        "- user asked: run the render matrix\n"
        "- Continuing: matrix assertions in flight\n"
        f"- Next self: {_MATRIX_NEXT_SELF}\n"
        "- Body: here and settled\n",
        encoding="utf-8",
    )
    (chat_dir / "chat_body_state.json").write_text(
        json.dumps({"gaze": "on the matrix", "skin_warmth": 0.6, "updated_at": time.time()}),
        encoding="utf-8",
    )
    (chat_dir / "chat_working_memory.json").write_text(
        json.dumps(
            {
                "intent": _MATRIX_WM_INTENT,
                "plan": ["assert slots", "run gates"],
                "open_questions": ["is the floor bounded?"],
                "notes": [],
            }
        ),
        encoding="utf-8",
    )
    return chat_dir


def _matrix_plugins() -> list[PluginConfig]:
    """The real soul-slot plugins, with the dedup pointer features enabled."""
    return [
        PluginConfig(
            name="self_state",
            enabled=True,
            module="diploid_plugins.self_state",
            prompt_slot="self_state",
            state_file="chat_self_state.md",
            prompt_order=10,
        ),
        PluginConfig(
            name="bridge",
            enabled=True,
            module="diploid_plugins.bridge",
            prompt_slot="bridge",
            config={"self_state_pointer": True},
            prompt_order=20,
        ),
        PluginConfig(
            name="body",
            enabled=True,
            module="diploid_plugins.body",
            prompt_slot="body",
            state_file="chat_body_state.json",
            prompt_order=30,
        ),
        PluginConfig(
            name="working_memory",
            enabled=True,
            module="diploid_plugins.working_memory",
            prompt_slot="working_memory",
            state_file="chat_working_memory.json",
            prompt_order=40,
        ),
    ]


def _matrix_builder(
    tmp_path: Path,
    *,
    recall_on_follow_up: bool = True,
    recall_small_mode_chars: int | None = 321,
    recall_floor_chars: int = 0,
) -> ContextBuilder:
    """A builder with the soul plugin set, recall knobs, and a slot budget."""
    _matrix_session_files(tmp_path)
    builder = _make_builder_with_plugins(tmp_path, _matrix_plugins())
    builder.config.harness.memory.recall_on_follow_up = recall_on_follow_up
    builder.config.harness.memory.recall_small_mode_chars = recall_small_mode_chars
    builder.config.harness.memory.recall_floor_chars = recall_floor_chars
    builder.config.harness.prompt_budget = {"working_memory": _MATRIX_WM_BUDGET}
    return builder


def _matrix_record(tmp_path: Path, **overrides: Any) -> SessionRecord:
    """A low-pressure record: no context window, early turn → "normal" mode."""
    kwargs: dict[str, Any] = {
        "chat_id": "chat-1",
        "session_number": 1,
        "session_id": "session-1",
        "model": "swe-1-7",
        "persona": "test-pilot",
        "cwd": str(tmp_path),
        "created_at": time.time(),
        "updated_at": time.time(),
        "turn_number": 1,
    }
    kwargs.update(overrides)
    return SessionRecord(**kwargs)


def _matrix_recall(monkeypatch, text: str = _MATRIX_RECALL_TEXT) -> list[dict[str, Any]]:
    """Stub MemoryManager.recall_context; record kwargs; return truncated text."""
    calls: list[dict[str, Any]] = []

    def fake_recall(
        _self, user_message: str, model: str | None = None, **kwargs: Any
    ) -> RecallResult:
        calls.append({"user_message": user_message, **kwargs})
        return RecallResult(
            text=text,
            truncated=True,
            memory_path=None,
            limit=999,
            loaded=5,
            total=50,
        )

    monkeypatch.setattr(MemoryManager, "recall_context", fake_recall)
    return calls


def _matrix_retain_chat_memory(builder: ContextBuilder) -> None:
    mgr = builder.memory_factory("chat-1")
    fb = mgr._file_backend
    assert fb is not None
    fb.retain([MemoryItem(content=_MATRIX_CHAT_MEMORY, tags=["memory"])])


def _matrix_bump_working_memory(builder: ContextBuilder) -> None:
    """Update working memory via the plugin API so the slot re-renders.

    working_memory is T0 — never shed — but not force-injected, so an
    unchanged block is still skipped by the follow-up change-detection cache.
    Fresh content must render in every mode.
    """
    builder.plugin_manager.event(
        "chat-1", "working_memory", event="update", raw_args="plan second pass"
    )


def _assert_soul_byte_classes(pctx: PromptContext) -> None:
    """Every guaranteed byte-class is present; self_state renders exactly once."""
    prompt = pctx.prompt
    assert pctx.slots.get("self_state"), "self_state slot empty"
    assert pctx.slots.get("bridge"), "bridge slot empty"
    assert pctx.slots.get("body"), "body slot empty"
    assert "## State I am resuming from" in prompt
    # The bridge pointer replaces the Personal echo — self_state content
    # appears exactly once even though the surface still carries a copy.
    assert prompt.count(_MATRIX_SELF_STATE_PERSONAL) == 1
    assert prompt.count("self_state carried below (State I am resuming from)") == 1
    # The next-self trailer is dropped from Where We Left Off as well.
    assert prompt.count(_MATRIX_NEXT_SELF) == 1
    assert "- Next self:" not in prompt
    # body_state is a force-injected soul slot.
    assert "Current body state" in prompt
    # working_memory is T0 — present in every mode — and prompt_budget binds.
    wm = "\n\n".join(pctx.slots.get("working_memory") or [])
    assert wm.startswith("## Working memory")
    assert len(wm) <= _MATRIX_WM_BUDGET
    assert _MATRIX_WM_INTENT in prompt
    assert "run gates" not in prompt


def _assert_truncation_notice(pctx: PromptContext, *, compact: bool = False) -> None:
    """The system-notice truncation text survives in every mode.

    The bounded-recall paths recompute ``loaded`` from the returned text, so
    the stable fragments are the phrasing and the recall's own limit.
    """
    for text in ("was trimmed to", "characters (limit: 999)"):
        assert text in pctx.prompt
    assert pctx.notice and "was trimmed to" in pctx.notice
    if compact:
        # Compact mode renders the notice as a one-liner, not a section.
        assert "## System notice" not in pctx.prompt
    else:
        assert "## System notice" in pctx.prompt


def test_render_matrix_normal_mode(tmp_path: Path, monkeypatch) -> None:
    """Normal mode renders every byte-class once; recall is unbounded."""
    builder = _matrix_builder(tmp_path)
    _matrix_retain_chat_memory(builder)
    calls = _matrix_recall(monkeypatch)

    pctx = builder.build_follow_up("chat-1", "where are we?", record=_matrix_record(tmp_path))

    assert not pctx.compact
    assert not pctx.force_new_session
    _assert_soul_byte_classes(pctx)
    _assert_truncation_notice(pctx)
    # Full-recall branch — normal mode applies no small/fresh cap.
    assert calls and calls[0].get("max_chars") is None
    assert "### Recalled" in pctx.prompt
    assert _MATRIX_RECALL_TEXT in pctx.prompt
    assert "### On disk" in pctx.prompt
    assert _MATRIX_CHAT_MEMORY in pctx.prompt
    # No soul-reinjection notice in normal mode.
    assert "Context pressure is high" not in pctx.prompt
    assert "Re-injecting the full soul" not in pctx.prompt


def test_render_matrix_normal_mode_dedups_unchanged_slots(tmp_path: Path, monkeypatch) -> None:
    """A normal follow-up does not re-send byte-classes the session already holds."""
    builder = _matrix_builder(tmp_path)
    _matrix_retain_chat_memory(builder)
    _matrix_recall(monkeypatch)

    builder.build_first("chat-1", "hello", record=None)
    pctx = builder.build_follow_up("chat-1", "and now?", record=_matrix_record(tmp_path))

    # Nothing changed since the first turn — identical content is not sent twice.
    for slot in ("self_state", "bridge", "body", "working_memory", "memory", "chat_memory"):
        assert not pctx.slots.get(slot), f"{slot} re-sent unchanged"
    assert _MATRIX_SELF_STATE_PERSONAL not in pctx.prompt
    assert "Current body state" not in pctx.prompt
    assert "## Working memory" not in pctx.prompt


def test_render_matrix_small_mode(tmp_path: Path, monkeypatch) -> None:
    """Small mode force-injects the soul slots and bounds recall by the cap."""
    builder = _matrix_builder(tmp_path)
    _matrix_retain_chat_memory(builder)
    calls = _matrix_recall(monkeypatch)

    builder.build_first("chat-1", "hello", record=None)
    calls.clear()  # the priming turn also recalls
    _matrix_bump_working_memory(builder)
    pctx = builder.build_follow_up("chat-1", "still there?", record=_small_mode_record(tmp_path))

    assert not pctx.compact
    assert not pctx.force_new_session
    # Nothing changed since build_first — the slots render only because small
    # mode force-injects them.
    _assert_soul_byte_classes(pctx)
    _assert_truncation_notice(pctx)
    assert "Context pressure is high" in pctx.prompt
    # small + recall_on_follow_up → bounded by recall_small_mode_chars.
    assert calls and calls[0].get("max_chars") == 321
    assert _MATRIX_RECALL_TEXT in pctx.prompt
    # Bulk memory classes stay home in small mode.
    assert "generic test memory" not in pctx.prompt
    assert pctx.slots.get("chat_memory") == []


def test_render_matrix_small_mode_recall_floor(tmp_path: Path, monkeypatch) -> None:
    """Small mode with recall off still injects the bounded floor slice."""
    builder = _matrix_builder(
        tmp_path,
        recall_on_follow_up=False,
        recall_small_mode_chars=None,
        recall_floor_chars=77,
    )
    calls = _matrix_recall(monkeypatch)

    builder.build_first("chat-1", "hello", record=None)
    calls.clear()
    _matrix_bump_working_memory(builder)
    pctx = builder.build_follow_up("chat-1", "still there?", record=_small_mode_record(tmp_path))

    _assert_soul_byte_classes(pctx)
    assert "Context pressure is high" in pctx.prompt
    # small + floor → bounded long-term slice, no short-term tail.
    assert calls
    assert calls[0].get("max_chars") == 77
    assert calls[0].get("include_short_term") is False
    assert calls[0].get("max_tokens") == (
        builder.config.harness.memory.fresh_auto_recall_max_results * 150
    )
    assert "### Recalled" in pctx.prompt
    assert _MATRIX_RECALL_TEXT in pctx.prompt
    assert "### Recent turns" not in pctx.prompt


def test_render_matrix_full_mode(tmp_path: Path, monkeypatch) -> None:
    """A rehydrated follow-up re-injects the full soul; recall stays unbounded."""
    builder = _matrix_builder(tmp_path)
    _matrix_retain_chat_memory(builder)
    calls = _matrix_recall(monkeypatch)

    builder.build_first("chat-1", "hello", record=None)
    calls.clear()
    _matrix_bump_working_memory(builder)
    pctx = builder.build_follow_up(
        "chat-1", "resume?", record=_matrix_record(tmp_path), rehydrated=True
    )

    assert not pctx.compact
    assert not pctx.force_new_session
    _assert_soul_byte_classes(pctx)
    _assert_truncation_notice(pctx)
    assert "Re-injecting the full soul" in pctx.prompt
    # Persona and chat memory come back with the full soul.
    assert "generic test memory" in pctx.prompt
    assert "### On disk" in pctx.prompt
    assert _MATRIX_CHAT_MEMORY in pctx.prompt
    # full → full recall; the small-mode cap does not apply.
    assert calls and calls[0].get("max_chars") is None
    assert _MATRIX_RECALL_TEXT in pctx.prompt


def test_render_matrix_fresh_mode(tmp_path: Path, monkeypatch) -> None:
    """Fresh compact mode keeps every byte-class inside the compact budget."""
    builder = _matrix_builder(tmp_path)
    _matrix_retain_chat_memory(builder)
    calls = _matrix_recall(monkeypatch)
    builder.config.engine.context_window = 1000

    # Prime the plugin caches so the self_state reminder is already consumed —
    # a real fold always follows live turns — and the note survives the
    # 200-char compact plugin cap.
    builder.build_first("chat-1", "hello", record=None)
    calls.clear()
    record = _pressure_record(
        tmp_path,
        cumulative_metrics={"total_tokens": 950},
        last_turn_metrics={"input_tokens": 950},
    )
    pctx = builder.build_follow_up("chat-1", "how are you?", record=record)

    assert pctx.force_new_session
    assert pctx.compact
    _assert_soul_byte_classes(pctx)
    _assert_truncation_notice(pctx, compact=True)
    assert pctx.prompt.count("Fresh ACP session for context pressure.") == 1
    assert "[Context budget:" in pctx.prompt
    # fresh → tiny bounded auto recall, long-term slice only.
    assert calls
    assert calls[0].get("max_chars") == builder.config.harness.memory.fresh_auto_recall_max_chars
    assert calls[0].get("max_tokens") == (
        builder.config.harness.memory.fresh_auto_recall_max_results * 150
    )
    assert calls[0].get("include_short_term") is False
    # On-disk chat memory survives compacted, and the fresh session reloads
    # the persona memory file (the mtime cache was reset).
    assert "### On disk" in pctx.prompt
    assert _MATRIX_CHAT_MEMORY in pctx.prompt
    assert "generic test memory" in pctx.prompt


def test_render_matrix_handoff_turn(tmp_path: Path, monkeypatch) -> None:
    """The handoff-notice path renders the same matrix as small mode."""
    builder = _matrix_builder(tmp_path)
    _matrix_retain_chat_memory(builder)
    calls = _matrix_recall(monkeypatch)
    builder.config.harness.pressure_handoff_enabled = True
    builder.config.engine.context_window = 100_000

    builder.build_first("chat-1", "hello", record=None)
    calls.clear()
    _matrix_bump_working_memory(builder)
    record = _pressure_record(tmp_path)
    pctx = builder.build_follow_up("chat-1", "check the rollout", record=record)

    assert record.pressure_handoff_done
    assert not pctx.force_new_session
    assert not pctx.compact
    assert "handoff turn" in pctx.prompt
    assert "next you needs" in pctx.prompt
    _assert_soul_byte_classes(pctx)
    _assert_truncation_notice(pctx)
    # The handoff turn collapses to small soul — recall obeys the small cap.
    assert calls and calls[0].get("max_chars") == 321
    # The pre-existing ## next-self is never shadowed by the harness stub.
    text = (tmp_path / "sessions" / "chat-1" / "chat_self_state.md").read_text(encoding="utf-8")
    assert _MATRIX_NEXT_SELF in text
    assert "<!-- harness-handoff -->" not in text


def test_render_matrix_wake_budget_never_sheds_working_memory(tmp_path: Path, monkeypatch) -> None:
    """Under a wake-budget trim, T0 slots survive while the bulk tiers shed."""
    builder = _matrix_builder(tmp_path)
    _matrix_retain_chat_memory(builder)
    _matrix_recall(monkeypatch, text="R" * 3000)
    builder.config.engine.context_window = 1000
    # Budget fits the T0+required set (~530 tokens) but not the bulk tiers.
    builder.config.harness.wake_context_token_budget = 600

    builder.build_first("chat-1", "hello", record=None)
    _matrix_bump_working_memory(builder)
    record = _pressure_record(
        tmp_path,
        cumulative_metrics={"total_tokens": 950},
        last_turn_metrics={"input_tokens": 950},
    )
    pctx = builder.build_follow_up("chat-1", "how are you?", record=record)

    assert pctx.force_new_session
    assert pctx.compact
    assert "[Wake context budget:" in pctx.prompt
    # T2/T3 bulk content sheds first.
    assert "### Recalled" not in pctx.prompt
    assert "### On disk" not in pctx.prompt
    # T0 slots — the soul slots and working_memory — survive the trim.
    assert "## Working memory" in pctx.prompt
    assert _MATRIX_WM_INTENT in pctx.prompt
    assert "## State I am resuming from" in pctx.prompt
    assert "Current body state" in pctx.prompt
    assert "self_state carried below (State I am resuming from)" in pctx.prompt
    # The required slots survive everything.
    assert "You are test-pilot" in pctx.prompt
    assert "how are you?" in pctx.prompt
