"""Tests for the conversational harness."""

import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from diploid_agent.acp_client import AcpModelError, AcpPromptResult, AcpSessionStaleError
from diploid_agent.config import (
    Config,
    DiploidConfig,
    HarnessConfig,
    McpConfig,
    McpServerConfig,
    PersonaConfig,
    PluginConfig,
    Secrets,
)
from diploid_agent.harness import ConversationHarness
from diploid_agent.models import ActiveTurn, ChatResult


def _make_config(
    tmp_path: Path,
    fixture_root: Path,
    *,
    acp_resume_enabled: bool = False,
    acp_timeout_auto_resend: bool = False,
) -> Config:
    return Config(
        diploid=DiploidConfig(
            bin="/bin/echo",
            model="swe-1-7",
            acp_resume_enabled=acp_resume_enabled,
            acp_timeout_auto_resend=acp_timeout_auto_resend,
        ),
        persona=PersonaConfig(
            name="test-pilot",
            profile_root=fixture_root,
            fleet_root=tmp_path / "fleet",
        ),
        harness=HarnessConfig(
            sessions_root=tmp_path / "sessions",
            session_store_path=tmp_path / "sessions.jsonl",
            memory={"backend": "file"},  # type: ignore[arg-type]
        ),
        secrets=Secrets(WINDSURF_API_KEY="test-key"),
    )


def test_new_session_creates_fresh_session_and_keeps_memory(monkeypatch, tmp_path: Path) -> None:
    """`/new` drops the old record and starts a new ACP session."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    call_log: list[tuple[str, ...]] = []

    def fake_create_session(
        prompt: str, *, cwd: Path | None = None, model: str | None = None, **kwargs
    ):
        call_log.append(("create", prompt[:20], str(cwd), model))
        return AcpPromptResult(reply=f"Ready. — {model or 'default'}", session_id="session-initial")

    def fake_send_message(
        session_id: str, prompt: str, *, cwd: Path | None = None, model: str | None = None, **kwargs
    ):
        call_log.append(("send", session_id, prompt[:20], model))
        return AcpPromptResult(reply="Follow-up. — DP")

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)
    monkeypatch.setattr(harness.client, "send_message", fake_send_message)

    # First turn establishes a session.
    result1 = harness.process("chat-1", "hello")
    assert result1.session_id == "session-initial"
    assert result1.turn_number == 1
    assert harness.status("chat-1")["active"]

    # /new starts a different session.
    result2 = harness.new_session("chat-1")
    assert result2.session_id == "session-initial"  # fake always returns the same id
    assert result2.turn_number == 1
    assert "New session started" in result2.reply

    # create_session should have been called twice (first turn + /new)
    assert [c[0] for c in call_log].count("create") == 2


def test_list_sessions_and_new_session_archive(monkeypatch, tmp_path: Path) -> None:
    """`/new` archives the previous session and `/sessions` lists both."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    monkeypatch.setattr(
        harness.client,
        "create_session",
        lambda prompt, *, cwd=None, model=None, **kwargs: AcpPromptResult(
            reply="Ready.", session_id="session-1"
        ),
    )
    monkeypatch.setattr(
        harness.client,
        "send_message",
        lambda session_id, prompt, *, cwd=None, model=None, **kwargs: AcpPromptResult(
            reply="Follow-up."
        ),
    )

    harness.process("chat-3", "hello")
    harness.process("chat-3", "world")
    harness.new_session("chat-3")

    listing = harness.list_sessions("chat-3")
    assert listing["active"] == 2
    assert len(listing["sessions"]) == 2
    assert listing["sessions"][0]["number"] == 1
    assert listing["sessions"][0]["is_active"] is False
    assert listing["sessions"][1]["number"] == 2
    assert listing["sessions"][1]["is_active"] is True


def test_new_session_keeps_durable_chat_ledger(monkeypatch, tmp_path: Path) -> None:
    """The chat transcript and memory files survive /new and stay append-only."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    monkeypatch.setattr(
        harness.client,
        "create_session",
        lambda prompt, *, cwd=None, model=None, **kwargs: AcpPromptResult(
            reply="Ready.", session_id="session-1"
        ),
    )
    monkeypatch.setattr(
        harness.client,
        "send_message",
        lambda session_id, prompt, *, cwd=None, model=None, **kwargs: AcpPromptResult(
            reply="Follow-up."
        ),
    )

    harness.process("chat-ledger", "hello")
    harness.process("chat-ledger", "world")
    chat_dir = tmp_path / "sessions" / "chat-ledger"
    transcript = chat_dir / "chat_transcript.jsonl"
    assert transcript.exists()
    lines_before = transcript.read_text().splitlines()
    assert len(lines_before) == 4  # 2 user + 2 assistant

    harness.new_session("chat-ledger")
    harness.process("chat-ledger", "again")

    lines_after = transcript.read_text().splitlines()
    assert len(lines_after) == 8
    contents = "\n".join(lines_after)
    assert "hello" in contents
    assert "world" in contents
    assert "again" in contents


def test_resume_session_rehydrates(monkeypatch, tmp_path: Path) -> None:
    """`/resume` copies an archived session and starts a fresh ACP session."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    def fake_create_session(prompt, *, cwd=None, model=None, **kwargs):
        return AcpPromptResult(reply="Ready.", session_id=f"session-{model}")

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)
    monkeypatch.setattr(
        harness.client, "send_message", lambda *a, **kwargs: AcpPromptResult(reply="Follow-up.")
    )
    monkeypatch.setattr(harness.client, "session_alive", lambda *a, **k: False)

    harness.process("chat-4", "hello")
    harness.new_session("chat-4")

    result = harness.resume_session("chat-4", 1)
    assert result.session_id == "session-swe-1-7"
    assert harness.list_sessions("chat-4")["active"] == 1


def test_branch_session_creates_new_active(monkeypatch, tmp_path: Path) -> None:
    """`/branch` creates a new active session copied from an archived one."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    def fake_create_session(prompt, *, cwd=None, model=None, **kwargs):
        return AcpPromptResult(reply="Ready.", session_id=f"session-{model}")

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)
    monkeypatch.setattr(
        harness.client, "send_message", lambda *a, **kwargs: AcpPromptResult(reply="Follow-up.")
    )

    harness.process("chat-5", "hello")
    harness.new_session("chat-5")

    result = harness.branch_session("chat-5", 1)
    assert result.session_id == "session-swe-1-7"

    listing = harness.list_sessions("chat-5")
    active = listing["active"]
    assert active == 3
    assert listing["sessions"][-1]["parent"] == 1


def test_auto_recovery_on_stale_session(monkeypatch, tmp_path: Path) -> None:
    """A stale ACP session in process() is rehydrated automatically."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    create_count = [0]
    prompts: list[str] = []

    def fake_create_session(prompt, *, cwd=None, model=None, **kwargs):
        create_count[0] += 1
        prompts.append(prompt)
        return AcpPromptResult(reply="Ready.", session_id=f"session-{create_count[0]}")

    def fake_send_message(session_id, prompt, *, cwd=None, model=None, **kwargs):
        raise RuntimeError("ACP session/prompt failed: Session not found")

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)
    monkeypatch.setattr(harness.client, "send_message", fake_send_message)

    result1 = harness.process("chat-6", "hello")
    assert result1.session_number == 1
    assert result1.session_id == "session-1"

    result2 = harness.process("chat-6", "follow-up")
    assert result2.session_number == 1
    assert result2.session_id == "session-2"
    assert create_count[0] == 2
    assert len(prompts) == 2
    assert "rehydrated" in prompts[1].lower()


def test_rehydration_injects_rehydration_notice_in_prompt(monkeypatch, tmp_path: Path) -> None:
    """A stale-session rehydration injects a rehydration notice into the prompt."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    create_count = [0]
    prompts: list[str] = []

    def fake_create_session(prompt, *, cwd=None, model=None, **kwargs):
        create_count[0] += 1
        prompts.append(prompt)
        return AcpPromptResult(reply="Ready.", session_id=f"session-{create_count[0]}")

    def fake_send_message(session_id, prompt, *, cwd=None, model=None, **kwargs):
        raise RuntimeError("ACP session/prompt failed: Session not found")

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)
    monkeypatch.setattr(harness.client, "send_message", fake_send_message)

    harness.process("chat-rehydrate", "hello")
    harness.process("chat-rehydrate", "follow-up")

    assert len(prompts) == 2
    assert "rehydrated" in prompts[1].lower()


def test_persistent_memory_recalls_on_memory_seeking_question(monkeypatch, tmp_path: Path) -> None:
    """The persistent_memory plugin injects a recall result for memory-seeking turns."""
    pytest.importorskip("diploid_plugins", reason="optional plugins extra not installed")
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = Config(
        diploid=DiploidConfig(bin="/bin/echo", model="swe-1-7"),
        persona=PersonaConfig(
            name="test-pilot",
            profile_root=fixture_root,
            fleet_root=tmp_path / "fleet",
        ),
        harness=HarnessConfig(
            sessions_root=tmp_path / "sessions",
            session_store_path=tmp_path / "sessions.jsonl",
            memory={"backend": "file"},  # type: ignore[arg-type]
            plugins=[
                PluginConfig(
                    name="persistent_memory",
                    enabled=True,
                    module="diploid_plugins.persistent_memory",
                    prompt_slot="persistent_memory",
                    first_prompt_only=False,
                    prompt_order=32,
                    state_file="chat_persistent_memory.json",
                    max_prompt_chars=1024,
                    config={
                        "auto_recall": True,
                        "auto_promote": True,
                        "auto_summarize_on_sleep": False,
                        "check_short_term": True,
                        "recall_max_tokens": 500,
                    },
                ),
            ],
        ),
        secrets=Secrets(WINDSURF_API_KEY="test-key"),
    )
    harness = ConversationHarness(config)

    prompts: list[str] = []

    def fake_create_session(prompt, *, cwd=None, model=None, **kwargs):
        prompts.append(prompt)
        return AcpPromptResult(reply="Ready.", session_id="session-1")

    def fake_recall(chat_id, query, tags=None, max_tokens=None):
        return ChatResult(reply="- We agreed on Postgres.")

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)
    monkeypatch.setattr(harness.runtime, "recall", fake_recall)

    harness.process("chat-pm", "What did we decide about the database?")
    assert len(prompts) == 1
    assert "## Persistent memory" in prompts[0]
    assert "Postgres" in prompts[0]

    prompts.clear()
    harness.process("chat-pm2", "hello")
    assert len(prompts) == 1
    assert "## Persistent memory" not in prompts[0]


def test_model_switch_starts_new_session(monkeypatch, tmp_path: Path) -> None:
    """`/model <name>` forces a new session when the model changes."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    monkeypatch.setattr(
        harness.client,
        "create_session",
        lambda prompt, *, cwd=None, model=None, **kwargs: AcpPromptResult(
            reply=f"Ready. — {model}", session_id=f"session-{model}"
        ),
    )

    harness.process("chat-2", "hello")
    result = harness.switch_model("chat-2", "glm-5-2")
    assert "glm-5-2" in result.reply
    assert result.session_id == "session-glm-5-2"


def test_model_switch_in_place_keeps_session(monkeypatch, tmp_path: Path) -> None:
    """`/model --in-place` switches the model on the live ACP session."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    create_calls: list[str | None] = []

    def fake_create_session(prompt, *, cwd=None, model=None, **kwargs):
        create_calls.append(model)
        return AcpPromptResult(reply=f"Ready. — {model}", session_id="session-1")

    set_calls: list[tuple[str, str]] = []

    def fake_set_session_model(session_id: str, model: str) -> str:
        set_calls.append((session_id, model))
        return model

    send_calls: list[tuple[str, str | None]] = []

    def fake_send_message(session_id, prompt, *, cwd=None, model=None, **kwargs):
        send_calls.append((session_id, model))
        return AcpPromptResult(reply="Follow-up.", session_id=session_id)

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)
    monkeypatch.setattr(harness.client, "send_message", fake_send_message)
    monkeypatch.setattr(harness.client, "set_session_model", fake_set_session_model)

    try:
        result1 = harness.process("chat-ip", "hello")
        assert result1.session_id == "session-1"

        result = harness.switch_model("chat-ip", "glm-5.2", in_place=True)
        assert "glm-5-2" in result.reply
        assert result.session_id == "session-1"
        assert result.session_number == result1.session_number
        assert set_calls == [("session-1", "glm-5-2")]
        assert len(create_calls) == 1  # no new ACP session was started

        record = harness.active_record("chat-ip")
        assert record.model == "glm-5-2"

        # Follow-up turns keep the switched model.
        harness.process("chat-ip", "still there?")
        assert send_calls[-1] == ("session-1", "glm-5-2")
    finally:
        harness.client.close()


def test_model_switch_in_place_records_clamped_effort(monkeypatch, tmp_path: Path) -> None:
    """The S1 regression pin: effort requested as `max` but clamped by the
    server to `high` must land in the durable record as `high` — the
    server-reported applied value, never the request."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    monkeypatch.setattr(
        harness.client,
        "create_session",
        lambda prompt, *, cwd=None, model=None, **kwargs: AcpPromptResult(
            reply="Ready.", session_id="session-1"
        ),
    )
    monkeypatch.setattr(
        harness.client,
        "set_session_model",
        lambda session_id, model: model,
    )

    def fake_set_config(
        session_id: str, config_id: str, value: str, *, fallback_to_requested: bool = True
    ) -> str:
        assert config_id == "thought_level"
        assert value == "max"
        assert fallback_to_requested is False  # record paths demand observation
        return "high"  # the server clamps — observed truth

    monkeypatch.setattr(harness.client, "set_session_config_option", fake_set_config)

    try:
        harness.process("chat-clamp", "hello")
        result = harness.switch_model("chat-clamp", "glm-5.2", in_place=True, effort="max")
        assert "effort `high`" in result.reply

        record = harness.active_record("chat-clamp")
        assert record.applied_effort == "high"
    finally:
        harness.client.close()


def test_fresh_session_record_carries_creation_effort_truth(monkeypatch, tmp_path: Path) -> None:
    """On session creation the record stamps the applied effort observed at
    the client layer — no explicit --effort flag needed. When a legacy record
    carries no field, it stays honestly None rather than being invented."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    monkeypatch.setattr(
        harness.client,
        "create_session",
        lambda prompt, *, cwd=None, model=None, **kwargs: AcpPromptResult(
            reply="Ready.", session_id="session-1", applied_effort="max"
        ),
    )

    try:
        harness.process("chat-effort", "hello")
        record = harness.active_record("chat-effort")
        assert record.applied_effort == "max"
    finally:
        harness.client.close()


def test_fresh_switch_ambiguous_pin_failure_records_unknown_not_stale(
    monkeypatch, tmp_path: Path
) -> None:
    """Blocking-seam pin: a timeout/transport failure mid-pin is ambiguous —
    the server may have applied it. Creation truth is then stale evidence and
    must NOT persist; the record stays honestly None."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    def fake_create(prompt, *, cwd=None, model=None, **kwargs):
        # Creation observes effort max (the client-default pin's truth).
        return AcpPromptResult(reply="Ready.", session_id="session-1", applied_effort="max")

    def fake_set_config_timeout(
        session_id: str, config_id: str, value: str, *, fallback_to_requested: bool = True
    ) -> str:
        raise TimeoutError("response lost in transit")

    monkeypatch.setattr(harness.client, "create_session", fake_create)
    monkeypatch.setattr(harness.client, "set_session_config_option", fake_set_config_timeout)

    try:
        harness.process("chat-ambig", "hello")
        # Fresh model switch with --effort: the pin fails ambiguously.
        result = harness.switch_model("chat-ambig", "glm-5.2", effort="min")
        assert "may or may not have applied" in result.reply
        record = harness.active_record("chat-ambig")
        # Neither creation truth (max) nor requested (min) is verified — None.
        assert record.applied_effort is None
    finally:
        harness.client.close()


def test_fresh_switch_rejected_pin_preserves_creation_truth(monkeypatch, tmp_path: Path) -> None:
    """The other half of the taxonomy: a server-side rejection proves the pin
    never applied, so the creation-time truth still stands."""
    from diploid_agent.acp_client.errors import AcpModelError

    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    def fake_create(prompt, *, cwd=None, model=None, **kwargs):
        return AcpPromptResult(reply="Ready.", session_id="session-1", applied_effort="max")

    def fake_set_config_rejected(
        session_id: str, config_id: str, value: str, *, fallback_to_requested: bool = True
    ) -> str:
        raise AcpModelError(
            "session/set_config_option",
            {"code": -32602, "message": "Invalid params", "data": "Invalid value 'min'"},
        )

    monkeypatch.setattr(harness.client, "create_session", fake_create)
    monkeypatch.setattr(harness.client, "set_session_config_option", fake_set_config_rejected)

    try:
        harness.process("chat-rej", "hello")
        result = harness.switch_model("chat-rej", "glm-5.2", effort="min")
        assert "Could not pin effort" in result.reply
        record = harness.active_record("chat-rej")
        # The rejection proves non-application — creation truth stands.
        assert record.applied_effort == "max"
    finally:
        harness.client.close()


def test_legacy_record_without_effort_stays_unknown() -> None:
    """Records written before the field existed load with None — unknown,
    never inferred. The field then self-heals only when truth is actually
    observed, never by backfill."""
    import time

    from diploid_agent.models import SessionRecord

    legacy_payload = {
        "chat_id": "c1",
        "session_number": 3,
        "session_id": "s-legacy",
        "model": "glm-5-2",
        "persona": "test-pilot",
        "cwd": "/tmp/x",
        "created_at": time.time(),
        "updated_at": time.time(),
        # no applied_effort key — the pre-S1 shape
    }
    record = SessionRecord.from_dict(legacy_payload)
    assert record.applied_effort is None

    # Round-trip: the field serializes as None — indistinguishable from
    # legacy on disk, which is correct: both mean "truth never observed".
    assert record.to_dict()["applied_effort"] is None


def test_model_switch_in_place_same_model_is_noop(monkeypatch, tmp_path: Path) -> None:
    """An in-place switch to the current model does not touch the engine."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    monkeypatch.setattr(
        harness.client,
        "create_session",
        lambda prompt, *, cwd=None, model=None, **kwargs: AcpPromptResult(
            reply="Ready.", session_id="session-1"
        ),
    )
    set_calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        harness.client,
        "set_session_model",
        lambda session_id, model: set_calls.append((session_id, model)),
    )

    try:
        harness.process("chat-same", "hello")
        # `swe-1.7` normalizes to the running model `swe-1-7`.
        result = harness.switch_model("chat-same", "swe-1.7", in_place=True)
        assert "Already using model `swe-1-7`" in result.reply
        assert set_calls == []
    finally:
        harness.client.close()


def test_model_switch_in_place_without_session_falls_back(monkeypatch, tmp_path: Path) -> None:
    """With no live session, an in-place switch falls back to a fresh session."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    create_calls: list[str | None] = []

    def fake_create_session(prompt, *, cwd=None, model=None, **kwargs):
        create_calls.append(model)
        return AcpPromptResult(reply=f"Ready. — {model}", session_id=f"session-{model}")

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)

    try:
        result = harness.switch_model("chat-new", "glm-5-2", in_place=True)
        assert "glm-5-2" in result.reply
        assert result.session_id == "session-glm-5-2"
        assert create_calls == ["glm-5-2"]
    finally:
        harness.client.close()


def test_model_switch_in_place_during_turn_is_queued(monkeypatch, tmp_path: Path) -> None:
    """An in-place switch parks behind a running turn and replays after it."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    monkeypatch.setattr(
        harness.client,
        "create_session",
        lambda prompt, *, cwd=None, model=None, **kwargs: AcpPromptResult(
            reply="Ready.", session_id="session-1"
        ),
    )
    set_calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        harness.client,
        "set_session_model",
        lambda session_id, model: set_calls.append((session_id, model)),
    )

    try:
        harness.process("chat-busy", "hello")
        harness._active_turns["chat-busy"] = ActiveTurn(
            "chat-busy", "session-1", "working", time.time()
        )
        result = harness.switch_model("chat-busy", "glm-5-2", in_place=True)
        assert "queued" in result.reply
        assert set_calls == []
        parked = [
            e for e in harness.wake_queue.pending(chat_id="chat-busy") if e.reason == "session_op"
        ]
        assert len(parked) == 1
        assert parked[0].payload["op"] == "switch_model"
        assert parked[0].payload["in_place"] is True

        # The parked wake replays the in-place switch on the live session.
        harness._active_turns.pop("chat-busy")
        replayed = harness.turn_controller.run_session_op("chat-busy", parked[0].payload)
        assert "glm-5-2" in replayed.reply
        assert set_calls == [("session-1", "glm-5-2")]
        assert harness.active_record("chat-busy").model == "glm-5-2"
    finally:
        harness.client.close()


def test_model_switch_in_place_engine_error_leaves_record(monkeypatch, tmp_path: Path) -> None:
    """A failed in-place switch reports the error and keeps the old model."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    monkeypatch.setattr(
        harness.client,
        "create_session",
        lambda prompt, *, cwd=None, model=None, **kwargs: AcpPromptResult(
            reply="Ready.", session_id="session-1"
        ),
    )

    def fake_set_session_model(session_id: str, model: str) -> str:
        raise RuntimeError("Session not found")

    monkeypatch.setattr(harness.client, "set_session_model", fake_set_session_model)

    try:
        harness.process("chat-err", "hello")
        result = harness.switch_model("chat-err", "glm-5-2", in_place=True)
        assert "Could not switch" in result.reply
        record = harness.active_record("chat-err")
        assert record.model == "swe-1-7"
        assert record.session_id == "session-1"
    finally:
        harness.client.close()


def test_session_op_blocks_turns_and_other_ops(monkeypatch, tmp_path: Path) -> None:
    """While an in-place switch is in flight, turns and session ops are refused.

    The `_session_ops` marker stays held across the unlocked ACP call so a
    turn starting mid-switch cannot pin a stale `record.model` and silently
    revert the switch when it finalizes.
    """
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    monkeypatch.setattr(
        harness.client,
        "create_session",
        lambda prompt, *, cwd=None, model=None, **kwargs: AcpPromptResult(
            reply="Ready.", session_id="session-1"
        ),
    )
    send_calls: list[str | None] = []

    def fake_send_message(session_id, prompt, *, cwd=None, model=None, **kwargs):
        send_calls.append(model)
        return AcpPromptResult(reply="Follow-up.", session_id=session_id)

    monkeypatch.setattr(harness.client, "send_message", fake_send_message)

    entered = threading.Event()
    release = threading.Event()

    def blocking_set_session_model(session_id: str, model: str) -> str:
        entered.set()
        assert release.wait(timeout=30)
        return model

    monkeypatch.setattr(harness.client, "set_session_model", blocking_set_session_model)

    try:
        harness.process("chat-gate", "hello")

        outcome: dict[str, ChatResult] = {}
        switch = threading.Thread(
            target=lambda: outcome.setdefault(
                "result", harness.switch_model("chat-gate", "glm-5-2", in_place=True)
            ),
            daemon=True,
        )
        switch.start()
        assert entered.wait(timeout=10)
        assert "chat-gate" in harness._session_ops

        # A user message is refused while the switch holds the chat; a
        # session op parks as a session_op wake instead of refusing.
        busy_turn = harness.process("chat-gate", "are you there?")
        assert "session operation is in progress" in busy_turn.reply
        busy_new = harness.new_session("chat-gate")
        assert "queued" in busy_new.reply
        parked = [
            e for e in harness.wake_queue.pending(chat_id="chat-gate") if e.reason == "session_op"
        ]
        assert len(parked) == 1
        assert parked[0].payload["op"] == "new"
        # A second op refuses while one is parked.
        second = harness.new_session("chat-gate")
        assert "already queued" in second.reply
        assert send_calls == []

        release.set()
        switch.join(timeout=30)
        result = outcome["result"]
        assert "glm-5-2" in result.reply
        assert result.session_id == "session-1"
        assert "chat-gate" not in harness._session_ops
        record = harness.active_record("chat-gate")
        assert record.model == "glm-5-2"
    finally:
        release.set()
        harness.client.close()


def test_queued_session_op_replays_via_wake(monkeypatch, tmp_path: Path) -> None:
    """A `/new` parked during a turn runs when the session_op wake fires."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    monkeypatch.setattr(
        harness.client,
        "create_session",
        lambda prompt, *, cwd=None, model=None, **kwargs: AcpPromptResult(
            reply="Ready.", session_id="session-1"
        ),
    )
    monkeypatch.setattr(
        harness.client,
        "send_message",
        lambda session_id, prompt, *, cwd=None, model=None, **kwargs: AcpPromptResult(
            reply="Follow-up.", session_id=session_id
        ),
    )

    try:
        harness.process("chat-q", "hello")
        assert harness.active_record("chat-q").session_number == 1

        # While the chat is busy the op parks as a session_op wake.
        harness._active_turns["chat-q"] = ActiveTurn("chat-q", "session-1", "working", time.time())
        queued = harness.new_session("chat-q")
        assert "queued" in queued.reply
        events = [
            e for e in harness.wake_queue.pending(chat_id="chat-q") if e.reason == "session_op"
        ]
        assert len(events) == 1

        # The wake reschedules while the gate is still closed...
        busy = harness.wake("chat-q", event_id=events[0].id)
        assert busy.reply == "Chat is busy; wake re-enqueued."

        # ...and replays once the turn clears, completing the wake.
        harness._active_turns.pop("chat-q")
        done = harness.wake("chat-q", event_id=events[0].id)
        assert done.reply == ""
        record = harness.active_record("chat-q")
        assert record.session_number == 2
        assert record.label == "new session"
    finally:
        harness.client.close()


def test_run_session_op_drops_unknown_payload(monkeypatch, tmp_path: Path) -> None:
    """A malformed parked op is dropped, not surfaced or retried."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)
    try:
        result = harness.turn_controller.run_session_op("chat-x", {"op": "bogus"})
        assert result.reply == ""
    finally:
        harness.client.close()


def test_partial_turn_returns_partial_notice(monkeypatch, tmp_path: Path) -> None:
    """A cancelled/partial ACP result is surfaced to the user."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    def fake_create_session(prompt, *, cwd=None, model=None, **kwargs):
        return AcpPromptResult(reply="Partial.", session_id="s-1", partial=True, cancelled=True)

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)

    result = harness.process("chat-partial", "hello")
    assert "Partial" in result.reply
    assert result.notice and "stopped" in result.notice.lower()


def test_stop_calls_cancel_and_returns_message(monkeypatch, tmp_path: Path) -> None:
    """stop() forwards a cancel request to the ACP client."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)
    cancel_log: list[str] = []

    def fake_cancel(session_id: str) -> None:
        cancel_log.append(session_id)

    monkeypatch.setattr(harness.client, "cancel", fake_cancel)

    from diploid_agent.models import ActiveTurn

    harness._active_turns["chat-stop"] = ActiveTurn("chat-stop", "s-1", "hello", time.time())

    result = harness.stop("chat-stop")
    assert "stopping" in result.reply.lower()
    assert "s-1" in cancel_log

    result2 = harness.stop("chat-no-active")
    assert "no running turn" in result2.reply.lower()


def test_process_includes_reply_to_quote_and_label(monkeypatch, tmp_path: Path) -> None:
    """A reply-to message is injected into the prompt with a clear label."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    prompts: list[str] = []

    def fake_create_session(prompt, *, cwd=None, model=None, **kwargs):
        prompts.append(prompt)
        return AcpPromptResult(reply="Ready.", session_id="session-1")

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)
    monkeypatch.setattr(
        harness.client,
        "send_message",
        lambda *a, **kwargs: AcpPromptResult(reply="Follow-up."),
    )

    result = harness.process(
        "chat-reply",
        "Can you explain this?",
        reply_to="This is the earlier bot message.",
        reply_to_is_bot=True,
    )
    assert result.reply == "Ready."
    prompt = prompts[0]
    assert "[In reply to the assistant's earlier message:]" in prompt
    assert "This is the earlier bot message." in prompt
    assert "[Your new message:]" in prompt
    assert "Can you explain this?" in prompt


def test_process_trims_long_reply_to_quote(monkeypatch, tmp_path: Path) -> None:
    """A reply-to quote longer than max_reply_quote_chars is trimmed."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    prompts: list[str] = []

    def fake_create_session(prompt, *, cwd=None, model=None, **kwargs):
        prompts.append(prompt)
        return AcpPromptResult(reply="Ready.", session_id="session-1")

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)

    long_quote = "word " * 600  # 3000 characters, well above the 2048 default cap.
    result = harness.process("chat-long-reply", "Explain.", reply_to=long_quote)
    assert result.reply == "Ready."
    prompt = prompts[0]
    assert "[..." in prompt and "truncated" in prompt
    # The repeated quote was trimmed; there should be far fewer "word " occurrences
    # than in the original 600-repetition string.
    assert prompt.count("word ") < 500


def test_system_notice_uses_recall_numbers_not_disk_size(monkeypatch, tmp_path: Path) -> None:
    """_build_system_notice must not mix RecallResult.loaded with chat_status.total."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    from diploid_agent.memory import RecallResult
    from diploid_agent.persona_composer import PersonaPrompt

    path = tmp_path / "chat-MEMORY.md"
    recall = RecallResult(
        text="Recent conversation:...",
        truncated=True,
        memory_path=path,
        limit=8192,
        loaded=17539,
        total=17541,
    )
    chat_status = {
        "path": path,
        "limit": 8192,
        "total": 1855,
        "exceeded": False,
    }
    persona = PersonaPrompt(
        text="",
        memory_text="",
        memory_truncated=False,
        memory_path=None,
        limit=0,
        loaded=0,
        total=0,
    )

    notice = harness._prompts._build_system_notice(persona, recall, chat_status)
    assert notice is not None
    # The notice should use recall's loaded/total, not the raw file size.
    assert "17539 of 17541" in notice
    assert "1855" not in notice


def test_chat_memory_exceeded_flag_tracks_file_not_prompt(monkeypatch, tmp_path: Path) -> None:
    """The session record's chat_memory_exceeded flag should reflect the file, not recall truncation."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    config.engine.model = "swe-1-7"
    harness = ConversationHarness(config)

    def fake_create_session(prompt, *, cwd=None, model=None, **kwargs):
        return AcpPromptResult(reply="Ready.", session_id="session-1")

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)
    monkeypatch.setattr(
        harness.client,
        "send_message",
        lambda *a, **kwargs: AcpPromptResult(reply="Follow-up."),
    )

    # Add enough long turns that the short-term transcript makes the prompt large.
    # Also make a keyword match from MEMORY.md so recall.truncated becomes true.
    mgr = harness._memory_manager("chat-flag")
    for i in range(5):
        mgr.record_turn(
            f"hello keyword turn {i} " * 100,
            f"assistant reply {i} " * 100,
            model="swe-1-7",
            turn_number=i + 1,
        )
    # The MEMORY.md file is still small; only recall is truncated.
    prompt, _, flags = harness._prompts._build_first_prompt("chat-flag", "hello keyword")
    assert (
        "Chat memory (short-term transcript + recalled content)" in prompt
        or not prompt.startswith("##")
    )
    # The record flag should be False because the on-disk file is not over cap.
    assert flags["chat_memory_exceeded"] is False

    # Now write enough to MEMORY.md to exceed the cap.
    memory_path = Path(mgr.chat_memory_path)
    memory_path.parent.mkdir(parents=True, exist_ok=True)
    memory_path.write_text("x" * 9000)
    _, _, flags = harness._prompts._build_first_prompt("chat-flag", "hello keyword")
    assert flags["chat_memory_exceeded"] is True


def test_system_notice_uses_chat_status_when_file_exceeds(tmp_path: Path) -> None:
    """If the on-disk memory file exceeds the cap but recall is not truncated, use chat_status."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    from diploid_agent.memory import RecallResult
    from diploid_agent.persona_composer import PersonaPrompt

    path = tmp_path / "chat-MEMORY.md"
    recall = RecallResult(
        text="Recent conversation:...",
        truncated=False,
        memory_path=path,
        limit=8192,
        loaded=200,
        total=200,
    )
    chat_status = {
        "path": path,
        "limit": 8192,
        "total": 18555,
        "exceeded": True,
    }
    persona = PersonaPrompt(
        text="",
        memory_text="",
        memory_truncated=False,
        memory_path=None,
        limit=0,
        loaded=0,
        total=0,
    )

    notice = harness._prompts._build_system_notice(persona, recall, chat_status)
    assert notice is not None
    assert "8192 of 18555" in notice
    assert "(limit: 8192)" in notice


def test_process_uses_telegram_message_registry_for_bot_reply(monkeypatch, tmp_path: Path) -> None:
    """A known reply_to_message_id resolves to the registry preview, not the Telegram quote."""
    import json

    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    prompts: list[str] = []

    def fake_create_session(prompt, *, cwd=None, model=None, **kwargs):
        prompts.append(prompt)
        return AcpPromptResult(reply="Ready.", session_id="session-1")

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)

    registry_path = harness.runtime._chat_store.telegram_message_registry_path("chat-reg")
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "message_id": 42,
        "chat_id": "chat-reg",
        "session_number": 1,
        "turn_number": 2,
        "preview": "Short preview.",
        "original_length": 100,
        "kind": "reply",
        "timestamp": time.time(),
    }
    registry_path.write_text(json.dumps(entry) + "\n")

    result = harness.process(
        "chat-reg",
        "Explain this.",
        reply_to="The full original bot message that should not be quoted.",
        reply_to_is_bot=True,
        reply_to_message_id=42,
    )
    assert result.reply == "Ready."
    prompt = prompts[0]
    assert "[In reply to the assistant's earlier message (session 1, turn 2):]" in prompt
    assert "Short preview." in prompt
    assert "The full original bot message that should not be quoted." not in prompt
    assert "[Your new message:]" in prompt
    assert "Explain this." in prompt


def test_process_caps_long_bot_reply_quote(monkeypatch, tmp_path: Path) -> None:
    """A reply to a long bot message is capped at max_bot_reply_quote_chars."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    prompts: list[str] = []

    def fake_create_session(prompt, *, cwd=None, model=None, **kwargs):
        prompts.append(prompt)
        return AcpPromptResult(reply="Ready.", session_id="session-1")

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)

    long_reply = "word " * 100  # 500 characters
    result = harness.process(
        "chat-bot-long",
        "Expand.",
        reply_to=long_reply,
        reply_to_is_bot=True,
    )
    assert result.reply == "Ready."
    prompt = prompts[0]
    assert "[In reply to the assistant's earlier message:]" in prompt
    assert "[..." in prompt and "truncated" in prompt
    assert prompt.count("word ") < 60


def test_process_streams_partial_message_and_thought(monkeypatch, tmp_path: Path) -> None:
    """process() updates active_turns while the ACP call is in flight."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    call_event = threading.Event()
    done_event = threading.Event()
    captured_callbacks: list[tuple[str, Any]] = []

    def fake_create_session(
        prompt: str,
        *,
        cwd: Path | None = None,
        model: str | None = None,
        on_chunk: Any | None = None,
        on_update: Any | None = None,
        **kwargs: Any,
    ) -> AcpPromptResult:
        # Simulate ACP streaming two message chunks and a thought chunk.
        for text in ["Hello, ", "world!"]:
            if on_chunk:
                on_chunk(text)
                captured_callbacks.append(("chunk", text))
        if on_update:
            on_update(
                {
                    "sessionUpdate": "agent_thought_chunk",
                    "content": {"type": "text", "text": "thinking..."},
                }
            )
            captured_callbacks.append(("thought", "thinking..."))
        call_event.set()
        done_event.wait(timeout=5.0)
        return AcpPromptResult(reply="Hello, world!", session_id="session-stream")

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)
    monkeypatch.setattr(
        harness.client,
        "send_message",
        lambda *a, **kwargs: AcpPromptResult(reply="Follow-up."),
    )

    result_holder: dict[str, Any] = {}

    def run_process() -> None:
        result_holder["result"] = harness.process("chat-stream", "hi")

    worker = threading.Thread(target=run_process)
    worker.start()

    # Wait until the fake ACP call has invoked callbacks.
    call_event.wait(timeout=5.0)

    # While the ACP call is still in flight, /turn can see partial state.
    status = harness.turn_status("chat-stream")
    assert status["status"] == "running"
    assert status["message_text"] == "Hello, world!"
    assert status["thought_text"] == "thinking..."

    # Let the fake ACP call complete and the worker finish.
    done_event.set()
    worker.join(timeout=5.0)

    result = result_holder["result"]
    assert result.reply == "Hello, world!"
    assert result.session_id == "session-stream"

    # Both chunks were passed to on_chunk and the thought to on_update.
    assert ("chunk", "Hello, ") in captured_callbacks
    assert ("chunk", "world!") in captured_callbacks
    assert ("thought", "thinking...") in captured_callbacks


def test_process_records_turn_metrics(monkeypatch, tmp_path: Path) -> None:
    """process() returns latency and ACP usage in ChatResult.metrics."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    def fake_create_session(
        prompt: str, *, cwd: Path | None = None, model: str | None = None, **kwargs: Any
    ):
        return AcpPromptResult(
            reply="Ready.",
            session_id="session-1",
            usage={
                "inputTokens": 100,
                "outputTokens": 50,
                "totalTokens": 150,
                "cachedReadTokens": 25,
            },
        )

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)

    result = harness.process("chat-metrics", "hello")
    assert result.reply == "Ready."
    assert result.metrics is not None
    assert result.metrics["input_tokens"] == 100
    assert result.metrics["output_tokens"] == 50
    assert result.metrics["total_tokens"] == 150
    assert result.metrics["cached_tokens"] == 25
    assert result.metrics["model"] == "swe-1-7"
    assert result.metrics["turn_number"] == 1
    assert result.metrics["latency_seconds"] >= 0

    status = harness.status("chat-metrics")
    assert status["last_turn_metrics"] == result.metrics
    assert status["cumulative_metrics"]["turns"] == 1
    assert status["cumulative_metrics"]["total_tokens"] == 150


def test_status_exposes_continuity(monkeypatch, tmp_path: Path) -> None:
    """status() reports the ACP continuity state from the lifecycle log."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root, acp_resume_enabled=True)
    harness = ConversationHarness(config)

    def fake_create_session(
        prompt: str, *, cwd: Path | None = None, model: str | None = None, **kwargs: Any
    ) -> AcpPromptResult:
        return AcpPromptResult(reply="Ready.", session_id="s-status")

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)

    process_result = harness.process("chat-continuity", "hello")
    harness.runtime.lifecycle_log.write(
        "session.new",
        chat_id="chat-continuity",
        session_id=process_result.session_id,
        model="swe-1-7",
    )
    result = harness.status("chat-continuity")
    cont = result["continuity"]
    assert cont["resume_enabled"] is True
    assert cont["current_session_id"] == "s-status"
    assert cont["state"] == "new"


def test_status_continuity_reports_last_wake_and_resume_counts(monkeypatch, tmp_path: Path) -> None:
    """status() exposes the last wake event and a resume success/failure summary."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root, acp_resume_enabled=True)
    harness = ConversationHarness(config)

    def fake_create_session(
        prompt: str, *, cwd: Path | None = None, model: str | None = None, **kwargs: Any
    ) -> AcpPromptResult:
        return AcpPromptResult(reply="Ready.", session_id="s-continuity")

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)

    harness.process("chat-resume-counts", "hello")
    lifecycle = harness.runtime.lifecycle_log
    lifecycle.write(
        "session.resume.success",
        chat_id="chat-resume-counts",
        session_id="s-continuity",
        reason="stale",
        detail={"duration_ms": 123.0},
    )
    lifecycle.write(
        "session.load.success",
        chat_id="chat-resume-counts",
        session_id="s-continuity",
        reason="stale",
        detail={"duration_ms": 45.0},
    )

    result = harness.status("chat-resume-counts")
    cont = result["continuity"]
    assert cont["last_wake_event"]["event"] == "session.load.success"
    assert cont["last_wake_event"]["session_id"] == "s-continuity"
    assert cont["resume_metrics"]["counts"]["resume_success"] == 1
    assert cont["resume_metrics"]["counts"]["load_success"] == 1
    assert cont["resume_metrics"]["average_duration_ms"] > 0


def test_status_exposes_context_usage(monkeypatch, tmp_path: Path) -> None:
    """status() includes a context_usage block with percentages when the window is known."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    config.engine.context_window = 1000
    harness = ConversationHarness(config)

    def fake_create_session(
        prompt: str, *, cwd: Path | None = None, model: str | None = None, **kwargs: Any
    ):
        return AcpPromptResult(
            reply="Ready.",
            session_id="session-1",
            usage={
                "inputTokens": 100,
                "outputTokens": 50,
                "totalTokens": 150,
                "cachedReadTokens": 25,
            },
        )

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)

    harness.process("chat-ctx-usage", "hello")
    status = harness.status("chat-ctx-usage")
    ctx = status["context_usage"]
    assert ctx["model"] == "swe-1-7"
    assert ctx["context_window"] == 1000
    assert ctx["last_turn"]["input_tokens"] == 100
    assert ctx["last_turn"]["input_percent"] == 10.0
    assert ctx["last_turn"]["total_percent"] == 15.0
    assert ctx["last_turn"]["available_tokens"] == 900
    assert ctx["cumulative"]["total_tokens"] == 150
    assert "max_chat_memory_chars" in ctx["memory_budgets"]
    assert "chat_memory_exceeded" in ctx["memory_exceeded"]


def test_metrics_exposed_in_prompt_when_enabled(monkeypatch, tmp_path: Path) -> None:
    """When expose_in_prompt is true, cumulative usage is injected into the prompt."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = Config(
        diploid=DiploidConfig(bin="/bin/echo", model="swe-1-7"),
        persona=PersonaConfig(
            name="test-pilot",
            profile_root=fixture_root,
            fleet_root=tmp_path / "fleet",
        ),
        harness=HarnessConfig(
            sessions_root=tmp_path / "sessions",
            session_store_path=tmp_path / "sessions.jsonl",
            memory={"backend": "file"},  # type: ignore[arg-type]
            metrics={"expose_in_prompt": True},  # type: ignore[arg-type]
        ),
        secrets=Secrets(WINDSURF_API_KEY="test-key"),
    )
    harness = ConversationHarness(config)

    prompts: list[str] = []

    def fake_create_session(
        prompt: str, *, cwd: Path | None = None, model: str | None = None, **kwargs: Any
    ):
        prompts.append(prompt)
        return AcpPromptResult(
            reply="Ready.",
            session_id="session-1",
            usage={"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
        )

    def fake_send_message(
        session_id: str,
        prompt: str,
        *,
        cwd: Path | None = None,
        model: str | None = None,
        **kwargs: Any,
    ) -> AcpPromptResult:
        prompts.append(prompt)
        return AcpPromptResult(
            reply="Follow-up.",
            usage={"inputTokens": 20, "outputTokens": 10, "totalTokens": 30},
        )

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)
    monkeypatch.setattr(harness.client, "send_message", fake_send_message)

    # First turn: no prior metrics, so no usage context yet.
    harness.process("chat-prompt-metrics", "hello")
    first_prompt = prompts[0]
    assert "## Cumulative usage" not in first_prompt

    # Follow-up: compact metrics line appended.
    harness.process("chat-prompt-metrics", "again")
    follow_prompt = prompts[1]
    assert "[Cumulative usage:" in follow_prompt
    assert "15 tokens" in follow_prompt

    # New session after model switch: full usage block.
    harness.process("chat-prompt-metrics", "new model", model="glm-5-2")
    new_prompt = prompts[2]
    assert "## Cumulative usage" in new_prompt
    assert "45 total token(s)" in new_prompt


def test_get_metrics_aggregates_per_chat_and_globally(monkeypatch, tmp_path: Path) -> None:
    """get_metrics returns per-chat and global cumulative metrics."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    def fake_create_session(
        prompt: str, *, cwd: Path | None = None, model: str | None = None, **kwargs: Any
    ):
        return AcpPromptResult(
            reply="Ready.",
            session_id="session-1",
            usage={"inputTokens": 100, "outputTokens": 50, "totalTokens": 150},
        )

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)

    harness.process("chat-a", "hello")
    harness.process("chat-b", "hello")

    chat_a = harness.get_metrics("chat-a")
    assert chat_a["cumulative"]["turns"] == 1
    assert chat_a["cumulative"]["total_tokens"] == 150

    global_metrics = harness.get_metrics()
    assert global_metrics["global"]["turns"] == 2
    assert global_metrics["global"]["total_tokens"] == 300


def test_new_session_uses_enabled_mcp_servers(monkeypatch, tmp_path: Path) -> None:
    """New sessions pass the enabled mcpServers list into create_session."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    config.harness.mcp = McpConfig(
        servers=[
            McpServerConfig(
                name="github",
                command="npx",
                args=["-y", "@modelcontextprotocol/server-github"],
                env=[],
            ),
        ],
        default_enabled=["github"],
    )
    harness = ConversationHarness(config)

    captured: dict[str, Any] = {}

    def fake_create_session(
        prompt: str,
        *,
        cwd: Path | None = None,
        model: str | None = None,
        mcp_servers: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> AcpPromptResult:
        captured["mcp_servers"] = mcp_servers
        return AcpPromptResult(reply="ok", session_id="session-1")

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)
    harness.new_session("chat-123")
    assert captured["mcp_servers"] == [
        {
            "name": "github",
            "command": "npx",
            "args": ["-y", "@modelcontextprotocol/server-github"],
            "env": ["HARNESS_URL=http://localhost:4003"],
        }
    ]


def test_mcp_enable_disable_persists(monkeypatch, tmp_path: Path) -> None:
    """Enabled/disabled MCP servers are stored on the active record."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    config.harness.mcp = McpConfig(
        servers=[
            McpServerConfig(name="github", command="npx", args=["-y"], env=[]),
            McpServerConfig(name="local", command="/bin/echo", args=["x"], env=[]),
        ],
        default_enabled=["github"],
    )
    harness = ConversationHarness(config)

    def fake_create_session(prompt: str, *, mcp_servers=None, **kwargs: Any) -> AcpPromptResult:
        return AcpPromptResult(reply="ok", session_id="session-1")

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)
    harness.new_session("chat-abc")
    assert harness.status("chat-abc")["enabled_mcp_servers"] == ["github"]

    harness.mcp_enable("chat-abc", "local")
    assert harness.status("chat-abc")["enabled_mcp_servers"] == ["github", "local"]

    harness.mcp_disable("chat-abc", "github")
    assert harness.status("chat-abc")["enabled_mcp_servers"] == ["local"]


def test_new_session_syncs_skills(monkeypatch, tmp_path: Path) -> None:
    """New sessions sync enabled skills into the chat working directory."""
    from diploid_agent.config import SkillsConfig

    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    shared = tmp_path / "personas" / "shared"
    shared.mkdir(parents=True)
    skill_dir = shared / "skills" / "review"
    skill_dir.mkdir(parents=True)
    skill_dir.joinpath("SKILL.md").write_text(
        "---\nname: review\n---\n\nReview changes.\n",
        encoding="utf-8",
    )
    config.harness.skills = SkillsConfig(shared_root=shared, default_enabled=["review"])

    harness = ConversationHarness(config)

    def fake_create_session(prompt: str, *, mcp_servers=None, **kwargs: Any) -> AcpPromptResult:
        return AcpPromptResult(reply="ok", session_id="session-1")

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)
    harness.new_session("chat-123")
    assert (harness.chat_dir("chat-123") / ".devin" / "skills" / "review" / "SKILL.md").exists()


def test_soft_timeout_invites_continue(monkeypatch, tmp_path: Path) -> None:
    """A cancelled/partial ACP result prompts the user to Continue."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    def fake_create_session(
        prompt: str, *, cwd: Path | None = None, model: str | None = None, **kwargs: Any
    ):
        return AcpPromptResult(
            reply="Partial.",
            session_id="s-1",
            partial=True,
            cancelled=False,
            stop_reason="cancelled",
            timed_out=True,
        )

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)

    result = harness.process("chat-partial", "hello")
    assert "Partial" in result.reply
    assert result.notice and "Continue" in result.notice


def test_continue_uses_same_session_after_soft_timeout(monkeypatch, tmp_path: Path) -> None:
    """After a soft timeout, 'Continue' reuses the same ACP session and adds an anchor."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    def fake_create_session(
        prompt: str, *, cwd: Path | None = None, model: str | None = None, **kwargs: Any
    ):
        return AcpPromptResult(
            reply="Partial.",
            session_id="s-1",
            partial=True,
            cancelled=False,
            stop_reason="cancelled",
            timed_out=True,
        )

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)

    result1 = harness.process("chat-continue", "hello")
    assert result1.session_number == 1
    assert result1.session_id == "s-1"
    assert harness.active_record("chat-continue").last_stop_reason == "cancelled"

    sent: list[tuple[str, str]] = []

    def fake_send_message(
        session_id: str,
        prompt: str,
        *,
        cwd: Path | None = None,
        model: str | None = None,
        **kwargs: Any,
    ) -> AcpPromptResult:
        sent.append((session_id, prompt))
        return AcpPromptResult(reply="Continued.", session_id=session_id)

    monkeypatch.setattr(harness.client, "send_message", fake_send_message)

    result2 = harness.process("chat-continue", "Continue")
    assert result2.session_number == 1
    assert result2.session_id == "s-1"
    assert sent[0][0] == "s-1"
    assert "interrupted" in sent[0][1]


def test_user_stop_does_not_auto_continue(monkeypatch, tmp_path: Path) -> None:
    """A /stop marks the turn as 'stopped' so auto_continue does not restart it."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    def fake_create_session(
        prompt: str, *, cwd: Path | None = None, model: str | None = None, **kwargs: Any
    ):
        active = harness._active_turns.get("chat-stop")
        if active is not None:
            active.stopped = True
        return AcpPromptResult(
            reply="Partial.",
            session_id="s-1",
            partial=True,
            cancelled=True,
            stop_reason="cancelled",
        )

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)

    result1 = harness.process("chat-stop", "hello")
    assert result1.session_number == 1
    assert result1.session_id == "s-1"
    assert harness.active_record("chat-stop").last_stop_reason == "stopped"


def test_hard_timeout_rehydrates_and_restarts_transport(monkeypatch, tmp_path: Path) -> None:
    """A hard timeout forces a new session; a stuck transport is restarted once."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    def fake_create_session(
        prompt: str, *, cwd: Path | None = None, model: str | None = None, **kwargs: Any
    ):
        return AcpPromptResult(
            reply="",
            session_id="s-1",
            partial=True,
            stop_reason="timeout",
            timed_out=True,
        )

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)

    result1 = harness.process("chat-hard", "hello")
    assert result1.session_number == 1
    assert result1.reply == ""
    assert "Continue" in (result1.notice or "")
    assert harness.active_record("chat-hard").last_stop_reason == "timeout"

    restarts: list[None] = []
    monkeypatch.setattr(
        harness.client,
        "restart_transport",
        lambda reason=None, chat_id=None: restarts.append(None),
    )

    call_count = [0]

    def fake_create_session2(
        prompt: str,
        *,
        cwd: Path | None = None,
        model: str | None = None,
        **kwargs: Any,
    ) -> AcpPromptResult:
        call_count[0] += 1
        if call_count[0] == 1:
            raise TimeoutError("stuck")
        return AcpPromptResult(reply="Resumed.", session_id="s-2")

    monkeypatch.setattr(harness.client, "create_session", fake_create_session2)

    result2 = harness.process("chat-hard", "Continue")
    assert result2.session_number == 2
    assert result2.session_id == "s-2"
    assert "Resumed." in result2.reply
    assert len(restarts) == 1
    assert call_count[0] == 2


def test_hard_timeout_ask_first_when_auto_resend_off(monkeypatch, tmp_path: Path) -> None:
    """With auto-resend disabled, a non-continuation message after a hard timeout asks first."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    def fake_create_session(
        prompt: str, *, cwd: Path | None = None, model: str | None = None, **kwargs: Any
    ):
        return AcpPromptResult(
            reply="",
            session_id="s-1",
            partial=True,
            stop_reason="timeout",
            timed_out=True,
        )

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)

    result1 = harness.process("chat-ask", "hello")
    assert result1.session_number == 1
    assert result1.reply == ""
    assert "Continue" in (result1.notice or "")
    assert harness.active_record("chat-ask").last_stop_reason == "timeout"

    second_calls: list[str] = []

    def fake_create_session2(
        prompt: str, *, cwd: Path | None = None, model: str | None = None, **kwargs: Any
    ) -> AcpPromptResult:
        second_calls.append(prompt)
        return AcpPromptResult(reply="should not be called", session_id="s-2")

    monkeypatch.setattr(harness.client, "create_session", fake_create_session2)

    result2 = harness.process("chat-ask", "what about this instead")
    assert result2.session_number == 1
    assert "hard time limit" in result2.reply.lower()
    assert "Continue" in result2.reply
    assert len(second_calls) == 0
    assert harness.active_record("chat-ask").last_stop_reason == "timeout"


def test_hard_timeout_auto_resend_does_not_ask(monkeypatch, tmp_path: Path) -> None:
    """With auto-resend enabled, a non-continuation message after a hard timeout is resent."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root, acp_timeout_auto_resend=True)
    harness = ConversationHarness(config)

    def fake_create_session(
        prompt: str, *, cwd: Path | None = None, model: str | None = None, **kwargs: Any
    ):
        return AcpPromptResult(
            reply="",
            session_id="s-1",
            partial=True,
            stop_reason="timeout",
            timed_out=True,
        )

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)

    result1 = harness.process("chat-auto", "hello")
    assert result1.session_number == 1
    assert result1.reply == ""
    assert "Continue" in (result1.notice or "")
    assert harness.active_record("chat-auto").last_stop_reason == "timeout"

    def fake_create_session2(
        prompt: str, *, cwd: Path | None = None, model: str | None = None, **kwargs: Any
    ) -> AcpPromptResult:
        return AcpPromptResult(reply="Resumed.", session_id="s-2")

    monkeypatch.setattr(harness.client, "create_session", fake_create_session2)

    result2 = harness.process("chat-auto", "what about this instead")
    assert result2.session_number == 2
    assert result2.session_id == "s-2"
    assert "Resumed." in result2.reply

    transcript_path = harness.chat_dir("chat-auto") / "chat_transcript.jsonl"
    assert transcript_path.exists()
    transcript = [
        json.loads(line) for line in transcript_path.read_text().splitlines() if line.strip()
    ]
    system_notes = [e for e in transcript if e.get("role") == "system"]
    assert len(system_notes) == 1
    assert "interrupted by a hard timeout" in system_notes[0]["content"]


def test_restart_records_memory_item(monkeypatch, tmp_path: Path) -> None:
    """A transport restart writes a recallable memory observation."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    monkeypatch.setattr(harness.client, "restart_transport", lambda reason=None, chat_id=None: None)

    result = harness.restart("chat-restart")
    assert "restarted" in result.reply.lower()

    manager = harness.runtime._memory_manager("chat-restart")
    memory = manager.backend.recall("restart")
    assert "ACP transport restarted" in memory
    assert "user /restart" in memory


def test_continuation_triggers_match_punctuation(monkeypatch, tmp_path: Path) -> None:
    """Continuation triggers ignore surrounding punctuation and whitespace."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    assert harness._prompts.is_continuation_message("Continue.") is True
    assert harness._prompts.is_continuation_message("  Go On!  ") is True
    assert harness._prompts.is_continuation_message("proceed") is True
    assert harness._prompts.is_continuation_message("what to continue") is False


def test_continuation_triggers_normalize_config_side(tmp_path: Path) -> None:
    """A configured trigger carrying punctuation still matches a bare message."""
    from types import SimpleNamespace

    from diploid_agent.context.anchors import PromptAnchors

    anchors = PromptAnchors(
        SimpleNamespace(engine=SimpleNamespace(continuation_triggers=["Keep Going!", "don't stop"]))
    )
    assert anchors.is_continuation_message("keep going") is True
    assert anchors.is_continuation_message("keep going.") is True
    assert anchors.is_continuation_message("dont stop") is True
    assert anchors.is_continuation_message("halt") is False


def test_harness_has_dispatch_store_and_notifier(tmp_path: Path) -> None:
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)
    assert harness.dispatch_store is not None
    assert harness.notifier is not None


def test_harness_continue_turn_after_dispatch(monkeypatch, tmp_path: Path) -> None:
    from diploid_agent.acp_client import AcpPromptResult

    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    call_log: list[tuple[str, ...]] = []

    def fake_create_session(prompt, *, cwd=None, model=None, **kwargs):
        call_log.append(("create", prompt[:50], str(cwd), model))
        return AcpPromptResult(reply="Ready.", session_id="session-1")

    def fake_send_message(session_id, prompt, *, cwd=None, model=None, **kwargs):
        call_log.append(("send", session_id, prompt, model))
        return AcpPromptResult(reply="Done.")

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)
    monkeypatch.setattr(harness.client, "send_message", fake_send_message)

    # First user turn.
    harness.process("chat-1", "Please dispatch a task")

    # Create dispatch.
    chat_result = harness.dispatch("chat-1")

    # Simulate external worker completing the dispatch.
    result = harness.continue_turn(
        chat_result.dispatch_id, "Background task completed with result."
    )

    assert result.reply == "Done."
    assert any(c[0] == "send" for c in call_log)
    send_call = next(c for c in call_log if c[0] == "send")
    assert "Background task completed" in send_call[2]
    assert "Continue" in send_call[2]

    completed = harness.dispatch_store.get(chat_result.dispatch_id)
    assert completed is not None
    assert completed.status.value == "completed"


def test_harness_continue_turn_rehydrates_stale_session(monkeypatch, tmp_path: Path) -> None:
    from diploid_agent.acp_client import AcpPromptResult

    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    call_log: list[tuple[str, ...]] = []

    def fake_create_session(prompt, *, cwd=None, model=None, **kwargs):
        call_log.append(("create",))
        return AcpPromptResult(reply="Rehydrated.", session_id="session-2")

    def fake_send_message(session_id, prompt, *, cwd=None, model=None, **kwargs):
        call_log.append(("send",))
        raise RuntimeError("ACP session/prompt failed: Session not found")

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)
    monkeypatch.setattr(harness.client, "send_message", fake_send_message)

    harness.process("chat-1", "Please dispatch")
    chat_result = harness.dispatch("chat-1")
    result = harness.continue_turn(chat_result.dispatch_id, "result")

    assert result.reply == "Rehydrated."
    assert ("create",) in call_log


def test_rehydrate_reuses_transport(monkeypatch, tmp_path: Path) -> None:
    """A stale follow-up creates a new session without restarting the transport."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    create_count = [0]
    send_count = [0]

    def fake_create_session(prompt, *, cwd=None, model=None, **kwargs):
        create_count[0] += 1
        return AcpPromptResult(
            reply=f"Ready {create_count[0]}.",
            session_id=f"session-{create_count[0]}",
        )

    def fake_send_message(session_id, prompt, *, cwd=None, model=None, **kwargs):
        send_count[0] += 1
        if session_id == "session-1":
            raise AcpSessionStaleError(
                "session/prompt",
                {"code": -32002, "message": "Session not found"},
            )
        return AcpPromptResult(reply=f"Follow-up {session_id}.", session_id=session_id)

    restart_calls = [0]

    def fake_restart():
        restart_calls[0] += 1

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)
    monkeypatch.setattr(harness.client, "send_message", fake_send_message)
    monkeypatch.setattr(harness.client, "restart", fake_restart)

    result1 = harness.process("chat-1", "hello")
    assert result1.reply == "Ready 1."
    assert result1.session_id == "session-1"

    result2 = harness.process("chat-1", "follow-up")
    assert result2.reply == "Ready 2."
    assert result2.session_id == "session-2"
    assert restart_calls[0] == 0


def test_rehydrate_anchors_to_persisted_interrupted_turn(monkeypatch, tmp_path: Path) -> None:
    """A leftover on-disk partial snapshot feeds the interrupted-turn anchor."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    prompts: list[str] = []

    def fake_create_session(prompt, *, cwd=None, model=None, **kwargs):
        prompts.append(prompt)
        return AcpPromptResult(reply="Ready.", session_id=f"session-{len(prompts)}")

    def fake_send_message(session_id, prompt, *, cwd=None, model=None, **kwargs):
        raise AcpSessionStaleError(
            "session/prompt",
            {"code": -32002, "message": "Session not found"},
        )

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)
    monkeypatch.setattr(harness.client, "send_message", fake_send_message)
    monkeypatch.setattr(harness.client, "session_alive", lambda session_id: False)

    result1 = harness.process("chat-persist", "hello")
    assert result1.session_id == "session-1"

    # Simulate a harness restart mid-turn: the in-process ActiveTurn is gone,
    # but the continuity plugin left an interrupted-turn snapshot behind.
    chat_dir = tmp_path / "sessions" / "chat-persist"
    chat_dir.mkdir(parents=True, exist_ok=True)
    (chat_dir / "chat_interrupted_turn.json").write_text(
        json.dumps(
            {
                "session_number": 1,
                "turn_number": 2,
                "user_message": "follow-up",
                "message_text": "I was halfway through drafting the report",
                "thought_text": "outline first, then details",
                "updated_at": time.time(),
                "current_intent": "follow-up",
                "last_side_effect": "edit_file (completed)",
                "last_side_effect_at": time.time(),
            }
        )
    )

    result2 = harness.process("chat-persist", "follow-up")
    assert result2.session_id == "session-2"
    assert len(prompts) == 2
    rehydrated_prompt = prompts[1]
    assert "interrupted" in rehydrated_prompt.lower()
    assert "I was halfway through drafting the report" in rehydrated_prompt
    assert "edit_file (completed)" in rehydrated_prompt


def test_interrupted_turn_number_is_not_reused(monkeypatch, tmp_path: Path) -> None:
    """A killed turn's number is persisted and skipped by the next turn."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    def fake_create_session(prompt, *, cwd=None, model=None, **kwargs):
        return AcpPromptResult(reply="Ready.", session_id="session-1")

    def fake_send_message(session_id, prompt, *, cwd=None, model=None, **kwargs):
        return AcpPromptResult(reply="Follow-up.", session_id=session_id)

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)
    monkeypatch.setattr(harness.client, "send_message", fake_send_message)

    harness.process("chat-turns", "hello", notify=False)

    # Simulate a harness kill mid-turn: the record was reserved but not completed.
    record = harness.runtime.active_record("chat-turns")
    record.reserve_turn_number()
    harness.runtime.append_record(record)
    chat_dir = tmp_path / "sessions" / "chat-turns"
    chat_dir.mkdir(parents=True, exist_ok=True)
    (chat_dir / "chat_active_turn.json").write_text(
        json.dumps(
            {
                "session_number": 1,
                "turn_number": record.pending_turn_number,
                "user_message": "follow-up",
                "message_text": "partial draft",
                "updated_at": time.time(),
            }
        )
    )

    # A new process starts from the persisted state.
    new_harness = ConversationHarness(config)
    monkeypatch.setattr(new_harness.client, "create_session", fake_create_session)
    monkeypatch.setattr(new_harness.client, "send_message", fake_send_message)
    new_record = new_harness.runtime.active_record("chat-turns")
    assert new_record.turn_number == 1
    assert new_record.pending_turn_number == 2

    result = new_harness.process("chat-turns", "follow-up", notify=False)
    assert result.turn_number == 3
    assert new_harness.runtime.active_record("chat-turns").turn_number == 3
    assert new_harness.runtime.active_record("chat-turns").pending_turn_number is None


def test_rehydrate_ignores_persisted_snapshot_for_other_message(
    monkeypatch, tmp_path: Path
) -> None:
    """A persisted snapshot for a different user message is not anchored."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    prompts: list[str] = []

    def fake_create_session(prompt, *, cwd=None, model=None, **kwargs):
        prompts.append(prompt)
        return AcpPromptResult(reply="Ready.", session_id=f"session-{len(prompts)}")

    def fake_send_message(session_id, prompt, *, cwd=None, model=None, **kwargs):
        raise AcpSessionStaleError(
            "session/prompt",
            {"code": -32002, "message": "Session not found"},
        )

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)
    monkeypatch.setattr(harness.client, "send_message", fake_send_message)
    monkeypatch.setattr(harness.client, "session_alive", lambda session_id: False)

    harness.process("chat-other", "hello")

    chat_dir = tmp_path / "sessions" / "chat-other"
    chat_dir.mkdir(parents=True, exist_ok=True)
    (chat_dir / "chat_interrupted_turn.json").write_text(
        json.dumps(
            {
                "session_number": 1,
                "turn_number": 2,
                "user_message": "a different earlier request",
                "message_text": "I was halfway through drafting the report",
                "updated_at": time.time(),
                "current_intent": "a different earlier request",
                "last_side_effect": "edit_file (completed)",
                "last_side_effect_at": time.time(),
            }
        )
    )

    result2 = harness.process("chat-other", "follow-up")
    assert result2.session_id == "session-2"
    assert len(prompts) == 2
    rehydrated_prompt = prompts[1]
    assert "I was halfway through drafting the report" not in rehydrated_prompt
    assert "edit_file (completed)" not in rehydrated_prompt


def test_rehydrate_survives_malformed_persisted_turn(monkeypatch, tmp_path: Path) -> None:
    """A corrupt-but-valid-JSON turn snapshot must not abort rehydration."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    prompts: list[str] = []

    def fake_create_session(prompt, *, cwd=None, model=None, **kwargs):
        prompts.append(prompt)
        return AcpPromptResult(reply="Ready.", session_id=f"session-{len(prompts)}")

    def fake_send_message(session_id, prompt, *, cwd=None, model=None, **kwargs):
        raise AcpSessionStaleError(
            "session/prompt",
            {"code": -32002, "message": "Session not found"},
        )

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)
    monkeypatch.setattr(harness.client, "send_message", fake_send_message)
    monkeypatch.setattr(harness.client, "session_alive", lambda session_id: False)

    harness.process("chat-bad", "hello")

    chat_dir = tmp_path / "sessions" / "chat-bad"
    chat_dir.mkdir(parents=True, exist_ok=True)
    # Non-string user_message: the match gate must skip, not crash.
    (chat_dir / "chat_interrupted_turn.json").write_text(
        json.dumps({"user_message": 123, "message_text": "marker-interrupted-leak"})
    )
    # Matching user_message but a non-string text field: skipped, not sliced.
    (chat_dir / "chat_active_turn.json").write_text(
        json.dumps(
            {
                "user_message": "follow-up",
                "message_text": 123,
                "thought_text": "marker-active-leak",
            }
        )
    )

    result2 = harness.process("chat-bad", "follow-up")
    assert result2.session_id == "session-2"
    assert len(prompts) == 2
    assert "marker-interrupted-leak" not in prompts[1]
    assert "marker-active-leak" not in prompts[1]


def test_first_turn_metrics_captured_per_session(monkeypatch, tmp_path: Path) -> None:
    """first_turn_metrics records the first prompt's calibration sample once."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    def fake_create_session(prompt, *, cwd=None, model=None, **kwargs):
        return AcpPromptResult(
            reply="Ready.",
            session_id="s-1",
            usage={"inputTokens": 1000, "outputTokens": 100},
        )

    def fake_send_message(session_id, prompt, *, cwd=None, model=None, **kwargs):
        return AcpPromptResult(
            reply="Follow-up.",
            session_id=session_id,
            usage={"inputTokens": 5000, "outputTokens": 100},
        )

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)
    monkeypatch.setattr(harness.client, "send_message", fake_send_message)

    harness.process("chat-ftm", "hello")
    record = harness.active_record("chat-ftm")
    assert record.first_turn_metrics is not None
    assert record.first_turn_metrics["input_tokens"] == 1000
    assert record.first_turn_metrics["prompt_chars"] > 0

    # A follow-up on the same session does not overwrite the first-turn sample.
    harness.process("chat-ftm", "follow-up")
    record = harness.active_record("chat-ftm")
    assert record.first_turn_metrics["input_tokens"] == 1000
    assert record.last_turn_metrics["input_tokens"] == 5000

    # A user-driven /new captures the synthetic activation turn's sample.
    def fake_create_session2(prompt, *, cwd=None, model=None, **kwargs):
        return AcpPromptResult(
            reply="New session ready.",
            session_id="s-2",
            usage={"inputTokens": 2000, "outputTokens": 50},
        )

    monkeypatch.setattr(harness.client, "create_session", fake_create_session2)
    harness.new_session("chat-ftm")
    record = harness.active_record("chat-ftm")
    assert record.first_turn_metrics["input_tokens"] == 2000


def test_turn_controller_rehydration_survives_model_error(monkeypatch, tmp_path: Path) -> None:
    """A model error during rehydration returns a ChatResult and records the stop reason."""
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    create_count = [0]

    def fake_create_session(prompt, *, cwd=None, model=None, **kwargs):
        create_count[0] += 1
        if create_count[0] == 2:
            raise AcpModelError(
                "session/new",
                {
                    "code": -32002,
                    "message": "Resource not found",
                    "data": {"uri": "Model not found: unknown. Available models: 'swe-1-7'"},
                },
            )
        return AcpPromptResult(reply="Ready.", session_id="session-1")

    def fake_send_message(session_id, prompt, *, cwd=None, model=None, **kwargs):
        raise AcpSessionStaleError(
            "session/prompt",
            {"code": -32002, "message": "Session not found"},
        )

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)
    monkeypatch.setattr(harness.client, "send_message", fake_send_message)

    result1 = harness.process("chat-1", "hello")
    assert result1.session_id == "session-1"

    result2 = harness.process("chat-1", "follow-up")
    assert isinstance(result2, ChatResult)
    assert "Could not continue" in result2.reply
    record = harness.runtime.active_record("chat-1")
    assert record is not None
    assert record.last_stop_reason == "error"


def test_first_prompt_includes_chat_memory_block(monkeypatch, tmp_path: Path) -> None:
    """A first-turn prompt includes the on-disk chat memory block."""
    from diploid_agent.acp_client import AcpPromptResult

    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = _make_config(tmp_path, fixture_root)
    harness = ConversationHarness(config)

    prompts: list[str] = []

    def fake_create_session(prompt, *, cwd=None, model=None, **kwargs):
        prompts.append(prompt)
        return AcpPromptResult(reply="Ready.", session_id="session-1")

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)
    monkeypatch.setattr(
        harness.client,
        "send_message",
        lambda *a, **kwargs: AcpPromptResult(reply="Follow-up."),
    )

    mgr = harness._memory_manager("chat-mem")
    mgr.retain("We agreed on Postgres.", tags=["memory"])

    harness.process("chat-mem", "hello")
    assert len(prompts) == 1
    assert "## Chat memory" in prompts[0]
    assert "### On disk" in prompts[0]
    assert "Postgres" in prompts[0]


def _make_portable_runtime(tmp_path: Path):
    import sys

    from diploid_agent.engine import TurnResult
    from diploid_agent.runtime.agent_runtime import AgentRuntime

    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    config = Config(
        diploid=DiploidConfig(bin=sys.executable, model="swe-1-7"),
        persona=PersonaConfig(
            name="test-pilot",
            profile_root=fixture_root,
            fleet_root=tmp_path / "fleet",
        ),
        harness=HarnessConfig(
            sessions_root=tmp_path / "sessions",
            session_store_path=tmp_path / "sessions.jsonl",
            memory={"backend": "file"},  # type: ignore[arg-type]
        ),
        secrets=Secrets(WINDSURF_API_KEY="test-key"),
    )
    runtime = AgentRuntime(config)

    class _FakeEngine:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str | None]] = []
            self.restarts: int = 0
            self.alive_calls: int = 0
            self.resume_calls: int = 0
            self.context_usage: dict[str, Any] | None = None

        def prompt(self, request, *, session_id=None, on_chunk=None, on_update=None):
            self.calls.append(("prompt", session_id))
            return TurnResult(reply="ok", session_id=session_id or "s-new")

        def resume_session(self, session_id, **kwargs):
            self.resume_calls += 1
            self.calls.append(("resume", session_id))
            return session_id

        def session_alive(self, session_id):
            self.alive_calls += 1
            return False

        def restart(self, reason=None, chat_id=None):
            self.restarts += 1

        def drain_session_replay(self, session_id):
            return []

        def latest_context_usage(self, session_id):
            return self.context_usage

        def list_models(self):
            return ["swe-1-7", "swe-2-high"]

        def is_stale_session_error(self, exc):
            return isinstance(exc, AcpSessionStaleError)

        def is_transport_error(self, exc):
            return False

        def is_acp_error(self, exc):
            return isinstance(exc, AcpModelError)

        def is_fatal_acp_error(self, exc):
            return isinstance(exc, AcpModelError)

        def close(self):
            pass

    fake = _FakeEngine()
    runtime.engine = fake
    return runtime, fake


def test_process_cleans_active_turns_on_append_and_notifier_failure(
    tmp_path: Path, monkeypatch
) -> None:
    runtime, _fake = _make_portable_runtime(tmp_path)
    try:
        runtime.process("chat-wedge", "first")

        # Failure inside append_record must not wedge _active_turns.
        orig_append = runtime.append_record
        monkeypatch.setattr(
            runtime,
            "append_record",
            lambda rec: (_ for _ in ()).throw(OSError("disk full")),
        )
        with pytest.raises(OSError, match="disk full"):
            runtime.process("chat-wedge", "second")
        assert "chat-wedge" not in runtime._active_turns

        # Failure inside notifier_stream.start must not wedge _active_turns.
        monkeypatch.setattr(runtime, "append_record", orig_append)
        from diploid_agent.turn.notifier import _NotifyStream

        monkeypatch.setattr(
            _NotifyStream,
            "start",
            lambda self: (_ for _ in ()).throw(RuntimeError("telegram boom")),
        )
        with pytest.raises(RuntimeError, match="telegram boom"):
            runtime.process("chat-wedge", "third")
        assert "chat-wedge" not in runtime._active_turns
    finally:
        runtime.shutdown()


def test_process_delivers_early_error_chat_result(tmp_path: Path, monkeypatch) -> None:
    runtime, fake = _make_portable_runtime(tmp_path)
    try:
        runtime.process("chat-early", "hello")
        monkeypatch.setattr(type(runtime), "_outbox_delivery_enabled", property(lambda self: True))
        delivered: list[ChatResult] = []
        finished: list[ChatResult] = []
        monkeypatch.setattr(runtime, "_deliver_chat_result", lambda cid, cr: delivered.append(cr))
        from diploid_agent.turn.notifier import _NotifyStream

        monkeypatch.setattr(_NotifyStream, "finish", lambda self, cr: finished.append(cr) or [])
        monkeypatch.setattr(
            fake,
            "prompt",
            lambda *a, **k: (_ for _ in ()).throw(
                AcpModelError("session/prompt", {"code": -32002, "message": "model gone"})
            ),
        )

        res = runtime.process("chat-early", "follow-up", notify=True)
        assert "Could not continue" in res.reply
        assert len(finished) == 1 and finished[0].reply == res.reply
        assert len(delivered) == 1 and delivered[0].reply == res.reply
        rec = runtime.active_record("chat-early")
        assert rec is not None and rec.last_stop_reason == "error"
    finally:
        runtime.shutdown()


def test_implicit_new_session_does_not_leak_pending_turn_number(tmp_path: Path) -> None:
    runtime, _fake = _make_portable_runtime(tmp_path)
    try:
        r1 = runtime.process("chat-boundary", "first")
        assert r1.session_number == 1 and r1.turn_number == 1
        old_rec = runtime.active_record("chat-boundary")
        assert old_rec is not None

        r2 = runtime.process("chat-boundary", "switch", model="swe-2-high")
        assert r2.session_number == 2
        assert r2.turn_number == 1
        assert old_rec.pending_turn_number is None
    finally:
        runtime.shutdown()


def test_pipeline_rehydrate_propagates_prompt_chars_and_runs_after_hook(
    tmp_path: Path, monkeypatch
) -> None:
    from diploid_agent.engine import TurnResult

    runtime, fake = _make_portable_runtime(tmp_path)
    try:
        runtime.process("chat-rehy", "hello")
        after_calls: list[str] = []
        monkeypatch.setattr(
            runtime._plugins,
            "after_engine_call",
            lambda cid, ctx: after_calls.append(ctx.reply) or ctx,
        )
        call_n = [0]

        def flaky_prompt(request, *, session_id=None, on_chunk=None, on_update=None):
            call_n[0] += 1
            if call_n[0] == 1:
                raise AcpSessionStaleError("session/prompt", {"code": -32002, "message": "stale"})
            return TurnResult(reply="recovered", session_id="s-2")

        monkeypatch.setattr(fake, "prompt", flaky_prompt)
        res = runtime.process("chat-rehy", "follow-up")
        assert res.reply == "recovered"
        assert after_calls == ["recovered"]
        rec = runtime.active_record("chat-rehy")
        assert rec is not None
        assert rec.first_turn_metrics is not None
        assert rec.first_turn_metrics["prompt_chars"] > 0
    finally:
        runtime.shutdown()


def test_rehydrate_separates_resume_prompt_fatal_error_and_skips_alive_after_restart(
    tmp_path: Path, monkeypatch
) -> None:
    from diploid_agent.models import ActiveTurn

    runtime, fake = _make_portable_runtime(tmp_path)
    try:
        runtime.config.engine.acp_resume_enabled = True
        runtime.process("chat-rehy2", "hello")
        rec = runtime.active_record("chat-rehy2")
        assert rec is not None
        events: list[tuple[str, dict[str, Any]]] = []
        runtime.lifecycle_log = type(
            "LC", (), {"write": lambda self, ev, **kw: events.append((ev, kw))}
        )()

        # 1) Resume succeeds, prompt raises fatal AcpModelError -> NOT resume.failure.
        monkeypatch.setattr(
            fake,
            "prompt",
            lambda *a, **k: (_ for _ in ()).throw(
                AcpModelError("session/prompt", {"code": -32002, "message": "bad model"})
            ),
        )
        runtime._active_turns["chat-rehy2"] = ActiveTurn("chat-rehy2", rec.session_id, "hi", 0.0)
        ret = runtime.turn_controller.rehydrate._rehydrate(
            "chat-rehy2",
            "hi",
            rec,
            rec.model,
            on_chunk=lambda t: None,
            on_update=lambda u: None,
        )
        assert isinstance(ret, ChatResult)
        assert "Could not continue" in ret.reply
        names = [e[0] for e in events]
        assert "rehydrate.resume.prompt_error" in names
        assert "rehydrate.resume.failure" not in names
        assert rec.last_stop_reason == "error"

        # 2) restart_first=True with acp_resume_enabled=False skips session_alive.
        runtime.config.engine.acp_resume_enabled = False
        fake.alive_calls = 0
        monkeypatch.setattr(
            fake,
            "prompt",
            lambda *a, **k: (_ for _ in ()).throw(TimeoutError("stuck")),
        )
        events.clear()
        ret2 = runtime.turn_controller.rehydrate._rehydrate(
            "chat-rehy2",
            "hi",
            rec,
            rec.model,
            on_chunk=lambda t: None,
            on_update=lambda u: None,
            restart_first=True,
        )
        assert isinstance(ret2, ChatResult)
        assert fake.alive_calls == 0
        assert "rehydrate.new_session.exhausted" in [e[0] for e in events]
    finally:
        runtime._active_turns.pop("chat-rehy2", None)
        runtime.shutdown()


def test_pipeline_persists_context_usage_without_monotonic_field(
    tmp_path: Path, monkeypatch
) -> None:
    from diploid_agent.acp_client.types import ACP_CONTEXT_USAGE_SOURCE

    runtime, fake = _make_portable_runtime(tmp_path)
    try:
        fake.context_usage = {
            "session_id": "s-new",
            "size": 100000,
            "used": 12000,
            "observed_at_wall": 1000.0,
            "observed_at_monotonic": 42.5,
            "transport_generation": 3,
            "freshness": "fresh",
            "staleness_reason": None,
            "source": ACP_CONTEXT_USAGE_SOURCE,
        }
        monkeypatch.setattr(runtime, "_latest_server_context_usage", lambda sid: fake.context_usage)
        runtime.process("chat-ctx", "hello")
        rec = runtime.active_record("chat-ctx")
        assert rec is not None
        assert rec.server_context_usage is not None
        assert "observed_at_monotonic" not in rec.server_context_usage
        assert "transport_generation" not in rec.server_context_usage
        assert rec.server_context_usage["used"] == 12000
    finally:
        runtime.shutdown()


def test_pipeline_skips_manual_fold_consume_on_empty_partial_result(
    tmp_path: Path, monkeypatch
) -> None:
    import diploid_agent.turn.pipeline as pipeline_module
    from diploid_agent.engine import TurnResult
    from diploid_agent.manual_fold import pending_path

    runtime, fake = _make_portable_runtime(tmp_path)
    try:
        runtime.process("chat-mf", "hello", model="swe-2-high")
        parent = runtime.active_record("chat-mf")
        assert parent is not None
        assert parent.model == "swe-2-high"

        chat_dir = runtime.chat_dir("chat-mf")
        chat_dir.mkdir(parents=True, exist_ok=True)
        (chat_dir / "chat_self_state.md").write_text("# self state\n\nsynthetic state\n")
        (chat_dir / "chat_MEMORY.md").write_text("# chat memory\n\nsynthetic memory\n")
        (chat_dir / "chat_PROMOTED.md").write_text("synthetic promoted\n")
        (chat_dir / "chat_open_items.jsonl").write_text(
            '{"status":"open","summary":"synthetic open item"}\n'
        )
        assert "Manual fold complete" in runtime.manual_fold("chat-mf").reply
        assert pending_path(chat_dir).exists()

        consume_calls: list[str] = []
        orig_consume = pipeline_module.consume_pending_restoration
        monkeypatch.setattr(
            pipeline_module,
            "consume_pending_restoration",
            lambda d, fid: consume_calls.append(fid) or orig_consume(d, fid),
        )
        used_models: list[str | None] = []

        def partial_prompt(request, *, session_id=None, on_chunk=None, on_update=None):
            used_models.append(request.model)
            return TurnResult(reply="", session_id="s-post", partial=True, stop_reason="timeout")

        monkeypatch.setattr(fake, "prompt", partial_prompt)
        res = runtime.process("chat-mf", "wake")
        assert used_models == ["swe-2-high"]  # inherited model from control_plane_parent
        assert consume_calls == []  # empty partial must NOT consume marker
        assert pending_path(chat_dir).exists()
        rec = runtime.active_record("chat-mf")
        assert rec is not None and rec.parent == parent.session_number
        assert "not marked completed" in (res.notice or "")
    finally:
        runtime.shutdown()


def test_conversation_harness_getattr_missing_runtime_no_recursion() -> None:
    bare = object.__new__(ConversationHarness)
    with pytest.raises(AttributeError):
        _ = bare.runtime
    with pytest.raises(AttributeError):
        _ = bare.some_missing_attr


@pytest.mark.parametrize(
    "exc",
    [
        ValueError("agy model selection requires server-advertised configOptions"),
        KeyError("missing_field"),
    ],
)
def test_pipeline_catches_value_and_key_errors_and_marks_stop_reason_error(
    tmp_path: Path, monkeypatch, exc: Exception
) -> None:
    runtime, fake = _make_portable_runtime(tmp_path)
    try:
        runtime.process("chat-ve", "hello")
        rec = runtime.active_record("chat-ve")
        assert rec is not None

        def boom(*args, **kwargs):
            raise exc

        monkeypatch.setattr(fake, "prompt", boom)
        result = runtime.process("chat-ve", "follow-up")
        assert "Unexpected error:" in result.reply
        updated = runtime.active_record("chat-ve")
        assert updated is not None
        assert updated.last_stop_reason == "error"
    finally:
        runtime.shutdown()


def test_session_hold_op_rejects_reentry_atomically(tmp_path: Path) -> None:
    runtime, _ = _make_portable_runtime(tmp_path)
    try:
        with runtime.turn_controller.session._hold_session_op("chat-op"):
            assert "chat-op" in runtime._session_ops
            with (
                pytest.raises(RuntimeError, match="already in progress"),
                runtime.turn_controller.session._hold_session_op("chat-op"),
            ):
                pass
        assert "chat-op" not in runtime._session_ops
    finally:
        runtime.shutdown()
