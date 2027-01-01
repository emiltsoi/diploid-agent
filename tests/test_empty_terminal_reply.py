"""Regression tests for terminal empty ACP replies."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from diploid_agent.acp_client import AcpClient, AcpPromptResult, AcpSessionStaleError
from diploid_agent.config import (
    Config,
    DiploidConfig,
    HarnessConfig,
    PersonaConfig,
    Secrets,
)
from diploid_agent.harness import ConversationHarness


def _make_config(tmp_path: Path, fixture_root: Path) -> Config:
    return Config(
        diploid=DiploidConfig(
            bin="/bin/echo",
            model="swe-1-7",
            acp_resume_enabled=True,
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


def _harness(tmp_path: Path) -> ConversationHarness:
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    return ConversationHarness(_make_config(tmp_path, fixture_root))


def test_terminal_empty_end_turn_does_not_rehydrate_and_returns_notice(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    harness = _harness(tmp_path)
    create_count = 0
    send_prompts: list[str] = []
    resume_calls: list[str] = []

    def fake_create_session(prompt: str, *, cwd=None, model=None, **kwargs: Any):
        nonlocal create_count
        create_count += 1
        return AcpPromptResult(reply="Ready.", session_id="s-1", stop_reason="end_turn")

    def fake_send_message(session_id: str, prompt: str, *, cwd=None, model=None, **kwargs: Any):
        send_prompts.append(prompt)
        return AcpPromptResult(reply="", session_id=session_id, stop_reason="end_turn")

    def fake_resume_session(session_id: str, **kwargs: Any) -> str:
        resume_calls.append(session_id)
        return session_id

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)
    monkeypatch.setattr(harness.client, "send_message", fake_send_message)
    monkeypatch.setattr(harness.client, "resume_session", fake_resume_session)

    first = harness.process("chat-empty-terminal", "hello")
    assert first.session_id == "s-1"
    result = harness.process("chat-empty-terminal", "please read the canary")

    assert result.reply == ""
    assert result.notice is not None
    assert "ended without assistant text" in result.notice
    assert "No additional automatic retry was performed" in result.notice
    assert create_count == 1
    assert len(send_prompts) == 1
    assert resume_calls == []
    assert harness.active_record("chat-empty-terminal").last_stop_reason == "completed"

    events = [
        event
        for event in harness.runtime.lifecycle_log.recent_events()
        if event.get("event") == "turn.empty_terminal_reply"
    ]
    assert len(events) == 1
    assert events[0]["session_id"] == "s-1"
    assert events[0]["detail"]["stop_reason"] == "end_turn"
    assert events[0]["detail"]["lane_class"] == "unknown"
    assert events[0]["detail"]["retained_side_effect_count"] == 0
    assert events[0]["detail"]["automatic_rehydration"] == "suppressed_terminal_empty_reply"


def test_empty_terminal_lifecycle_event_is_metadata_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    harness = _harness(tmp_path)
    sensitive_path = "/private-test-canary/do-not-log.txt"

    def fake_create_session(prompt: str, *, cwd=None, model=None, **kwargs: Any):
        return AcpPromptResult(reply="Ready.", session_id="s-1", stop_reason="end_turn")

    def fake_send_message(session_id: str, prompt: str, *, cwd=None, model=None, **kwargs: Any):
        on_update = kwargs.get("on_update")
        if on_update is not None:
            on_update(
                {
                    "sessionUpdate": "tool_call",
                    "toolCallId": "call-sensitive",
                    "title": "read_file sensitive tool title",
                    "status": "failed",
                    "rawInput": {"path": sensitive_path},
                }
            )
        return AcpPromptResult(reply="", session_id=session_id, stop_reason="end_turn")

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)
    monkeypatch.setattr(harness.client, "send_message", fake_send_message)

    harness.process("chat-empty-metadata", "hello")
    harness.process("chat-empty-metadata", "please read the canary")

    events = [
        event
        for event in harness.runtime.lifecycle_log.recent_events()
        if event.get("event") == "turn.empty_terminal_reply"
    ]
    assert len(events) == 1
    detail = events[0]["detail"]
    assert detail["retained_side_effect_count"] == 1
    assert detail["retained_side_effect_statuses"] == ["failed"]
    serialized = json.dumps(events[0], sort_keys=True)
    assert sensitive_path not in serialized
    assert "sensitive tool title" not in serialized
    assert "rawInput" not in serialized


def test_missing_stop_reason_empty_result_still_rehydrates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    harness = _harness(tmp_path)
    create_count = 0
    send_count = 0

    def fake_create_session(prompt: str, *, cwd=None, model=None, **kwargs: Any):
        nonlocal create_count
        create_count += 1
        return AcpPromptResult(
            reply=f"Ready {create_count}.",
            session_id=f"session-{create_count}",
            stop_reason="end_turn",
        )

    def fake_send_message(session_id: str, prompt: str, *, cwd=None, model=None, **kwargs: Any):
        nonlocal send_count
        send_count += 1
        return AcpPromptResult(reply="", session_id=session_id, stop_reason=None)

    def fake_resume_session(session_id: str, **kwargs: Any) -> str:
        raise RuntimeError("resume unavailable in test")

    monkeypatch.setattr(harness.client, "create_session", fake_create_session)
    monkeypatch.setattr(harness.client, "send_message", fake_send_message)
    monkeypatch.setattr(harness.client, "resume_session", fake_resume_session)

    first = harness.process("chat-empty-missing-stop", "hello")
    assert first.session_id == "session-1"
    result = harness.process("chat-empty-missing-stop", "follow-up")

    assert result.reply == "Ready 2."
    assert result.session_id == "session-2"
    assert create_count == 2
    assert send_count == 1


async def test_acp_prompt_empty_response_without_stop_reason_is_stale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = AcpClient(agent_bin="/bin/true", api_key="test-key")
    client._state._loop = asyncio.get_running_loop()

    async def fake_send(
        msg: dict[str, Any],
        timeout: float | None = None,
        on_wire_written: Any = None,
        write_generation: int | None = None,
    ) -> None:
        if on_wire_written is not None:
            on_wire_written()
        client._state._pending[msg["id"]].set_result(
            {"jsonrpc": "2.0", "id": msg["id"], "result": {}}
        )

    monkeypatch.setattr(client._transport, "_send", fake_send)

    with pytest.raises(AcpSessionStaleError, match="returned an empty reply"):
        await client._prompt("s-1", "hello")
