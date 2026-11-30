"""Focused tests for deliberate compaction lifecycle evidence."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from diploid_agent.acp_client import AcpClient, AcpPromptResult, _Prompt
from diploid_agent.acp_client.transport import _acp_recv_log_preview
from diploid_agent.engine.acp import AcpEngine
from diploid_agent.engine.fake import FakeAgentEngine


def _client() -> AcpClient:
    return AcpClient(agent_bin="/bin/true", api_key="test-key")


def _mark_wire_written(kwargs: dict[str, Any]) -> None:
    callback = kwargs.get("on_wire_written")
    if callback is not None:
        callback()


def test_compaction_wire_log_is_redacted_before_preview_truncation() -> None:
    secret = "private summary body " * 30
    line = (
        json.dumps(
            {
                "jsonrpc": "2.0",
                "method": "_cognition.ai/compaction",
                "params": {"sessionId": "s-1", "status": "completed", "summary": secret},
            }
        )
        + "\n"
    ).encode()

    preview = _acp_recv_log_preview(line)

    assert preview == "<redacted _cognition.ai/compaction notification>"
    assert str(len(line)) not in preview
    assert secret[:20] not in preview
    assert "summary" not in preview


def test_non_compaction_wire_log_keeps_existing_bounded_preview() -> None:
    line = (
        b'{"jsonrpc":"2.0","method":"session/update","params":{"text":"hello' + b"x" * 300 + b'"}\n'
    )

    preview = _acp_recv_log_preview(line)

    assert preview.startswith('{"jsonrpc":"2.0"')
    assert len(preview) == 200


def test_compaction_event_capture_is_structural_and_privacy_safe() -> None:
    client = _client()
    secret = "must-not-be-retained"

    client._record_compaction_notification(
        {
            "sessionId": "s-1",
            "status": "completed",
            "summary": secret,
            "messages": [{"role": "user", "content": secret}],
        }
    )

    events = list(client._state._compaction_events["s-1"])
    assert len(events) == 1
    event = events[0]
    assert event.session_id == "s-1"
    assert event.status == "completed"
    assert event.sequence == 1
    assert event.transport_generation == client._state.generation
    assert not hasattr(event, "summary")
    assert secret not in repr(event)


async def test_compact_session_invokes_literal_compact_and_classifies_completed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _client()
    client._state._loop = asyncio.get_running_loop()
    invoked: list[str] = []

    async def fake_prompt(session_id: str, text: str, **kwargs: Any) -> AcpPromptResult:
        invoked.append(text)
        _mark_wire_written(kwargs)
        client._record_compaction_notification({"sessionId": session_id, "status": "started"})
        client._record_compaction_notification(
            {
                "sessionId": session_id,
                "status": "completed",
                "summary": "secret summary body",
            }
        )
        return AcpPromptResult(reply="", session_id=session_id, stop_reason="end_turn")

    monkeypatch.setattr(client, "_prompt", fake_prompt)

    result = await client._sessions._compact_session("s-1", timeout=1.0, wait_timeout=0.5)

    assert invoked == ["/compact"]
    assert result.outcome == "completed"
    assert [event.status for event in result.events] == ["started", "completed"]
    assert result.error is None
    assert client._state._compaction_waiters == {}


async def test_compact_session_timeout_is_unevaluable(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client()
    client._state._loop = asyncio.get_running_loop()

    async def fake_prompt(session_id: str, text: str, **kwargs: Any) -> AcpPromptResult:
        _mark_wire_written(kwargs)
        return AcpPromptResult(reply="", session_id=session_id, stop_reason="end_turn")

    monkeypatch.setattr(client, "_prompt", fake_prompt)

    result = await client._sessions._compact_session("s-1", timeout=1.0, wait_timeout=0.01)

    assert result.outcome == "timeout_unevaluable"
    assert result.events == []
    assert result.error is not None


async def test_compact_session_missing_wire_boundary_degrades_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _client()
    client._state._loop = asyncio.get_running_loop()

    async def fake_prompt(session_id: str, text: str, **kwargs: Any) -> AcpPromptResult:
        return AcpPromptResult(reply="", session_id=session_id, stop_reason="end_turn")

    monkeypatch.setattr(client, "_prompt", fake_prompt)

    result = await client._sessions._compact_session("s-1", timeout=1.0, wait_timeout=0.01)

    assert result.outcome == "evidence_degraded"
    assert result.error is not None
    assert "wire boundary" in result.error


async def test_compact_session_ignores_other_session_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _client()
    client._state._loop = asyncio.get_running_loop()

    async def fake_prompt(session_id: str, text: str, **kwargs: Any) -> AcpPromptResult:
        _mark_wire_written(kwargs)
        client._record_compaction_notification({"sessionId": "s-2", "status": "completed"})
        return AcpPromptResult(reply="", session_id=session_id, stop_reason="end_turn")

    monkeypatch.setattr(client, "_prompt", fake_prompt)

    result = await client._sessions._compact_session("s-1", timeout=1.0, wait_timeout=0.01)

    assert result.outcome == "timeout_unevaluable"
    assert result.events == []


async def test_compact_session_classifies_failed_with_overlap_as_possible_preemption(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _client()
    client._state._loop = asyncio.get_running_loop()

    async def fake_prompt(session_id: str, text: str, **kwargs: Any) -> AcpPromptResult:
        _mark_wire_written(kwargs)
        waiter = client._state._compaction_waiters[session_id][0]
        waiter.overlapping_prompt = True
        client._record_compaction_notification({"sessionId": session_id, "status": "failed"})
        return AcpPromptResult(reply="", session_id=session_id, stop_reason="end_turn")

    monkeypatch.setattr(client, "_prompt", fake_prompt)

    result = await client._sessions._compact_session("s-1", timeout=1.0, wait_timeout=0.5)

    assert result.outcome == "possible_preemption"
    assert [event.status for event in result.events] == ["failed"]


async def test_compact_session_sends_literal_compact_as_ordinary_session_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _client()
    client._state._loop = asyncio.get_running_loop()
    sent: list[dict[str, Any]] = []

    async def fake_send(
        msg: dict[str, Any],
        timeout: float | None = None,
        on_wire_written: Any = None,
    ) -> None:
        sent.append(msg)
        if on_wire_written is not None:
            on_wire_written()
        client._record_compaction_notification({"sessionId": "s-1", "status": "completed"})
        client._state._pending[msg["id"]].set_result(
            {"jsonrpc": "2.0", "id": msg["id"], "result": {"stopReason": "end_turn"}}
        )

    monkeypatch.setattr(client._transport, "_send", fake_send)

    result = await client._sessions._compact_session("s-1", timeout=1.0, wait_timeout=0.5)

    assert len(sent) == 1
    assert sent[0]["method"] == "session/prompt"
    assert sent[0]["params"] == {
        "sessionId": "s-1",
        "prompt": [{"type": "text", "text": "/compact"}],
    }
    assert result.invocation_result.stop_reason == "end_turn"
    assert result.invocation_result.usage is None
    assert result.outcome == "completed"


async def test_compact_session_ignores_terminal_event_before_wire_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _client()
    client._state._loop = asyncio.get_running_loop()

    async def fake_send(
        msg: dict[str, Any],
        timeout: float | None = None,
        on_wire_written: Any = None,
    ) -> None:
        client._record_compaction_notification({"sessionId": "s-1", "status": "completed"})
        if on_wire_written is not None:
            on_wire_written()
        client._state._pending[msg["id"]].set_result(
            {"jsonrpc": "2.0", "id": msg["id"], "result": {"stopReason": "end_turn"}}
        )

    monkeypatch.setattr(client._transport, "_send", fake_send)

    result = await client._sessions._compact_session("s-1", timeout=1.0, wait_timeout=0.01)

    assert result.outcome == "timeout_unevaluable"
    assert result.events == []


async def test_compact_session_accepts_fast_terminal_event_after_wire_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _client()
    client._state._loop = asyncio.get_running_loop()

    async def fake_send(
        msg: dict[str, Any],
        timeout: float | None = None,
        on_wire_written: Any = None,
    ) -> None:
        if on_wire_written is not None:
            on_wire_written()
        client._record_compaction_notification({"sessionId": "s-1", "status": "completed"})
        client._state._pending[msg["id"]].set_result(
            {"jsonrpc": "2.0", "id": msg["id"], "result": {"stopReason": "end_turn"}}
        )

    monkeypatch.setattr(client._transport, "_send", fake_send)

    result = await client._sessions._compact_session("s-1", timeout=1.0, wait_timeout=0.5)

    assert result.outcome == "completed"
    assert [event.status for event in result.events] == ["completed"]


async def test_compact_session_wire_failure_alone_is_failed_or_canceled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _client()
    client._state._loop = asyncio.get_running_loop()

    async def fake_prompt(session_id: str, text: str, **kwargs: Any) -> AcpPromptResult:
        _mark_wire_written(kwargs)
        client._record_compaction_notification({"sessionId": session_id, "status": "failed"})
        return AcpPromptResult(reply="", session_id=session_id, stop_reason="end_turn")

    monkeypatch.setattr(client, "_prompt", fake_prompt)

    result = await client._sessions._compact_session("s-1", timeout=1.0, wait_timeout=0.5)

    assert result.outcome == "failed_or_canceled"
    assert result.outcome != "possible_preemption"


async def test_compact_session_transport_generation_change_degrades_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _client()
    client._state._loop = asyncio.get_running_loop()

    async def fake_prompt(session_id: str, text: str, **kwargs: Any) -> AcpPromptResult:
        _mark_wire_written(kwargs)
        client._state.generation += 1
        return AcpPromptResult(reply="", session_id=session_id, stop_reason="end_turn")

    monkeypatch.setattr(client, "_prompt", fake_prompt)

    result = await client._sessions._compact_session("s-1", timeout=1.0, wait_timeout=0.5)

    assert result.outcome == "evidence_degraded"
    assert result.error is not None


def test_regular_prompt_output_capture_is_unchanged() -> None:
    client = _client()
    loop = asyncio.new_event_loop()
    try:
        prompt = _Prompt(
            session_id="s-1",
            prompt_id=1,
            text="ordinary prompt",
            future=loop.create_future(),
            cancel_done=loop.create_future(),
        )
    finally:
        loop.close()
    client._active_prompts["s-1"] = prompt

    client._route_update(
        {
            "params": {
                "sessionId": "s-1",
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": "ordinary visible reply"},
                },
            }
        }
    )

    assert prompt.chunks == ["ordinary visible reply"]
    assert len(prompt.updates) == 1


def test_compaction_invocation_does_not_buffer_output_text() -> None:
    client = _client()
    loop = asyncio.new_event_loop()
    try:
        prompt = _Prompt(
            session_id="s-1",
            prompt_id=1,
            text="/compact",
            future=loop.create_future(),
            cancel_done=loop.create_future(),
            capture_output=False,
        )
    finally:
        loop.close()
    client._active_prompts["s-1"] = prompt

    client._route_update(
        {
            "params": {
                "sessionId": "s-1",
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": "summary body must not be retained"},
                },
            }
        }
    )

    assert prompt.chunks == []
    assert list(prompt.updates) == []


def test_engine_base_compact_session_is_explicitly_unsupported() -> None:
    engine = FakeAgentEngine()

    with pytest.raises(NotImplementedError, match="does not support compaction"):
        engine.compact_session("s-1")


def test_acp_engine_compact_session_passthrough() -> None:
    class FakeClient:
        def __init__(self) -> None:
            self.calls: list[tuple[str, float | None, float]] = []

        def compact_session(
            self,
            session_id: str,
            *,
            timeout: float | None = None,
            wait_timeout: float = 30.0,
        ) -> str:
            self.calls.append((session_id, timeout, wait_timeout))
            return "classified"

    fake = FakeClient()
    engine = object.__new__(AcpEngine)
    engine._client = fake

    assert engine.compact_session("s-1", timeout=2.0, wait_timeout=3.0) == "classified"
    assert fake.calls == [("s-1", 2.0, 3.0)]
