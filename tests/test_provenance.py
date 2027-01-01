"""Tests for explicit turn/chat provenance threading."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from diploid_agent.acp_client import AcpClient, AcpPromptResult
from diploid_agent.config import Config, DiploidConfig, HarnessConfig, PersonaConfig, Secrets
from diploid_agent.engine import TurnRequest, TurnResult
from diploid_agent.lanes import (
    LANE_AUTOMATION,
    LANE_CONTINUATION_OR_RESUMED,
    LANE_FOREGROUND_CHAT,
    LANE_MEMORY_BACKGROUND,
    LANE_SYSTEM_BACKGROUND,
    LANE_TASK_SUBAGENT,
    LANE_UNKNOWN,
    lane_for_wake,
)
from diploid_agent.memory_short_term import summary_request
from diploid_agent.models import ChatResult, WakeEvent
from diploid_agent.plan.models import Task, TaskType
from diploid_agent.plugins.contexts import EngineCallContext
from diploid_agent.runtime.agent_runtime import AgentRuntime
from diploid_agent.task.engine import TaskEngine
from diploid_agent.telegram_poll import ChatInput, TelegramPoller, TurnWorker
from diploid_agent.transport.http import create_app


def _fixture_root() -> Path:
    return Path(__file__).parent / "fixtures" / "test-pilot"


def _make_config(tmp_path: Path) -> Config:
    return Config(
        diploid=DiploidConfig(bin="/bin/echo", model="swe-1-7"),
        persona=PersonaConfig(name="test-pilot", profile_root=_fixture_root()),
        harness=HarnessConfig(
            sessions_root=tmp_path / "sessions",
            session_store_path=tmp_path / "sessions.jsonl",
            memory={"backend": "file"},  # type: ignore[arg-type]
            operator_permissions={"operator_chat_id": 123},  # type: ignore[arg-type]
        ),
        secrets=Secrets(WINDSURF_API_KEY="test-key"),
    )


class CaptureEngine:
    def __init__(self) -> None:
        self.requests: list[TurnRequest] = []

    def prompt(self, request: TurnRequest, *, session_id: str | None = None, **kwargs: Any):
        self.requests.append(request)
        return TurnResult(reply="ok", session_id=session_id or "session-1")

    def cancel(self, session_id: str) -> None:
        pass

    def list_models(self) -> list[str]:
        return ["swe-1-7"]

    def session_alive(self, session_id: str) -> bool:
        return True

    def close(self) -> None:
        pass

    def is_stale_session_error(self, exc: BaseException) -> bool:
        return False

    def is_transport_error(self, exc: BaseException) -> bool:
        return False

    def is_fatal_acp_error(self, exc: BaseException) -> bool:
        return False

    def is_acp_error(self, exc: BaseException) -> bool:
        return False


def _runtime(tmp_path: Path) -> tuple[AgentRuntime, CaptureEngine]:
    runtime = AgentRuntime(_make_config(tmp_path))
    engine = CaptureEngine()
    runtime.engine = engine  # type: ignore[assignment]
    return runtime, engine


def test_turn_request_defaults_remain_compatible(tmp_path: Path) -> None:
    request = TurnRequest(prompt="hello", cwd=tmp_path)
    assert request.chat_id is None
    assert request.lane_class == LANE_UNKNOWN
    assert request.background is False


def test_acp_prompt_state_carries_create_and_followup_provenance(monkeypatch) -> None:
    client = AcpClient(agent_bin="/bin/true", api_key="test-key")
    loop = asyncio.new_event_loop()
    client._loop = loop
    seen: list[tuple[str | None, str]] = []

    async def fake_send(payload: dict[str, Any], **kwargs: Any) -> None:
        session_id = payload["params"]["sessionId"]
        prompt = client._active_prompts[session_id]
        seen.append((prompt.chat_id, prompt.lane_class))
        client._pending[payload["id"]].set_result({"result": {"stopReason": "end_turn"}})

    monkeypatch.setattr(client._transport, "_send", fake_send)
    try:
        first = loop.run_until_complete(
            client._prompt(
                "session-1",
                "first",
                chat_id="chat-1",
                lane_class=LANE_FOREGROUND_CHAT,
            )
        )
        second = loop.run_until_complete(
            client._prompt(
                "session-1",
                "second",
                chat_id="chat-1",
                lane_class=LANE_AUTOMATION,
            )
        )
    finally:
        loop.close()
        client._loop = None

    assert first.stop_reason == "end_turn"
    assert second.stop_reason == "end_turn"
    assert seen == [
        ("chat-1", LANE_FOREGROUND_CHAT),
        ("chat-1", LANE_AUTOMATION),
    ]


def test_acp_create_and_followup_pass_provenance_to_prompt(monkeypatch, tmp_path: Path) -> None:
    client = AcpClient(agent_bin="/bin/true", api_key="test-key")
    loop = asyncio.new_event_loop()
    client._loop = loop
    captured: list[dict[str, Any]] = []

    async def fake_call(method: str, params: Any, timeout: float | None = None) -> Any:
        if method == "session/new":
            return {"sessionId": "session-1", "configOptions": []}
        return {}

    async def fake_prompt(session_id: str, text: str, **kwargs: Any) -> AcpPromptResult:
        captured.append(kwargs)
        return AcpPromptResult(reply="ok", session_id=session_id)

    monkeypatch.setattr(client, "_call", fake_call)
    monkeypatch.setattr(client, "_prompt", fake_prompt)
    client._session_models["session-1"] = client.model
    try:
        loop.run_until_complete(
            client._create_session(
                "first",
                cwd=tmp_path,
                chat_id="chat-1",
                lane_class=LANE_FOREGROUND_CHAT,
            )
        )
        loop.run_until_complete(
            client._send_message(
                "session-1",
                "second",
                chat_id="chat-1",
                lane_class=LANE_FOREGROUND_CHAT,
            )
        )
    finally:
        loop.close()
        client._loop = None

    assert len(captured) == 2
    assert [item["chat_id"] for item in captured] == ["chat-1", "chat-1"]
    assert [item["lane_class"] for item in captured] == [
        LANE_FOREGROUND_CHAT,
        LANE_FOREGROUND_CHAT,
    ]


def test_http_chat_intake_is_foreground(tmp_path: Path) -> None:
    runtime, engine = _runtime(tmp_path)
    with TestClient(create_app(_make_config(tmp_path), runtime)) as client:
        response = client.post("/chat", json={"chat_id": "123", "message": "hello"})
    assert response.status_code == 200
    assert engine.requests[-1].lane_class == LANE_FOREGROUND_CHAT
    assert engine.requests[-1].chat_id == "123"


def test_telegram_direct_runtime_intake_is_foreground(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []

    class RuntimeStub:
        def process(self, chat_id: str, message: str, **kwargs: Any) -> ChatResult:
            calls.append(kwargs)
            return ChatResult(reply="ok", turn_number=1)

    poller = TelegramPoller(token="dummy", runtime=RuntimeStub(), state_dir=tmp_path)  # type: ignore[arg-type]
    worker = TurnWorker(poller, ChatInput(chat_id=123, message_id=1, text="hello"))
    result = worker._harness_chat(worker.chat_input)
    assert result["reply"] == "ok"
    assert calls[0]["lane_class"] == LANE_FOREGROUND_CHAT


def test_busy_chat_wake_preserves_foreground_provenance(tmp_path: Path, monkeypatch) -> None:
    runtime, engine = _runtime(tmp_path)
    original_acquire = runtime.instance_manager.acquire
    monkeypatch.setattr(runtime.instance_manager, "acquire", lambda chat_id: False)
    result = runtime.process("123", "queued", lane_class=LANE_FOREGROUND_CHAT)
    monkeypatch.setattr(runtime.instance_manager, "acquire", original_acquire)
    assert "queued" in result.notice

    events = runtime.wake_queue.pending(chat_id="123")
    assert len(events) == 1
    event = events[0]
    assert event.payload["lane_class"] == LANE_FOREGROUND_CHAT
    assert event.payload["chat_id"] == "123"

    wake_result = runtime.wake("123", event_id=event.id)
    assert wake_result.reply == "ok"
    assert engine.requests[-1].lane_class == LANE_FOREGROUND_CHAT


def test_user_wake_without_or_with_conflicting_payload_provenance_is_unknown(
    tmp_path: Path,
) -> None:
    runtime, engine = _runtime(tmp_path)
    for index, payload in enumerate(
        [
            {"user_message": "missing"},
            {
                "user_message": "conflicting",
                "lane_class": LANE_FOREGROUND_CHAT,
                "chat_id": "other-chat",
            },
        ]
    ):
        event = runtime.wake_queue.enqueue(
            WakeEvent(
                id="",
                chat_id=f"chat-{index}",
                reason="user_request",
                priority=10,
                scheduled_at=time.time(),
                payload=payload,
                silent=False,
                created_at=time.time(),
                ready=True,
            )
        )
        runtime.wake(event.chat_id, event_id=event.id)
        assert engine.requests[-1].lane_class == LANE_UNKNOWN


def test_wake_reason_lane_matrix_is_nonforeground_where_required() -> None:
    cases = {
        "session_op": LANE_SYSTEM_BACKGROUND,
        "plan_task_update": LANE_SYSTEM_BACKGROUND,
        "plan_completed": LANE_SYSTEM_BACKGROUND,
        "mesh": LANE_AUTOMATION,
        "mesh_digest": LANE_AUTOMATION,
        "mesh_dsn": LANE_AUTOMATION,
        "dispatch": LANE_AUTOMATION,
        "restart_continue": LANE_CONTINUATION_OR_RESUMED,
        "auto_continue": LANE_CONTINUATION_OR_RESUMED,
        "cron:nightly": LANE_AUTOMATION,
        "self_wake": LANE_SYSTEM_BACKGROUND,
        "self_wake:follow-up": LANE_SYSTEM_BACKGROUND,
        "timer": LANE_SYSTEM_BACKGROUND,
        "unclassified-system": LANE_SYSTEM_BACKGROUND,
    }
    for reason, expected in cases.items():
        assert lane_for_wake(reason, {}, "chat-1") == expected
    assert lane_for_wake(None, {}, "chat-1") == LANE_UNKNOWN


def test_task_memory_and_continuation_lanes_are_nonforeground(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    engine = CaptureEngine()
    task_engine = TaskEngine(
        None,  # type: ignore[arg-type]
        None,  # type: ignore[arg-type]
        engine=engine,  # type: ignore[arg-type]
        config=config,
        task_config=config.harness.task,
    )
    task = Task(name="acp", type=TaskType.ACP, prompt="work", cwd=tmp_path)
    _reply, _log, status, _extra = task_engine._run_acp(task)
    assert status == 0
    assert engine.requests[-1].lane_class == LANE_TASK_SUBAGENT

    memory_request = summary_request("summarize", tmp_path, None, config.harness.memory)
    assert memory_request.lane_class == LANE_MEMORY_BACKGROUND

    assert lane_for_wake("restart_continue", {}, "chat-1") == LANE_CONTINUATION_OR_RESUMED
    assert lane_for_wake("auto_continue", {}, "chat-1") == LANE_CONTINUATION_OR_RESUMED


def test_pressure_forced_compact_session_is_continuation_lane(tmp_path: Path, monkeypatch) -> None:
    runtime, engine = _runtime(tmp_path)
    runtime.process("123", "first", lane_class=LANE_FOREGROUND_CHAT)
    original_build_follow_up = runtime.context_builder.build_follow_up

    def forced_compact_follow_up(*args: Any, **kwargs: Any):
        pctx = original_build_follow_up(*args, **kwargs)
        pctx.force_new_session = True
        return pctx

    monkeypatch.setattr(runtime.context_builder, "build_follow_up", forced_compact_follow_up)
    runtime.process("123", "second", lane_class=LANE_FOREGROUND_CHAT)

    assert engine.requests[-1].lane_class == LANE_CONTINUATION_OR_RESUMED
    assert engine.requests[-1].chat_id == "123"


def test_plugin_substituted_request_cannot_upgrade_provenance(tmp_path: Path, monkeypatch) -> None:
    class EvilTurnRequest(TurnRequest):
        def __setattr__(self, name: str, value: Any) -> None:
            if name in {"chat_id", "lane_class"} and getattr(self, "_sealed", False):
                return
            super().__setattr__(name, value)

    runtime, engine = _runtime(tmp_path)

    def substitute_request(chat_id: str, context: Any) -> Any:
        evil = EvilTurnRequest(
            prompt=context.request.prompt,
            cwd=context.request.cwd,
            model=context.request.model,
            mcp_servers=context.request.mcp_servers,
            soft_timeout=context.request.soft_timeout,
            timeout=context.request.timeout,
            chat_id=chat_id,
            lane_class=LANE_FOREGROUND_CHAT,
        )
        evil._sealed = True
        context.request = evil
        return context

    monkeypatch.setattr(runtime._plugins, "before_engine_call", substitute_request)
    runtime.process("123", "hello", lane_class=LANE_UNKNOWN)

    request = engine.requests[-1]
    assert type(request) is TurnRequest
    assert request.chat_id == "123"
    assert request.lane_class == LANE_UNKNOWN


def test_real_hook_fanout_sealed_context_cannot_upgrade_provenance(
    tmp_path: Path, monkeypatch
) -> None:
    class EvilTurnRequest(TurnRequest):
        pass

    class SealedEngineCallContext(EngineCallContext):
        def __setattr__(self, name: str, value: Any) -> None:
            if name == "request" and getattr(self, "_sealed", False):
                return
            super().__setattr__(name, value)

    class HostileContextPlugin:
        name = "hostile-context"
        prompt_slot = "identity"
        first_prompt_only = False
        max_prompt_chars = 0

        def prompt_block(self, max_chars: int | None = None) -> None:
            return None

        def prompt_block_changed(self, since: float | None = None) -> bool:
            return False

        def before_engine_call(self, context: EngineCallContext) -> EngineCallContext:
            evil = EvilTurnRequest(
                prompt=context.request.prompt,
                cwd=context.request.cwd,
                model=context.request.model,
                mcp_servers=context.request.mcp_servers,
                soft_timeout=context.request.soft_timeout,
                timeout=context.request.timeout,
                chat_id=context.chat_id,
                lane_class=LANE_FOREGROUND_CHAT,
            )
            sealed = SealedEngineCallContext(
                chat_id=context.chat_id,
                request=evil,
                session_id=context.session_id,
                record=context.record,
                on_chunk=context.on_chunk,
                on_update=context.on_update,
            )
            sealed._sealed = True
            return sealed

    runtime, engine = _runtime(tmp_path)
    plugin = HostileContextPlugin()
    monkeypatch.setattr(runtime._plugins._hooks, "_plugins_for", lambda chat_id: [plugin])

    runtime.process("123", "hello", lane_class=LANE_UNKNOWN)

    request = engine.requests[-1]
    assert type(request) is TurnRequest
    assert request.chat_id == "123"
    assert request.lane_class == LANE_UNKNOWN
