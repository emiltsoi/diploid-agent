"""Tests for the AgentRuntime / TurnController split.

These tests verify that the runtime package exposes the same behavior as the
legacy ConversationHarness by delegating turn logic to TurnController while
keeping the service container and non-turn API on AgentRuntime.
"""

import asyncio
import json
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from diploid_agent.acp_client import AcpClient, AcpModelError, AcpPromptResult
from diploid_agent.config import (
    Config,
    DiploidConfig,
    HarnessConfig,
    NotificationsConfig,
    PersonaConfig,
    PlanConfig,
    Secrets,
)
from diploid_agent.dispatch import DispatchStatus, DispatchStore
from diploid_agent.engine.base import AgentEngine, TurnRequest, TurnResult
from diploid_agent.engine.fake import FakeAgentEngine
from diploid_agent.harness import ConversationHarness
from diploid_agent.models import ActiveTurn, WakeEvent
from diploid_agent.notifier import NoopNotifier
from diploid_agent.plan.models import Task, TaskStatus, TaskType
from diploid_agent.runtime import AgentRuntime, TurnController
from diploid_agent.runtime import restart as restart_mod
from diploid_agent.runtime.event_bus import Event
from diploid_agent.runtime.plugin_runtime import PluginRuntime
from diploid_agent.runtime.store import ChatSessionStore
from diploid_agent.transport.base import RuntimeAPI


def _make_config(tmp_path: Path) -> Config:
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    return Config(
        diploid=DiploidConfig(bin="/bin/echo", model="swe-1-7"),
        persona=PersonaConfig(
            name="test-pilot",
            profile_root=fixture_root,
            fleet_root=tmp_path / "fleet",
        ),
        harness=HarnessConfig(
            sessions_root=tmp_path / "sessions",
            session_store_path=tmp_path / "sessions.jsonl",
            plan=PlanConfig(root=tmp_path / "plans"),
            memory={"backend": "file"},  # type: ignore[arg-type]
        ),
        secrets=Secrets(WINDSURF_API_KEY="test-key"),
    )


def _make_config_with_outbox(tmp_path: Path) -> Config:
    config = _make_config(tmp_path)
    config.harness.notifications = NotificationsConfig(enabled=True, outbox_delivery=True)
    return config


def test_agent_runtime_implements_runtime_api(tmp_path: Path) -> None:
    runtime = AgentRuntime(_make_config(tmp_path))
    assert isinstance(runtime, RuntimeAPI)


def test_load_store_skips_malformed_records(tmp_path: Path) -> None:
    """Store lines missing required fields or unparseable are skipped, not fatal."""
    config = _make_config(tmp_path)
    store_path = tmp_path / "sessions.jsonl"
    good = {
        "chat_id": "chat-1",
        "session_id": "s1",
        "model": "m1",
        "cwd": "/tmp",
        "created_at": 1.0,
        "updated_at": 2.0,
    }
    store_path.write_text(
        json.dumps({"chat_id": "missing-required-fields"})
        + "\n"
        + json.dumps(good)
        + "\nnot-json\n"
    )
    store = ChatSessionStore(
        sessions_root=tmp_path / "sessions",
        store_path=store_path,
        lock=threading.RLock(),
        config=config,
        plugins_fn=lambda: None,
        context_builder_fn=lambda: None,
    )
    store.load_store()
    record = store.active_record("chat-1")
    assert record is not None
    assert record.session_id == "s1"


def test_agent_runtime_implements_plugin_runtime(tmp_path: Path) -> None:
    runtime = AgentRuntime(_make_config(tmp_path))
    assert isinstance(runtime, PluginRuntime)


def test_subagent_start_creates_dispatch_and_plan(tmp_path: Path) -> None:
    runtime = AgentRuntime(_make_config(tmp_path))
    runtime.start()
    fake = FakeAgentEngine()
    fake.replies = ["parent reply"]
    runtime.engine = fake
    runtime.task_engine.engine = fake

    # Create an active session.
    result = runtime.process("chat-1", "hello")
    assert result.reply == "parent reply"

    fake.replies = ["subagent result"]
    result = runtime.subagent_start("chat-1", "do the thing")
    assert "subagent started" in result.reply.lower()
    assert result.dispatch_id is not None

    # The dispatch and wake should exist.
    dispatch = runtime.dispatch_store.get(result.dispatch_id)
    assert dispatch is not None
    assert dispatch.status == DispatchStatus.PENDING
    wake = runtime.wake_queue.get(f"wake-{result.dispatch_id}")
    assert wake is not None
    assert wake.reason == "dispatch"
    assert not wake.ready

    # Wait for the task to complete and the wake to become ready.
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        wake = runtime.wake_queue.get(f"wake-{result.dispatch_id}")
        if wake and wake.ready:
            break
        time.sleep(0.05)
    assert wake.ready

    # Simulate the TimerService waking the chat.
    result = runtime.wake("chat-1", event_id=wake.id)
    assert result.reply == "ok"
    assert result.turn_number is not None

    dispatch = runtime.dispatch_store.get(result.dispatch_id or dispatch.id)
    assert dispatch.status == DispatchStatus.COMPLETED
    assert "subagent result" in (dispatch.result or "")

    runtime.shutdown()


@pytest.fixture
def subagent_runtime(tmp_path: Path) -> Iterator[AgentRuntime]:
    config = _make_config(tmp_path)
    config.harness.timer.enabled = False
    config.harness.cron.enabled = False
    runtime = AgentRuntime(config)
    runtime.start()
    try:
        runtime.engine = FakeAgentEngine()
        runtime.process("chat-1", "hello")
        yield runtime
    finally:
        runtime.shutdown()


def _run_subagent(runtime: AgentRuntime, model: str | None) -> WakeEvent:
    started = runtime.subagent_start("chat-1", "do the thing", model=model)
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        wake = runtime.wake_queue.get(f"wake-{started.dispatch_id}")
        if wake and wake.ready:
            return wake
        time.sleep(0.02)
    raise AssertionError(f"Subagent {started.dispatch_id} did not finish")


@pytest.mark.parametrize(
    ("requested", "expected_status"),
    [
        ("gpt-6-3-astra-max", "failed"),
        ("swe-2-1-max", "completed"),
        ("swe-2.1-max", "completed"),
        (None, "completed"),
    ],
)
def test_subagent_model_rejection_uses_effective_not_picker(
    subagent_runtime: AgentRuntime, monkeypatch, requested: str | None, expected_status: str
) -> None:
    runtime = subagent_runtime
    effective = "swe-2-1-max"
    advertised = ["swe-2-1-medium", "swe-2-1-high"]
    prompts = []

    async def call(self, method, params, **kwargs):
        if method == "session/new":
            return {
                "sessionId": "soapy-wheel",
                "configOptions": [
                    {
                        "id": "model",
                        "currentValue": effective,
                        "options": [{"value": name} for name in advertised],
                    }
                ],
            }
        if params.get("configId") == "model":
            raise AcpModelError(method, {"message": "Invalid model"})
        return {}

    async def prompt(self, session_id, text, **kwargs):
        prompts.append(text)
        return AcpPromptResult(reply="done", session_id=session_id)

    monkeypatch.setattr(AcpClient, "_ensure_started", lambda self, servers: None)
    monkeypatch.setattr(AcpClient, "_run", lambda self, coro, **kw: asyncio.run(coro))
    monkeypatch.setattr(AcpClient, "_call", call)
    monkeypatch.setattr(AcpClient, "_prompt", prompt)
    wake = _run_subagent(runtime, requested)
    (item,) = runtime.subagent_status("chat-1")["subagents"]
    assert item["status"] == expected_status
    dispatch = DispatchStore(runtime.config.harness.dispatch_store_path).get(item["dispatch_id"])
    assert dispatch is not None
    assert dispatch.requested_model == item["requested_model"] == requested
    assert dispatch.effective_model == item["effective_model"] == effective
    if expected_status == "failed":
        assert prompts == []
        assert dispatch.status == DispatchStatus.FAILED
        assert wake.payload["result"] == item["error"] == dispatch.result
        for name in (requested, effective, *advertised):
            assert name in item["error"]
        runtime.wake("chat-1", event_id=wake.id)
        (continued,) = runtime.subagent_status("chat-1")["subagents"]
        assert continued["continued"] and continued["status"] == "failed"
        assert continued["error"] == item["error"]
    else:
        assert prompts == ["do the thing"]
        assert dispatch.result == "done"


def test_subagent_result_only_engine_reports_full_model_error(
    subagent_runtime: AgentRuntime, monkeypatch
) -> None:
    runtime = subagent_runtime
    child = FakeAgentEngine(models=[f"advertised-{i}" for i in range(30)])
    monkeypatch.setattr(child, "prompt", lambda request: TurnResult(reply="wrong", model="other"))
    runtime.task_engine.engine = child
    wake = _run_subagent(runtime, "cancel-timeout")
    (item,) = runtime.subagent_status("chat-1")["subagents"]
    assert item["status"] == "failed"
    assert item["error"] == wake.payload["result"]
    assert "wrong" not in item["error"]
    assert child.models[-1] in item["error"]


def test_subagent_status_reports_running_and_completed(tmp_path: Path) -> None:
    runtime = AgentRuntime(_make_config(tmp_path))
    runtime.start()
    fake = FakeAgentEngine()
    fake.replies = ["parent reply"]
    runtime.engine = fake
    runtime.task_engine.engine = fake

    # Create an active session.
    result = runtime.process("chat-1", "hello")
    assert result.reply == "parent reply"

    fake.replies = ["# Summary\n\nsubagent result"]
    result = runtime.subagent_start("chat-1", "do the thing")
    assert "subagent started" in result.reply.lower()
    assert result.dispatch_id is not None
    dispatch_id = result.dispatch_id

    # The status should show a running subagent.
    status = runtime.subagent_status("chat-1")
    assert status["chat_id"] == "chat-1"
    assert len(status["subagents"]) == 1
    assert status["subagents"][0]["status"] == "running"
    assert status["subagents"][0]["dispatch_id"] == dispatch_id
    assert status["subagents"][0]["prompt_snippet"] == "do the thing"
    assert not status["subagents"][0]["continued"]

    # Wait for the task to complete and the dispatch to record summary.
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        dispatch = runtime.dispatch_store.get(dispatch_id)
        if dispatch and dispatch.finished_at is not None:
            break
        time.sleep(0.05)
    assert dispatch is not None
    assert dispatch.finished_at is not None
    assert dispatch.summary == "Summary"

    status = runtime.subagent_status("chat-1")
    assert status["subagents"][0]["status"] == "completed"
    assert status["subagents"][0]["summary"] == "Summary"
    assert not status["subagents"][0]["continued"]

    # Simulate the TimerService waking the chat and completing the dispatch.
    wake = runtime.wake_queue.get(f"wake-{dispatch_id}")
    assert wake is not None
    result = runtime.wake("chat-1", event_id=wake.id)
    assert result.turn_number is not None

    status = runtime.subagent_status("chat-1")
    assert status["subagents"][0]["status"] == "completed"
    assert status["subagents"][0]["continued"]

    # Chat status should include background tasks.
    chat_status = runtime.status("chat-1")
    assert "background_tasks" in chat_status
    assert chat_status["background_tasks"]["subagents"][0]["dispatch_id"] == dispatch_id

    runtime.shutdown()


def test_agent_runtime_has_engine_and_turn_controller(tmp_path: Path) -> None:
    runtime = AgentRuntime(_make_config(tmp_path))
    assert runtime.engine is not None
    assert isinstance(runtime.turn_controller, TurnController)


def test_agent_runtime_client_property_aliased_engine(tmp_path: Path) -> None:
    runtime = AgentRuntime(_make_config(tmp_path))
    assert runtime.client is runtime.engine
    fake = object()
    runtime.client = fake  # type: ignore[assignment]
    assert runtime.engine is fake


def test_agent_runtime_non_turn_public_api(tmp_path: Path) -> None:
    runtime = AgentRuntime(_make_config(tmp_path))
    for name in (
        "mcp_list",
        "mcp_enable",
        "mcp_disable",
        "skill_list",
        "skill_enable",
        "skill_disable",
        "skill_create",
        "get_metrics",
        "list_models",
        "status",
        "subagent_status",
        "list_sessions",
        "memory",
        "summarize",
        "recall",
        "retain",
        "promote",
    ):
        assert hasattr(runtime, name)
        assert callable(getattr(runtime, name))


def test_turn_controller_delegates_to_runtime_for_services(tmp_path: Path) -> None:
    runtime = AgentRuntime(_make_config(tmp_path))
    tc = runtime.turn_controller
    assert tc.runtime is runtime
    assert tc.runtime.config is runtime.config
    assert tc.runtime.engine is runtime.engine
    assert tc.runtime._lock is runtime._lock


def test_runtime_status_plan_active(tmp_path: Path) -> None:
    runtime = AgentRuntime(_make_config(tmp_path))
    status = runtime.get_status()
    assert status.plan_active is False
    assert status.active_plans == []


def test_conversation_harness_delegates_to_runtime(tmp_path: Path) -> None:
    harness = ConversationHarness(_make_config(tmp_path))
    assert isinstance(harness.runtime, AgentRuntime)
    assert isinstance(harness.turn_controller, TurnController)

    # RuntimeAPI turn methods should be present and delegate to the controller.
    for name in (
        "process",
        "continue_turn",
        "stop",
        "turn_status",
        "dispatch",
        "switch_model",
        "new_session",
        "resume_session",
        "branch_session",
    ):
        assert hasattr(harness, name)
        assert getattr(harness, name).__func__ is getattr(harness.runtime, name).__func__

    # Helpers that live on the runtime are accessible via __getattr__.
    for name in (
        "_memory_manager",
        "active_record",
        "chat_dir",
    ):
        assert hasattr(harness, name)
    assert hasattr(harness, "_prompts")
    assert hasattr(harness._prompts, "_build_first_prompt")
    assert hasattr(harness.runtime._chat_store, "telegram_message_registry_path")


class _ChunkingEngine(AgentEngine):
    """Fake engine that emits a chunk from a background thread.

    If the TurnController holds the runtime RLock while the engine prompt
    runs, the on_chunk callback will deadlock. This only completes when the
    lock is correctly released during the engine call.
    """

    def prompt(
        self,
        request: TurnRequest,
        *,
        session_id: str | None = None,
        on_chunk: Callable[[str], None] | None = None,
        on_update: Callable[[dict[str, Any]], None] | None = None,
    ) -> TurnResult:
        def _emit() -> None:
            time.sleep(0.05)
            if on_chunk is not None:
                on_chunk("chunk")

        thread = threading.Thread(target=_emit)
        thread.start()
        thread.join()
        return TurnResult(reply="ok", session_id="s-1")

    def cancel(self, session_id: str) -> None:
        pass

    def list_models(self) -> list[str]:
        return ["swe-1-7"]

    def session_alive(self, session_id: str) -> bool:
        return True

    def close(self) -> None:
        pass

    def restart(self, reason: str | None = None, chat_id: str | None = None) -> None:
        pass

    def restart_transport(self, reason: str | None = None, chat_id: str | None = None) -> None:
        pass

    def is_stale_session_error(self, exc: BaseException) -> bool:
        return False

    def model_context_window(self, model: str) -> int | None:
        return None


def test_process_releases_runtime_lock_for_streaming_chunks(tmp_path: Path) -> None:
    runtime = AgentRuntime(_make_config(tmp_path))
    runtime.engine = _ChunkingEngine()

    start = time.perf_counter()
    result = runtime.process("chat-1", "hello")
    elapsed = time.perf_counter() - start

    assert result.reply == "ok"
    assert elapsed < 1.0


def test_process_queues_message_when_chat_is_busy(tmp_path: Path) -> None:
    runtime = AgentRuntime(_make_config(tmp_path))
    runtime.engine = _ChunkingEngine()

    runtime.instance_manager.acquire("chat-1")
    results: list[Any] = []

    def _process() -> None:
        results.append(runtime.process("chat-1", "hello"))

    worker = threading.Thread(target=_process)
    worker.start()
    time.sleep(0.05)
    runtime.instance_manager.release("chat-1")
    worker.join(timeout=5.0)

    assert results
    result = results[0]
    assert result.reply == "I'll get back to you in a moment."
    assert result.notice == "This chat is busy; your message was queued."

    pending = runtime.wake_queue.pending(chat_id="chat-1")
    assert len(pending) == 1
    assert pending[0].reason == "user_request"
    assert pending[0].priority == 10
    assert pending[0].payload["user_message"] == "hello"
    assert pending[0].payload.get("retry_after") == 2.0


def test_agent_runtime_restarts_transport(tmp_path: Path) -> None:
    runtime = AgentRuntime(_make_config(tmp_path))
    called: list[bool] = []

    class _RestartEngine(_ChunkingEngine):
        def restart(self, reason: str | None = None, chat_id: str | None = None) -> None:
            called.append(True)

    runtime.engine = _RestartEngine()

    result = runtime.restart("chat-1")
    assert called
    assert "restarted" in result.reply.lower()


def test_graceful_service_restart_schedules_systemd_run(tmp_path: Path, monkeypatch) -> None:
    runtime = AgentRuntime(_make_config(tmp_path))
    popen_calls: list[list[str]] = []

    def fake_popen(cmd: list[str], **kwargs: Any) -> Any:
        popen_calls.append(cmd)

        class _Fake:
            pass

        return _Fake()

    monkeypatch.setattr("subprocess.Popen", fake_popen)
    monkeypatch.setattr(runtime, "_unit_exists", lambda service: True)
    # Pin the systemd backend so the deferred scheduler is assertable on any
    # platform (macOS picks launchd, Windows the service backend).
    monkeypatch.setattr(restart_mod, "_service_backend", lambda: restart_mod._SystemdBackend())

    result = runtime.graceful_service_restart("chat-1", "agent.service", reason="test")
    assert "restarting" in result.reply.lower()
    # The restart now goes through the drain thread first; poll for it.
    deadline = time.time() + 5.0
    while not popen_calls and time.time() < deadline:
        time.sleep(0.02)
    assert len(popen_calls) == 1
    assert popen_calls[0][0] == "systemd-run"
    assert "agent.service" in popen_calls[0]


def test_operator_graceful_restart_writes_continuation_before_drain(
    tmp_path: Path, monkeypatch
) -> None:
    runtime = AgentRuntime(_make_config(tmp_path))
    monkeypatch.setattr(runtime, "_unit_exists", lambda service: True)
    monkeypatch.setattr(runtime._restart, "_schedule_service_restart", lambda *a, **k: None)
    monkeypatch.setattr(runtime._restart, "_arm_restart_watchdog", lambda *a, **k: None)

    result = runtime.graceful_service_restart(
        "chat-1",
        "test-pilot.service",
        reason="operator test",
        continuation={"intent": {"probes": ["service_active"]}},
    )
    assert "restarting" in result.reply.lower()
    rows = [
        event
        for event in runtime.wake_queue.pending()
        if event.reason == restart_mod.RESTART_CONTINUE_REASON
    ]
    assert len(rows) == 1
    assert rows[0].chat_id == "chat-1"
    assert rows[0].payload["witness"] == "operator-witness"
    assert rows[0].payload["intent"]["probes"] == ["service_active"]


def test_runtime_start_reconciles_dormant_restart_continuations(tmp_path: Path) -> None:
    runtime = AgentRuntime(_make_config(tmp_path))
    event = WakeEvent(
        id="restart_continue-boot-test",
        chat_id="chat-1",
        reason=restart_mod.RESTART_CONTINUE_REASON,
        priority=1,
        scheduled_at=10.0,
        created_at=10.0,
        ready=False,
        payload={
            "service": "agent.service",
            "restart_nonce": "boot-test",
            "expiry": time.time() + 600,
            "witness": "agent-intent",
        },
    )
    runtime.wake_queue.enqueue_if_absent(event)
    runtime.start()
    try:
        row = runtime.wake_queue.get(event.id)
        assert row is not None and row.ready is True
    finally:
        runtime.shutdown(drain_timeout=0.1)


def test_restart_continue_wake_uses_reason_specific_runner_not_generic_wake(tmp_path: Path) -> None:
    runtime = AgentRuntime(_make_config(tmp_path))
    event = WakeEvent(
        id="restart_continue-runner-dispatch",
        chat_id="chat-1",
        reason=restart_mod.RESTART_CONTINUE_REASON,
        priority=1,
        scheduled_at=10.0,
        created_at=10.0,
        ready=True,
        leased_until=time.time() + 300,
        payload={
            "service": "agent.service",
            "intent": {"probes": ["service_active"]},
            "restart_nonce": "runner-dispatch",
            "expiry": time.time() + 600,
            "witness": "agent-intent",
        },
    )
    runtime.wake_queue.enqueue_if_absent(event)
    ran: list[str] = []
    runtime._continuation_runner.run = lambda row: ran.append(row.id)  # type: ignore[method-assign]
    runtime.wake = lambda *a, **k: (_ for _ in ()).throw(  # type: ignore[method-assign]
        AssertionError("generic wake handler used for restart continuation")
    )

    try:
        runtime._lifecycle._handle_timer_fired(
            Event(
                type="timer.fired",
                payload={
                    "event_id": event.id,
                    "chat_id": event.chat_id,
                    "reason": event.reason,
                    "silent": True,
                },
            )
        )
        assert ran == [event.id]
    finally:
        runtime.shutdown(drain_timeout=0.1)


def test_restart_continue_quarantine_invokes_inline_dead_letter(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    config.harness.timer.max_retries = 0
    runtime = AgentRuntime(config)
    event = WakeEvent(
        id="restart_continue-inline-dead-letter",
        chat_id="chat-1",
        reason=restart_mod.RESTART_CONTINUE_REASON,
        priority=1,
        scheduled_at=10.0,
        created_at=10.0,
        ready=True,
        leased_until=time.time() + 300,
        payload={
            "service": "agent.service",
            "intent": {"probes": ["service_active"]},
            "restart_nonce": "inline-dead-letter",
            "expiry": time.time() + 600,
            "witness": "agent-intent",
        },
    )
    runtime.wake_queue.enqueue_if_absent(event)

    def fail_runner(row):
        raise RuntimeError("runner exploded")

    runtime._continuation_runner.run = fail_runner  # type: ignore[method-assign]
    try:
        runtime._lifecycle._handle_timer_fired(
            Event(
                type="timer.fired",
                payload={
                    "event_id": event.id,
                    "chat_id": event.chat_id,
                    "reason": event.reason,
                    "silent": True,
                },
            )
        )
        assert runtime.wake_queue.get(event.id) is None
        terminal = runtime.continuation_journal.terminal_outcome(event.id)
        assert terminal is not None
        assert terminal["outcome"] == "dead_lettered"
        assert terminal["evidence"]["no_refire"] is True
        assert terminal["evidence"]["incident"]["id"].endswith(event.id)
    finally:
        runtime.shutdown(drain_timeout=0.1)


def test_graceful_restart_drains_active_turn_without_lock(tmp_path: Path, monkeypatch) -> None:
    """An in-flight turn defers the systemd-run; the drain must not hold _lock."""
    runtime = AgentRuntime(_make_config(tmp_path))
    popen_calls: list[list[str]] = []

    def fake_popen(cmd: list[str], **kwargs: Any) -> Any:
        popen_calls.append(cmd)

        class _Fake:
            pass

        return _Fake()

    monkeypatch.setattr("subprocess.Popen", fake_popen)
    monkeypatch.setattr(restart_mod, "_service_backend", lambda: restart_mod._SystemdBackend())

    monkeypatch.setattr(runtime, "_unit_exists", lambda service: True)

    active = ActiveTurn("chat-1", None, "hello", time.time())
    with runtime._lock:
        runtime._active_turns["chat-1"] = active

    result = runtime.graceful_service_restart("chat-1", "test-pilot.service", reason="test")
    assert "current turn" in result.reply
    assert runtime._restart_draining.is_set()

    # While the drain waits, the runtime lock must stay acquirable — the turn's
    # finally needs it to pop _active_turns; holding it here would deadlock.
    assert runtime._lock.acquire(timeout=2.0)
    runtime._lock.release()

    # No restart is scheduled while the turn is still in flight.
    time.sleep(0.3)
    assert not popen_calls

    # Finish the turn the way the turn loop's finally does.
    with runtime._lock:
        runtime._active_turns.pop("chat-1", None)
    with active._condition:
        active._condition.notify_all()

    deadline = time.time() + 5.0
    while not popen_calls and time.time() < deadline:
        time.sleep(0.02)
    assert popen_calls and popen_calls[0][0] == "systemd-run"
    assert "test-pilot.service" in popen_calls[0]


def test_graceful_restart_cap_expires_with_active_turn(tmp_path: Path, monkeypatch) -> None:
    """When the drain cap expires the restart fires anyway (breadcrumb keeps the draft)."""
    runtime = AgentRuntime(_make_config(tmp_path))
    popen_calls: list[list[str]] = []

    def fake_popen(cmd: list[str], **kwargs: Any) -> Any:
        popen_calls.append(cmd)

        class _Fake:
            pass

        return _Fake()

    monkeypatch.setattr("subprocess.Popen", fake_popen)
    monkeypatch.setattr(restart_mod, "_service_backend", lambda: restart_mod._SystemdBackend())

    monkeypatch.setattr(runtime, "_unit_exists", lambda service: True)

    # A turn that never finishes.
    with runtime._lock:
        runtime._active_turns["chat-1"] = ActiveTurn("chat-1", None, "hello", time.time())

    runtime.schedule_draining_restart(
        "test.service", chat_id="chat-1", reason="test", drain_cap=0.2
    )

    deadline = time.time() + 5.0
    while not popen_calls and time.time() < deadline:
        time.sleep(0.02)
    assert popen_calls and popen_calls[0][0] == "systemd-run"
    # The stuck turn is still registered; the restart fired anyway.
    assert "chat-1" in runtime._active_turns


def test_restart_flush_runs_plugin_shutdown(tmp_path: Path, monkeypatch) -> None:
    """Before the timer fires, on_shutdown reaches every chat's plugin instances."""
    runtime = AgentRuntime(_make_config(tmp_path))
    runtime.chat_state("chat-1")
    runtime.chat_state("chat-2")

    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        runtime._plugins,
        "on_shutdown",
        lambda chat_id, ctx: calls.append((chat_id, ctx.reason)),
    )

    runtime._flush_plugins_for_restart()

    assert sorted(calls) == [("chat-1", "restart"), ("chat-2", "restart")]


def test_graceful_restart_refuses_missing_unit(tmp_path: Path, monkeypatch) -> None:
    """A bogus unit name must not wedge the service in a drain that never ends."""
    runtime = AgentRuntime(_make_config(tmp_path))
    monkeypatch.setattr(runtime, "_unit_exists", lambda service: False)
    popen_calls: list[list[str]] = []
    monkeypatch.setattr("subprocess.Popen", lambda cmd, **kwargs: popen_calls.append(cmd))

    result = runtime.graceful_service_restart("chat-1", "nope.service", reason="test")

    assert "no such" in result.reply.lower()
    assert not runtime._restart_draining.is_set()
    assert not popen_calls
    # Cooldown cleared so a corrected retry is not blocked.
    assert runtime._last_service_restart_at == 0.0


def test_restart_watchdog_clears_drain_when_restart_never_fires(
    tmp_path: Path,
) -> None:
    """If the transient unit dies before restarting us, the drain self-heals."""
    runtime = AgentRuntime(_make_config(tmp_path))
    runtime._started = True
    runtime._restart_draining.set()
    runtime._last_service_restart_at = time.time()

    runtime._arm_restart_watchdog("gone.service", due_in=0.0, chat_id=None, margin=0.05)

    deadline = time.time() + 5.0
    while runtime._restart_draining.is_set() and time.time() < deadline:
        time.sleep(0.02)
    assert not runtime._restart_draining.is_set()
    assert runtime._last_service_restart_at == 0.0


def test_restart_watchdog_leaves_real_shutdown_alone(tmp_path: Path) -> None:
    """The watchdog must not clear the drain while shutdown() is underway."""
    runtime = AgentRuntime(_make_config(tmp_path))
    runtime._started = False
    runtime._restart_draining.set()

    runtime._arm_restart_watchdog("x.service", due_in=0.0, chat_id=None, margin=0.05)
    time.sleep(0.2)

    assert runtime._restart_draining.is_set()


def test_process_rejects_new_turns_while_draining(tmp_path: Path) -> None:
    """Once the drain starts, new turns are refused instead of extending the drain."""
    runtime = AgentRuntime(_make_config(tmp_path))
    runtime._restart_draining.set()

    result = runtime.process("chat-1", "hello")
    assert "restart" in result.reply.lower()
    assert "chat-1" not in runtime._active_turns


def test_shutdown_drains_active_turn_without_lock(tmp_path: Path) -> None:
    """External SIGTERM shutdown should wait for in-flight turns like a restart."""
    runtime = AgentRuntime(_make_config(tmp_path))
    active = ActiveTurn("chat-1", None, "hello", time.time())
    with runtime._lock:
        runtime._active_turns["chat-1"] = active

    done = threading.Event()

    def _shutdown() -> None:
        runtime.shutdown(drain_timeout=2.0)
        done.set()

    thread = threading.Thread(target=_shutdown, daemon=True)
    thread.start()

    time.sleep(0.2)
    assert not done.is_set()
    assert runtime._restart_draining.is_set()
    # The drain must not hold runtime._lock while waiting for the turn's finally.
    assert runtime._lock.acquire(timeout=2.0)
    runtime._lock.release()

    with runtime._lock:
        runtime._active_turns.pop("chat-1", None)
    with active._condition:
        active._condition.notify_all()

    assert done.wait(5.0)
    thread.join(5.0)


def test_auto_continue_suppression(tmp_path: Path) -> None:
    runtime = AgentRuntime(_make_config(tmp_path))
    assert runtime.is_auto_continue_suppressed("chat-1") is False
    runtime.suppress_auto_continue("chat-1", seconds=10)
    assert runtime.is_auto_continue_suppressed("chat-1") is True
    runtime.suppress_auto_continue(seconds=10)
    assert runtime.is_auto_continue_suppressed("chat-2") is True


def _enqueue_dispatch_wake(runtime: AgentRuntime, dispatch_id: str) -> None:
    wake_id = f"wake-{dispatch_id}"
    runtime.wake_queue.enqueue(
        WakeEvent(
            id=wake_id,
            chat_id="chat-1",
            reason="dispatch",
            priority=1,
            scheduled_at=time.time(),
            created_at=time.time(),
            silent=False,
            payload={"dispatch_id": dispatch_id},
            ready=False,
        )
    )


def test_complete_subagent_task_persists_full_result(tmp_path: Path) -> None:
    """_complete_subagent_task writes the full result and leaves the dispatch ready."""
    runtime = AgentRuntime(_make_config(tmp_path))
    try:
        dispatch = runtime.dispatch_store.add("chat-1", "session-1", context="test")
        _enqueue_dispatch_wake(runtime, dispatch.id)

        task = Task(
            name="subagent",
            type=TaskType.SUBAGENT,
            chat_id="chat-1",
            dispatch_id=dispatch.id,
            status=TaskStatus.DONE,
            result="# Summary\n\nfull subagent result",
            started_at=time.time() - 10,
            completed_at=time.time(),
        )
        runtime._complete_subagent_task(task)

        dispatch = runtime.dispatch_store.get(dispatch.id)
        assert dispatch is not None
        assert dispatch.status == DispatchStatus.PENDING
        assert dispatch.result == "# Summary\n\nfull subagent result"
        assert dispatch.summary == "Summary"
        assert dispatch.full_result_path is not None
        result_file = Path(dispatch.full_result_path)
        assert result_file.exists()
        assert result_file.read_text() == "# Summary\n\nfull subagent result"

        wake = runtime.wake_queue.get(f"wake-{dispatch.id}")
        assert wake is not None
        assert wake.ready
    finally:
        runtime.shutdown()


def test_complete_subagent_task_timeout_notifies_and_marks_status(tmp_path: Path) -> None:
    """A timed-out subagent is marked TIMEOUT, persisted, and the user is notified."""
    runtime = AgentRuntime(_make_config(tmp_path))

    class _FakeNotifier(NoopNotifier):
        def __init__(self) -> None:
            self.sent: list[tuple[str, str]] = []

        def send(self, chat_id: str, text: str, *, reply_to_message_id: int | None = None) -> None:
            self.sent.append((chat_id, text))

    fake = _FakeNotifier()
    runtime.notifier = fake  # type: ignore[assignment]

    try:
        dispatch = runtime.dispatch_store.add("chat-1", "session-1", context="timeout test")
        _enqueue_dispatch_wake(runtime, dispatch.id)

        task = Task(
            name="subagent",
            type=TaskType.SUBAGENT,
            chat_id="chat-1",
            dispatch_id=dispatch.id,
            status=TaskStatus.DONE,
            result="partial result",
            log="Subagent stopped early: timed out",
            stop_reason="timeout",
            timed_out=True,
            partial=True,
            started_at=time.time() - 60,
            completed_at=time.time(),
        )
        runtime._complete_subagent_task(task)

        dispatch = runtime.dispatch_store.get(dispatch.id)
        assert dispatch is not None
        assert dispatch.status == DispatchStatus.TIMEOUT
        assert dispatch.stop_reason == "timeout"
        assert dispatch.timed_out is True
        assert dispatch.partial is True
        assert dispatch.full_result_path is not None
        assert "partial result" in Path(dispatch.full_result_path).read_text()

        assert len(fake.sent) == 1
        assert fake.sent[0][0] == "chat-1"
        assert "timed out" in fake.sent[0][1]
        assert "Partial summary:" in fake.sent[0][1]

        wake = runtime.wake_queue.get(f"wake-{dispatch.id}")
        assert wake is not None
        assert wake.ready
        assert runtime._subagent._subagent_status_name(task, dispatch) == "timeout"
    finally:
        runtime.shutdown()


def test_outbox_pop_returns_enqueued_result(tmp_path: Path) -> None:
    runtime = AgentRuntime(_make_config_with_outbox(tmp_path))
    runtime.start()
    fake = FakeAgentEngine()
    fake.replies = ["parent reply"]
    runtime.engine = fake
    runtime.task_engine.engine = fake

    result = runtime.process("chat-1", "hello")
    assert result.reply == "parent reply"

    popped = runtime.outbox_pop("chat-1", wait=2.0)
    assert popped is not None
    assert popped.reply == "parent reply"
    assert popped.turn_number is not None

    runtime.shutdown()


def test_emit_turn_started_enqueues_marker(tmp_path: Path) -> None:
    """emit_turn_started pushes a self-describing marker dict onto the outbox."""
    runtime = AgentRuntime(_make_config_with_outbox(tmp_path))
    try:
        runtime._outbox.emit_turn_started("12345")
        popped = runtime.outbox_pop("12345", wait=0.5)
        assert popped == {
            "kind": "turn_started",
            "chat_id": "12345",
            "session_number": None,
            "turn_number": None,
            "user_message": None,
            "result": None,
        }
        runtime._outbox.emit_turn_started("12345", session_number=3, turn_number=7)
        popped = runtime.outbox_pop("12345", wait=0.5)
        assert popped == {
            "kind": "turn_started",
            "chat_id": "12345",
            "session_number": 3,
            "turn_number": 7,
            "user_message": None,
            "result": None,
        }
    finally:
        runtime.shutdown()


def test_emit_turn_started_noop_without_outbox(tmp_path: Path) -> None:
    """Markers are skipped when no transport consumes the outbox."""
    runtime = AgentRuntime(_make_config(tmp_path))
    try:
        runtime._outbox.emit_turn_started("12345")
        assert runtime.outbox_pop("12345", wait=0.0) is None
    finally:
        runtime.shutdown()


def test_wake_turn_enqueues_marker_before_result(tmp_path: Path) -> None:
    """A non-silent wake turn's marker precedes its result in the outbox."""
    runtime = AgentRuntime(_make_config_with_outbox(tmp_path))
    runtime.start()
    fake = FakeAgentEngine()
    fake.replies = ["user reply", "wake reply"]
    runtime.engine = fake
    runtime.task_engine.engine = fake

    runtime.process("chat-1", "hello")
    runtime.outbox_pop("chat-1", wait=1.0)  # drain the user-turn result

    runtime.wake_queue.enqueue(
        WakeEvent(
            id="wake-marker",
            chat_id="chat-1",
            reason="mesh",
            priority=1,
            scheduled_at=time.time(),
            created_at=time.time(),
            silent=False,
            ready=False,
        )
    )
    result = runtime.wake("chat-1", event_id="wake-marker")
    assert result.reply == "wake reply"

    marker = runtime.outbox_pop("chat-1", wait=1.0)
    assert marker == {
        "kind": "turn_started",
        "chat_id": "chat-1",
        "session_number": 2,
        "turn_number": 1,
        "user_message": "[system wake: mesh]",
        "result": None,
    }
    final = runtime.outbox_pop("chat-1", wait=1.0)
    assert final is not None
    assert final.reply == "wake reply"

    runtime.shutdown()


def test_silent_wake_enqueues_no_marker(tmp_path: Path) -> None:
    """Silent wakes stay typing-only: no marker, no outbox result."""
    runtime = AgentRuntime(_make_config_with_outbox(tmp_path))
    runtime.start()
    fake = FakeAgentEngine()
    fake.replies = ["user reply", "quiet reply"]
    runtime.engine = fake
    runtime.task_engine.engine = fake

    runtime.process("chat-1", "hello")
    runtime.outbox_pop("chat-1", wait=1.0)

    runtime.wake_queue.enqueue(
        WakeEvent(
            id="wake-silent",
            chat_id="chat-1",
            reason="mesh",
            priority=1,
            scheduled_at=time.time(),
            created_at=time.time(),
            silent=True,
            ready=False,
        )
    )
    runtime.wake("chat-1", event_id="wake-silent")

    assert runtime.outbox_pop("chat-1", wait=0.5) is None

    runtime.shutdown()


def test_subagent_timeout_with_outbox_enqueues_notification(tmp_path: Path) -> None:
    runtime = AgentRuntime(_make_config_with_outbox(tmp_path))

    try:
        dispatch = runtime.dispatch_store.add("chat-1", "session-1", context="timeout test")
        _enqueue_dispatch_wake(runtime, dispatch.id)

        task = Task(
            name="subagent",
            type=TaskType.SUBAGENT,
            chat_id="chat-1",
            dispatch_id=dispatch.id,
            status=TaskStatus.DONE,
            result="partial result",
            log="Subagent stopped early: timed out",
            stop_reason="timeout",
            timed_out=True,
            partial=True,
            started_at=time.time() - 60,
            completed_at=time.time(),
        )
        runtime._complete_subagent_task(task)

        notification = runtime.outbox_pop("chat-1", wait=2.0)
        assert notification is not None
        assert "timed out" in notification.reply
        assert "Partial summary" in notification.reply
        assert notification.dispatch_id == dispatch.id

        wake = runtime.wake_queue.get(f"wake-{dispatch.id}")
        assert wake is not None
        assert wake.ready
    finally:
        runtime.shutdown()


def test_dispatch_failed_wake_continues_and_updates_status(tmp_path: Path) -> None:
    runtime = AgentRuntime(_make_config_with_outbox(tmp_path))
    runtime.start()
    fake = FakeAgentEngine()
    fake.replies = ["parent reply", "failed subagent note"]
    runtime.engine = fake
    runtime.task_engine.engine = fake

    runtime.process("chat-1", "hello")

    active = runtime.active_record("chat-1")
    assert active is not None
    dispatch = runtime.dispatch_store.add("chat-1", active.session_id)
    _enqueue_dispatch_wake(runtime, dispatch.id)

    task = Task(
        name="subagent",
        type=TaskType.SUBAGENT,
        chat_id="chat-1",
        dispatch_id=dispatch.id,
        status=TaskStatus.FAILED,
        result="",
        log="Subagent failed",
        partial=False,
        started_at=time.time() - 30,
        completed_at=time.time(),
    )
    runtime._complete_subagent_task(task)

    dispatch = runtime.dispatch_store.get(dispatch.id)
    assert dispatch is not None
    assert dispatch.status == DispatchStatus.FAILED

    wake = runtime.wake_queue.get(f"wake-{dispatch.id}")
    assert wake is not None
    assert wake.ready

    result = runtime.wake("chat-1", event_id=wake.id)
    assert result.turn_number is not None
    assert "failed" in result.reply.lower() or "subagent" in result.reply.lower()

    runtime.shutdown()


def test_open_items_ledger_is_durable_across_session_copy(tmp_path: Path) -> None:
    """chat_open_items.jsonl is a durable file: copy_session_dir neither
    deletes it from the live chat dir nor copies it into archives — the
    claims ledger persists in place across folds, like chat_MEMORY.md."""
    store = ChatSessionStore(
        sessions_root=tmp_path / "sessions",
        store_path=tmp_path / "sessions.jsonl",
        lock=threading.RLock(),
        config=_make_config(tmp_path),
        plugins_fn=lambda: type("P", (), {"durable_files": staticmethod(list)})(),
        context_builder_fn=lambda: None,
    )
    active = tmp_path / "sessions" / "chat-1"
    archive = tmp_path / "sessions" / "chat-1" / ".archive" / "1"
    active.mkdir(parents=True)
    ledger = active / "chat_open_items.jsonl"
    ledger.write_text('{"_schema": "open_items/v1"}\n')
    (active / "transient.tmp").write_text("transient")

    store.copy_session_dir(active, archive)

    assert ledger.exists()  # left in place
    assert not (archive / "chat_open_items.jsonl").exists()  # not copied out
    assert (archive / "transient.tmp").exists()  # non-durable files do copy


def test_complete_subagent_task_persists_result_in_wake_payload(tmp_path: Path) -> None:
    runtime = AgentRuntime(_make_config(tmp_path))
    try:
        dispatch = runtime.dispatch_store.add("chat-1", "session-1", context="persist")
        _enqueue_dispatch_wake(runtime, dispatch.id)

        task = Task(
            name="subagent",
            type=TaskType.SUBAGENT,
            chat_id="chat-1",
            dispatch_id=dispatch.id,
            status=TaskStatus.DONE,
            result="persisted subagent output",
            started_at=time.time() - 5,
            completed_at=time.time(),
        )
        runtime._complete_subagent_task(task)

        from diploid_agent.runtime.wake_queue import WakeQueue

        reloaded = WakeQueue(runtime.config.harness.wake_store_path).get(f"wake-{dispatch.id}")
        assert reloaded is not None
        assert reloaded.ready is True
        assert reloaded.payload["result"] == "persisted subagent output"
    finally:
        runtime.shutdown()


def test_chat_store_chat_dir_enforces_sessions_root_containment(
    tmp_path: Path, monkeypatch
) -> None:
    store = ChatSessionStore(
        sessions_root=tmp_path / "sessions",
        store_path=tmp_path / "sessions.jsonl",
        lock=threading.RLock(),
        config=_make_config(tmp_path),
        plugins_fn=lambda: None,
        context_builder_fn=lambda: None,
    )
    monkeypatch.setattr("diploid_agent.runtime.store.safe_dir_name", lambda _name: "../escape")
    try:
        store.chat_dir("chat-1")
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("chat_dir must reject paths resolving outside sessions_root")


def test_prune_chat_protects_pending_manual_fold_source_record(tmp_path: Path) -> None:
    from diploid_agent.manual_fold import write_manual_fold, write_pending_marker
    from diploid_agent.models import SessionRecord

    config = _make_config(tmp_path)
    config.harness.session_prune_enabled = True
    config.harness.session_prune_days = 1
    store = ChatSessionStore(
        sessions_root=tmp_path / "sessions",
        store_path=tmp_path / "sessions.jsonl",
        lock=threading.RLock(),
        config=config,
        plugins_fn=lambda: type("P", (), {"durable_files": staticmethod(list)})(),
        context_builder_fn=lambda: None,
    )
    chat_dir = store.chat_dir("chat-1")
    chat_dir.mkdir(parents=True)
    old_ts = time.time() - 30 * 86400
    folded = SessionRecord(
        chat_id="chat-1",
        persona="test-pilot",
        session_id="s-folded",
        model="m1",
        cwd=str(chat_dir),
        created_at=old_ts,
        updated_at=old_ts,
        session_number=1,
        manual_folded=True,
    )
    unprotected = SessionRecord(
        chat_id="chat-1",
        persona="test-pilot",
        session_id="s-old",
        model="m1",
        cwd=str(chat_dir),
        created_at=old_ts,
        updated_at=old_ts,
        session_number=2,
        manual_folded=True,
    )
    state = store.chat_state("chat-1")
    state.sessions[1] = folded
    state.sessions[2] = unprotected
    artifact = write_manual_fold(
        chat_id="chat-1",
        chat_dir=chat_dir,
        record=folded,
        self_state_path=chat_dir / "chat_self_state.md",
        chat_memory_path=chat_dir / "chat_MEMORY.md",
        promoted_memory_path=chat_dir / "chat_PROMOTED.md",
        open_items_path=chat_dir / "chat_open_items.jsonl",
        persona_memory_path=config.persona.profile_root / "MEMORY.md",
        config=config.harness.manual_fold,
        context_window=100_000,
        chars_per_token=4.0,
    )
    write_pending_marker(chat_dir, artifact)

    store.prune_chat("chat-1")
    assert 1 in state.sessions
    assert 2 not in state.sessions


def test_graceful_restart_validates_service_before_mutating_state(
    tmp_path: Path, monkeypatch
) -> None:
    runtime = AgentRuntime(_make_config(tmp_path))
    monkeypatch.setattr(runtime, "_unit_exists", lambda _service: False)
    ev = runtime.wake_queue.enqueue(
        WakeEvent(
            id="ac-1",
            chat_id="chat-1",
            reason="auto_continue",
            priority=1,
            scheduled_at=time.time() + 60,
            created_at=time.time(),
            ready=True,
        )
    )

    res = runtime.graceful_service_restart("chat-1", "bad;service", reason="test")
    assert "invalid service name" in res.reply.lower()
    assert runtime.is_auto_continue_suppressed("chat-1") is False
    assert runtime.wake_queue.get(ev.id) is not None

    res2 = runtime.graceful_service_restart("chat-1", "missing.service", reason="test")
    assert "no such" in res2.reply.lower()
    assert runtime.is_auto_continue_suppressed("chat-1") is False
    assert runtime.wake_queue.get(ev.id) is not None


def test_config_manager_persists_mesh_and_avoids_plugin_snapshot(tmp_path: Path) -> None:
    import yaml

    from diploid_agent.config import PluginConfig, TimerConfig

    cfg = _make_config(tmp_path)
    cfg.harness.plugins = [PluginConfig(name="alpha", enabled=True)]
    runtime = AgentRuntime(cfg)

    # Editing an unrelated section must not snapshot plugins into overrides.
    runtime.update_timer_config(TimerConfig(interval_seconds=12.0))
    saved = yaml.safe_load(runtime._runtime_overrides_path.read_text(encoding="utf-8"))
    assert "plugins" not in saved

    # Mesh chat_map update persists and reloads across a fresh runtime.
    runtime.update_mesh_chat_map(
        chat_map={"peer-a": "chat-a"},
        chat_mapping="single",
        fallback_chat_id="mesh:custom",
    )
    saved = yaml.safe_load(runtime._runtime_overrides_path.read_text(encoding="utf-8"))
    assert saved["mesh"]["chat_map"] == {"peer-a": "chat-a"}
    assert saved["mesh"]["chat_mapping"] == "single"
    assert saved["mesh"]["fallback_chat_id"] == "mesh:custom"

    reloaded_runtime = AgentRuntime(_make_config(tmp_path))
    assert reloaded_runtime.config.harness.mesh.chat_map == {"peer-a": "chat-a"}
    assert reloaded_runtime.config.harness.mesh.chat_mapping == "single"
    assert reloaded_runtime.config.harness.mesh.fallback_chat_id == "mesh:custom"


def test_config_manager_empty_plugins_override_clears_yaml_plugins(tmp_path: Path) -> None:
    import yaml

    from diploid_agent.config import PluginConfig

    cfg = _make_config(tmp_path)
    cfg.harness.plugins = [PluginConfig(name="alpha", enabled=True)]
    overrides_path = cfg.harness.session_store_path.parent / "runtime-overrides.yaml"
    overrides_path.write_text(yaml.safe_dump({"plugins": []}), encoding="utf-8")

    runtime = AgentRuntime(cfg)
    assert runtime.config.harness.plugins == []


def test_config_manager_rejects_unknown_keys_and_redacts_secrets(tmp_path: Path) -> None:
    from diploid_agent.config import McpServerConfig

    cfg = _make_config(tmp_path)
    cfg.harness.notifications.webhook_url = "https://hooks.example/secret-token"
    cfg.harness.mcp.servers = [
        McpServerConfig(
            name="s1",
            type="stdio",
            command="node",
            env=["API_TOKEN=super-secret", "OTHER_ENV=hidden"],
        ),
        McpServerConfig(
            name="s2",
            type="http",
            url="https://mcp.example/sse",
            headers=["Authorization: Bearer top-secret", "X-Custom=val-secret"],
        ),
    ]
    runtime = AgentRuntime(cfg)

    try:
        runtime.update_config({"unknown_section": {}})
    except ValueError as exc:
        assert "unknown_section" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("update_config must reject unknown top-level keys")

    data = runtime.get_config()
    assert data["harness"]["notifications"]["webhook_url"] == "***"
    servers = {s["name"]: s for s in data["harness"]["mcp"]["servers"]}
    assert servers["s1"]["env"] == ["API_TOKEN=***", "OTHER_ENV=***"]
    assert servers["s2"]["headers"] == ["Authorization: ***", "X-Custom=***"]


def test_config_manager_validates_whole_section_before_mutating(tmp_path: Path) -> None:
    from pydantic import ValidationError

    from diploid_agent.config import TaskConfig

    runtime = AgentRuntime(_make_config(tmp_path))
    runtime.config.harness.task.workers = 3
    runtime.config.harness.task.shell_timeout = 45.0

    bad = TaskConfig.model_construct(
        workers=8,
        shell_timeout=-1.0,
        model_fields_set={"workers", "shell_timeout"},
    )
    try:
        runtime.update_task_config(bad)
    except ValidationError:
        pass
    else:  # pragma: no cover
        raise AssertionError("invalid merged section must raise ValidationError")

    # First field must NOT have been applied before the second field failed.
    assert runtime.config.harness.task.workers == 3
    assert runtime.config.harness.task.shell_timeout == 45.0


def test_init_plugins_does_not_double_record_validation_incident(tmp_path: Path) -> None:
    from diploid_agent.config import PluginConfig

    cfg = _make_config(tmp_path)
    cfg.harness.plugins = [PluginConfig(name="broken", module="nonexistent.plugin.module")]
    runtime = AgentRuntime(cfg)
    incidents = runtime.incidents_for_plugin("broken")
    assert len(incidents) == 1
    assert incidents[0]["phase"] == "startup"


def test_subagent_start_rolls_back_on_start_task_failure(tmp_path: Path) -> None:
    import sys

    from diploid_agent.dispatch import DispatchStatus
    from diploid_agent.plan.models import TaskStatus

    cfg = _make_config(tmp_path)
    cfg.engine.bin = sys.executable
    runtime = AgentRuntime(cfg)
    try:
        fake = FakeAgentEngine()
        fake.replies = ["parent reply"]
        runtime.engine = fake
        runtime.task_engine.engine = fake
        runtime.process("chat-1", "hello")

        def _boom(_plan_id: str, _task_id: str) -> None:
            raise RuntimeError("pool saturated")

        runtime.task_engine.start_task = _boom  # type: ignore[method-assign]
        try:
            runtime.subagent_start("chat-1", "do work")
        except RuntimeError as exc:
            assert "pool saturated" in str(exc)
        else:  # pragma: no cover
            raise AssertionError("subagent_start must re-raise start_task failure")

        dispatches = runtime.dispatch_store.list_by_chat("chat-1")
        assert len(dispatches) == 1
        assert dispatches[0].status == DispatchStatus.FAILED
        assert "pool saturated" in (dispatches[0].result or "")
        assert runtime.wake_queue.get(f"wake-{dispatches[0].id}") is None
        plans = runtime.plan_manager.list_plans(chat_id="chat-1")
        assert len(plans) == 1
        assert plans[0].tasks[0].status == TaskStatus.FAILED
    finally:
        runtime.shutdown()


def test_outbox_bounded_per_chat_drops_oldest_and_warns(tmp_path: Path, caplog) -> None:
    from diploid_agent.metrics import MetricsCollector
    from diploid_agent.models import ChatResult
    from diploid_agent.runtime.outbox import RuntimeOutbox

    outbox = RuntimeOutbox(
        config=_make_config(tmp_path),
        metrics=MetricsCollector(),
        store={},
        lock=threading.RLock(),
        notifier_fn=lambda: None,
        max_outbox_per_chat=3,
    )
    with caplog.at_level("WARNING"):
        outbox._enqueue_outbox("chat-a", ChatResult(reply="a1"))
        outbox._enqueue_outbox("chat-b", ChatResult(reply="b1"))
        outbox._enqueue_outbox("chat-a", ChatResult(reply="a2"))
        outbox._enqueue_outbox("chat-a", ChatResult(reply="a3"))
        outbox._enqueue_outbox("chat-a", ChatResult(reply="a4"))

    assert "dropping oldest item" in caplog.text
    # Global FIFO order skips dropped a1, preserving b1 before a2..a4.
    popped = [outbox.outbox_pop(return_chat_id=True) for _ in range(4)]
    assert [(cid, item.reply) for cid, item in popped] == [
        ("chat-b", "b1"),
        ("chat-a", "a2"),
        ("chat-a", "a3"),
        ("chat-a", "a4"),
    ]
    assert outbox.outbox_pop() is None


def test_compact_store_and_save_overrides_fsync(tmp_path: Path, monkeypatch) -> None:
    import sys

    from diploid_agent.runtime import config_manager, store

    cfg = _make_config(tmp_path)
    cfg.engine.bin = sys.executable
    runtime = AgentRuntime(cfg)
    try:
        fsync_calls: list[int] = []
        dir_fsync_calls: list[Path] = []
        monkeypatch.setattr(store.os, "fsync", lambda fd: fsync_calls.append(fd))
        monkeypatch.setattr(store, "fsync_dir", lambda p: dir_fsync_calls.append(p))
        monkeypatch.setattr(config_manager.os, "fsync", lambda fd: fsync_calls.append(fd))
        monkeypatch.setattr(config_manager, "fsync_dir", lambda p: dir_fsync_calls.append(p))
        runtime._chat_store.compact_store()
        assert runtime._config_manager._save_runtime_overrides() is True
        assert len(fsync_calls) == 2
        assert len(dir_fsync_calls) == 2
        assert not list(tmp_path.glob("*.tmp"))
    finally:
        runtime.shutdown()


def test_voice_model_cache_loads_outside_lock(tmp_path: Path, monkeypatch) -> None:
    import sys
    import types

    from diploid_agent.transport.telegram import voice

    lock_held_during_load: list[bool] = []
    voice._model_cache.clear()
    voice._voice_cache.clear()

    class _FakeWhisper:
        def __init__(self, *_a, **_kw) -> None:
            lock_held_during_load.append(voice._model_cache_lock.locked())

        def transcribe(self, _path: str):
            return [types.SimpleNamespace(text="hello")], None

    class _FakePiper:
        @classmethod
        def load(cls, _path: str):
            lock_held_during_load.append(voice._model_cache_lock.locked())
            return cls()

        def synthesize(self, _text: str):
            return [
                types.SimpleNamespace(
                    sample_channels=1,
                    sample_width=2,
                    sample_rate=16000,
                    audio_int16_bytes=b"\x00\x00",
                )
            ]

    monkeypatch.setitem(
        sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=_FakeWhisper)
    )
    monkeypatch.setitem(sys.modules, "piper", types.SimpleNamespace(PiperVoice=_FakePiper))

    def _fake_ffmpeg(*_a, **_kw):
        (tmp_path / "say.ogg").write_bytes(b"OggS")
        return types.SimpleNamespace(returncode=0, stderr=b"")

    monkeypatch.setattr(voice.subprocess, "run", _fake_ffmpeg)

    audio = tmp_path / "in.ogg"
    audio.write_bytes(b"OggS")
    assert voice._transcribe_faster_whisper(audio, "tiny") == "hello"
    assert voice._synthesize_piper("hi", str(tmp_path / "model.onnx"), tmp_path) is not None
    assert lock_held_during_load == [False, False]
    voice._model_cache.clear()
    voice._voice_cache.clear()
