"""Tests for AgentRuntime daemon lifecycle."""

from __future__ import annotations

import time
from pathlib import Path

from diploid_agent.config import (
    Config,
    DiploidConfig,
    HarnessConfig,
    PersonaConfig,
    PlanConfig,
    Secrets,
    TimerConfig,
)
from diploid_agent.models import WakeEvent
from diploid_agent.plan.models import Task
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
            plan=PlanConfig(root=tmp_path / "plans"),
            memory={"backend": "file"},  # type: ignore[arg-type]
            timer=TimerConfig(enabled=True, interval_seconds=0.1),
        ),
        secrets=Secrets(WINDSURF_API_KEY="test-key"),
    )


def test_runtime_start_is_idempotent(tmp_path: Path) -> None:
    runtime = AgentRuntime(_make_config(tmp_path))
    runtime.start()
    assert runtime.timer_service.running is True
    assert runtime.event_bus.running is True

    runtime.start()
    assert runtime.timer_service.running is True

    runtime.shutdown()


def test_runtime_shutdown_stops_services(tmp_path: Path) -> None:
    runtime = AgentRuntime(_make_config(tmp_path))
    runtime.start()
    assert runtime.timer_service.running is True
    runtime.shutdown()
    assert runtime.timer_service.running is False
    assert runtime.event_bus.running is False


def test_runtime_get_status_reports_state(tmp_path: Path) -> None:
    runtime = AgentRuntime(_make_config(tmp_path))
    runtime.start()
    try:
        status = runtime.get_status()
        assert status.instance_id == runtime.instance_id
        assert status.uptime_seconds >= 0.0
        assert status.event_bus_running is True
        assert status.timer_running is True
        assert status.plan_count == 0
        assert status.active_chat_count == 0
    finally:
        runtime.shutdown()


class FakeEngine:
    def prompt(self, *a, **k):
        from diploid_agent.engine import TurnResult

        return TurnResult(reply="woken", session_id="s1")

    def list_models(self):
        return ["m1"]

    def restart(self):
        pass

    def is_stale_session_error(self, exc):
        return False

    def close(self):
        pass


def test_timer_event_handler_wakes_chat(tmp_path: Path) -> None:
    runtime = AgentRuntime(_make_config(tmp_path))
    runtime.engine = FakeEngine()

    event = WakeEvent(
        id="",
        chat_id="chat-1",
        reason="timer",
        priority=1,
        scheduled_at=time.time() - 1,
        payload={},
        silent=True,
        created_at=time.time(),
        ready=True,
    )
    enqueued = runtime.wake_queue.enqueue(event)

    runtime.start()
    try:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if runtime.wake_queue.get(enqueued.id) is None:
                break
            time.sleep(0.05)
    finally:
        runtime.shutdown()

    assert runtime.wake_queue.get(enqueued.id) is None


def test_timer_fired_busy_wake_never_loses_event(tmp_path: Path) -> None:
    """Production-scar regression: a chat held busy past max_retries must not
    lose the wake — contention is not a failure class.

    2026-11-26: a mesh reply dead-lettered into wake_queue.quarantine.jsonl
    during a long active turn because busy replies went through fail() and
    burned max_retries. This test holds a chat busy for ~10x max_retries
    contention cycles and asserts the wake survives with zero attempts.
    """
    config = _make_config(tmp_path)
    config.harness.timer.max_retries = 3
    runtime = AgentRuntime(config)
    runtime.engine = FakeEngine()

    event = WakeEvent(
        id="",
        chat_id="chat-1",
        reason="mesh",
        priority=1,
        scheduled_at=time.time() - 1,
        payload={"retry_after": 0.1},
        silent=True,
        created_at=time.time(),
        ready=True,
    )
    enqueued = runtime.wake_queue.enqueue(event)

    # Hold the chat busy from this thread — the timer thread's wake always
    # hits contention and takes the busy reply.
    assert runtime.instance_manager.acquire("chat-1")

    runtime.start()
    try:
        # retry_after 0.1s at interval 0.1s: ~30 contention cycles in 3s,
        # ten times the max_retries budget that used to kill the event.
        time.sleep(3.0)
    finally:
        runtime.shutdown()
        runtime.instance_manager.release("chat-1")

    still = runtime.wake_queue.get(enqueued.id)
    assert still is not None, "busy retries lost the wake — the production scar is back"
    assert still.attempts == 0
    assert runtime.wake_queue.quarantined() == []


def test_task_completed_handler_marks_plan_done(tmp_path: Path) -> None:
    runtime = AgentRuntime(_make_config(tmp_path))
    runtime.start()
    try:
        plan = runtime.plan_create("lifecycle-plan", tasks=[Task(name="t", command="")])
        task = plan.tasks[0]

        from diploid_agent.runtime.event_bus import Event

        runtime.event_bus.post(
            Event(
                type="task.completed",
                payload={
                    "plan_id": plan.id,
                    "task_id": task.id,
                    "result": "done-via-event",
                    "log": "",
                },
            )
        )

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            updated = runtime.plan_manager.get_task(plan.id, task.id)
            if updated is not None and updated.result == "done-via-event":
                break
            time.sleep(0.05)

        updated = runtime.plan_manager.get_task(plan.id, task.id)
        assert updated is not None
        assert updated.result == "done-via-event"
    finally:
        runtime.shutdown()


def test_timer_fired_bills_cron_turn_delivery(tmp_path: Path) -> None:
    """A cron: wake that produced a real turn bills the job's daily budget."""
    runtime = AgentRuntime(_make_config(tmp_path))
    runtime.engine = FakeEngine()
    billed: list[str] = []

    class FakeCron:
        def record_turn_delivery(self, job_id: str) -> None:
            billed.append(job_id)

    runtime._lifecycle._cron_service = FakeCron()

    event = runtime.wake_queue.enqueue(
        WakeEvent(
            id="",
            chat_id="chat-1",
            reason="cron:tidy",
            priority=1,
            scheduled_at=time.time() - 1,
            payload={"user_message": "[cron] done", "cron_job_id": "tidy"},
            silent=False,
            created_at=time.time(),
            ready=True,
        )
    )

    from diploid_agent.runtime.event_bus import Event

    runtime._lifecycle._handle_timer_fired(
        Event(
            type="timer.fired",
            payload={
                "event_id": event.id,
                "chat_id": "chat-1",
                "reason": "cron:tidy",
                "silent": False,
            },
        )
    )

    assert billed == ["tidy"]
    assert runtime.wake_queue.get(event.id) is None


def test_timer_fired_non_cron_wake_does_not_bill(tmp_path: Path) -> None:
    runtime = AgentRuntime(_make_config(tmp_path))
    runtime.engine = FakeEngine()
    billed: list[str] = []

    class FakeCron:
        def record_turn_delivery(self, job_id: str) -> None:
            billed.append(job_id)

    runtime._lifecycle._cron_service = FakeCron()

    event = runtime.wake_queue.enqueue(
        WakeEvent(
            id="",
            chat_id="chat-1",
            reason="self_wake",
            priority=1,
            scheduled_at=time.time() - 1,
            payload={"user_message": "tick"},
            silent=True,
            created_at=time.time(),
            ready=True,
        )
    )

    from diploid_agent.runtime.event_bus import Event

    runtime._lifecycle._handle_timer_fired(
        Event(
            type="timer.fired",
            payload={
                "event_id": event.id,
                "chat_id": "chat-1",
                "reason": "self_wake",
                "silent": True,
            },
        )
    )

    assert billed == []


def test_wake_retry_replies_include_draining_refusals() -> None:
    from diploid_agent.runtime.lifecycle import _WAKE_RETRY_REPLIES

    assert (
        "The service is draining for a restart; please send your message again in a moment."
        in _WAKE_RETRY_REPLIES
    )
    assert "The service is draining for a restart; continuation deferred." in _WAKE_RETRY_REPLIES


def test_timer_fired_defers_without_waking_during_restart_drain(tmp_path: Path) -> None:
    runtime = AgentRuntime(_make_config(tmp_path))
    called = False

    def fail_if_called(*_a, **_k):
        nonlocal called
        called = True
        raise AssertionError("wake must not run while draining")

    runtime.wake = fail_if_called  # type: ignore[method-assign]
    event = runtime.wake_queue.enqueue(
        WakeEvent(
            id="",
            chat_id="chat-1",
            reason="mesh",
            priority=1,
            scheduled_at=time.time() - 1,
            payload={},
            silent=False,
            created_at=time.time(),
            ready=True,
        )
    )
    before = time.time()
    runtime._restart_draining.set()
    from diploid_agent.runtime.event_bus import Event

    runtime._lifecycle._handle_timer_fired(
        Event(
            type="timer.fired",
            payload={
                "event_id": event.id,
                "chat_id": "chat-1",
                "reason": "mesh",
                "silent": False,
            },
        )
    )
    try:
        assert called is False
        deferred = runtime.wake_queue.get(event.id)
        assert deferred is not None
        assert deferred.attempts == 0
        assert deferred.scheduled_at >= before + 9.0
    finally:
        runtime.shutdown(drain_timeout=0.1)


def test_event_bus_timer_fired_does_not_block_task_completed(tmp_path: Path) -> None:
    import threading

    runtime = AgentRuntime(_make_config(tmp_path))
    wake_started = threading.Event()
    wake_release = threading.Event()

    def slow_wake(*_a, **_k):
        from diploid_agent.models import ChatResult

        wake_started.set()
        wake_release.wait(timeout=5.0)
        return ChatResult(reply="ok", turn_number=1)

    runtime.wake = slow_wake  # type: ignore[method-assign]
    wake_ev = runtime.wake_queue.enqueue(
        WakeEvent(
            id="",
            chat_id="chat-1",
            reason="timer",
            priority=1,
            scheduled_at=time.time() - 1,
            payload={},
            silent=True,
            created_at=time.time(),
            ready=True,
        )
    )
    plan = runtime.plan_create("concurrent-plan", tasks=[Task(name="t", command="")])
    task = plan.tasks[0]

    runtime.start()
    try:
        from diploid_agent.runtime.event_bus import Event

        runtime.event_bus.post(
            Event(
                type="timer.fired",
                payload={
                    "event_id": wake_ev.id,
                    "chat_id": "chat-1",
                    "reason": "timer",
                    "silent": True,
                },
            )
        )
        assert wake_started.wait(timeout=2.0)

        runtime.event_bus.post(
            Event(
                type="task.completed",
                payload={
                    "plan_id": plan.id,
                    "task_id": task.id,
                    "result": "fast-task",
                    "log": "",
                },
            )
        )

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            updated = runtime.plan_manager.get_task(plan.id, task.id)
            if updated is not None and updated.result == "fast-task":
                break
            time.sleep(0.02)
        updated = runtime.plan_manager.get_task(plan.id, task.id)
        assert updated is not None
        assert updated.result == "fast-task"
        assert not wake_release.is_set()
    finally:
        wake_release.set()
        runtime.shutdown(drain_timeout=1.0)


def test_cron_plan_completion_does_not_enqueue_plan_completed_wake(tmp_path: Path) -> None:
    runtime = AgentRuntime(_make_config(tmp_path))
    plan = runtime.plan_create(
        "__cron__",
        chat_id="chat-1",
        tasks=[Task(name="tick", command="", quiet=True)],
    )
    task = plan.tasks[0]

    from diploid_agent.runtime.event_bus import Event

    runtime._lifecycle._handle_task_completed(
        Event(
            type="task.completed",
            payload={"plan_id": plan.id, "task_id": task.id, "result": "ok", "log": ""},
        )
    )
    try:
        assert [e for e in runtime.wake_queue.pending() if e.reason == "plan_completed"] == []
    finally:
        runtime.shutdown(drain_timeout=0.1)


def test_duplicate_task_completed_and_failed_skip_plan_rewrite(tmp_path: Path, monkeypatch) -> None:
    runtime = AgentRuntime(_make_config(tmp_path))
    plan = runtime.plan_create("dup-plan", chat_id="chat-1", tasks=[Task(name="t", command="")])
    task = plan.tasks[0]
    runtime.plan_manager.complete_task(plan.id, task.id, result="initial")

    calls: list[str] = []
    monkeypatch.setattr(
        runtime.plan_manager, "complete_task", lambda *a, **k: calls.append("complete")
    )
    monkeypatch.setattr(runtime.plan_manager, "fail_task", lambda *a, **k: calls.append("fail"))

    from diploid_agent.runtime.event_bus import Event

    runtime._lifecycle._handle_task_completed(
        Event(type="task.completed", payload={"plan_id": plan.id, "task_id": task.id})
    )
    runtime._lifecycle._handle_task_failed(
        Event(type="task.failed", payload={"plan_id": plan.id, "task_id": task.id})
    )
    try:
        assert calls == []
    finally:
        runtime.shutdown(drain_timeout=0.1)


def test_shutdown_closes_engine_and_notifier(tmp_path: Path) -> None:
    runtime = AgentRuntime(_make_config(tmp_path))
    closed: list[str] = []

    class _ClosableEngine(FakeEngine):
        def close(self):
            closed.append("engine")

    class _ClosableNotifier:
        def send(self, *a, **k):
            return None

        def typing(self, *a, **k):
            return None

        def health(self):
            return True

        def close(self):
            closed.append("notifier")

    runtime.engine = _ClosableEngine()
    runtime.notifier = _ClosableNotifier()  # type: ignore[assignment]
    runtime.start()
    runtime.shutdown(drain_timeout=0.1)
    assert "notifier" in closed
    assert "engine" in closed


def test_shutdown_flushes_plugins_once_across_repeated_calls(tmp_path: Path, monkeypatch) -> None:
    from diploid_agent.models import ChatState

    monkeypatch.setattr(
        "diploid_agent.runtime.agent_runtime.build_engine",
        lambda *a, **k: FakeEngine(),
    )
    runtime = AgentRuntime(_make_config(tmp_path))
    runtime._store["chat-1"] = ChatState()
    flushed: list[tuple[str, str]] = []

    monkeypatch.setattr(
        runtime._plugins,
        "on_shutdown",
        lambda chat_id, ctx: flushed.append((chat_id, ctx.reason)),
    )
    runtime.start()
    runtime.shutdown(drain_timeout=0.1)
    runtime.shutdown(drain_timeout=0.1)
    assert flushed == [("chat-1", "shutdown")]


def test_shutdown_skips_plugin_flush_during_active_restart_drain(
    tmp_path: Path, monkeypatch
) -> None:
    from diploid_agent.models import ChatState

    monkeypatch.setattr(
        "diploid_agent.runtime.agent_runtime.build_engine",
        lambda *a, **k: FakeEngine(),
    )
    runtime = AgentRuntime(_make_config(tmp_path))
    runtime._store["chat-1"] = ChatState()
    flushed: list[tuple[str, str]] = []

    monkeypatch.setattr(
        runtime._plugins,
        "on_shutdown",
        lambda chat_id, ctx: flushed.append((chat_id, ctx.reason)),
    )
    runtime.start()
    runtime._restart_draining.set()
    runtime._state.pending_restart = {"service": "test-pilot.service"}
    runtime.shutdown(drain_timeout=0.1)
    assert flushed == []
