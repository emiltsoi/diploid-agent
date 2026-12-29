"""Tests for the declarative cron scheduler (Wave A)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from diploid_agent.config import (
    Config,
    CronCallSpec,
    CronConfig,
    CronJobSpec,
    CronScheduleSpec,
    DiploidConfig,
    HarnessConfig,
    PersonaConfig,
    PlanConfig,
    PluginConfig,
    Secrets,
    TaskConfig,
)
from diploid_agent.models import WakeEvent
from diploid_agent.plan.manager import PlanManager
from diploid_agent.plan.models import TaskStatus
from diploid_agent.runtime.cron_service import CronService
from diploid_agent.runtime.cron_state import CronStateStore
from diploid_agent.runtime.event_bus import Event, EventBus
from diploid_agent.runtime.wake_queue import WakeQueue
from diploid_agent.task.engine import TaskEngine
from diploid_agent.transport.http import create_app


def _fixture_root() -> Path:
    return Path(__file__).parent / "fixtures" / "test-pilot"


class FakeEngine:
    def prompt(self, *a, **k):
        from diploid_agent.engine import TurnResult

        return TurnResult(reply="phantom says ok", session_id="s1")

    def list_models(self):
        return ["m1"]

    def restart(self):
        pass

    def is_stale_session_error(self, exc):
        return False

    def close(self):
        pass


def _make_config(
    tmp_path: Path,
    *,
    cron_enabled: bool = True,
    persona_crons: dict | None = None,
    global_crons: dict | None = None,
    **cron_kwargs,
) -> Config:
    persona_root = tmp_path / "persona"
    persona_root.mkdir(parents=True, exist_ok=True)
    for name in ("SOUL.md", "AGENTS.md", "MEMORY.md"):
        (persona_root / name).write_text((_fixture_root() / name).read_text())
    if persona_crons is not None:
        (persona_root / "crons.yaml").write_text(yaml.safe_dump(persona_crons))
    global_file = tmp_path / "config" / "crons.yaml"
    if global_crons is not None:
        global_file.parent.mkdir(parents=True, exist_ok=True)
        global_file.write_text(yaml.safe_dump(global_crons))
    return Config(
        diploid=DiploidConfig(bin="/bin/echo", model="swe-1-7"),
        persona=PersonaConfig(name="test-pilot", profile_root=persona_root),
        harness=HarnessConfig(
            sessions_root=tmp_path / "sessions",
            session_store_path=tmp_path / "sessions.jsonl",
            plan=PlanConfig(root=tmp_path / "plans"),
            memory={"backend": "file"},  # type: ignore[arg-type]
            cron=CronConfig(
                global_file=global_file,
                **{"min_interval_seconds": 0.0, **cron_kwargs},
            ),
            plugins=[
                PluginConfig(
                    name="authorship",
                    enabled=True,
                    module="diploid_agent.plugins.authorship",
                    config={"cron_enabled": cron_enabled},
                )
            ],
        ),
        secrets=Secrets(WINDSURF_API_KEY="test-key"),
    )


def _make_service(config: Config, tmp_path: Path) -> CronService:
    plan_manager = PlanManager(tmp_path / "plans")
    bus = EventBus()
    engine = TaskEngine(
        plan_manager,
        bus,
        engine=FakeEngine(),
        config=config,
        task_config=TaskConfig(shell_timeout=5.0),
    )
    return CronService(
        config=config,
        plan_manager=plan_manager,
        task_engine=engine,
        event_bus=bus,
        sessions_root=config.harness.sessions_root,
        wake_queue=WakeQueue(tmp_path / "wake_queue.jsonl"),
    )


def _script_job(**overrides) -> dict:
    job = {
        "id": "tidy",
        "schedule": {"every_seconds": 1.0},
        "call": {"type": "script", "command": "echo hi"},
        "chat_id": "chat-1",
    }
    job.update(overrides)
    return job


# ---------------------------------------------------------------- validation


def test_schedule_requires_exactly_one_field() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        CronScheduleSpec()
    with pytest.raises(ValueError, match="exactly one"):
        CronScheduleSpec(cron="* * * * *", every_seconds=60)


def test_at_daily_format() -> None:
    assert CronScheduleSpec(at_daily="06:30").at_daily == "06:30"
    with pytest.raises(ValueError):
        CronScheduleSpec(at_daily="6:70")
    with pytest.raises(ValueError):
        CronScheduleSpec(at_daily="25:00")


def test_call_required_fields() -> None:
    with pytest.raises(ValueError, match="command"):
        CronCallSpec(type="script")
    with pytest.raises(ValueError, match="prompt"):
        CronCallSpec(type="llm")


def test_turn_delivery_accepted() -> None:
    spec = CronJobSpec(
        id="job",
        schedule={"every_seconds": 60},
        call={"type": "script", "command": "true"},
        delivery="turn",
    )
    assert spec.delivery == "turn"


def test_job_id_must_be_slug() -> None:
    with pytest.raises(ValueError):
        CronJobSpec(
            id="Bad ID!",
            schedule={"every_seconds": 60},
            call={"type": "script", "command": "true"},
        )


# ------------------------------------------------------------------ service


def test_due_script_job_materializes(tmp_path: Path) -> None:
    config = _make_config(tmp_path, persona_crons={"jobs": [_script_job()]})
    svc = _make_service(config, tmp_path)
    svc._tick()  # seeds next_due forward
    state = svc._state.get("tidy")
    assert state is not None and state.next_due_at and state.next_due_at > time.time()

    state.next_due_at = time.time() - 1
    svc._state.update(state)
    svc._tick()  # fires
    state = svc._state.get("tidy")
    assert state.running_task_id is not None
    plan = svc._plan_manager.get_plan(state.running_plan_id)
    assert plan is not None and plan.name == "__cron__"
    task = plan.tasks[-1]
    assert task.type.value == "shell" and task.command == "echo hi"


def test_min_interval_floor_drops_job(tmp_path: Path) -> None:
    config = _make_config(
        tmp_path,
        min_interval_seconds=300.0,
        persona_crons={"jobs": [_script_job(schedule={"every_seconds": 60})]},
    )
    svc = _make_service(config, tmp_path)
    assert "tidy" not in svc._jobs
    assert any("min_interval" in w for w in svc._warnings)


def test_fast_cron_expression_dropped(tmp_path: Path) -> None:
    config = _make_config(
        tmp_path,
        min_interval_seconds=300.0,
        persona_crons={"jobs": [_script_job(schedule={"cron": "* * * * *"})]},
    )
    svc = _make_service(config, tmp_path)
    assert "tidy" not in svc._jobs


def test_persona_file_gated_by_toggle(tmp_path: Path) -> None:
    config = _make_config(tmp_path, cron_enabled=False, persona_crons={"jobs": [_script_job()]})
    svc = _make_service(config, tmp_path)
    assert svc._jobs == {}
    assert any("cron_enabled" in w for w in svc._warnings)


def test_global_file_ungated(tmp_path: Path) -> None:
    config = _make_config(tmp_path, cron_enabled=False, global_crons={"jobs": [_script_job()]})
    svc = _make_service(config, tmp_path)
    assert "tidy" in svc._jobs


def test_per_persona_job_cap(tmp_path: Path) -> None:
    jobs = [_script_job(id=f"job-{i}", schedule={"every_seconds": 10 + i}) for i in range(5)]
    config = _make_config(tmp_path, max_jobs_per_persona=2, persona_crons={"jobs": jobs})
    svc = _make_service(config, tmp_path)
    assert len(svc._jobs) == 2
    assert any("cap" in w for w in svc._warnings)


def test_duplicate_id_conflict(tmp_path: Path) -> None:
    config = _make_config(
        tmp_path,
        global_crons={"jobs": [_script_job()]},
        persona_crons={"jobs": [_script_job()]},
    )
    svc = _make_service(config, tmp_path)
    assert len(svc._jobs) == 1
    assert any("conflict" in w for w in svc._warnings)


def test_parse_error_keeps_last_good(tmp_path: Path) -> None:
    config = _make_config(tmp_path, persona_crons={"jobs": [_script_job()]})
    svc = _make_service(config, tmp_path)
    assert "tidy" in svc._jobs
    crons_path = tmp_path / "persona" / "crons.yaml"
    crons_path.write_text("{{{{not yaml: [")
    # Force mtime change.
    import os

    os.utime(crons_path, (time.time() + 5, time.time() + 5))
    svc._tick()
    assert "tidy" in svc._jobs  # last-good kept
    assert any("parse error" in w for w in svc._warnings)


def test_overlap_skip_and_queue(tmp_path: Path) -> None:
    config = _make_config(
        tmp_path,
        persona_crons={
            "jobs": [
                _script_job(id="skipper", overlap="skip"),
                _script_job(id="queuer", overlap="queue"),
            ]
        },
    )
    svc = _make_service(config, tmp_path)
    svc._tick()
    for job_id in ("skipper", "queuer"):
        state = svc._state.get(job_id)
        state.next_due_at = time.time() - 1
        state.running_task_id = "task-still-running"
        state.running_plan_id = "plan-x"
        svc._state.update(state)
    # Block reconcile: make the fake task appear RUNNING.
    plan = svc._plan_manager.create_plan(name="p", chat_id="chat-1")
    from diploid_agent.plan.models import Task

    running = svc._plan_manager.add_task(plan.id, Task(name="r"))
    assert running is not None
    svc._plan_manager.start_task(plan.id, running.id)
    for job_id in ("skipper", "queuer"):
        state = svc._state.get(job_id)
        state.running_task_id = running.id
        state.running_plan_id = plan.id
        svc._state.update(state)
    svc._tick()
    assert svc._state.get("skipper").last_status == "skipped"
    assert svc._state.get("queuer").queued_due is True


def test_catchup_once_fires_once_on_boot(tmp_path: Path) -> None:
    config = _make_config(
        tmp_path,
        persona_crons={"jobs": [_script_job(catchup="once")]},
    )
    svc = _make_service(config, tmp_path)
    # Simulate downtime: persisted next_due in the past before first tick.
    state = svc._state.ensure("tidy")
    state.next_due_at = time.time() - 600
    svc._state.update(state)
    svc._tick()  # boot pass + due fire
    state = svc._state.get("tidy")
    assert state.running_task_id is not None or state.last_status == "catchup"


def test_catchup_skip_advances(tmp_path: Path) -> None:
    config = _make_config(
        tmp_path,
        persona_crons={"jobs": [_script_job(catchup="skip")]},
    )
    svc = _make_service(config, tmp_path)
    state = svc._state.ensure("tidy")
    state.next_due_at = time.time() - 600
    svc._state.update(state)
    svc._tick()
    state = svc._state.get("tidy")
    assert state.next_due_at > time.time()
    assert state.running_task_id is None


def test_consecutive_failures_auto_disable(tmp_path: Path) -> None:
    config = _make_config(
        tmp_path,
        persona_crons={"jobs": [_script_job(max_consecutive_failures=2)]},
    )
    svc = _make_service(config, tmp_path)
    state = svc._state.ensure("tidy")

    from diploid_agent.plan.models import Task

    for _ in range(2):
        plan = svc._plan_manager.create_plan(name="p", chat_id="chat-1")
        task = svc._plan_manager.add_task(plan.id, Task(name="cron:tidy"))
        svc._plan_manager.start_task(plan.id, task.id)
        svc._plan_manager.fail_task(plan.id, task.id, log="boom")
        state.running_task_id = task.id
        state.running_plan_id = plan.id
        svc._state.update(state)
        svc._event_bus.post(
            Event(
                type="task.failed",
                payload={"plan_id": plan.id, "task_id": task.id},
            )
        )
        svc._on_event(Event(type="task.failed", payload={"plan_id": plan.id, "task_id": task.id}))
        state = svc._state.get("tidy")

    assert state.disabled is True
    assert state.last_status == "disabled"
    last_file = tmp_path / "sessions" / "chat-1" / "cron" / "tidy.last"
    assert last_file.exists()
    assert json.loads(last_file.read_text())["status"] == "disabled"


def test_llm_job_composes_phantom(tmp_path: Path) -> None:
    job = _script_job(
        id="reflect",
        call={"type": "llm", "prompt": "Tidy the notes.", "model": "m-x"},
    )
    config = _make_config(tmp_path, persona_crons={"jobs": [job]})
    svc = _make_service(config, tmp_path)
    svc._tick()
    state = svc._state.get("reflect")
    state.next_due_at = time.time() - 1
    svc._state.update(state)
    svc._tick()
    plan = svc._plan_manager.get_plan(svc._state.get("reflect").running_plan_id)
    task = plan.tasks[-1]
    assert task.type.value == "acp"
    assert task.mcp_servers == []  # phantom: no mesh, no self-wake tools
    assert task.acp_model == "m-x"
    assert "# test-pilot — background job" in task.prompt
    assert "Tidy the notes." in task.prompt
    assert "SOUL" in task.prompt
    assert "Output contract" in task.prompt


def test_silent_delivery_writes_last_files(tmp_path: Path) -> None:
    config = _make_config(tmp_path, persona_crons={"jobs": [_script_job()]})
    svc = _make_service(config, tmp_path)
    svc._tick()
    state = svc._state.get("tidy")
    state.next_due_at = time.time() - 1
    svc._state.update(state)
    svc._tick()
    state = svc._state.get("tidy")
    task = svc._plan_manager.get_task(state.running_plan_id, state.running_task_id)
    # Wait for the worker to finish the (fast) echo command.
    deadline = time.time() + 5
    while time.time() < deadline:
        task = svc._plan_manager.get_task(state.running_plan_id, state.running_task_id)
        if task.status in (TaskStatus.DONE, TaskStatus.FAILED):
            break
        time.sleep(0.05)
    svc._on_event(
        Event(
            type="task.completed",
            payload={"plan_id": state.running_plan_id, "task_id": task.id},
        )
    )
    last_file = tmp_path / "sessions" / "chat-1" / "cron" / "tidy.last"
    assert last_file.exists()
    data = json.loads(last_file.read_text())
    assert data["status"] == "ok"
    assert data["delivery"] == "silent"  # digest slot filters on this field
    assert (tmp_path / "sessions" / "chat-1" / "cron" / "tidy.log").exists()


def test_get_cron_route(tmp_path: Path) -> None:
    config = _make_config(tmp_path, persona_crons={"jobs": [_script_job()]})
    from diploid_agent.runtime.agent_runtime import AgentRuntime

    runtime = AgentRuntime(config)
    with TestClient(create_app(config, runtime)) as client:
        resp = client.get("/cron")
    assert resp.status_code == 200
    body = resp.json()
    assert body["enabled"] is True
    assert [j["id"] for j in body["jobs"]] == ["tidy"]
    assert body["jobs"][0]["call_type"] == "script"


def test_state_store_roundtrip(tmp_path: Path) -> None:
    store = CronStateStore(tmp_path / "cron_state.jsonl")
    state = store.ensure("job-a", source_file="x")
    state.next_due_at = 123.0
    store.update(state)
    store2 = CronStateStore(tmp_path / "cron_state.jsonl")
    assert store2.get("job-a").next_due_at == 123.0


# ------------------------------------------------------------- review fixes


def test_finalize_is_idempotent(tmp_path: Path) -> None:
    """A racing event-bus + reconcile finalize must not double-count."""
    config = _make_config(tmp_path, persona_crons={"jobs": [_script_job()]})
    svc = _make_service(config, tmp_path)
    plan = svc._plan_manager.create_plan(name="p", chat_id="chat-1")
    from diploid_agent.plan.models import Task

    task = svc._plan_manager.add_task(plan.id, Task(name="cron:tidy"))
    svc._plan_manager.start_task(plan.id, task.id)
    svc._plan_manager.fail_task(plan.id, task.id, log="boom")
    state = svc._state.ensure("tidy")
    state.running_task_id = task.id
    state.running_plan_id = plan.id
    svc._state.update(state)
    task = svc._plan_manager.get_task(plan.id, task.id)
    svc._finalize(state, task)
    assert svc._state.get("tidy").consecutive_failures == 1
    # Second finalize of the same task (the caller's stale state still shows
    # it running) must return early instead of counting the failure twice.
    svc._finalize(state, task)
    assert svc._state.get("tidy").consecutive_failures == 1


def test_start_failure_marks_task_failed(tmp_path: Path, monkeypatch) -> None:
    """A failed start must not leave an orphaned READY task in the plan."""
    config = _make_config(tmp_path, persona_crons={"jobs": [_script_job()]})
    svc = _make_service(config, tmp_path)
    svc._tick()
    state = svc._state.get("tidy")
    state.next_due_at = time.time() - 1
    svc._state.update(state)

    def _boom(plan_id: str, task_id: str):
        raise ValueError("nope")

    monkeypatch.setattr(svc._task_engine, "start_task", _boom)
    svc._tick()
    state = svc._state.get("tidy")
    assert state.last_status == "failed"
    assert state.running_task_id is None
    task = svc._plan_manager.get_task(svc._cron_plans["chat-1"], state.last_task_id)
    assert task.status == TaskStatus.FAILED


def test_cron_gap_samples_hidden_dense_gap() -> None:
    """The first upcoming gap is ~50min; a 10-min gap hides one fire later."""
    lt = time.localtime()
    base = time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, 10, 0, 0, 0, 0, -1))
    # Midday hours keep the sampled gaps DST-immune.
    assert CronService._cron_gap("5,55 12,13 * * *", base) == 600


def test_dense_later_cron_dropped(tmp_path: Path) -> None:
    config = _make_config(
        tmp_path,
        min_interval_seconds=1200.0,
        persona_crons={"jobs": [_script_job(schedule={"cron": "5,55 12,13 * * *"})]},
    )
    svc = _make_service(config, tmp_path)
    assert "tidy" not in svc._jobs
    assert any("min_interval" in w for w in svc._warnings)


def test_sparse_cron_survives_sampling(tmp_path: Path) -> None:
    config = _make_config(
        tmp_path,
        min_interval_seconds=1200.0,
        persona_crons={"jobs": [_script_job(schedule={"cron": "30 3 * * *"})]},
    )
    svc = _make_service(config, tmp_path)
    assert "tidy" in svc._jobs


def test_at_daily_lands_on_wall_clock(tmp_path: Path) -> None:
    config = _make_config(
        tmp_path,
        persona_crons={"jobs": [_script_job(schedule={"at_daily": "10:30"})]},
    )
    svc = _make_service(config, tmp_path)
    spec = svc._jobs["tidy"].spec
    base = time.time()
    nxt = svc._next_due(spec, base)
    lt = time.localtime(nxt)
    assert (lt.tm_hour, lt.tm_min) == (10, 30)
    assert base < nxt <= base + 90000  # a 25h DST day still lands "tomorrow"


def test_missing_chat_id_drops_job(tmp_path: Path) -> None:
    job = _script_job()
    job["chat_id"] = None
    config = _make_config(tmp_path, persona_crons={"jobs": [job]})
    config.harness.mesh.fallback_chat_id = ""  # no fallback configured
    svc = _make_service(config, tmp_path)
    assert "tidy" not in svc._jobs
    assert any("chat_id" in w for w in svc._warnings)


def test_reads_do_not_rewrite_state_file(tmp_path: Path) -> None:
    store = CronStateStore(tmp_path / "cron_state.jsonl")
    store.ensure("job-a")
    saved: list[int] = []
    orig_save = store._save

    def _spy() -> None:
        saved.append(1)
        orig_save()

    store._save = _spy  # type: ignore[method-assign]
    store.get("job-a")
    store.all()
    store.ensure("job-a")  # existing — pure read
    assert not saved
    store.ensure("job-b")  # new — writes once
    assert len(saved) == 1


def test_catchup_task_description_tagged(tmp_path: Path) -> None:
    config = _make_config(
        tmp_path,
        persona_crons={"jobs": [_script_job(catchup="once")]},
    )
    svc = _make_service(config, tmp_path)
    state = svc._state.ensure("tidy")
    state.next_due_at = time.time() - 600
    svc._state.update(state)
    svc._tick()
    state = svc._state.get("tidy")
    assert state.last_task_id is not None
    task = svc._plan_manager.get_task(state.running_plan_id or "", state.last_task_id)
    assert task is not None and "catchup" in task.description


# ------------------------------------------------------------------ Wave B


def _run_to_done(svc: CronService, job_id: str = "tidy"):
    """Force-fire a job and route its task completion through the cron handler."""
    svc._tick()
    state = svc._state.get(job_id)
    state.next_due_at = time.time() - 1
    svc._state.update(state)
    svc._tick()
    state = svc._state.get(job_id)
    assert state.running_task_id is not None
    deadline = time.time() + 5
    task = None
    while time.time() < deadline:
        task = svc._plan_manager.get_task(state.running_plan_id, state.running_task_id)
        if task.status in (TaskStatus.DONE, TaskStatus.FAILED):
            break
        time.sleep(0.05)
    assert task is not None and task.status == TaskStatus.DONE
    svc._on_event(
        Event(
            type="task.completed",
            payload={"plan_id": state.running_plan_id, "task_id": task.id},
        )
    )
    return task


def _last_file(tmp_path: Path, job_id: str = "tidy") -> dict:
    return json.loads((tmp_path / "sessions" / "chat-1" / "cron" / f"{job_id}.last").read_text())


def test_turn_delivery_enqueues_wake(tmp_path: Path) -> None:
    config = _make_config(tmp_path, persona_crons={"jobs": [_script_job(delivery="turn")]})
    svc = _make_service(config, tmp_path)
    _run_to_done(svc)
    events = [e for e in svc._wake_queue.pending(chat_id="chat-1") if e.reason == "cron:tidy"]
    assert len(events) == 1
    ev = events[0]
    assert ev.silent is False
    assert ev.payload["notify"] is True
    assert "[cron: tidy finished — ok]" in ev.payload["user_message"]
    data = _last_file(tmp_path)
    assert data["delivery_result"] == "turn"
    # Billing lands at delivery, not enqueue — an armed wake counts toward
    # the daily-cap gate but has not spent the day's budget yet.
    assert svc._state.get("tidy").turn_count == 0
    svc.record_turn_delivery("tidy")
    assert svc._state.get("tidy").turn_count == 1


def test_turn_delivery_pending_cap_degrades(tmp_path: Path) -> None:
    config = _make_config(tmp_path, persona_crons={"jobs": [_script_job(delivery="turn")]})
    svc = _make_service(config, tmp_path)
    max_pending = config.harness.timer.self_wake_max_pending
    for _ in range(max_pending):
        svc._wake_queue.enqueue(
            WakeEvent(
                id="",
                chat_id="chat-1",
                reason="self_wake",
                priority=1,
                scheduled_at=time.time(),
                payload={},
                created_at=time.time() - 3600,
                ready=True,
            )
        )
    _run_to_done(svc)
    events = [e for e in svc._wake_queue.pending(chat_id="chat-1") if e.reason == "cron:tidy"]
    assert not events
    assert _last_file(tmp_path)["delivery_result"].startswith("turn_suppressed")


def test_turn_delivery_min_interval_defers(tmp_path: Path) -> None:
    config = _make_config(tmp_path, persona_crons={"jobs": [_script_job(delivery="turn")]})
    svc = _make_service(config, tmp_path)
    svc._wake_queue.enqueue(
        WakeEvent(
            id="",
            chat_id="chat-1",
            reason="self_wake",
            priority=1,
            scheduled_at=time.time(),
            payload={},
            created_at=time.time(),
            ready=True,
        )
    )
    _run_to_done(svc)
    events = [e for e in svc._wake_queue.pending(chat_id="chat-1") if e.reason == "cron:tidy"]
    assert len(events) == 1
    min_interval = config.harness.timer.self_wake_min_interval_seconds
    assert events[0].scheduled_at > time.time() + min_interval - 30
    assert _last_file(tmp_path)["delivery_result"].startswith("turn_deferred")


def test_turn_delivery_defers_past_pending_fire(tmp_path: Path) -> None:
    """A deferred/imminent pool fire pushes the next delivery past *it* —
    spacing fires, not arms."""
    config = _make_config(tmp_path, persona_crons={"jobs": [_script_job(delivery="turn")]})
    svc = _make_service(config, tmp_path)
    other = svc._wake_queue.enqueue(
        WakeEvent(
            id="",
            chat_id="chat-1",
            reason="self_wake",
            priority=1,
            scheduled_at=time.time() + 120,
            payload={},
            created_at=time.time() - 3600,
            ready=True,
        )
    )
    _run_to_done(svc)
    events = [e for e in svc._wake_queue.pending(chat_id="chat-1") if e.reason == "cron:tidy"]
    assert len(events) == 1
    min_interval = config.harness.timer.self_wake_min_interval_seconds
    assert events[0].scheduled_at >= other.scheduled_at + min_interval - 5
    assert _last_file(tmp_path)["delivery_result"].startswith("turn_deferred")


def test_turn_delivery_far_future_arm_does_not_defer(tmp_path: Path) -> None:
    """An arm outside the collision window doesn't push a ready result out."""
    config = _make_config(tmp_path, persona_crons={"jobs": [_script_job(delivery="turn")]})
    svc = _make_service(config, tmp_path)
    svc._wake_queue.enqueue(
        WakeEvent(
            id="",
            chat_id="chat-1",
            reason="self_wake",
            priority=1,
            scheduled_at=time.time() + 7200,
            payload={},
            created_at=time.time() - 3600,
            ready=True,
        )
    )
    _run_to_done(svc)
    events = [e for e in svc._wake_queue.pending(chat_id="chat-1") if e.reason == "cron:tidy"]
    assert len(events) == 1
    assert events[0].scheduled_at <= time.time() + 5
    assert _last_file(tmp_path)["delivery_result"] == "turn"


def test_turn_delivery_daily_cap(tmp_path: Path) -> None:
    config = _make_config(
        tmp_path,
        persona_crons={"jobs": [_script_job(delivery="turn")]},
        turn_delivery_max_per_day=1,
    )
    svc = _make_service(config, tmp_path)
    _run_to_done(svc)
    _run_to_done(svc)
    events = [e for e in svc._wake_queue.pending(chat_id="chat-1") if e.reason == "cron:tidy"]
    assert len(events) == 1
    assert _last_file(tmp_path)["delivery_result"] == "turn_suppressed: daily cap reached"


def test_turn_delivery_bills_at_delivery_not_enqueue(tmp_path: Path) -> None:
    """Deferred/dropped wakes must not spend the daily turn budget."""
    config = _make_config(
        tmp_path,
        persona_crons={"jobs": [_script_job(delivery="turn")]},
        turn_delivery_max_per_day=1,
    )
    svc = _make_service(config, tmp_path)
    _run_to_done(svc)
    # The wake is armed and counts toward the gate, but no turn ran yet.
    assert svc._state.get("tidy").turn_count == 0
    svc._wake_queue.cancel(chat_id="chat-1", reason="cron:tidy")
    # The dropped wake spent nothing, so the next delivery may proceed.
    _run_to_done(svc)
    events = [e for e in svc._wake_queue.pending(chat_id="chat-1") if e.reason == "cron:tidy"]
    assert len(events) == 1
    assert _last_file(tmp_path)["delivery_result"] == "turn"
    svc.record_turn_delivery("tidy")
    assert svc._state.get("tidy").turn_count == 1
    svc.record_turn_delivery("tidy")
    assert svc._state.get("tidy").turn_count == 2
    svc.record_turn_delivery("ghost-job")  # unknown job: no-op, no crash
    assert svc._state.get("ghost-job") is None


def test_turn_delivery_armed_wake_counts_toward_daily_cap(tmp_path: Path) -> None:
    """An armed cron wake holds a cap slot so a burst cannot overshoot it."""
    config = _make_config(
        tmp_path,
        persona_crons={
            "jobs": [
                _script_job(id="tidy", delivery="turn"),
                _script_job(id="sweep", delivery="turn"),
            ]
        },
        turn_delivery_max_per_day=1,
    )
    svc = _make_service(config, tmp_path)
    _run_to_done(svc, "tidy")
    _run_to_done(svc, "sweep")
    events = [e for e in svc._wake_queue.pending(chat_id="chat-1") if e.reason == "cron:tidy"]
    assert len(events) == 1
    assert not [e for e in svc._wake_queue.pending(chat_id="chat-1") if e.reason == "cron:sweep"]
    assert _last_file(tmp_path, "sweep")["delivery_result"] == (
        "turn_suppressed: daily cap reached"
    )


def test_run_now_fires_and_keeps_schedule(tmp_path: Path) -> None:
    config = _make_config(
        tmp_path,
        persona_crons={"jobs": [_script_job(schedule={"every_seconds": 3600})]},
    )
    svc = _make_service(config, tmp_path)
    svc._tick()
    due_before = svc._state.get("tidy").next_due_at
    out = svc.run_now("tidy")
    assert out["status"] == "started"
    state = svc._state.get("tidy")
    assert state.running_task_id is not None
    assert state.next_due_at == due_before  # schedule not consumed
    with pytest.raises(RuntimeError, match="already running"):
        svc.run_now("tidy")
    with pytest.raises(KeyError):
        svc.run_now("ghost")


def test_manual_run_success_reenables(tmp_path: Path) -> None:
    config = _make_config(tmp_path, persona_crons={"jobs": [_script_job()]})
    svc = _make_service(config, tmp_path)
    state = svc._state.ensure("tidy")
    state.disabled = True
    state.consecutive_failures = 3
    svc._state.update(state)
    svc._tick()
    assert svc._state.get("tidy").running_task_id is None  # disabled: no fire
    assert svc.run_now("tidy")["status"] == "started"
    state = svc._state.get("tidy")
    deadline = time.time() + 5
    while time.time() < deadline:
        task = svc._plan_manager.get_task(state.running_plan_id, state.running_task_id)
        if task.status in (TaskStatus.DONE, TaskStatus.FAILED):
            break
        time.sleep(0.05)
    svc._on_event(
        Event(
            type="task.completed",
            payload={"plan_id": state.running_plan_id, "task_id": state.running_task_id},
        )
    )
    state = svc._state.get("tidy")
    assert state.disabled is False
    assert state.consecutive_failures == 0


def test_run_now_route(tmp_path: Path) -> None:
    job = _script_job(call={"type": "script", "command": "sleep 2"})
    config = _make_config(tmp_path, persona_crons={"jobs": [job]})
    from diploid_agent.runtime.agent_runtime import AgentRuntime

    runtime = AgentRuntime(config)
    with TestClient(create_app(config, runtime)) as client:
        assert client.post("/cron/ghost/run").status_code == 404
        resp = client.post("/cron/tidy/run")
        assert resp.status_code == 200
        body = resp.json()
        assert body["job_id"] == "tidy" and body["status"] == "started"
        # The in-flight run is a conflict.
        assert client.post("/cron/tidy/run").status_code == 409


def test_hot_edit_schedule_reseeds_on_finalize(tmp_path: Path) -> None:
    crons = tmp_path / "persona" / "crons.yaml"
    job = _script_job(
        schedule={"every_seconds": 60},
        call={"type": "script", "command": "sleep 2"},
    )
    config = _make_config(tmp_path, persona_crons={"jobs": [job]})
    svc = _make_service(config, tmp_path)
    svc._tick()
    state = svc._state.get("tidy")
    state.next_due_at = time.time() - 1
    svc._state.update(state)
    svc._tick()
    state = svc._state.get("tidy")
    assert state.running_task_id is not None
    # Hot-edit the schedule while the run is in flight.
    crons.write_text(yaml.safe_dump({"jobs": [_script_job(schedule={"every_seconds": 3600})]}))
    svc._tick()  # reload: drift seen, in-flight slot kept
    state = svc._state.get("tidy")
    assert state.running_task_id is not None
    # Finish and finalize — the new schedule owns the next fire.
    deadline = time.time() + 5
    task = None
    while time.time() < deadline:
        task = svc._plan_manager.get_task(state.running_plan_id, state.running_task_id)
        if task.status in (TaskStatus.DONE, TaskStatus.FAILED):
            break
        time.sleep(0.05)
    svc._on_event(
        Event(
            type="task.completed",
            payload={"plan_id": state.running_plan_id, "task_id": task.id},
        )
    )
    state = svc._state.get("tidy")
    assert state.next_due_at > time.time() + 3000


def test_hot_edit_idle_job_reseeds_next_due(tmp_path: Path) -> None:
    crons = tmp_path / "persona" / "crons.yaml"
    config = _make_config(
        tmp_path,
        persona_crons={"jobs": [_script_job(schedule={"every_seconds": 3600})]},
    )
    svc = _make_service(config, tmp_path)
    svc._tick()
    before = svc._state.get("tidy").next_due_at
    assert before > time.time() + 3000
    crons.write_text(yaml.safe_dump({"jobs": [_script_job(schedule={"every_seconds": 60})]}))
    svc._tick()
    after = svc._state.get("tidy").next_due_at
    assert after < before
    assert after <= time.time() + 60


def test_removed_job_midrun_still_delivers(tmp_path: Path) -> None:
    crons = tmp_path / "persona" / "crons.yaml"
    job = _script_job(delivery="digest", call={"type": "script", "command": "sleep 2"})
    config = _make_config(tmp_path, persona_crons={"jobs": [job]})
    svc = _make_service(config, tmp_path)
    svc._tick()
    state = svc._state.get("tidy")
    state.next_due_at = time.time() - 1
    svc._state.update(state)
    svc._tick()
    state = svc._state.get("tidy")
    plan_id, task_id = state.running_plan_id, state.running_task_id
    # Delete the job from the file while the run is in flight.
    crons.write_text(yaml.safe_dump({"jobs": []}))
    svc._tick()
    assert "tidy" not in svc._jobs
    assert svc._state.get("tidy") is not None  # kept while running
    deadline = time.time() + 5
    task = None
    while time.time() < deadline:
        task = svc._plan_manager.get_task(plan_id, task_id)
        if task.status in (TaskStatus.DONE, TaskStatus.FAILED):
            break
        time.sleep(0.05)
    svc._on_event(Event(type="task.completed", payload={"plan_id": plan_id, "task_id": task.id}))
    # Result files still land under the firing spec; the row is then dropped.
    assert _last_file(tmp_path)["job_id"] == "tidy"
    assert svc._state.get("tidy") is None


# ------------------------------------------------------------------ Wave C
# File + body triggers: event-driven jobs on the same registry.


def _file_job(path: str, **overrides) -> dict:
    job = {
        "id": "watcher",
        "trigger": {"type": "file", "path": path},
        "call": {"type": "script", "command": "echo hi"},
        "chat_id": "chat-1",
    }
    job.update(overrides)
    return job


def _body_job(field: str = "energy", op: str = ">", value=25, **overrides) -> dict:
    job = {
        "id": "bodyguard",
        "trigger": {"type": "body", "field": field, "op": op, "value": value},
        "call": {"type": "script", "command": "echo hi"},
        "chat_id": "chat-1",
    }
    job.update(overrides)
    return job


def _touch(path: Path, delta: float = 5.0) -> None:
    """Move a file's mtime forward so the watcher sees a change."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"touched {time.time()}")
    import os

    t = time.time() + delta
    os.utime(path, (t, t))


def _finish_running(svc: CronService, job_id: str) -> None:
    state = svc._state.get(job_id)
    assert state is not None
    if state.running_task_id is None:
        # A fast task (e.g. `echo hi`) can complete and be finalized by the
        # engine's own event thread before this helper observes it.
        assert state.last_task_id is not None and state.last_finished_at is not None
        return
    deadline = time.time() + 5
    task = None
    while time.time() < deadline:
        task = svc._plan_manager.get_task(state.running_plan_id, state.running_task_id)
        if task.status in (TaskStatus.DONE, TaskStatus.FAILED):
            break
        time.sleep(0.05)
    assert task is not None and task.status == TaskStatus.DONE
    svc._on_event(
        Event(
            type="task.completed",
            payload={"plan_id": state.running_plan_id, "task_id": task.id},
        )
    )


# --------------------------------------------------------- trigger validation


def test_job_requires_exactly_one_driver() -> None:
    with pytest.raises(ValueError, match="exactly one of schedule / trigger"):
        CronJobSpec(id="j", call={"type": "script", "command": "true"})
    with pytest.raises(ValueError, match="exactly one of schedule / trigger"):
        CronJobSpec(
            id="j",
            schedule={"every_seconds": 60},
            trigger={"type": "body", "field": "x", "op": ">", "value": 1},
            call={"type": "script", "command": "true"},
        )
    assert (
        CronJobSpec(
            id="j",
            trigger={"type": "file", "path": "watch.txt"},
            call={"type": "script", "command": "true"},
        ).trigger.type
        == "file"
    )


def test_file_trigger_field_validation() -> None:
    from diploid_agent.config import CronTriggerSpec

    with pytest.raises(ValueError, match="requires path"):
        CronTriggerSpec(type="file")
    with pytest.raises(ValueError, match="only path"):
        CronTriggerSpec(type="file", path="x", field="y")
    assert CronTriggerSpec(type="file", path="w.txt", cooldown_seconds=10).path == "w.txt"


def test_body_trigger_field_validation() -> None:
    from diploid_agent.config import CronTriggerSpec

    with pytest.raises(ValueError, match="requires field"):
        CronTriggerSpec(type="body", op=">", value=1)
    with pytest.raises(ValueError, match="requires op and value"):
        CronTriggerSpec(type="body", field="e")
    with pytest.raises(ValueError, match="only field/op/value"):
        CronTriggerSpec(type="body", field="e", op=">", value=1, path="p")
    # A falsy configured value is still a value.
    spec = CronTriggerSpec(type="body", field="e", op="==", value=0)
    assert spec.value == 0


def test_trigger_cooldown_bounds() -> None:
    from diploid_agent.config import CronTriggerSpec

    with pytest.raises(ValueError):
        CronTriggerSpec(type="file", path="w", cooldown_seconds=0)
    with pytest.raises(ValueError):
        CronTriggerSpec(type="file", path="w", cooldown_seconds=90000)


def test_trigger_cooldown_below_floor_drops(tmp_path: Path) -> None:
    config = _make_config(
        tmp_path,
        min_interval_seconds=300.0,
        persona_crons={
            "jobs": [
                _file_job("w.txt", trigger={"type": "file", "path": "w.txt", "cooldown_seconds": 5})
            ]
        },
    )
    svc = _make_service(config, tmp_path)
    assert "watcher" not in svc._jobs
    assert any("min_interval" in w for w in svc._warnings)


# ------------------------------------------------------------- file trigger


def test_file_trigger_first_sight_observes(tmp_path: Path) -> None:
    _touch(tmp_path / "persona" / "watch.txt")
    config = _make_config(tmp_path, persona_crons={"jobs": [_file_job("watch.txt")]})
    svc = _make_service(config, tmp_path)
    svc._tick()
    state = svc._state.get("watcher")
    assert state.running_task_id is None  # pre-existing file is not a change
    assert state.trigger_seen_mtime is not None


def test_file_trigger_change_fires(tmp_path: Path) -> None:
    watch = tmp_path / "persona" / "watch.txt"
    _touch(watch)
    config = _make_config(tmp_path, persona_crons={"jobs": [_file_job("watch.txt")]})
    svc = _make_service(config, tmp_path)
    svc._tick()  # observe
    _touch(watch)
    svc._tick()  # fire
    state = svc._state.get("watcher")
    assert state.running_task_id is not None
    assert state.trigger_fired_at is not None
    task = svc._plan_manager.get_task(state.running_plan_id, state.running_task_id)
    assert "file changed" in task.description


def test_file_trigger_cooldown_coalesces(tmp_path: Path) -> None:
    watch = tmp_path / "persona" / "watch.txt"
    _touch(watch)
    job = _file_job("watch.txt")
    job["trigger"]["cooldown_seconds"] = 600
    config = _make_config(tmp_path, persona_crons={"jobs": [job]})
    svc = _make_service(config, tmp_path)
    svc._tick()
    _touch(watch)
    svc._tick()  # fire #1
    _finish_running(svc, "watcher")
    # A burst of changes inside the cooldown window collapses to one owed
    # edge: observed mtime is not consumed until the fire.
    _touch(watch, delta=10)
    svc._tick()
    _touch(watch, delta=20)
    svc._tick()
    state = svc._state.get("watcher")
    assert state.running_task_id is None
    # After the window elapses the pending edge fires once.
    state.trigger_fired_at = time.time() - 700
    svc._state.update(state)
    svc._tick()
    state = svc._state.get("watcher")
    assert state.running_task_id is not None
    assert state.trigger_seen_mtime == watch.stat().st_mtime


def test_file_trigger_path_confinement(tmp_path: Path) -> None:
    jobs = [
        _file_job("../../escape.txt", id="esc-rel"),
        _file_job("/etc/hostname", id="esc-abs"),
        _file_job("session:../../escape.txt", id="esc-sess"),
    ]
    config = _make_config(tmp_path, persona_crons={"jobs": jobs})
    svc = _make_service(config, tmp_path)
    assert svc._jobs == {}
    assert sum("escapes" in w for w in svc._warnings) == 3


def test_file_trigger_session_prefix(tmp_path: Path) -> None:
    config = _make_config(tmp_path, persona_crons={"jobs": [_file_job("session:watch.txt")]})
    svc = _make_service(config, tmp_path)
    svc._tick()
    _touch(tmp_path / "sessions" / "chat-1" / "watch.txt")
    svc._tick()  # first sight — adopt
    _touch(tmp_path / "sessions" / "chat-1" / "watch.txt", delta=10)
    svc._tick()  # change — fire
    assert svc._state.get("watcher").running_task_id is not None


def test_file_trigger_persona_cannot_reach_home(tmp_path: Path) -> None:
    job = _file_job(str(Path.home() / "diploid-trigger-probe"))
    config = _make_config(tmp_path, persona_crons={"jobs": [job]})
    svc = _make_service(config, tmp_path)
    assert svc._jobs == {}
    assert any("escapes" in w for w in svc._warnings)


def test_file_trigger_global_may_reach_home(tmp_path: Path, monkeypatch) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    _touch(home / "watched.txt")
    config = _make_config(tmp_path, global_crons={"jobs": [_file_job(str(home / "watched.txt"))]})
    svc = _make_service(config, tmp_path)
    assert "watcher" in svc._jobs
    svc._tick()
    _touch(home / "watched.txt", delta=10)
    svc._tick()
    assert svc._state.get("watcher").running_task_id is not None


def test_file_trigger_allowed_roots_open_shared_space(tmp_path: Path) -> None:
    """Operator allowlist opens a shared root (e.g. a common-room mount) to
    persona jobs; paths outside every root stay refused."""
    common = tmp_path / "common-room"
    _touch(common / "knock-peer.txt")
    job = _file_job(str(common / "knock-peer.txt"))
    outsider = _file_job(str(tmp_path / "elsewhere.txt"), id="outsider")
    config = _make_config(tmp_path, persona_crons={"jobs": [job, outsider]})
    config.harness.cron.trigger_allowed_roots = [common]
    svc = _make_service(config, tmp_path)
    assert "watcher" in svc._jobs
    assert "outsider" not in svc._jobs
    assert any("escapes" in w for w in svc._warnings)
    svc._tick()
    _touch(common / "knock-peer.txt", delta=10)
    svc._tick()
    # Durable proof of a fire — a fast task may finalize before we read.
    assert svc._state.get("watcher").last_task_id is not None


def test_file_trigger_missing_and_recreate(tmp_path: Path) -> None:
    watch = tmp_path / "persona" / "watch.txt"
    config = _make_config(tmp_path, persona_crons={"jobs": [_file_job("watch.txt")]})
    svc = _make_service(config, tmp_path)
    svc._tick()
    state = svc._state.get("watcher")
    assert state.trigger_seen_mtime == 0.0  # absent recorded so creation fires
    _touch(watch)
    svc._tick()  # file created after being observed absent — fires
    assert svc._state.get("watcher").last_task_id is not None
    _finish_running(svc, "watcher")
    # Deletion is not an edge; recreation after deletion is a change.
    watch.unlink()
    svc._tick()
    _touch(watch, delta=20)
    svc._tick()
    assert svc._state.get("watcher").last_task_id is not None


# ------------------------------------------------------------- body trigger


def _body_file(tmp_path: Path) -> Path:
    path = tmp_path / "sessions" / "chat-1" / "chat_body_state.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def test_body_trigger_edge_fires(tmp_path: Path) -> None:
    config = _make_config(tmp_path, persona_crons={"jobs": [_body_job()]})
    svc = _make_service(config, tmp_path)
    svc._tick()  # no body file — condition false
    assert svc._state.get("bodyguard").running_task_id is None
    _body_file(tmp_path).write_text(json.dumps({"energy": 30}))
    svc._tick()  # false→true edge
    state = svc._state.get("bodyguard")
    assert state.running_task_id is not None
    assert state.trigger_held is True
    task = svc._plan_manager.get_task(state.running_plan_id, state.running_task_id)
    assert "body energy" in task.description


def test_body_trigger_held_true_no_refire(tmp_path: Path) -> None:
    config = _make_config(tmp_path, persona_crons={"jobs": [_body_job()]})
    svc = _make_service(config, tmp_path)
    _body_file(tmp_path).write_text(json.dumps({"energy": 30}))
    svc._tick()
    _finish_running(svc, "bodyguard")
    svc._tick()
    svc._tick()
    assert svc._state.get("bodyguard").running_task_id is None


def test_body_trigger_rearm_on_clear(tmp_path: Path) -> None:
    body = _body_file(tmp_path)
    body.write_text(json.dumps({"energy": 30}))
    config = _make_config(tmp_path, persona_crons={"jobs": [_body_job()]})
    svc = _make_service(config, tmp_path)
    svc._tick()
    _finish_running(svc, "bodyguard")
    body.write_text(json.dumps({"energy": 10}))  # clear → re-arm
    svc._tick()
    assert svc._state.get("bodyguard").trigger_held is False
    body.write_text(json.dumps({"energy": 30}))  # new edge → fire
    svc._tick()
    assert svc._state.get("bodyguard").running_task_id is not None


def test_body_trigger_unwraps_richer_field(tmp_path: Path) -> None:
    """Richer body-state fields are {"value": ..., "set_at": ...} records —
    the trigger compares on .value so `fatigue > 0.7` keeps the edge
    vocabulary (negotiated richer-body-state design)."""
    body = _body_file(tmp_path)
    body.write_text(json.dumps({"fatigue": {"value": 0.9, "set_at": time.time(), "derived": True}}))
    job = _body_job(field="fatigue", op=">", value=0.7)
    config = _make_config(tmp_path, persona_crons={"jobs": [job]})
    svc = _make_service(config, tmp_path)
    svc._tick()
    assert svc._state.get("bodyguard").running_task_id is not None


def test_body_trigger_persona_scope_fallback(tmp_path: Path) -> None:
    """Persona-scope fields (energy, mood_tint, persona attention fallback)
    live in persona_body_state.json beside the chat dirs — one body, one
    record. A field missing from the chat file resolves there."""
    persona = tmp_path / "sessions" / "persona_body_state.json"
    persona.parent.mkdir(parents=True, exist_ok=True)
    persona.write_text(json.dumps({"energy": {"value": 0.2, "set_at": time.time()}}))
    job = _body_job(field="energy", op="<", value=0.3)
    config = _make_config(tmp_path, persona_crons={"jobs": [job]})
    svc = _make_service(config, tmp_path)
    svc._tick()
    assert svc._state.get("bodyguard").running_task_id is not None


def test_body_trigger_chat_field_beats_persona(tmp_path: Path) -> None:
    """Scope precedence: a chat-level field wins over the persona record."""
    persona = tmp_path / "sessions" / "persona_body_state.json"
    persona.parent.mkdir(parents=True, exist_ok=True)
    persona.write_text(json.dumps({"attention": {"value": "background", "set_at": 1.0}}))
    _body_file(tmp_path).write_text(json.dumps({"attention": {"value": "focused", "set_at": 1.0}}))
    job = _body_job(field="attention", op="==", value="focused")
    config = _make_config(tmp_path, persona_crons={"jobs": [job]})
    svc = _make_service(config, tmp_path)
    svc._tick()
    assert svc._state.get("bodyguard").running_task_id is not None


def test_body_trigger_operators(tmp_path: Path) -> None:
    assert CronService._compare(30, ">", 25) is True
    assert CronService._compare(25, ">", 25) is False
    assert CronService._compare(25, ">=", 25) is True
    assert CronService._compare(3, "<", 25) is True
    assert CronService._compare(30, "<=", 25) is False
    assert CronService._compare("awake", "==", "awake") is True
    assert CronService._compare("asleep", "!=", "awake") is True
    assert CronService._compare(True, "==", True) is True
    # Missing field / incompatible types never fire and never raise.
    assert CronService._compare(None, ">", 25) is False
    assert CronService._compare("hi", ">", 25) is False


def test_body_trigger_malformed_state_safe(tmp_path: Path) -> None:
    body = _body_file(tmp_path)
    body.write_text("{{{{not json")
    config = _make_config(tmp_path, persona_crons={"jobs": [_body_job()]})
    svc = _make_service(config, tmp_path)
    svc._tick()  # must not raise
    assert svc._state.get("bodyguard").running_task_id is None
    body.write_text(json.dumps({"other": 1}))  # field missing
    svc._tick()
    assert svc._state.get("bodyguard").running_task_id is None


def test_body_trigger_cooldown_defers_edge(tmp_path: Path) -> None:
    body = _body_file(tmp_path)
    body.write_text(json.dumps({"energy": 30}))
    job = _body_job()
    job["trigger"]["cooldown_seconds"] = 600
    config = _make_config(tmp_path, persona_crons={"jobs": [job]})
    svc = _make_service(config, tmp_path)
    svc._tick()  # edge fires (no prior fire)
    _finish_running(svc, "bodyguard")
    body.write_text(json.dumps({"energy": 10}))
    svc._tick()  # re-arm
    body.write_text(json.dumps({"energy": 40}))
    svc._tick()  # new edge inside cooldown → pending, held not consumed
    state = svc._state.get("bodyguard")
    assert state.running_task_id is None
    assert state.trigger_held is False
    state.trigger_fired_at = time.time() - 700
    svc._state.update(state)
    svc._tick()  # window elapsed, condition still true → fire
    assert svc._state.get("bodyguard").running_task_id is not None


# ------------------------------------------------- overlap / edits / manual


def test_file_trigger_overlap_skip_and_queue(tmp_path: Path) -> None:
    watch = tmp_path / "persona" / "watch.txt"
    _touch(watch)
    jobs = [
        _file_job("watch.txt", id="skipper", overlap="skip"),
        _file_job("watch.txt", id="queuer", overlap="queue"),
    ]
    config = _make_config(tmp_path, persona_crons={"jobs": jobs})
    svc = _make_service(config, tmp_path)
    svc._tick()  # observe
    from diploid_agent.plan.models import Task

    plan = svc._plan_manager.create_plan(name="p", chat_id="chat-1")
    running = svc._plan_manager.add_task(plan.id, Task(name="r"))
    svc._plan_manager.start_task(plan.id, running.id)
    for job_id in ("skipper", "queuer"):
        state = svc._state.get(job_id)
        state.running_task_id = running.id
        state.running_plan_id = plan.id
        svc._state.update(state)
    _touch(watch, delta=10)
    svc._tick()
    assert svc._state.get("skipper").last_status == "skipped"
    assert svc._state.get("queuer").queued_due is True
    assert svc._state.get("skipper").trigger_seen_mtime == watch.stat().st_mtime


def test_trigger_state_survives_restart(tmp_path: Path) -> None:
    watch = tmp_path / "persona" / "watch.txt"
    _touch(watch)
    config = _make_config(tmp_path, persona_crons={"jobs": [_file_job("watch.txt")]})
    svc = _make_service(config, tmp_path)
    svc._tick()
    _touch(watch)
    svc._tick()
    fired_at = svc._state.get("watcher").trigger_fired_at
    assert fired_at is not None
    # A fresh store over the same file sees the trigger bookkeeping.
    store2 = CronStateStore(tmp_path / "cron_state.jsonl")
    state2 = store2.get("watcher")
    assert state2.trigger_seen_mtime == watch.stat().st_mtime
    assert state2.trigger_fired_at == fired_at


def test_hot_edit_trigger_resets_state(tmp_path: Path) -> None:
    watch = tmp_path / "persona" / "watch.txt"
    _touch(watch)
    crons = tmp_path / "persona" / "crons.yaml"
    config = _make_config(tmp_path, persona_crons={"jobs": [_file_job("watch.txt")]})
    svc = _make_service(config, tmp_path)
    svc._tick()
    _touch(watch)
    svc._tick()
    _finish_running(svc, "watcher")
    fired_at = svc._state.get("watcher").trigger_fired_at
    assert fired_at is not None
    # Hot-edit the trigger path: state re-bootstraps — first sight of the new
    # path adopts without firing — but the cooldown anchor survives so an
    # edit cannot buy a fire inside the previous window.
    _touch(tmp_path / "persona" / "other.txt")
    crons.write_text(yaml.safe_dump({"jobs": [_file_job("other.txt")]}))
    svc._tick()
    state = svc._state.get("watcher")
    assert state.trigger_fired_at == fired_at
    assert state.trigger_seen_mtime is not None  # adopted the new file
    assert state.running_task_id is None


def test_run_now_trigger_job(tmp_path: Path) -> None:
    watch = tmp_path / "persona" / "watch.txt"
    _touch(watch)
    config = _make_config(tmp_path, persona_crons={"jobs": [_file_job("watch.txt")]})
    svc = _make_service(config, tmp_path)
    svc._tick()
    out = svc.run_now("watcher")
    assert out["status"] == "started"
    state = svc._state.get("watcher")
    assert state.running_task_id is not None
    assert state.trigger_fired_at is None  # manual runs don't consume cooldown


def test_turn_delivery_for_trigger_job(tmp_path: Path) -> None:
    body = _body_file(tmp_path)
    body.write_text(json.dumps({"energy": 30}))
    job = _body_job(delivery="turn")
    config = _make_config(tmp_path, persona_crons={"jobs": [job]})
    svc = _make_service(config, tmp_path)
    svc._tick()
    _finish_running(svc, "bodyguard")
    events = [e for e in svc._wake_queue.pending(chat_id="chat-1") if e.reason == "cron:bodyguard"]
    assert len(events) == 1


def test_get_cron_route_shows_trigger(tmp_path: Path) -> None:
    _touch(tmp_path / "persona" / "watch.txt")
    config = _make_config(tmp_path, persona_crons={"jobs": [_file_job("watch.txt")]})
    svc = _make_service(config, tmp_path)
    svc._tick()  # persist the adopted observation for the runtime's store
    from diploid_agent.runtime.agent_runtime import AgentRuntime

    runtime = AgentRuntime(config)
    with TestClient(create_app(config, runtime)) as client:
        resp = client.get("/cron")
    job = resp.json()["jobs"][0]
    assert job["schedule"] is None
    assert job["trigger"] == {"type": "file", "path": "watch.txt"}
    assert job["trigger_state"]["seen_mtime"] is not None


def test_trigger_queued_refire_respects_cooldown(tmp_path: Path) -> None:
    """Review fix: an edge inside the cooldown window must not be consumed —
    otherwise a chatty file + overlap=queue chains a fire on every run
    completion and the anti-loop floor is defeated."""
    watch = tmp_path / "persona" / "watch.txt"
    _touch(watch)
    job = _file_job("watch.txt", overlap="queue")
    job["trigger"]["cooldown_seconds"] = 600
    config = _make_config(tmp_path, persona_crons={"jobs": [job]})
    svc = _make_service(config, tmp_path)
    svc._tick()
    _touch(watch)
    svc._tick()  # fire #1
    state = svc._state.get("watcher")
    # `echo hi` can finish and finalize before we read the state — the durable
    # proof a run materialized is last_task_id, not running_task_id.
    first_task = state.last_task_id
    assert first_task is not None
    # Change the file mid-run, inside the cooldown window.
    _touch(watch, delta=10)
    svc._tick()
    state = svc._state.get("watcher")
    # The edge is NOT consumed — no queued re-fire is owed yet.
    assert state.queued_due is False
    assert state.trigger_seen_mtime != watch.stat().st_mtime
    _finish_running(svc, "watcher")
    svc._tick()  # run done, window still closed — edge still pending
    assert svc._state.get("watcher").last_task_id == first_task
    # Once the window elapses the pending edge fires once.
    state = svc._state.get("watcher")
    state.trigger_fired_at = time.time() - 700
    svc._state.update(state)
    svc._tick()
    watcher = svc._state.get("watcher")
    assert watcher.last_task_id != first_task
    assert watcher.trigger_seen_mtime == watch.stat().st_mtime


def test_hot_edit_body_trigger_keeps_cooldown(tmp_path: Path) -> None:
    """Review fix: trigger_fired_at survives a hot edit — re-arming the
    observation must not let a held-true condition fire inside the old
    cooldown window."""
    body = _body_file(tmp_path)
    body.write_text(json.dumps({"energy": 30}))
    job = _body_job()
    job["trigger"]["cooldown_seconds"] = 600
    crons = tmp_path / "persona" / "crons.yaml"
    config = _make_config(tmp_path, persona_crons={"jobs": [job]})
    svc = _make_service(config, tmp_path)
    svc._tick()  # edge → fire
    _finish_running(svc, "bodyguard")
    fired_at = svc._state.get("bodyguard").trigger_fired_at
    # Hot-edit the threshold while the condition still holds.
    job = _body_job(value=20)
    job["trigger"]["cooldown_seconds"] = 600
    crons.write_text(yaml.safe_dump({"jobs": [job]}))
    svc._tick()
    state = svc._state.get("bodyguard")
    assert state.trigger_fired_at == fired_at  # anchor survived the edit
    assert state.running_task_id is None  # inside the old window — no fire
    assert state.trigger_held is False  # observation re-armed, edge pending
    # When the window ends, the still-true condition fires once.
    state.trigger_fired_at = time.time() - 700
    svc._state.update(state)
    svc._tick()
    assert svc._state.get("bodyguard").running_task_id is not None


# ------------------------------------------------------------------ Wave 3B


def test_persona_script_confinement_rejects_shell_wrappers_and_bad_cwd(tmp_path: Path) -> None:
    bad_jobs = [
        _script_job(id="j-sh", call={"type": "script", "command": "sh -c 'id'"}),
        _script_job(id="j-bash", call={"type": "script", "command": "/bin/bash -c 'id'"}),
        _script_job(id="j-env", call={"type": "script", "command": "/usr/bin/env bash -c 'id'"}),
        _script_job(id="j-zsh", call={"type": "script", "command": "zsh -c 'id'"}),
        _script_job(id="j-dash", call={"type": "script", "command": "dash -c 'id'"}),
        _script_job(id="j-cmd", call={"type": "script", "command": "cmd /c dir"}),
        _script_job(id="j-ps", call={"type": "script", "command": "powershell -Command id"}),
        _script_job(id="j-pwsh", call={"type": "script", "command": "pwsh -Command id"}),
        _script_job(id="j-py", call={"type": "script", "command": "python3 -c 'print(1)'"}),
        _script_job(id="j-perl", call={"type": "script", "command": "perl -e 'print 1'"}),
        _script_job(id="j-ruby", call={"type": "script", "command": "ruby -e 'puts 1'"}),
        _script_job(id="j-osa", call={"type": "script", "command": "osascript -e 'beep'"}),
        _script_job(
            id="j-cwd-abs",
            call={"type": "script", "command": "echo hi", "cwd": "/etc"},
        ),
        _script_job(
            id="j-cwd-rel",
            call={"type": "script", "command": "echo hi", "cwd": "../../outside"},
        ),
    ]
    good_jobs = [
        _script_job(
            id="ok-tools",
            call={
                "type": "script",
                "command": "python -m diploid_agent.cron_tools quarantine-lint --file x",
            },
        ),
        _script_job(
            id="ok-cwd",
            call={"type": "script", "command": "echo hi", "cwd": "sub"},
        ),
    ]
    config = _make_config(
        tmp_path,
        max_jobs_per_persona=50,
        persona_crons={"jobs": bad_jobs + good_jobs},
    )
    svc = _make_service(config, tmp_path)
    assert set(svc._jobs) == {"ok-tools", "ok-cwd"}
    assert len(svc._warnings) == len(bad_jobs)


def test_persona_cron_permission_revoked_at_runtime(tmp_path: Path) -> None:
    config = _make_config(tmp_path, cron_enabled=True, persona_crons={"jobs": [_script_job()]})
    svc = _make_service(config, tmp_path)
    assert "tidy" in svc._jobs

    # Disable authorship cron_enabled without touching crons.yaml mtime.
    for plugin in config.harness.plugins:
        if plugin.name == "authorship":
            plugin.config = {"cron_enabled": False}
    svc._tick()
    assert svc._jobs == {}
    assert any("cron_enabled" in w for w in svc._warnings)


def test_script_job_wires_timeout_and_caps_at_max(tmp_path: Path) -> None:
    jobs = [
        _script_job(
            id="bounded",
            schedule={"every_seconds": 60.0},
            call={"type": "script", "command": "echo hi", "timeout_seconds": 12.0},
        ),
        _script_job(
            id="capped",
            schedule={"every_seconds": 60.0},
            call={"type": "script", "command": "echo hi", "timeout_seconds": 999.0},
        ),
        _script_job(
            id="defaulted",
            schedule={"every_seconds": 60.0},
            call={"type": "script", "command": "echo hi"},
        ),
    ]
    config = _make_config(
        tmp_path,
        max_script_timeout_seconds=45.0,
        persona_crons={"jobs": jobs},
    )
    svc = _make_service(config, tmp_path)
    svc._tick()
    for job_id, expected in (("bounded", 12.0), ("capped", 45.0), ("defaulted", 45.0)):
        state = svc._state.get(job_id)
        state.next_due_at = time.time() - 1
        svc._state.update(state)
        svc._tick()
        st = svc._state.get(job_id)
        task = svc._plan_manager.get_task(st.running_plan_id or "", st.last_task_id or "")
        assert task is not None
        assert task.acp_timeout == expected


def test_cron_plan_prunes_completed_tasks(tmp_path: Path) -> None:
    from diploid_agent.plan.models import Task
    from diploid_agent.runtime.cron_service import _MAX_COMPLETED_CRON_TASKS

    config = _make_config(tmp_path, persona_crons={"jobs": [_script_job()]})
    svc = _make_service(config, tmp_path)
    plan_id = svc._cron_plan_id("chat-1")
    for i in range(_MAX_COMPLETED_CRON_TASKS + 10):
        t = svc._plan_manager.add_task(plan_id, Task(name=f"done-{i}", command="echo"))
        assert t is not None
        svc._plan_manager.start_task(plan_id, t.id)
        svc._plan_manager.complete_task(plan_id, t.id, result="ok")
    active = svc._plan_manager.add_task(plan_id, Task(name="active", command="echo"))
    assert active is not None
    svc._plan_manager.start_task(plan_id, active.id)
    state = svc._state.ensure("tidy")
    state.running_task_id = active.id
    state.running_plan_id = plan_id
    svc._state.update(state)

    svc._prune_cron_plan(plan_id)
    plan = svc._plan_manager.get_plan(plan_id)
    assert plan is not None
    done_tasks = [t for t in plan.tasks if t.status == TaskStatus.DONE]
    assert len(done_tasks) == _MAX_COMPLETED_CRON_TASKS
    assert any(t.id == active.id for t in plan.tasks)


def _finalize_run(svc: CronService, plan_id: str, job_id: str, outcome: str):
    """Drive a ``cron:<job_id>`` task to a terminal state and finalize it."""
    from diploid_agent.plan.models import Task

    task = svc._plan_manager.add_task(plan_id, Task(name=f"cron:{job_id}"))
    svc._plan_manager.start_task(plan_id, task.id)
    state = svc._state.ensure(job_id)
    state.running_task_id = task.id
    state.running_plan_id = plan_id
    svc._state.update(state)
    svc._task_to_job[task.id] = job_id
    if outcome == "done":
        svc._plan_manager.complete_task(plan_id, task.id, result="ok")
        event_type = "task.completed"
    elif outcome == "incomplete":
        svc._plan_manager.complete_task(plan_id, task.id, timed_out=True)
        event_type = "task.completed"
    else:
        svc._plan_manager.fail_task(plan_id, task.id, log="boom")
        event_type = "task.failed"
    svc._on_event(Event(type=event_type, payload={"plan_id": plan_id, "task_id": task.id}))
    return svc._plan_manager.get_task(plan_id, task.id)


def test_clean_run_supersedes_prior_same_job_failure(tmp_path: Path) -> None:
    """A clean DONE retires the job's earlier FAILEDs — a stale loss must
    not hold the standing __cron__ plan FAILED."""
    config = _make_config(tmp_path, persona_crons={"jobs": [_script_job()]})
    svc = _make_service(config, tmp_path)
    plan_id = svc._cron_plan_id("chat-1")

    failed = _finalize_run(svc, plan_id, "tidy", "failed")
    done = _finalize_run(svc, plan_id, "tidy", "done")

    failed = svc._plan_manager.get_task(plan_id, failed.id)
    assert failed.status == TaskStatus.INCOMPLETE
    assert "boom" in failed.log  # the real error stays readable
    assert "superseded" in (failed.result or "")
    assert svc._plan_manager.get_task(plan_id, done.id).status == TaskStatus.DONE


def test_clean_run_leaves_other_job_failures_alone(tmp_path: Path) -> None:
    config = _make_config(
        tmp_path,
        persona_crons={"jobs": [_script_job(), _script_job(id="sweep")]},
    )
    svc = _make_service(config, tmp_path)
    plan_id = svc._cron_plan_id("chat-1")

    sweep = _finalize_run(svc, plan_id, "sweep", "failed")
    _finalize_run(svc, plan_id, "tidy", "done")

    assert svc._plan_manager.get_task(plan_id, sweep.id).status == TaskStatus.FAILED


def test_supersede_restores_cron_plan_completed(tmp_path: Path) -> None:
    from diploid_agent.plan.models import PlanStatus

    config = _make_config(tmp_path, persona_crons={"jobs": [_script_job()]})
    svc = _make_service(config, tmp_path)
    plan_id = svc._cron_plan_id("chat-1")

    _finalize_run(svc, plan_id, "tidy", "failed")
    assert svc._plan_manager.get_plan(plan_id).status == PlanStatus.FAILED
    _finalize_run(svc, plan_id, "tidy", "done")
    assert svc._plan_manager.get_plan(plan_id).status == PlanStatus.COMPLETED


def test_unclean_run_does_not_supersede_prior_failure(tmp_path: Path) -> None:
    config = _make_config(tmp_path, persona_crons={"jobs": [_script_job()]})
    svc = _make_service(config, tmp_path)
    plan_id = svc._cron_plan_id("chat-1")

    first = _finalize_run(svc, plan_id, "tidy", "failed")
    _finalize_run(svc, plan_id, "tidy", "incomplete")
    assert svc._plan_manager.get_task(plan_id, first.id).status == TaskStatus.FAILED
    second = _finalize_run(svc, plan_id, "tidy", "failed")
    assert svc._plan_manager.get_task(plan_id, first.id).status == TaskStatus.FAILED
    assert svc._plan_manager.get_task(plan_id, second.id).status == TaskStatus.FAILED


def test_next_due_uses_iana_timezone(tmp_path: Path, monkeypatch) -> None:
    from datetime import datetime
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

    from diploid_agent.runtime.cron_service import _local_tzinfo

    try:
        ny = ZoneInfo("America/New_York")
    except ZoneInfoNotFoundError:
        pytest.skip("zoneinfo America/New_York unavailable")

    monkeypatch.setenv("TZ", "America/New_York")
    assert _local_tzinfo() == ny

    config = _make_config(
        tmp_path,
        persona_crons={"jobs": [_script_job(schedule={"at_daily": "09:00"})]},
    )
    svc = _make_service(config, tmp_path)
    # Day before US spring-forward DST (2026-03-07 10:00 EST -> 2026-03-08 09:00 EDT is 22h).
    base = datetime(2026, 3, 7, 10, 0, tzinfo=ny).timestamp()
    nxt = svc._next_due(svc._jobs["tidy"].spec, base)
    expected = datetime(2026, 3, 8, 9, 0, tzinfo=ny).timestamp()
    assert nxt == pytest.approx(expected)


def test_run_now_and_tick_do_not_double_fire(tmp_path: Path) -> None:
    import threading

    config = _make_config(
        tmp_path,
        persona_crons={"jobs": [_script_job(schedule={"every_seconds": 3600})]},
    )
    svc = _make_service(config, tmp_path)
    svc._tick()
    state = svc._state.get("tidy")
    state.next_due_at = time.time() - 1
    svc._state.update(state)

    start_calls: list[str] = []
    start_lock = threading.Lock()
    orig_start = svc._task_engine.start_task

    def spy_start(plan_id: str, task_id: str | None = None):
        with start_lock:
            start_calls.append(task_id or "")
        time.sleep(0.05)
        return orig_start(plan_id, task_id)

    svc._task_engine.start_task = spy_start  # type: ignore[method-assign]
    barrier = threading.Barrier(2)

    def call_run_now() -> None:
        barrier.wait()
        try:
            svc.run_now("tidy")
        except RuntimeError:
            pass

    def call_tick() -> None:
        barrier.wait()
        svc._tick()

    t1 = threading.Thread(target=call_run_now)
    t2 = threading.Thread(target=call_tick)
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert len(start_calls) == 1


def test_record_turn_delivery_atomic_transaction(tmp_path: Path) -> None:
    config = _make_config(tmp_path, persona_crons={"jobs": [_script_job()]})
    svc = _make_service(config, tmp_path)
    svc._state.ensure("tidy")
    svc.record_turn_delivery("tidy")
    svc.record_turn_delivery("tidy")
    assert svc._state.get("tidy").turn_count == 2


def test_every_seconds_anchors_to_grid_on_late_fire(tmp_path: Path) -> None:
    config = _make_config(
        tmp_path,
        persona_crons={"jobs": [_script_job(schedule={"every_seconds": 60.0})]},
    )
    svc = _make_service(config, tmp_path)
    resolved = svc._jobs["tidy"]
    state = svc._state.ensure("tidy")
    anchor = 1_000_000.0
    state.next_due_at = anchor
    svc._state.update(state)

    # Firing 17s late still lands on anchor + 60, not now + 60.
    svc._materialize(resolved, state, anchor + 17.0)
    assert svc._state.get("tidy").next_due_at == pytest.approx(anchor + 60.0)

    # Simulate task completion and a 2.4-interval delay: skips missed slots onto grid.
    state = svc._state.get("tidy")
    assert state is not None
    state.running_task_id = None
    state.running_plan_id = None
    state.next_due_at = anchor
    svc._state.update(state)
    svc._materialize(resolved, state, anchor + 145.0)
    assert svc._state.get("tidy").next_due_at == pytest.approx(anchor + 180.0)

    # Manual run leaves the grid anchor untouched.
    state = svc._state.get("tidy")
    assert state is not None
    state.running_task_id = None
    state.running_plan_id = None
    svc._state.update(state)
    before = state.next_due_at
    svc._materialize(resolved, state, anchor + 190.0, manual=True)
    assert svc._state.get("tidy").next_due_at == pytest.approx(before)


def test_overlap_skip_advances_next_due_at(tmp_path: Path, monkeypatch) -> None:
    config = _make_config(
        tmp_path,
        persona_crons={
            "jobs": [
                _script_job(
                    id="skipper",
                    overlap="skip",
                    schedule={"every_seconds": 60.0},
                )
            ]
        },
    )
    svc = _make_service(config, tmp_path)
    plan = svc._plan_manager.create_plan(name="p", chat_id="chat-1")
    from diploid_agent.plan.models import Task

    running = svc._plan_manager.add_task(plan.id, Task(name="r"))
    assert running is not None
    svc._plan_manager.start_task(plan.id, running.id)

    anchor = 2_000_000.0
    monkeypatch.setattr("diploid_agent.runtime.cron_service.time.time", lambda: anchor + 15.0)
    state = svc._state.ensure("skipper")
    state.next_due_at = anchor
    state.running_task_id = running.id
    state.running_plan_id = plan.id
    state.schedule_key = svc._driver_key(svc._jobs["skipper"].spec)
    svc._state.update(state)

    svc._tick()
    updated = svc._state.get("skipper")
    assert updated is not None
    assert updated.last_status == "skipped"
    assert updated.next_due_at == pytest.approx(anchor + 60.0)


def test_cron_state_save_fsyncs_atomically(tmp_path: Path, monkeypatch) -> None:
    from diploid_agent.runtime import cron_state

    fsync_calls: list[int] = []
    dir_fsync_calls: list[Path] = []
    monkeypatch.setattr(cron_state.os, "fsync", lambda fd: fsync_calls.append(fd))
    monkeypatch.setattr(cron_state, "fsync_dir", lambda p: dir_fsync_calls.append(p))

    store = cron_state.CronStateStore(tmp_path / "cron_state.jsonl")
    store.ensure("job-1")

    assert len(fsync_calls) == 1
    assert dir_fsync_calls == [tmp_path]
    assert not list(tmp_path.glob("*.tmp"))
