"""Tests for the harness-owned restart-continuation runner."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from diploid_agent.models import WakeEvent
from diploid_agent.runtime.continuation_journal import ContinuationJournal
from diploid_agent.runtime.continuation_runner import ContinuationRunner
from diploid_agent.runtime.restart import RESTART_CONTINUE_REASON
from diploid_agent.runtime.wake_queue import WakeQueue


class _Incidents:
    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def record(self, **kwargs) -> None:
        self.records.append(kwargs)

    def record_if_absent(self, incident_id: str, **kwargs):
        for row in self.records:
            if row.get("id") == incident_id:
                return row, False
        row = {"id": incident_id, **kwargs}
        self.records.append(row)
        return row, True


class _Outbox:
    def __init__(self, order: list[str] | None = None) -> None:
        self._outbox_delivery_enabled = True
        self.delivered: list[tuple[str, str]] = []
        self.logged: list[tuple[str, str]] = []
        self._order = order

    def _log_result_event(self, chat_id: str, result) -> None:
        self.logged.append((chat_id, result.reply))

    def _deliver_chat_result(self, chat_id: str, result) -> None:
        self.delivered.append((chat_id, result.reply))
        if self._order is not None:
            self._order.append("deliver")


class _Mcp:
    def enabled_servers(self, chat_id: str) -> list[dict[str, Any]]:
        return [{"name": "diploid-memory", "command": "python", "args": [], "env": []}]


class _Runtime:
    def __init__(self) -> None:
        self.mcp = _Mcp()


class _Response:
    status_code = 200
    text = "{}"

    def json(self):
        return {"status": "ok", "components": {}}


class _ChildResult:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.model = "fake-child"
        self.session_id = "child-session"
        self.stop_reason = "end_turn"
        self.timed_out = False
        self.cancelled = False
        self.partial = False


class _ChildEngine:
    def __init__(self, reply: str | None = None) -> None:
        self.requests = []
        self.closed = False
        self._reply = reply

    def prompt(self, request):
        self.requests.append(request)
        if self._reply is not None:
            return _ChildResult(self._reply)
        outcome = (
            "escalated"
            if "service is not active" in request.prompt or "missing or malformed" in request.prompt
            else "cleared"
        )
        heading = (
            "[restart-continuation escalation]"
            if outcome == "escalated"
            else "[restart-continuation]"
        )
        probes = []
        for name in ("health_endpoint", "service_active", "mcp_tools_loaded", "intent"):
            if f'"{name}"' in request.prompt:
                probes.append(f"- {name}: " + ("FAILED" if outcome == "escalated" else "ok"))
        return _ChildResult("\n".join([f"{heading} test-pilot.service: {outcome}", *probes]))

    def close(self) -> None:
        self.closed = True


def _config():
    return SimpleNamespace(
        harness=SimpleNamespace(
            listen_host="127.0.0.1", listen_port=4003, sessions_root=Path("sessions")
        ),
        engine=SimpleNamespace(model="fake-model"),
    )


def _row(
    row_id: str = "restart_continue-test",
    *,
    expiry: float = 200.0,
    intent: dict[str, Any] | None = None,
    leased_until: float | None = 400.0,
) -> WakeEvent:
    return WakeEvent(
        id=row_id,
        chat_id="chat-1",
        reason=RESTART_CONTINUE_REASON,
        priority=1,
        scheduled_at=90.0,
        created_at=80.0,
        ready=True,
        leased_until=leased_until,
        payload={
            "service": "test-pilot.service",
            "intent": intent
            if intent is not None
            else {"probes": ["health_endpoint", "service_active", "mcp_tools_loaded"]},
            "restart_nonce": "nonce-test",
            "expiry": expiry,
            "witness": "agent-intent",
        },
    )


def _runner(
    tmp_path: Path,
    *,
    outbox: _Outbox | None = None,
    service_active: tuple[bool, dict[str, Any]] = (True, {"state": "active"}),
    child_engine: _ChildEngine | None = None,
) -> tuple[ContinuationRunner, WakeQueue, ContinuationJournal, _Outbox, _Incidents]:
    queue = WakeQueue(tmp_path / "wake.jsonl")
    journal = ContinuationJournal(tmp_path / "continuation.jsonl")
    incidents = _Incidents()
    outbox = outbox or _Outbox()
    runner = ContinuationRunner(
        config=_config(),
        wake_queue=queue,
        continuation_journal=journal,
        outbox=outbox,
        runtime_api=_Runtime(),
        incidents=incidents,
        service_active_fn=lambda service: service_active,
        child_engine_factory=lambda: child_engine or _ChildEngine(),
        now_fn=lambda: 100.0,
    )
    return runner, queue, journal, outbox, incidents


def test_successful_runner_orders_report_journal_then_complete(tmp_path: Path, monkeypatch) -> None:
    order: list[str] = []
    outbox = _Outbox(order)
    runner, queue, journal, _outbox, _incidents = _runner(tmp_path, outbox=outbox)
    monkeypatch.setattr("httpx.get", lambda *a, **k: _Response())
    row = _row()
    queue.enqueue_if_absent(row)
    queue.ready(row.id, now=90.0)
    row = queue.get(row.id)
    assert row is not None
    row.leased_until = 400.0

    original_append = journal.append_terminal
    original_complete = queue.complete

    def append_with_order(*args, **kwargs):
        order.append("journal")
        return original_append(*args, **kwargs)

    def complete_with_order(*args, **kwargs):
        order.append("complete")
        return original_complete(*args, **kwargs)

    monkeypatch.setattr(journal, "append_terminal", append_with_order)
    monkeypatch.setattr(queue, "complete", complete_with_order)

    runner.run(row)

    assert order == ["deliver", "journal", "complete"]
    terminal = journal.terminal_outcome(row.id)
    assert terminal is not None
    assert terminal["outcome"] == "cleared"
    assert terminal["restart_nonce"] == "nonce-test"
    assert terminal["evidence"]["report"]["shape"] == "restart-health-v1"
    assert terminal["evidence"]["delivery"]["chat_id"] == "chat-1"
    assert set(terminal["evidence"]["probes"]) == {
        "health_endpoint",
        "service_active",
        "mcp_tools_loaded",
    }
    assert all(result["ok"] for result in terminal["evidence"]["probes"].values())
    assert queue.get(row.id) is None
    assert "[restart-continuation] test-pilot.service: cleared" in outbox.delivered[0][1]


def test_adverse_probe_outcome_is_mechanically_escalated(tmp_path: Path, monkeypatch) -> None:
    runner, _queue, journal, outbox, _incidents = _runner(
        tmp_path,
        service_active=(False, {"state": "inactive"}),
    )
    monkeypatch.setattr("httpx.get", lambda *a, **k: _Response())
    row = _row()
    runner.run(row)

    terminal = journal.terminal_outcome(row.id)
    assert terminal is not None
    assert terminal["outcome"] == "escalated"
    assert terminal["evidence"]["probes"]["service_active"]["ok"] is False
    assert terminal["evidence"]["probes"]["service_active"]["evidence"]["state"] == "inactive"
    assert "[restart-continuation escalation]" in outbox.delivered[0][1]


def test_expiry_is_validated_before_probe_or_report(tmp_path: Path, monkeypatch) -> None:
    runner, queue, journal, outbox, _incidents = _runner(tmp_path)
    row = _row(expiry=99.0)

    def forbidden_probe(row):  # pragma: no cover - must never run
        raise AssertionError("expired continuation executed probes")

    monkeypatch.setattr(runner, "_execute_intent_probes", forbidden_probe)
    runner.run(row)

    terminal = journal.terminal_outcome(row.id)
    assert terminal is not None
    assert terminal["outcome"] == "expired"
    assert terminal["evidence"]["expired_before"] == "execution"
    assert outbox.delivered == []
    assert queue.get(row.id) is None


def test_existing_terminal_suppresses_duplicate_effects_but_reports_visible(
    tmp_path: Path, monkeypatch
) -> None:
    runner, queue, journal, outbox, _incidents = _runner(tmp_path)
    row = _row()
    journal.append_terminal(
        row.id,
        "cleared",
        chat_id=row.chat_id,
        restart_nonce="nonce-test",
        evidence={"original": True},
        now=90.0,
    )

    def forbidden_probe(row):  # pragma: no cover - must never run
        raise AssertionError("duplicate continuation re-executed probes")

    monkeypatch.setattr(runner, "_execute_intent_probes", forbidden_probe)
    runner.run(row)

    assert "duplicate suppressed" in outbox.delivered[0][1]
    assert queue.get(row.id) is None
    assert journal.terminal_outcome(row.id)["evidence"] == {"original": True}


def test_terminal_journal_failure_leaves_wake_for_duplicate_visible_retry(
    tmp_path: Path, monkeypatch
) -> None:
    runner, queue, journal, outbox, incidents = _runner(tmp_path)
    monkeypatch.setattr("httpx.get", lambda *a, **k: _Response())
    row = _row()
    queue.enqueue_if_absent(row)

    def fail_append(*args, **kwargs):
        raise OSError("journal unavailable")

    monkeypatch.setattr(journal, "append_terminal", fail_append)
    with pytest.raises(OSError, match="journal unavailable"):
        runner.run(row)

    assert outbox.delivered, "report happens before the journal write"
    assert queue.get(row.id) is not None, "wake must not complete without terminal evidence"
    assert incidents.records[-1]["action"] == "evidence_failed"


def test_near_expired_lease_defers_without_execution(tmp_path: Path, monkeypatch) -> None:
    runner, queue, journal, outbox, _incidents = _runner(tmp_path)
    row = _row(leased_until=105.0)
    queue.enqueue_if_absent(row)

    def forbidden_probe(row):  # pragma: no cover - must never run
        raise AssertionError("near-expired lease executed probes")

    monkeypatch.setattr(runner, "_execute_intent_probes", forbidden_probe)
    runner.run(row)

    stored = queue.get(row.id)
    assert stored is not None
    assert stored.leased_until is None
    assert stored.scheduled_at >= time.time() + 9.0
    assert outbox.delivered == []
    assert journal.terminal_outcome(row.id) is None


def test_malformed_intent_escalates_never_clears(tmp_path: Path, monkeypatch) -> None:
    runner, _queue, journal, outbox, _incidents = _runner(tmp_path)
    monkeypatch.setattr("httpx.get", lambda *a, **k: _Response())
    row = _row(intent={})
    runner.run(row)

    terminal = journal.terminal_outcome(row.id)
    assert terminal is not None
    assert terminal["outcome"] == "escalated"
    assert terminal["evidence"]["probes"]["intent"]["ok"] is False
    assert "[restart-continuation escalation]" in outbox.delivered[0][1]


def test_busy_chat_defers_before_execution_to_preserve_per_chat_serialization(
    tmp_path: Path, monkeypatch
) -> None:
    class BusyInstanceManager:
        def acquire(self, chat_id: str) -> bool:
            return False

        def release(self, chat_id: str) -> None:  # pragma: no cover - must not be reached
            raise AssertionError("release without acquire")

    runner, queue, journal, outbox, _incidents = _runner(tmp_path)
    runtime = _Runtime()
    runtime.instance_manager = BusyInstanceManager()
    runner._runtime_api = runtime
    row = _row()
    queue.enqueue_if_absent(row)

    def forbidden_probe(row):  # pragma: no cover - must never run
        raise AssertionError("busy chat executed continuation probes")

    monkeypatch.setattr(runner, "_execute_intent_probes", forbidden_probe)
    runner.run(row)

    stored = queue.get(row.id)
    assert stored is not None and stored.leased_until is None
    assert outbox.delivered == []
    assert journal.terminal_outcome(row.id) is None


def test_acquired_chat_instance_lock_is_released_after_runner(tmp_path: Path, monkeypatch) -> None:
    class InstanceManager:
        def __init__(self) -> None:
            self.acquired: list[str] = []
            self.released: list[str] = []

        def acquire(self, chat_id: str) -> bool:
            self.acquired.append(chat_id)
            return True

        def release(self, chat_id: str) -> None:
            self.released.append(chat_id)

    runner, _queue, journal, _outbox, _incidents = _runner(tmp_path)
    manager = InstanceManager()
    runtime = _Runtime()
    runtime.instance_manager = manager
    runner._runtime_api = runtime
    monkeypatch.setattr("httpx.get", lambda *a, **k: _Response())
    row = _row()
    runner.run(row)

    assert manager.acquired == [row.chat_id]
    assert manager.released == [row.chat_id]
    assert journal.terminal_outcome(row.id) is not None


def test_child_formats_with_explicit_empty_mcp_surface(tmp_path: Path, monkeypatch) -> None:
    child = _ChildEngine()
    runner, _queue, journal, outbox, _incidents = _runner(tmp_path, child_engine=child)
    monkeypatch.setattr("httpx.get", lambda *a, **k: _Response())
    row = _row()
    runner.run(row)

    assert len(child.requests) == 1
    assert child.requests[0].mcp_servers == []
    assert child.closed is True
    terminal = journal.terminal_outcome(row.id)
    assert terminal["outcome"] == "cleared"
    evidence = terminal["evidence"]["child_report"]
    assert evidence["accepted"] is True
    assert evidence["mcp_servers"] == []
    assert "health_endpoint" in outbox.delivered[0][1]


def test_missing_child_report_output_escalates_and_falls_back(tmp_path: Path, monkeypatch) -> None:
    child = _ChildEngine(reply="")
    runner, _queue, journal, outbox, _incidents = _runner(tmp_path, child_engine=child)
    monkeypatch.setattr("httpx.get", lambda *a, **k: _Response())
    row = _row()
    runner.run(row)

    terminal = journal.terminal_outcome(row.id)
    assert terminal["outcome"] == "escalated"
    assert terminal["evidence"]["child_report"]["accepted"] is False
    assert "child report missing" in terminal["evidence"]["child_report"]["detail"]
    assert "child_report: FAILED" in outbox.delivered[0][1]


def test_malformed_child_report_output_escalates(tmp_path: Path, monkeypatch) -> None:
    child = _ChildEngine(reply="everything is fine")
    runner, _queue, journal, outbox, _incidents = _runner(tmp_path, child_engine=child)
    monkeypatch.setattr("httpx.get", lambda *a, **k: _Response())
    row = _row()
    runner.run(row)

    terminal = journal.terminal_outcome(row.id)
    assert terminal["outcome"] == "escalated"
    assert terminal["evidence"]["child_report"]["accepted"] is False
    assert "heading malformed" in terminal["evidence"]["child_report"]["detail"]
    assert "[restart-continuation escalation]" in outbox.delivered[0][1]


def test_child_factory_failure_escalates(tmp_path: Path, monkeypatch) -> None:
    runner, _queue, journal, outbox, _incidents = _runner(tmp_path)
    runner._child_engine_factory = lambda: (_ for _ in ()).throw(RuntimeError("no child engine"))
    monkeypatch.setattr("httpx.get", lambda *a, **k: _Response())
    runner.run(_row())

    terminal = journal.terminal_outcome(_row().id)
    assert terminal["outcome"] == "escalated"
    assert terminal["evidence"]["child_report"]["accepted"] is False
    assert "child formatting failed" in terminal["evidence"]["child_report"]["detail"]
    assert "child_report: FAILED" in outbox.delivered[0][1]


def test_dead_letter_creates_terminal_escalation_once_and_never_refires(tmp_path: Path) -> None:
    runner, queue, journal, outbox, incidents = _runner(tmp_path)
    row = _row()
    queue.enqueue_if_absent(row)
    dead = queue.fail(row.id, retry_after=1.0, max_retries=0, last_error="boom", now=100.0)
    assert dead is not None and queue.get(row.id) is None

    assert runner.dead_letter(dead, last_error="boom") is True
    terminal = journal.terminal_outcome(row.id)
    assert terminal is not None
    assert terminal["outcome"] == "dead_lettered"
    assert terminal["evidence"]["no_refire"] is True
    assert terminal["evidence"]["incident"]["created"] is True
    assert "dead_lettered" in outbox.delivered[0][1]
    assert outbox.logged[0][1] == outbox.delivered[0][1]
    assert queue.pop_due(now=500.0) == []

    assert runner.dead_letter(dead, last_error="boom") is False
    dead_incidents = [r for r in incidents.records if r.get("action") == "dead_lettered"]
    assert len(dead_incidents) == 1
    assert dead_incidents[0]["id"] == f"restart-continuation-dead-letter-{row.id}"


def test_dead_letter_existing_terminal_suppresses_second_escalation(tmp_path: Path) -> None:
    runner, _queue, journal, outbox, incidents = _runner(tmp_path)
    row = _row()
    journal.append_terminal(
        row.id,
        "cleared",
        chat_id=row.chat_id,
        restart_nonce="nonce-test",
        evidence={"original": True},
        now=90.0,
    )

    assert runner.dead_letter(row, last_error="late failure") is False
    assert outbox.delivered == []
    assert not [r for r in incidents.records if r.get("action") == "dead_lettered"]


def test_dead_letter_reconciler_backstops_missing_terminal_once(tmp_path: Path) -> None:
    runner, queue, journal, outbox, incidents = _runner(tmp_path)
    row = _row()
    queue.enqueue_if_absent(row)
    queue.fail(row.id, retry_after=1.0, max_retries=0, last_error="silent crash", now=100.0)

    first = runner.reconcile_dead_letters()
    assert first["reconciled"] == 1
    assert journal.terminal_outcome(row.id)["outcome"] == "dead_lettered"

    second = runner.reconcile_dead_letters()
    assert second["reconciled"] == 0
    assert second["already_terminal"] == 1
    dead_incidents = [r for r in incidents.records if r.get("action") == "dead_lettered"]
    assert len(dead_incidents) == 1
    assert len(outbox.delivered) == 1


def test_expiry_while_deferred_behind_user_turn_closes_without_execution(
    tmp_path: Path, monkeypatch
) -> None:
    class Gate:
        def __init__(self) -> None:
            self.busy = True

        def acquire(self, chat_id: str) -> bool:
            return not self.busy

        def release(self, chat_id: str) -> None:
            pass

    runner, queue, journal, outbox, _incidents = _runner(tmp_path)
    gate = Gate()
    runtime = _Runtime()
    runtime.instance_manager = gate
    runner._runtime_api = runtime
    now = {"value": 100.0}
    runner._now = lambda: now["value"]
    row = _row(expiry=130.0)
    queue.enqueue_if_absent(row)

    def forbidden_probe(row):  # pragma: no cover - must never run
        raise AssertionError("expired deferred continuation executed probes")

    monkeypatch.setattr(runner, "_execute_intent_probes", forbidden_probe)
    runner.run(row)
    assert queue.get(row.id) is not None
    assert journal.terminal_outcome(row.id) is None

    deferred = queue.get(row.id)
    assert deferred is not None
    assert deferred.id == row.id

    gate.busy = False
    now["value"] = 131.0
    # The queue uses wall-clock backoff for deferral; this test's fake runner
    # clock models the later retry after the user turn has outlasted expiry.
    deferred.scheduled_at = 100.0
    deferred.leased_until = 400.0
    runner.run(deferred)

    terminal = journal.terminal_outcome(row.id)
    assert terminal is not None
    assert terminal["outcome"] == "expired"
    assert queue.get(row.id) is None
    assert outbox.delivered == []
