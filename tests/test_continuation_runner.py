"""Tests for the harness-owned restart-continuation runner."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from diploid_agent.config import EngineConfig
from diploid_agent.engine import build_engine
from diploid_agent.models import WakeEvent
from diploid_agent.runtime.continuation_journal import ContinuationJournal
from diploid_agent.runtime.continuation_runner import (
    ContinuationRunner,
    continuation_child_engine_config,
    continuation_child_start_args,
)
from diploid_agent.runtime.event_log import EventLog
from diploid_agent.runtime.outbox import RuntimeOutbox
from diploid_agent.runtime.restart import RESTART_CONTINUE_REASON
from diploid_agent.runtime.wake_queue import WakeQueue

_MCP_STUB_CODE = """
import json
import sys

for line in sys.stdin:
    request = json.loads(line)
    method = request.get("method")
    req_id = request.get("id")
    if method == "initialize":
        print(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "stub", "version": "0"}}}), flush=True)
    elif method == "tools/list":
        print(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"tools": [{"name": "stub_tool"}]}}), flush=True)
"""


def _mcp_stub_server() -> dict[str, Any]:
    return {
        "name": "stub-mcp",
        "command": sys.executable,
        "args": ["-c", _MCP_STUB_CODE],
        "env": [],
    }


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

    def accept_restart_continuation_report(
        self,
        chat_id: str,
        text: str,
        *,
        wake_id: str,
        service: str | None,
        outcome: str,
        report_shape: str,
    ):
        self.logged.append((chat_id, text))
        self._deliver_chat_result(chat_id, type("Result", (), {"reply": text})())
        return {
            "chat_id": chat_id,
            "operator_event_kind": "restart_continuation_report",
            "operator_event_seq": len(self.logged),
            "operator_event_accepted_at": 100.0,
            "outbox_enqueue_attempted": True,
            "external_delivery": "best_effort",
        }

    def _deliver_chat_result(self, chat_id: str, result) -> None:
        self.delivered.append((chat_id, result.reply))
        if self._order is not None:
            self._order.append("deliver")


class _Mcp:
    def enabled_servers(self, chat_id: str) -> list[dict[str, Any]]:
        return [_mcp_stub_server()]


class _Runtime:
    def __init__(self, root: Path) -> None:
        self.mcp = _Mcp()
        self._root = root

    def chat_dir(self, chat_id: str) -> Path:
        path = self._root / chat_id
        path.mkdir(parents=True, exist_ok=True)
        return path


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
        self._client = SimpleNamespace(
            start_args=continuation_child_start_args("fake-model"),
            agent_bin=Path("/bin/echo"),
            acp_ephemeral_data_home=True,
        )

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
        engine=SimpleNamespace(model="fake-model", bin="/bin/echo"),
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
        runtime_api=_Runtime(tmp_path),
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
    assert terminal["evidence"]["report_acceptance"]["chat_id"] == "chat-1"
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
    runtime = _Runtime(tmp_path)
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
    runtime = _Runtime(tmp_path)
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


def test_child_prompt_preserves_probe_names_with_verbose_evidence(
    tmp_path: Path, monkeypatch
) -> None:
    child = _ChildEngine()
    runner, _queue, journal, _outbox, _incidents = _runner(tmp_path, child_engine=child)
    monkeypatch.setattr("httpx.get", lambda *a, **k: _Response())
    monkeypatch.setattr(
        runner,
        "_probe_mcp_tools_loaded",
        lambda chat_id: (True, "verbose MCP evidence", {"padding": "x" * 10000}),
    )
    row = _row()

    runner.run(row)

    assert child.requests
    prompt = child.requests[0].prompt
    for name in ("health_endpoint", "service_active", "mcp_tools_loaded"):
        assert name in prompt
    manifest_text = prompt.split("Machine-readable evidence: ", 1)[1]
    manifest = json.loads(manifest_text)
    assert set(manifest["probes"]) == {"health_endpoint", "service_active", "mcp_tools_loaded"}
    assert all(result["ok"] is True for result in manifest["probes"].values())
    terminal = journal.terminal_outcome(row.id)
    assert terminal is not None
    assert terminal["outcome"] == "cleared"
    assert terminal["evidence"]["child_report"]["accepted"] is True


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
    runtime = _Runtime(tmp_path)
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


def test_production_child_engine_config_is_dedicated_summarizer(tmp_path: Path) -> None:
    agent_bin = tmp_path / "agent-bin"
    agent_bin.write_text("#!/bin/sh\n")
    agent_bin.chmod(0o755)
    config = EngineConfig(bin=str(agent_bin), model="swe-1-7", acp_ephemeral_data_home=False)
    child_config = continuation_child_engine_config(config)

    engine = build_engine(child_config, api_key="test-key")
    try:
        client = engine._client
        assert client.start_args == [
            "acp",
            "--agent-type",
            "summarizer",
            "--model",
            "swe-1-7",
        ]
        assert client.acp_ephemeral_data_home is True
        assert client.agent_bin == agent_bin.resolve()
    finally:
        engine.close()


def test_child_cwd_is_created_before_prompt(tmp_path: Path, monkeypatch) -> None:
    child = _ChildEngine()
    existed_during_prompt: list[bool] = []
    orig_prompt = child.prompt

    def spy_prompt(request):
        existed_during_prompt.append(request.cwd.is_dir())
        return orig_prompt(request)

    child.prompt = spy_prompt  # type: ignore[method-assign]
    runner, _queue, journal, _outbox, _incidents = _runner(tmp_path, child_engine=child)
    monkeypatch.setattr("httpx.get", lambda *a, **k: _Response())
    row = _row()

    runner.run(row)

    assert child.requests
    assert existed_during_prompt == [True]
    assert not child.requests[0].cwd.exists(), "temporary continuation cwd must be cleaned up"
    terminal = journal.terminal_outcome(row.id)
    assert terminal is not None
    assert terminal["evidence"]["child_report"]["cwd_created"] is True
    assert terminal["evidence"]["child_report"]["agent_type"] == "summarizer"
    assert terminal["evidence"]["child_report"]["xdg_data_home"] == (
        "isolated_ephemeral_child_home"
    )


def test_child_timeout_does_not_exceed_remaining_lease_budget(tmp_path: Path, monkeypatch) -> None:
    child = _ChildEngine()
    runner, _queue, journal, _outbox, _incidents = _runner(tmp_path, child_engine=child)
    monkeypatch.setattr("httpx.get", lambda *a, **k: _Response())
    row = _row(leased_until=135.0)  # 35 seconds remain at now=100

    runner.run(row)

    assert child.requests
    assert child.requests[0].timeout <= 30.0
    terminal = journal.terminal_outcome(row.id)
    assert terminal is not None
    assert terminal["evidence"]["child_report"]["timeout"] <= 30.0


def test_report_acceptance_is_durable_event_before_transient_delivery(tmp_path: Path) -> None:
    events = EventLog(chat_dir_fn=lambda chat_id: tmp_path / chat_id)
    order: list[str] = []

    class StrictEvents:
        def append_durable(self, *args, **kwargs):
            order.append("durable_accept")
            return events.append_durable(*args, **kwargs)

    class OutboxSurface:
        _outbox_delivery_enabled = True

        def __init__(self) -> None:
            self._event_log = StrictEvents()
            self.delivered: list[str] = []

        def _deliver_chat_result(self, chat_id: str, result) -> None:
            order.append("transient_deliver")
            self.delivered.append(result.reply)

    surface = OutboxSurface()
    evidence = RuntimeOutbox.accept_restart_continuation_report(
        surface,
        "chat-1",
        "bounded report",
        wake_id="wake-1",
        service="test-pilot.service",
        outcome="cleared",
        report_shape="restart-health-v1",
    )

    assert order == ["durable_accept", "transient_deliver"]
    assert evidence["operator_event_kind"] == "restart_continuation_report"
    assert evidence["operator_event_seq"] == 1
    assert evidence["external_delivery"] == "best_effort"
    persisted = events.since("chat-1")["events"][0]
    assert persisted["payload"]["wake_id"] == "wake-1"
    assert persisted["payload"]["outcome"] == "cleared"
    assert persisted["payload"]["service"] == "test-pilot.service"
    assert persisted["payload"]["report"] == "bounded report"


def test_report_acceptance_failure_prevents_transient_delivery(tmp_path: Path) -> None:
    class FailingEvents:
        def append_durable(self, *args, **kwargs):
            raise OSError("no durable write")

    class OutboxSurface:
        _outbox_delivery_enabled = True

        def __init__(self) -> None:
            self._event_log = FailingEvents()
            self.delivered: list[str] = []

        def _deliver_chat_result(self, chat_id: str, result) -> None:
            self.delivered.append(result.reply)

    surface = OutboxSurface()
    with pytest.raises(OSError, match="no durable write"):
        RuntimeOutbox.accept_restart_continuation_report(
            surface,
            "chat-1",
            "bounded report",
            wake_id="wake-1",
            service="test-pilot.service",
            outcome="cleared",
            report_shape="restart-health-v1",
        )
    assert surface.delivered == []


def test_dead_letter_reconciler_live_wins_when_row_is_both_live_and_quarantined(
    tmp_path: Path,
) -> None:
    runner, queue, journal, _outbox, _incidents = _runner(tmp_path)
    row = _row()
    queue.enqueue_if_absent(row)
    queue._append_quarantine(row, now=100.0, last_error="simulated crash ambiguity")

    counts = runner.reconcile_dead_letters()

    assert counts["live_ambiguous"] == 1
    assert counts["reconciled"] == 0
    assert journal.terminal_outcome(row.id) is None

    queue.complete(row.id)
    counts = runner.reconcile_dead_letters()

    assert counts["reconciled"] == 1
    terminal = journal.terminal_outcome(row.id)
    assert terminal is not None
    assert terminal["outcome"] == "dead_lettered"


def test_durable_report_survives_terminal_journal_before_transport_consumption(
    tmp_path: Path, monkeypatch
) -> None:
    events = EventLog(chat_dir_fn=lambda chat_id: tmp_path / chat_id)

    class ProductionAcceptanceSurface:
        _outbox_delivery_enabled = True

        def __init__(self) -> None:
            self._event_log = events
            self.unconsumed: list[str] = []

        def _deliver_chat_result(self, chat_id: str, result) -> None:
            # Enqueued in memory but deliberately never consumed: this is the
            # crash-after-terminal-journal seam with process state discarded.
            self.unconsumed.append(result.reply)

        def accept_restart_continuation_report(self, *args, **kwargs):
            return RuntimeOutbox.accept_restart_continuation_report(self, *args, **kwargs)

    surface = ProductionAcceptanceSurface()
    runner, _queue, journal, _outbox, _incidents = _runner(tmp_path, outbox=surface)  # type: ignore[arg-type]
    monkeypatch.setattr("httpx.get", lambda *a, **k: _Response())
    row = _row()

    runner.run(row)

    terminal = journal.terminal_outcome(row.id)
    assert terminal is not None
    assert terminal["outcome"] == "cleared"
    assert surface.unconsumed  # present only in the dead process's memory
    fresh_events = EventLog(chat_dir_fn=lambda chat_id: tmp_path / chat_id)
    reports = [
        event
        for event in fresh_events.since("chat-1")["events"]
        if event["kind"] == "restart_continuation_report"
    ]
    assert len(reports) == 1
    assert reports[0]["payload"]["wake_id"] == row.id
    assert reports[0]["payload"]["outcome"] == "cleared"
    assert terminal["evidence"]["report_acceptance"]["operator_event_seq"] == reports[0]["seq"]


def test_best_effort_transport_failure_does_not_invalidate_durable_acceptance(
    tmp_path: Path,
) -> None:
    events = EventLog(chat_dir_fn=lambda chat_id: tmp_path / chat_id)

    class OutboxSurface:
        _outbox_delivery_enabled = True

        def __init__(self) -> None:
            self._event_log = events

        def _deliver_chat_result(self, chat_id: str, result) -> None:
            raise RuntimeError("telegram unavailable")

    surface = OutboxSurface()
    evidence = RuntimeOutbox.accept_restart_continuation_report(
        surface,
        "chat-1",
        "bounded report",
        wake_id="wake-1",
        service="test-pilot.service",
        outcome="cleared",
        report_shape="restart-health-v1",
    )

    assert evidence["outbox_enqueue_error"] == "telegram unavailable"
    assert events.since("chat-1")["events"][0]["kind"] == "restart_continuation_report"


def test_health_host_normalization(tmp_path: Path, monkeypatch) -> None:
    from diploid_agent.runtime.continuation_runner import _normalize_health_host

    for raw in ("", "0.0.0.0", "::", "[::]", "127.0.0.1", "::1", "[::1]"):
        assert _normalize_health_host(raw) == "localhost"
    assert _normalize_health_host("example.local") == "example.local"
    assert _normalize_health_host("fe80::1") == "[fe80::1]"

    seen_urls: list[str] = []

    def fake_get(url, timeout=1.0):
        seen_urls.append(url)
        return _Response()

    monkeypatch.setattr("httpx.get", fake_get)
    runner, *_ = _runner(tmp_path)
    runner._config.harness.listen_host = "::"
    ok, _detail, evidence = runner._probe_health_endpoint()
    assert ok is True
    assert seen_urls == ["http://localhost:4003/health"]
    assert evidence["url"] == "http://localhost:4003/health"


def test_continuation_child_engine_config_supports_agy(tmp_path: Path) -> None:
    from diploid_agent.acp_client.substrate import AgySubstrateProfile

    agent_bin = tmp_path / "agy-bin"
    agent_bin.write_text("#!/bin/sh\n")
    agent_bin.chmod(0o755)
    seat_root = tmp_path / "seat"
    seat_root.mkdir()
    config = EngineConfig(
        bin=str(agent_bin),
        model="agy-model-1",
        substrate={
            "kind": "agy",
            "state_layout": "isolated-seat",
            "seat_root": seat_root,
        },
    )
    child_cfg = continuation_child_engine_config(config)
    assert "--agent-type" not in child_cfg.start_args
    assert "summarizer" not in child_cfg.start_args
    assert child_cfg.start_args == continuation_child_start_args(config.model, substrate_kind="agy")
    assert child_cfg.acp_ephemeral_data_home is True
    # Call validate_start_args without __init__ so the test stays portable on
    # Windows (where SubstrateHome requires POSIX passwd lookup).
    AgySubstrateProfile.validate_start_args(
        object.__new__(AgySubstrateProfile),
        child_cfg.start_args,
    )


def test_mcp_probe_terminates_server_that_stays_open_after_tools_list(tmp_path: Path) -> None:
    stay_open_code = """
import json, sys, time
for _ in range(3):
    line = sys.stdin.readline()
    if not line:
        break
    req = json.loads(line)
    method = req.get("method")
    req_id = req.get("id")
    if method == "initialize":
        print(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "stay-open", "version": "0"}}}), flush=True)
    elif method == "tools/list":
        print(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"tools": [{"name": "live_tool"}]}}), flush=True)
time.sleep(30)
"""
    runner, *_ = _runner(tmp_path)
    started = time.monotonic()
    evidence = runner._probe_one_mcp_server(
        {
            "name": "stay-open",
            "command": sys.executable,
            "args": ["-c", stay_open_code],
            "env": [],
        },
        "chat-1",
        timeout=10.0,
    )
    elapsed = time.monotonic() - started
    assert "error" not in evidence, evidence
    assert evidence["tools"] == ["live_tool"]
    assert elapsed < 5.0
