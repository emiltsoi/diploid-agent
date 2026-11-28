"""Cohesive restart-continuation acceptance drills on the non-critical test-pilot seat."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from diploid_agent.config import (
    Config,
    DiploidConfig,
    HarnessConfig,
    PersonaConfig,
    PlanConfig,
    Secrets,
)
from diploid_agent.engine import TurnRequest
from diploid_agent.runtime.continuation_journal import ContinuationJournal
from diploid_agent.runtime.continuation_runner import (
    ContinuationRunner,
    continuation_child_start_args,
)
from diploid_agent.runtime.restart import RESTART_CONTINUE_REASON, RuntimeRestart
from diploid_agent.runtime.state import RuntimeState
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
    def __init__(self, order: list[str]) -> None:
        self._outbox_delivery_enabled = True
        self.logged: list[tuple[str, str]] = []
        self.delivered: list[tuple[str, str]] = []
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
        self._order.append("deliver")


class _Mcp:
    def enabled_servers(self, chat_id: str) -> list[dict[str, Any]]:
        return [_mcp_stub_server()]


class _RuntimeApi:
    def __init__(self, root: Path) -> None:
        self.mcp = _Mcp()
        self._root = root

    def chat_dir(self, chat_id: str) -> Path:
        path = self._root / chat_id
        path.mkdir(parents=True, exist_ok=True)
        return path


class _HealthResponse:
    status_code = 200

    def json(self):
        return {"status": "ok", "components": {}}


class _ChildResult:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.model = "drill-child"
        self.session_id = "drill-child-session"
        self.stop_reason = "end_turn"
        self.timed_out = False
        self.cancelled = False
        self.partial = False


class _ChildEngine:
    def __init__(self) -> None:
        self.requests: list[TurnRequest] = []
        self.closed = False
        self._client = type(
            "ClientEvidence",
            (),
            {
                "start_args": continuation_child_start_args("swe-1-7"),
                "agent_bin": Path("/bin/echo"),
                "acp_ephemeral_data_home": True,
            },
        )()

    def prompt(self, request: TurnRequest):
        self.requests.append(request)
        escalated = '"outcome": "escalated"' in request.prompt
        outcome = "escalated" if escalated else "cleared"
        heading = "[restart-continuation escalation]" if escalated else "[restart-continuation]"
        lines = [f"{heading} test-pilot.service: {outcome}"]
        for probe in ("health_endpoint", "service_active", "mcp_tools_loaded"):
            lines.append(f"- {probe}: " + ("FAILED" if escalated else "ok"))
        return _ChildResult("\n".join(lines))

    def close(self) -> None:
        self.closed = True


def _config(tmp_path: Path) -> Config:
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


def _restart(
    config: Config,
    queue: WakeQueue,
    journal: ContinuationJournal,
    incidents: _Incidents,
) -> RuntimeRestart:
    restart = RuntimeRestart(
        config=config,
        state=RuntimeState(),
        lock=threading.RLock(),
        wake_queue=queue,
        continuation_journal=journal,
        incidents=incidents,
        plugins=None,  # type: ignore[arg-type]
        chat_store=None,  # type: ignore[arg-type]
        active_turns={},
        session_ops=set(),
        store={},
        instance_id="acceptance-drill",
        instance_started_at=time.time(),
        suppress_auto_continue_fn=lambda *a, **k: None,
        unit_exists_fn=lambda service: service == "test-pilot.service",
        memory_manager=None,  # type: ignore[arg-type]
        notify_fn=lambda chat_id, text: None,
    )
    restart._schedule_service_restart = lambda *a, **k: None  # type: ignore[method-assign]
    restart._arm_restart_watchdog = lambda *a, **k: None  # type: ignore[method-assign]
    return restart


def _write_arm_and_run(
    tmp_path: Path,
    monkeypatch,
    *,
    door: str,
    service_active: tuple[bool, dict[str, Any]],
    crash_before_journal: bool = False,
) -> tuple[ContinuationJournal, WakeQueue, _Outbox, _ChildEngine, str]:
    config = _config(tmp_path)
    queue = WakeQueue(tmp_path / "wake.jsonl")
    journal = ContinuationJournal(tmp_path / "continuation.jsonl")
    incidents = _Incidents()
    order: list[str] = []
    outbox = _Outbox(order)
    restart = _restart(config, queue, journal, incidents)
    accepted, refusal, wake_id = restart._write_continuation_intent(
        "test-pilot.service",
        "chat-1",
        "acceptance drill",
        {"intent": {"probes": ["health_endpoint", "service_active", "mcp_tools_loaded"]}},
        door,
    )
    assert accepted, refusal
    assert wake_id is not None
    dormant = queue.get(wake_id)
    assert dormant is not None
    assert dormant.ready is False

    counts = restart.reconcile_continuation_boot()
    assert counts == {"armed": 1, "expired": 0, "obsolete": 0}
    due = queue.pop_due(now=time.time() + 1.0)
    assert [row.id for row in due] == [wake_id]
    row = due[0]

    child = _ChildEngine()
    runner = ContinuationRunner(
        config=config,
        wake_queue=queue,
        continuation_journal=journal,
        outbox=outbox,
        runtime_api=_RuntimeApi(tmp_path),
        incidents=incidents,
        service_active_fn=lambda service: service_active,
        child_engine_factory=lambda: child,
    )
    monkeypatch.setattr("httpx.get", lambda *a, **k: _HealthResponse())

    original_append = journal.append_terminal
    original_complete = queue.complete

    def append_with_order(*args, **kwargs):
        order.append("journal")
        return original_append(*args, **kwargs)

    def complete_with_order(*args, **kwargs):
        order.append("complete")
        return original_complete(*args, **kwargs)

    monkeypatch.setattr(queue, "complete", complete_with_order)
    if crash_before_journal:

        def fail_append(*args, **kwargs):
            raise OSError("simulated death before terminal journal write")

        monkeypatch.setattr(journal, "append_terminal", fail_append)
        with pytest.raises(OSError, match="simulated death"):
            runner.run(row)
        assert queue.get(wake_id) is not None
        monkeypatch.setattr(journal, "append_terminal", original_append)

    monkeypatch.setattr(journal, "append_terminal", append_with_order)
    runner.run(row)

    expected_order = (
        ["deliver", "deliver", "journal", "complete"]
        if crash_before_journal
        else ["deliver", "journal", "complete"]
    )
    assert order == expected_order
    return journal, queue, outbox, child, wake_id


def test_agent_intent_boot_to_cleared_report_is_exactly_once_drill(
    tmp_path: Path, monkeypatch
) -> None:
    journal, queue, outbox, child, wake_id = _write_arm_and_run(
        tmp_path,
        monkeypatch,
        door="agent",
        service_active=(True, {"state": "active"}),
    )

    terminal = journal.terminal_outcome(wake_id)
    assert terminal is not None
    assert terminal["outcome"] == "cleared"
    assert terminal["evidence"]["witness"] == "agent-intent"
    assert terminal["evidence"]["child_report"]["accepted"] is True
    assert terminal["evidence"]["child_report"]["mcp_servers"] == []
    assert terminal["evidence"]["report_acceptance"]["chat_id"] == "chat-1"
    assert terminal["evidence"]["probes"]["health_endpoint"]["ok"] is True
    assert terminal["evidence"]["probes"]["service_active"]["ok"] is True
    assert terminal["evidence"]["probes"]["mcp_tools_loaded"]["ok"] is True
    assert queue.get(wake_id) is None
    assert len(outbox.logged) == 1
    assert len(outbox.delivered) == 1
    assert outbox.logged[0] == outbox.delivered[0]
    assert "[restart-continuation] test-pilot.service: cleared" in outbox.delivered[0][1]
    assert child.requests[0].mcp_servers == []
    assert child.closed is True


def test_report_delivered_then_death_before_journal_retries_visibly_drill(
    tmp_path: Path, monkeypatch
) -> None:
    journal, queue, outbox, child, wake_id = _write_arm_and_run(
        tmp_path,
        monkeypatch,
        door="agent",
        service_active=(True, {"state": "active"}),
        crash_before_journal=True,
    )

    terminal = journal.terminal_outcome(wake_id)
    assert terminal is not None
    assert terminal["outcome"] == "cleared"
    assert queue.get(wake_id) is None
    assert len(outbox.delivered) == 2, "duplicate-visible is tolerated before terminal evidence"
    assert outbox.logged == outbox.delivered
    assert len(child.requests) == 2, "read-only probes may be repeated; terminal effects may not"
    assert all(request.mcp_servers == [] for request in child.requests)


def test_operator_witness_adverse_probe_escalates_visibly_drill(
    tmp_path: Path, monkeypatch
) -> None:
    journal, queue, outbox, _child, wake_id = _write_arm_and_run(
        tmp_path,
        monkeypatch,
        door="operator",
        service_active=(False, {"state": "inactive"}),
    )

    terminal = journal.terminal_outcome(wake_id)
    assert terminal is not None
    assert terminal["outcome"] == "escalated"
    assert terminal["evidence"]["witness"] == "operator-witness"
    assert terminal["evidence"]["probes"]["service_active"]["ok"] is False
    assert terminal["evidence"]["probes"]["service_active"]["evidence"]["state"] == "inactive"
    assert queue.get(wake_id) is None
    assert len(outbox.delivered) == 1
    assert outbox.logged[0] == outbox.delivered[0]
    assert (
        "[restart-continuation escalation] test-pilot.service: escalated" in outbox.delivered[0][1]
    )
    assert RESTART_CONTINUE_REASON not in {
        row.reason for row in queue.pending() + queue.quarantined()
    }
