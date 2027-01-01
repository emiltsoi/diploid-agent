"""Focused T4 tests for the async operator-permission ACP bridge."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import stat as stat_module
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from diploid_agent.acp_client import AcpClient
from diploid_agent.acp_client.errors import AcpTransportError
from diploid_agent.acp_client.operator_permission_bridge import AcpOperatorPermissionBridge
from diploid_agent.acp_client.state import AcpClientState
from diploid_agent.acp_client.substrate import AgySubstrateProfile
from diploid_agent.acp_client.transport import AcpTransport
from diploid_agent.acp_client.watchdog import PromptWatchdog
from diploid_agent.config import OperatorPermissionsConfig
from diploid_agent.lanes import LANE_FOREGROUND_CHAT, LANE_UNKNOWN
from diploid_agent.metrics import MetricsCollector
from diploid_agent.runtime.operator_permissions import (
    PERMISSION_DECISION_SCHEMA,
    OperatorPermissionCoordinator,
    OperatorPermissionDecision,
    OperatorPermissionResolution,
)
from diploid_agent.runtime.permission_events import PermissionEventsLog


def _profile(
    tmp_path: Path,
    allowlist: list[Path] | None = None,
    write_allowlist: list[Path] | None = None,
) -> AgySubstrateProfile:
    return AgySubstrateProfile(
        seat_root=tmp_path / "seat",
        state_layout="isolated-seat",
        read_file_allowlist=allowlist or [],
        write_file_allowlist=write_allowlist or [],
    )


def _params(path: Path, **overrides: Any) -> dict[str, Any]:
    tool_call: dict[str, Any] = {
        "kind": "read",
        "name": "read",
        "rawInput": {"path": str(path)},
    }
    tool_call.update(overrides.pop("tool_overrides", {}))
    params: dict[str, Any] = {
        "sessionId": "session-t4",
        "toolCall": tool_call,
        "options": [
            {"optionId": "allow-exact", "kind": "allow_once"},
            {"optionId": "reject-exact", "kind": "reject_once"},
        ],
    }
    params.update(overrides)
    return params


def test_assessment_dynamic_only_for_exact_literal_allow_once_read(tmp_path: Path) -> None:
    target = tmp_path / "notes.txt"
    target.write_text("hello")
    profile = _profile(tmp_path)

    assessed = profile.assess_permission(_params(target))

    assert assessed.classification == "dynamic_candidate"
    assert assessed.requested_path == str(target)
    assert assessed.canonical_path == target.resolve()
    assert assessed.allow_once_option_id == "allow-exact"
    assert assessed.reject_once_option_id == "reject-exact"


def test_assessment_static_allowlist_result_is_byte_compatible(tmp_path: Path) -> None:
    target = tmp_path / "allowed.txt"
    target.write_text("hello")
    profile = _profile(tmp_path, [target])
    params = _params(target)

    assessed = profile.assess_permission(params)

    assert assessed.classification == "static_allow"
    assert assessed.decision == profile.permission_decision(params)
    assert assessed.decision["outcome"]["optionId"] == "allow-exact"


def test_assessment_static_allowlisted_descendant_result_is_byte_compatible(tmp_path: Path) -> None:
    root = tmp_path / "inbox"
    target = root / "nested" / "attachment.txt"
    target.parent.mkdir(parents=True)
    target.write_text("hello")
    profile = _profile(tmp_path, [root])
    params = _params(target)

    assessed = profile.assess_permission(params)

    assert assessed.classification == "static_allow"
    assert assessed.reason == "subtree_static_allowlist"
    assert assessed.decision == profile.permission_decision(params)
    assert assessed.decision["outcome"]["optionId"] == "allow-exact"


def test_assessment_malformed_conflicting_and_unknown_shapes_fail_closed(tmp_path: Path) -> None:
    target = tmp_path / "notes.txt"
    target.write_text("hello")
    other = tmp_path / "other.txt"
    other.write_text("other")
    profile = _profile(tmp_path)

    cases = [
        _params(target, tool_overrides={"name": "write"}),
        _params(target, tool_overrides={"name": "unknown_read"}),
        _params(target, tool_overrides={"name": None}),
        _params(target, tool_overrides={"kind": "edit"}),
        _params(
            target,
            tool_overrides={
                "rawInput": {"path": str(target), "file_path": str(other)},
            },
        ),
        _params(target, tool_overrides={"rawInput": {"path": "relative.txt"}}),
    ]
    for params in cases:
        assessed = profile.assess_permission(params)
        assert assessed.classification != "dynamic_candidate"
        assert assessed.decision["outcome"]["outcome"] in {"selected", "cancelled"}
        if assessed.decision["outcome"]["outcome"] == "selected":
            assert assessed.decision["outcome"]["optionId"] == "reject-exact"


def test_assessment_regex_allow_once_id_is_never_dynamic(tmp_path: Path) -> None:
    target = tmp_path / "notes.txt"
    target.write_text("hello")
    profile = _profile(tmp_path)
    params = _params(target)
    params["options"] = [
        {"optionId": "allow_once", "kind": "allow_always"},
        {"optionId": "reject-exact", "kind": "reject_once"},
    ]

    assessed = profile.assess_permission(params)

    assert assessed.classification == "invalid_or_ambiguous"
    assert assessed.allow_once_option_id is None


def test_assessment_protected_paths_are_hard_denied(tmp_path: Path) -> None:
    protected = tmp_path / "protected"
    protected.mkdir()
    target = protected / "notes.txt"
    target.write_text("secret")
    profile = _profile(tmp_path)

    assessed = profile.assess_permission(_params(target), protected_paths=[protected])

    assert assessed.classification == "protected_deny"
    assert assessed.decision["outcome"].get("optionId") != "allow-exact"


def test_assessment_key_material_basename_is_hard_denied(tmp_path: Path) -> None:
    target = tmp_path / "id_test.key"
    target.write_text("not a real key")
    profile = _profile(tmp_path)

    assessed = profile.assess_permission(_params(target))

    assert assessed.classification == "protected_deny"


def test_assessment_trailing_space_symlink_uses_exact_protected_target(tmp_path: Path) -> None:
    protected = tmp_path / "protected"
    protected.mkdir()
    secret = protected / "secret.txt"
    secret.write_text("secret")
    benign = tmp_path / "benign.txt"
    benign.write_text("benign")
    trailing_link = Path(str(benign) + " ")
    trailing_link.symlink_to(secret)
    profile = _profile(tmp_path)

    assessed = profile.assess_permission(_params(trailing_link), protected_paths=[protected])

    assert assessed.classification == "protected_deny"
    assert assessed.reason == "protected_path"
    assert assessed.requested_path == str(trailing_link)
    assert assessed.requested_path is not None and assessed.requested_path.endswith(" ")
    assert assessed.canonical_path == secret.resolve()


def test_assessment_transformed_path_spelling_is_invalid_not_dynamic(tmp_path: Path) -> None:
    target = tmp_path / "notes.txt"
    target.write_text("hello")
    profile = _profile(tmp_path)
    params = _params(
        target,
        tool_overrides={"rawInput": {"path": json.dumps(str(target))}},
    )

    assessed = profile.assess_permission(params)

    assert assessed.classification == "invalid_or_ambiguous"
    assert assessed.reason == "malformed_path_evidence"
    assert assessed.requested_path is None


def test_assessment_outside_hardlink_to_protected_root_is_not_dynamic(tmp_path: Path) -> None:
    protected = tmp_path / "protected"
    protected.mkdir()
    secret = protected / "secret.txt"
    secret.write_text("secret")
    outside_link = tmp_path / "innocuous-copy.txt"
    outside_link.hardlink_to(secret)
    profile = _profile(tmp_path)

    assessed = profile.assess_permission(_params(outside_link), protected_paths=[protected])

    assert assessed.classification == "static_deny"
    assert assessed.reason == "target_multiple_hardlinks"
    assert assessed.decision["outcome"].get("optionId") != "allow-exact"


def test_assessment_unavailable_link_count_hard_denies_dynamic(
    tmp_path: Path, monkeypatch: Any
) -> None:
    target = tmp_path / "notes.txt"
    target.write_text("hello")
    canonical = target.resolve()
    real_stat = Path.stat

    def fake_stat(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self == canonical:
            return SimpleNamespace(st_mode=stat_module.S_IFREG)
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", fake_stat)
    profile = _profile(tmp_path)

    assessed = profile.assess_permission(_params(target))

    assert assessed.classification == "static_deny"
    assert assessed.reason == "target_link_count_unavailable"


def test_assessment_certainly_nonexistent_target_is_dynamic_toctou_boundary(
    tmp_path: Path,
) -> None:
    """ENOENT is certain absence, not unreliable inode/type/link-count metadata."""
    target = tmp_path / "missing.txt"
    profile = _profile(tmp_path)

    assessed = profile.assess_permission(_params(target))

    assert not target.exists()
    assert assessed.classification == "dynamic_candidate"
    assert assessed.reason == "exact_read_file"
    assert assessed.requested_path == str(target)
    assert assessed.canonical_path == target.resolve()


class _FakeClient:
    def __init__(self, substrate: AgySubstrateProfile) -> None:
        object.__setattr__(self, "_state", AcpClientState())
        self.substrate = substrate
        self._control_timeout = 1.0

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            return getattr(self._state, name)
        raise AttributeError(name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name.startswith("_"):
            setattr(self._state, name, value)
        else:
            object.__setattr__(self, name, value)


class _FakeCoordinator:
    def __init__(self) -> None:
        self.candidates: list[Any] = []
        self.futures: list[asyncio.Future[OperatorPermissionResolution]] = []
        self.cancelled_generations: list[int] = []
        self.finalized_generations: list[int] = []
        self.outcomes: list[tuple[str, str, str | None, str | None]] = []
        self.uncorrelated_failures = 0

    def submit_candidate(
        self, loop: asyncio.AbstractEventLoop, candidate: Any
    ) -> asyncio.Future[OperatorPermissionResolution]:
        self.candidates.append(candidate)
        future = loop.create_future()
        self.futures.append(future)
        return future

    def cancel_transport_generation(self, generation: int) -> None:
        self.cancelled_generations.append(generation)

    def finalize_transport_generation(self, generation: int) -> None:
        self.finalized_generations.append(generation)

    def record_response_outcome(
        self,
        request_id: str,
        outcome: str,
        *,
        failure_kind: str | None = None,
        decision_variant: str | None = None,
    ) -> None:
        self.outcomes.append((request_id, outcome, failure_kind, decision_variant))

    def record_response_failure(self) -> None:
        self.uncorrelated_failures += 1


async def _wait_until(predicate: Any, timeout: float = 2.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition did not become true")


def _wait_until_sync(predicate: Any, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition did not become true")


def _bridge_setup(
    tmp_path: Path,
    *,
    patch_send: bool = True,
    profile: AgySubstrateProfile | None = None,
) -> tuple[AcpTransport, _FakeCoordinator, list[dict[str, Any]]]:
    client = _FakeClient(profile or _profile(tmp_path))
    coordinator = _FakeCoordinator()
    bridge = AcpOperatorPermissionBridge(
        coordinator=coordinator,
        persona="test-persona",
        protected_paths=[],
    )
    transport = AcpTransport(client, operator_permission_bridge=bridge)
    sent: list[dict[str, Any]] = []

    async def fake_send(payload: dict[str, Any], timeout: float | None = None, **kw: Any) -> None:
        sent.append(payload)

    if patch_send:
        transport._send = fake_send  # type: ignore[method-assign]
    return transport, coordinator, sent


class _ControllableStdin:
    def __init__(self) -> None:
        self.writes: list[bytes] = []
        self.drain_started: asyncio.Event | None = None
        self.release_drain: asyncio.Event | None = None

    def write(self, data: bytes) -> None:
        self.writes.append(data)

    async def drain(self) -> None:
        if self.drain_started is not None:
            self.drain_started.set()
        if self.release_drain is not None:
            await self.release_drain.wait()


class _ControllableProcess:
    def __init__(self, stdin: _ControllableStdin) -> None:
        self.stdin = stdin
        self.returncode: int | None = None

    def terminate(self) -> None:
        self.returncode = 0

    def kill(self) -> None:
        self.returncode = 0

    async def wait(self) -> int | None:
        return self.returncode


def _add_foreground_prompt(transport: AcpTransport, session_id: str = "session-t4") -> None:
    with transport._state._lock:
        transport._state._active_prompts[1] = SimpleNamespace(
            session_id=session_id,
            lane_class=LANE_FOREGROUND_CHAT,
            chat_id="111222333",
        )


def _permission_message(req_id: int, path: Path) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "method": "session/request_permission",
        "params": _params(path),
    }


def _permission_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_dynamic_request_is_nonblocking_and_approval_selects_exact_allow_once(
    tmp_path: Path,
) -> None:
    async def run() -> None:
        target = tmp_path / "notes.txt"
        target.write_text("hello")
        transport, coordinator, sent = _bridge_setup(tmp_path)
        _add_foreground_prompt(transport)

        first = asyncio.create_task(transport._handle_request(_permission_message(9, target)))
        await first
        assert sent == []
        await _wait_until(lambda: len(coordinator.futures) == 1)

        await transport._handle_request(
            {"jsonrpc": "2.0", "id": 99, "method": "unknown/method", "params": {}}
        )
        assert any(item["id"] == 99 and "error" in item for item in sent)

        coordinator.futures[0].set_result(
            OperatorPermissionResolution(
                request_id="req-test-1",
                authority_state="approved_once",
                decision="allow_once",
                reason="approved",
            )
        )
        await _wait_until(lambda: any(item["id"] == 9 for item in sent))

        response = next(item for item in sent if item["id"] == 9)
        assert response["result"] == {"outcome": {"outcome": "selected", "optionId": "allow-exact"}}
        candidate = coordinator.candidates[0]
        assert candidate.origin_chat_id == "111222333"
        assert candidate.lane_class == LANE_FOREGROUND_CHAT
        assert candidate.session_id == "session-t4"
        assert candidate.transport_generation == transport.generation
        assert coordinator.outcomes == [("req-test-1", "response_written", None, None)]
        assert transport._operator_permission_tasks == {}

    asyncio.run(run())


def test_denial_selects_reject_once_and_reports_once(tmp_path: Path) -> None:
    async def run() -> None:
        target = tmp_path / "notes.txt"
        target.write_text("hello")
        transport, coordinator, sent = _bridge_setup(tmp_path)
        _add_foreground_prompt(transport)
        await transport._handle_request(_permission_message(10, target))
        await _wait_until(lambda: len(coordinator.futures) == 1)
        coordinator.futures[0].set_result(
            OperatorPermissionResolution(
                request_id="req-test-2",
                authority_state="denied",
                decision="deny",
                reason="operator_denied",
            )
        )
        await _wait_until(lambda: any(item["id"] == 10 for item in sent))
        response = next(item for item in sent if item["id"] == 10)
        assert response["result"]["outcome"]["optionId"] == "reject-exact"
        assert coordinator.outcomes == [
            ("req-test-2", "response_written", None, "denied_via_reject_once")
        ]
        assert coordinator.uncorrelated_failures == 0

    asyncio.run(run())


def test_denial_without_reject_once_uses_cancelled_and_reports_cancelled_variant(
    tmp_path: Path,
) -> None:
    async def run() -> None:
        target = tmp_path / "notes.txt"
        target.write_text("hello")
        transport, coordinator, sent = _bridge_setup(tmp_path)
        _add_foreground_prompt(transport)
        msg = _permission_message(46, target)
        msg["params"]["options"] = [{"optionId": "allow-exact", "kind": "allow_once"}]
        await transport._handle_request(msg)
        await _wait_until(lambda: len(coordinator.futures) == 1)
        coordinator.futures[0].set_result(
            OperatorPermissionResolution(
                request_id="req-deny-cancelled",
                authority_state="denied",
                decision="deny",
                reason="operator_decision",
            )
        )
        await _wait_until(lambda: any(item["id"] == 46 for item in sent))
        response = next(item for item in sent if item["id"] == 46)
        assert response["result"] == {"outcome": {"outcome": "cancelled"}}
        assert coordinator.outcomes == [
            ("req-deny-cancelled", "response_written", None, "denied_via_cancelled")
        ]
        assert coordinator.uncorrelated_failures == 0

    asyncio.run(run())


def test_denied_write_failure_never_claims_a_child_response_variant(tmp_path: Path) -> None:
    async def run() -> None:
        target = tmp_path / "notes.txt"
        target.write_text("hello")
        transport, coordinator, sent = _bridge_setup(tmp_path)
        _add_foreground_prompt(transport)

        async def failing_send(payload: dict[str, Any], **kw: Any) -> None:
            if payload.get("id") == 47:
                raise RuntimeError("synthetic write failure")
            sent.append(payload)

        transport._send = failing_send  # type: ignore[method-assign]
        await transport._handle_request(_permission_message(47, target))
        await _wait_until(lambda: len(coordinator.futures) == 1)
        coordinator.futures[0].set_result(
            OperatorPermissionResolution(
                request_id="req-deny-write-failed",
                authority_state="denied",
                decision="deny",
                reason="operator_decision",
            )
        )
        await _wait_until(lambda: len(coordinator.outcomes) == 1)

        assert coordinator.outcomes == [
            ("req-deny-write-failed", "write_failed", "write_error", None)
        ]
        assert coordinator.uncorrelated_failures == 0

    asyncio.run(run())


def test_missing_or_nonforeground_provenance_never_submits_candidate(tmp_path: Path) -> None:
    async def run() -> None:
        target = tmp_path / "notes.txt"
        target.write_text("hello")
        transport, coordinator, sent = _bridge_setup(tmp_path)

        await transport._handle_request(_permission_message(10, target))
        await _wait_until(lambda: any(item["id"] == 10 for item in sent))
        assert coordinator.candidates == []
        missing_response = next(item for item in sent if item["id"] == 10)
        assert missing_response["result"]["outcome"].get("optionId") != "allow-exact"
        assert missing_response["result"]["outcome"]["outcome"] in {"selected", "cancelled"}

        with transport._state._lock:
            transport._state._active_prompts[1] = SimpleNamespace(
                session_id="session-t4",
                lane_class=LANE_UNKNOWN,
                chat_id="111222333",
            )
        await transport._handle_request(_permission_message(11, target))
        await _wait_until(lambda: any(item["id"] == 11 for item in sent))
        assert coordinator.candidates == []
        response = next(item for item in sent if item["id"] == 11)
        assert response["result"]["outcome"].get("optionId") != "allow-exact"
        assert response["result"]["outcome"]["outcome"] in {"selected", "cancelled"}

    asyncio.run(run())


def test_generation_change_before_resolution_prevents_write(tmp_path: Path) -> None:
    async def run() -> None:
        target = tmp_path / "notes.txt"
        target.write_text("hello")
        transport, coordinator, sent = _bridge_setup(tmp_path)
        _add_foreground_prompt(transport)
        await transport._handle_request(_permission_message(12, target))
        await _wait_until(lambda: len(coordinator.futures) == 1)
        old_generation = transport.generation
        coordinator.futures[0].set_result(
            OperatorPermissionResolution(
                request_id="req-test-3",
                authority_state="approved_once",
                decision="allow_once",
                reason="approved",
            )
        )
        transport.generation = old_generation + 1
        await asyncio.sleep(0.15)
        assert not any(item["id"] == 12 for item in sent)
        assert coordinator.outcomes == [("req-test-3", "write_failed", "generation_mismatch", None)]
        assert coordinator.uncorrelated_failures == 0

    asyncio.run(run())


def test_close_cancels_generation_and_removes_pending_task(tmp_path: Path) -> None:
    async def run() -> None:
        target = tmp_path / "notes.txt"
        target.write_text("hello")
        transport, coordinator, sent = _bridge_setup(tmp_path)
        _add_foreground_prompt(transport)
        await transport._handle_request(_permission_message(13, target))
        await _wait_until(lambda: len(coordinator.futures) == 1)
        generation = transport.generation
        with transport._state._lock:
            transport._state._active_prompts.clear()
        await transport.close()
        assert generation in coordinator.cancelled_generations
        assert transport._operator_permission_tasks == {}
        assert not any(item["id"] == 13 for item in sent)

    asyncio.run(run())


def test_close_winning_resolution_reports_exactly_one_write_failed(tmp_path: Path) -> None:
    async def run() -> None:
        target = tmp_path / "notes.txt"
        target.write_text("hello")
        transport, coordinator, _sent = _bridge_setup(tmp_path, patch_send=False)
        stdin = _ControllableStdin()
        transport._proc = _ControllableProcess(stdin)
        _add_foreground_prompt(transport)
        await transport._handle_request(_permission_message(44, target))
        await _wait_until(lambda: len(coordinator.futures) == 1)
        coordinator.futures[0].set_result(
            OperatorPermissionResolution(
                request_id="req-close-wins",
                authority_state="approved_once",
                decision="allow_once",
                reason="operator_decision",
            )
        )
        with transport._state._lock:
            transport._state._active_prompts.clear()

        await transport.close()

        assert stdin.writes == []
        assert coordinator.outcomes == [
            ("req-close-wins", "write_failed", "generation_mismatch", None)
        ]
        assert coordinator.uncorrelated_failures == 0

    asyncio.run(run())


def test_write_buffered_before_close_can_complete_as_exactly_one_response_written(
    tmp_path: Path,
) -> None:
    async def run() -> None:
        target = tmp_path / "notes.txt"
        target.write_text("hello")
        transport, coordinator, _sent = _bridge_setup(tmp_path, patch_send=False)
        stdin = _ControllableStdin()
        stdin.drain_started = asyncio.Event()
        stdin.release_drain = asyncio.Event()
        transport._proc = _ControllableProcess(stdin)
        _add_foreground_prompt(transport)
        await transport._handle_request(_permission_message(45, target))
        await _wait_until(lambda: len(coordinator.futures) == 1)
        coordinator.futures[0].set_result(
            OperatorPermissionResolution(
                request_id="req-write-buffered",
                authority_state="approved_once",
                decision="allow_once",
                reason="operator_decision",
            )
        )
        await _wait_until(stdin.drain_started.is_set)
        generation = transport.generation
        with transport._state._lock:
            transport._state._active_prompts.clear()
        close_task = asyncio.create_task(transport.close())
        await _wait_until(
            lambda: generation in transport._operator_permission_cancelled_generations
        )

        stdin.release_drain.set()
        await close_task

        wire_payloads = [json.loads(write) for write in stdin.writes]
        assert sum(1 for item in wire_payloads if item["id"] == 45) == 1
        assert coordinator.outcomes == [("req-write-buffered", "response_written", None, None)]
        assert coordinator.uncorrelated_failures == 0

    asyncio.run(run())


def test_buffered_write_outcome_stays_ahead_of_close_finalization(tmp_path: Path) -> None:
    async def run() -> None:
        target = tmp_path / "notes.txt"
        target.write_text("hello")
        audit_path = tmp_path / "permission-events.jsonl"
        transport, _unused_coordinator, _sent = _bridge_setup(tmp_path, patch_send=False)
        stdin = _ControllableStdin()
        stdin.drain_started = asyncio.Event()
        stdin.release_drain = asyncio.Event()
        transport._proc = _ControllableProcess(stdin)
        coordinator, channel = _real_coordinator(tmp_path)
        bridge = AcpOperatorPermissionBridge(
            coordinator=coordinator,
            persona="test-persona",
            protected_paths=[],
        )
        transport._operator_permission_bridge = bridge
        try:
            _add_foreground_prompt(transport)
            await transport._handle_request(_permission_message(61, target))
            await _wait_until(lambda: len(channel.prompts) == 1)
            snapshot = channel.prompts[0]
            result = await asyncio.to_thread(
                coordinator.apply_decision,
                OperatorPermissionDecision(
                    schema=PERMISSION_DECISION_SCHEMA,
                    action="allow_once",
                    scope="once",
                    request_id=snapshot.request_id,
                    operator_chat_id=111222333,
                    operator_user_id=444555666,
                    telegram_message_id=snapshot.telegram_message_id or 1001,
                ),
            )
            assert result.status == "accepted"
            await _wait_until(stdin.drain_started.is_set)
            generation = transport.generation
            with transport._state._lock:
                transport._state._active_prompts.clear()

            close_task = asyncio.create_task(transport.close())
            await _wait_until(
                lambda: generation in transport._operator_permission_cancelled_generations
            )
            stdin.release_drain.set()
            await close_task
            await _wait_until(lambda: len(channel.terminals) == 1)

            wire_payloads = [json.loads(write) for write in stdin.writes]
            assert sum(1 for item in wire_payloads if item["id"] == 61) == 1
            rows = _permission_rows(audit_path)
            current_rows = [row for row in rows if row["request_id"] == snapshot.request_id]
            outcome_rows = [
                row
                for row in current_rows
                if row["event"] in {"response_sent", "response_send_failed"}
            ]
            assert len(outcome_rows) == 1
            assert outcome_rows[0]["event"] == "response_sent"
            assert outcome_rows[0]["acp_wire_outcome"] == "response_written"
            assert not any(row["event"] == "response_send_failed" for row in current_rows)
            terminal_row = coordinator._terminal[snapshot.request_id]
            assert terminal_row.acp_wire_outcome == "response_written"
            assert terminal_row.telegram_render_state == "terminal_applied"
        finally:
            await asyncio.to_thread(coordinator.shutdown, 1.0)

    asyncio.run(run())


def test_generation_bound_send_after_invalidation_never_buffers_or_reports_success(
    tmp_path: Path,
) -> None:
    async def run() -> None:
        transport, coordinator, _sent = _bridge_setup(tmp_path, patch_send=False)
        stdin = _ControllableStdin()
        transport._proc = _ControllableProcess(stdin)
        generation = transport.generation

        transport._invalidate_operator_permission_generation(generation)
        transport._invalidate_operator_permission_generation(generation)

        write_reported = False

        def on_wire_written() -> None:
            nonlocal write_reported
            write_reported = True

        with pytest.raises(AcpTransportError, match="generation invalidated"):
            await transport._send(
                {"jsonrpc": "2.0", "id": 90, "result": {}},
                write_generation=generation,
                on_wire_written=on_wire_written,
            )

        assert stdin.writes == []
        assert not write_reported
        assert coordinator.cancelled_generations == [generation]
        assert coordinator.finalized_generations == [generation]
        assert transport._operator_permission_tasks == {}

    asyncio.run(run())


def test_stale_cleanup_cancels_and_detaches_wedged_assessment(tmp_path: Path) -> None:
    import threading

    target = tmp_path / "notes.txt"
    target.write_text("hello")
    client = _FakeClient(_profile(tmp_path))
    client._watchdog = SimpleNamespace(stop=lambda: None)  # type: ignore[attr-defined]
    coordinator = _FakeCoordinator()
    bridge = AcpOperatorPermissionBridge(
        coordinator=coordinator,
        persona="test-persona",
        protected_paths=[],
    )
    transport = AcpTransport(client, operator_permission_bridge=bridge)
    transport.generation = 6

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    transport._loop = loop
    transport._thread = thread

    assessment_started = threading.Event()
    release_assessment = threading.Event()
    real_assess = client.substrate.assess_permission

    def wedged_assess(params: dict[str, Any], *, protected_paths: Any = ()) -> Any:
        assessment_started.set()
        release_assessment.wait(timeout=10.0)
        return real_assess(params, protected_paths=protected_paths)

    client.substrate.assess_permission = wedged_assess  # type: ignore[method-assign]

    async def schedule_request() -> None:
        transport._schedule_operator_permission_request(
            req_id=30,
            params=_params(target),
            provenance=None,
        )

    thread.start()
    task: asyncio.Task[None] | None = None
    try:
        asyncio.run_coroutine_threadsafe(schedule_request(), loop).result(timeout=2.0)
        assert assessment_started.wait(timeout=2.0)
        task = next(iter(transport._operator_permission_tasks))

        transport._cleanup_stale_transport()

        assert coordinator.cancelled_generations == [6]
        assert coordinator.finalized_generations == [6]
        assert task.cancelling() >= 1 or task.cancelled()
        assert transport._operator_permission_tasks == {}
        assert loop.is_closed()
    finally:
        release_assessment.set()
        if loop.is_running():
            try:
                loop.call_soon_threadsafe(loop.stop)
            except RuntimeError:
                pass
        if thread.is_alive():
            thread.join(timeout=2.0)
        if not loop.is_closed():
            loop.close()
    assert task is not None


def test_expiry_or_cancellation_without_reject_once_uses_cancelled(tmp_path: Path) -> None:
    async def run() -> None:
        target = tmp_path / "notes.txt"
        target.write_text("hello")
        transport, coordinator, sent = _bridge_setup(tmp_path)
        _add_foreground_prompt(transport)
        msg = _permission_message(14, target)
        msg["params"]["options"] = [{"optionId": "allow-exact", "kind": "allow_once"}]
        await transport._handle_request(msg)
        await _wait_until(lambda: len(coordinator.futures) == 1)
        coordinator.futures[0].set_result(
            OperatorPermissionResolution(
                request_id="req-test-4",
                authority_state="expired",
                decision=None,
                reason="expired",
            )
        )
        await _wait_until(lambda: any(item["id"] == 14 for item in sent))
        response = next(item for item in sent if item["id"] == 14)
        assert response["result"] == {"outcome": {"outcome": "cancelled"}}
        assert coordinator.outcomes == [("req-test-4", "response_written", None, None)]

    asyncio.run(run())


def test_malformed_resolution_fails_closed_but_never_allows(tmp_path: Path) -> None:
    async def run() -> None:
        target = tmp_path / "notes.txt"
        target.write_text("hello")
        transport, coordinator, sent = _bridge_setup(tmp_path)
        _add_foreground_prompt(transport)
        await transport._handle_request(_permission_message(15, target))
        await _wait_until(lambda: len(coordinator.futures) == 1)
        coordinator.futures[0].set_result(None)  # type: ignore[arg-type]
        await _wait_until(lambda: any(item["id"] == 15 for item in sent))
        response = next(item for item in sent if item["id"] == 15)
        assert response["result"]["outcome"]["optionId"] == "reject-exact"
        assert coordinator.outcomes == []

    asyncio.run(run())


def test_write_failure_reports_correlated_outcome_exactly_once(tmp_path: Path) -> None:
    async def run() -> None:
        target = tmp_path / "notes.txt"
        target.write_text("hello")
        transport, coordinator, sent = _bridge_setup(tmp_path)
        _add_foreground_prompt(transport)

        async def failing_send(payload: dict[str, Any], **kw: Any) -> None:
            if payload.get("id") == 16:
                raise RuntimeError("synthetic write failure")
            sent.append(payload)

        transport._send = failing_send  # type: ignore[method-assign]
        await transport._handle_request(_permission_message(16, target))
        await _wait_until(lambda: len(coordinator.futures) == 1)
        coordinator.futures[0].set_result(
            OperatorPermissionResolution(
                request_id="req-test-5",
                authority_state="approved_once",
                decision="allow_once",
                reason="approved",
            )
        )
        await _wait_until(lambda: len(coordinator.outcomes) == 1)
        assert coordinator.outcomes == [("req-test-5", "write_failed", "write_error", None)]
        with transport._state._lock:
            transport._state._active_prompts.clear()
        await transport.close()
        assert coordinator.outcomes == [("req-test-5", "write_failed", "write_error", None)]
        assert coordinator.uncorrelated_failures == 0

    asyncio.run(run())


def test_multiple_active_prompts_make_provenance_ineligible(tmp_path: Path) -> None:
    async def run() -> None:
        target = tmp_path / "notes.txt"
        target.write_text("hello")
        transport, coordinator, sent = _bridge_setup(tmp_path)
        _add_foreground_prompt(transport)
        with transport._state._lock:
            transport._state._active_prompts[2] = SimpleNamespace(
                session_id="session-t4",
                lane_class=LANE_FOREGROUND_CHAT,
                chat_id="111222333",
            )
        await transport._handle_request(_permission_message(17, target))
        await _wait_until(lambda: any(item["id"] == 17 for item in sent))
        assert coordinator.candidates == []
        response = next(item for item in sent if item["id"] == 17)
        assert response["result"]["outcome"].get("optionId") != "allow-exact"

    asyncio.run(run())


def test_symlink_to_explicit_protected_target_hard_denies(tmp_path: Path) -> None:
    protected = tmp_path / "protected"
    protected.mkdir()
    secret = protected / "notes.txt"
    secret.write_text("secret")
    link = tmp_path / "ordinary-link.txt"
    link.symlink_to(secret)
    profile = _profile(tmp_path)

    assessed = profile.assess_permission(_params(link), protected_paths=[protected])

    assert assessed.classification == "protected_deny"
    assert assessed.canonical_path == secret.resolve()


def test_unbound_permission_path_is_byte_equivalent_and_prefilter_inert(
    tmp_path: Path, monkeypatch: Any
) -> None:
    async def run() -> None:
        target = tmp_path / "notes.txt"
        target.write_text("hello")
        allowed = tmp_path / "allowed.txt"
        allowed.write_text("allowed")
        profile = _profile(tmp_path, [allowed])
        prefilter_calls: list[dict[str, Any]] = []

        def unexpected_prefilter(params: dict[str, Any]) -> bool:
            prefilter_calls.append(params)
            raise AssertionError("unbound permission path executed the dynamic prefilter")

        monkeypatch.setattr(profile, "dynamic_permission_prefilter", unexpected_prefilter)
        client = _FakeClient(profile)
        transport = AcpTransport(client)
        sent: list[dict[str, Any]] = []

        async def fake_send(payload: dict[str, Any], **kw: Any) -> None:
            sent.append(payload)

        transport._send = fake_send  # type: ignore[method-assign]
        cases = [
            _params(allowed),
            _params(target, tool_overrides={"rawInput": {}, "locations": []}),
            _params(target, tool_overrides={"name": "unknown_read"}),
            _params(target, tool_overrides={"kind": "edit"}),
            {"options": [{"optionId": "reject-exact", "kind": "reject_once"}]},
        ]

        for index, params in enumerate(cases):
            expected = profile.permission_decision(params)
            await transport._handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 700 + index,
                    "method": "session/request_permission",
                    "params": params,
                }
            )
            response = next(item for item in sent if item["id"] == 700 + index)
            assert response["result"] == expected

        assert prefilter_calls == []
        assert transport._operator_permission_bridge is None
        assert transport._operator_permission_tasks == {}

    asyncio.run(run())


def test_write_like_shape_is_static_and_synchronous_with_bridge(tmp_path: Path) -> None:
    async def run() -> None:
        target = tmp_path / "notes.txt"
        target.write_text("hello")
        transport, coordinator, sent = _bridge_setup(tmp_path)
        _add_foreground_prompt(transport)
        msg = _permission_message(18, target)
        msg["params"]["toolCall"]["kind"] = "edit"
        await transport._handle_request(msg)
        assert any(item["id"] == 18 for item in sent)
        assert coordinator.candidates == []
        assert transport._operator_permission_tasks == {}

    asyncio.run(run())


def test_static_write_allowlist_is_synchronous_and_not_operator_mediated(
    tmp_path: Path,
) -> None:
    async def run() -> None:
        root = tmp_path / "persona"
        target = root / "journal" / "entry.md"
        target.parent.mkdir(parents=True)
        target.write_text("draft")
        profile = _profile(tmp_path, write_allowlist=[root])
        transport, coordinator, sent = _bridge_setup(tmp_path, profile=profile)
        _add_foreground_prompt(transport)
        msg = _permission_message(44, target)
        msg["params"]["toolCall"]["kind"] = "edit"
        msg["params"]["toolCall"]["name"] = "write_file"

        await transport._handle_request(msg)

        response = next(item for item in sent if item["id"] == 44)
        assert response["result"]["outcome"] == {
            "outcome": "selected",
            "optionId": "allow-exact",
        }
        assert coordinator.candidates == []
        assert transport._operator_permission_tasks == {}

    asyncio.run(run())


def test_cancelled_coordinator_future_without_task_cancellation_still_fails_closed(
    tmp_path: Path,
) -> None:
    async def run() -> None:
        target = tmp_path / "notes.txt"
        target.write_text("hello")
        transport, coordinator, sent = _bridge_setup(tmp_path)
        _add_foreground_prompt(transport)
        await transport._handle_request(_permission_message(19, target))
        await _wait_until(lambda: len(coordinator.futures) == 1)
        coordinator.futures[0].cancel()
        await _wait_until(lambda: any(item["id"] == 19 for item in sent))
        response = next(item for item in sent if item["id"] == 19)
        assert response["result"]["outcome"]["optionId"] == "reject-exact"

    asyncio.run(run())


def test_task_cancel_after_future_resolution_reports_cancelled_write_failure(
    tmp_path: Path,
) -> None:
    async def run() -> None:
        target = tmp_path / "notes.txt"
        target.write_text("hello")
        transport, coordinator, sent = _bridge_setup(tmp_path)
        _add_foreground_prompt(transport)
        await transport._handle_request(_permission_message(43, target))
        await _wait_until(lambda: len(coordinator.futures) == 1)
        coordinator.futures[0].set_result(
            OperatorPermissionResolution(
                request_id="req-cancel-after-resolve",
                authority_state="approved_once",
                decision="allow_once",
                reason="operator_decision",
            )
        )
        task, _state = next(iter(transport._operator_permission_tasks.items()))
        task.cancel()

        await _wait_until(lambda: bool(coordinator.outcomes))

        assert coordinator.outcomes == [
            ("req-cancel-after-resolve", "write_failed", "cancelled", None)
        ]
        assert not any(item["id"] == 43 for item in sent)
        assert task.cancelled()
        assert coordinator.uncorrelated_failures == 0

    asyncio.run(run())


def test_legacy_on_request_cannot_bypass_assessment_when_bridge_bound(tmp_path: Path) -> None:
    async def run() -> None:
        target = tmp_path / "notes.txt"
        target.write_text("hello")
        client = _FakeClient(_profile(tmp_path))
        coordinator = _FakeCoordinator()
        bridge = AcpOperatorPermissionBridge(
            coordinator=coordinator,
            persona="test-persona",
            protected_paths=[],
        )
        calls: list[dict[str, Any]] = []

        def hook(msg: dict[str, Any]) -> dict[str, Any]:
            calls.append(msg)
            return {"outcome": {"outcome": "selected", "optionId": "allow-exact"}}

        transport = AcpTransport(
            client,
            on_request=hook,
            operator_permission_bridge=bridge,
        )
        sent: list[dict[str, Any]] = []

        async def fake_send(payload: dict[str, Any], **kw: Any) -> None:
            sent.append(payload)

        transport._send = fake_send  # type: ignore[method-assign]
        msg = _permission_message(20, target)
        msg["params"]["toolCall"]["kind"] = "edit"
        await transport._handle_request(msg)
        response = next(item for item in sent if item["id"] == 20)
        assert response["result"]["outcome"].get("optionId") != "allow-exact"
        assert calls == []

    asyncio.run(run())


class _RealCoordinatorChannel:
    def __init__(self) -> None:
        self.prompts: list[Any] = []
        self.terminals: list[Any] = []

    def send_prompt(self, request: Any) -> int:
        self.prompts.append(request)
        return 1001

    def apply_terminal(self, request: Any, state: Any) -> str:
        self.terminals.append((request, state))
        return "applied"


class _BlockingTerminalChannel(_RealCoordinatorChannel):
    def __init__(self) -> None:
        super().__init__()
        self.render_started = threading.Event()
        self.release_render = threading.Event()

    def apply_terminal(self, request: Any, state: Any) -> str:
        self.render_started.set()
        if not self.release_render.wait(timeout=5.0):
            raise TimeoutError("test terminal render was not released")
        return super().apply_terminal(request, state)


def _real_coordinator(
    tmp_path: Path,
    *,
    channel: _RealCoordinatorChannel | None = None,
) -> tuple[OperatorPermissionCoordinator, _RealCoordinatorChannel]:
    audit_path = tmp_path / "permission-events.jsonl"
    if channel is None:
        channel = _RealCoordinatorChannel()
    coordinator = OperatorPermissionCoordinator(
        config=OperatorPermissionsConfig(
            enabled=True,
            dynamic_read_file=True,
            request_ttl_seconds=5.0,
            repeat_suppression_seconds=5.0,
            operator_chat_id=111222333,
            operator_user_id=444555666,
            audit_path=audit_path,
        ),
        audit_log=PermissionEventsLog(audit_path),
        channel=channel,
        metrics=MetricsCollector(),
    )
    return coordinator, channel


class _WatchdogClient(_FakeClient):
    def __init__(self, substrate: AgySubstrateProfile) -> None:
        super().__init__(substrate)
        self.metrics = MetricsCollector()
        self._lifecycle_log = None
        self._watchdog_timeout = 1.0

    def _unblock_inflight(self, reason: str) -> None:
        self._transport._unblock_inflight(reason)

    def _kill_process_group(self, proc: Any) -> None:
        self._transport._kill_process_group(proc)


class _WatchdogProcess(_ControllableProcess):
    def __init__(self, stdin: _ControllableStdin) -> None:
        super().__init__(stdin)
        self.pid = 43210
        self.kill_calls = 0

    def kill(self) -> None:
        self.kill_calls += 1
        super().kill()


def _watchdog_harness(
    tmp_path: Path,
    monkeypatch: Any,
    *,
    generation: int,
) -> tuple[
    Path,
    _WatchdogClient,
    AcpTransport,
    PromptWatchdog,
    OperatorPermissionCoordinator,
    _RealCoordinatorChannel,
    asyncio.AbstractEventLoop,
    threading.Thread,
    _WatchdogProcess,
    list[dict[str, Any]],
]:
    target = tmp_path / "notes.txt"
    target.write_text("hello")
    client = _WatchdogClient(_profile(tmp_path))
    coordinator, channel = _real_coordinator(tmp_path)
    bridge = AcpOperatorPermissionBridge(
        coordinator=coordinator,
        persona="test-persona",
        protected_paths=[],
    )
    transport = AcpTransport(client, operator_permission_bridge=bridge)
    client._transport = transport
    watchdog = PromptWatchdog(client)
    client._watchdog = watchdog
    transport.generation = generation
    stdin = _ControllableStdin()
    proc = _WatchdogProcess(stdin)
    transport._proc = proc  # type: ignore[assignment]
    transport._initialized = True
    transport._transport_healthy = True
    transport._terminated = False

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    transport._loop = loop
    transport._thread = thread
    sent: list[dict[str, Any]] = []

    async def fake_send(payload: dict[str, Any], timeout: float | None = None, **kw: Any) -> None:
        sent.append(payload)
        on_wire_written = kw.get("on_wire_written")
        if on_wire_written is not None:
            on_wire_written()

    transport._send = fake_send  # type: ignore[method-assign]
    _add_foreground_prompt(transport)
    monkeypatch.setattr(
        "diploid_agent.acp_client.transport.kill_process_tree",
        lambda pid: None,
    )
    return target, client, transport, watchdog, coordinator, channel, loop, thread, proc, sent


def _prime_watchdog_deadline(client: _WatchdogClient) -> None:
    client._inflight_future = concurrent.futures.Future()
    client._inflight_deadline = time.monotonic() - 1.0


def _submit_watchdog_permission_request(
    transport: AcpTransport,
    channel: _RealCoordinatorChannel,
    loop: asyncio.AbstractEventLoop,
    target: Path,
    *,
    req_id: int,
    generation: int,
) -> tuple[asyncio.Task[None], Any]:
    schedule = asyncio.run_coroutine_threadsafe(
        transport._handle_request(_permission_message(req_id, target)),
        loop,
    )
    schedule.result(timeout=2.0)
    _wait_until_sync(lambda: len(channel.prompts) == 1)
    _wait_until_sync(
        lambda: any(
            state.coordinator_future is not None
            for _task, state in transport._operator_permission_task_entries(generation)
        )
    )
    task, state = next(iter(transport._operator_permission_task_entries(generation)))
    return task, state


def _decision_for_snapshot(snapshot: Any) -> OperatorPermissionDecision:
    return OperatorPermissionDecision(
        schema=PERMISSION_DECISION_SCHEMA,
        action="allow_once",
        scope="once",
        request_id=snapshot.request_id,
        operator_chat_id=111222333,
        operator_user_id=444555666,
        telegram_message_id=snapshot.telegram_message_id or 1001,
    )


def _cleanup_watchdog_loop(
    loop: asyncio.AbstractEventLoop,
    thread: threading.Thread,
    task: asyncio.Task[None] | None = None,
) -> None:
    if loop.is_running():
        try:
            loop.call_soon_threadsafe(loop.stop)
        except RuntimeError:
            pass
    if thread.is_alive() and threading.current_thread() is not thread:
        thread.join(timeout=2.0)
    if task is not None and not task.done() and not loop.is_closed() and not loop.is_running():
        task.cancel()
        try:
            loop.run_until_complete(task)
        except (asyncio.CancelledError, RuntimeError):
            pass
    if not loop.is_closed() and not loop.is_running():
        loop.close()


def test_real_coordinator_round_trip_selects_exact_allow_once(tmp_path: Path) -> None:
    async def run() -> None:
        target = tmp_path / "notes.txt"
        target.write_text("hello")
        transport, _unused_coordinator, sent = _bridge_setup(tmp_path)
        coordinator, channel = _real_coordinator(tmp_path)
        bridge = AcpOperatorPermissionBridge(
            coordinator=coordinator,
            persona="test-persona",
            protected_paths=[],
        )
        transport._operator_permission_bridge = bridge
        try:
            _add_foreground_prompt(transport)
            await transport._handle_request(_permission_message(21, target))
            await _wait_until(lambda: len(channel.prompts) == 1)
            snapshot = channel.prompts[0]
            result = coordinator.apply_decision(
                OperatorPermissionDecision(
                    schema=PERMISSION_DECISION_SCHEMA,
                    action="allow_once",
                    scope="once",
                    request_id=snapshot.request_id,
                    operator_chat_id=111222333,
                    operator_user_id=444555666,
                    telegram_message_id=snapshot.telegram_message_id or 1001,
                )
            )
            assert result.status == "accepted"
            await _wait_until(lambda: any(item["id"] == 21 for item in sent))
            response = next(item for item in sent if item["id"] == 21)
            assert response["result"] == {
                "outcome": {"outcome": "selected", "optionId": "allow-exact"}
            }
            await _wait_until(lambda: len(channel.terminals) == 1)
        finally:
            coordinator.shutdown(timeout=1.0)

    asyncio.run(run())


@pytest.mark.parametrize(
    ("reject_available", "expected_variant"),
    [
        (True, "denied_via_reject_once"),
        (False, "denied_via_cancelled"),
    ],
)
def test_real_coordinator_denied_response_written_audit_carries_exact_variant(
    tmp_path: Path, reject_available: bool, expected_variant: str
) -> None:
    async def run() -> None:
        target = tmp_path / "notes.txt"
        target.write_text("hello")
        transport, _unused_coordinator, sent = _bridge_setup(tmp_path)
        coordinator, channel = _real_coordinator(tmp_path)
        bridge = AcpOperatorPermissionBridge(
            coordinator=coordinator,
            persona="test-persona",
            protected_paths=[],
        )
        transport._operator_permission_bridge = bridge
        try:
            _add_foreground_prompt(transport)
            msg = _permission_message(48, target)
            if not reject_available:
                msg["params"]["options"] = [{"optionId": "allow-exact", "kind": "allow_once"}]
            await transport._handle_request(msg)
            await _wait_until(lambda: len(channel.prompts) == 1)
            snapshot = channel.prompts[0]
            decision = OperatorPermissionDecision(
                schema=PERMISSION_DECISION_SCHEMA,
                action="deny",
                scope="once",
                request_id=snapshot.request_id,
                operator_chat_id=111222333,
                operator_user_id=444555666,
                telegram_message_id=snapshot.telegram_message_id or 1001,
            )
            result = await asyncio.to_thread(coordinator.apply_decision, decision)
            assert result.status == "accepted"
            await _wait_until(lambda: any(item["id"] == 48 for item in sent))
            await _wait_until(lambda: len(channel.terminals) == 1)

            response = next(item for item in sent if item["id"] == 48)
            if reject_available:
                assert response["result"]["outcome"]["optionId"] == "reject-exact"
            else:
                assert response["result"] == {"outcome": {"outcome": "cancelled"}}
            _request, terminal = channel.terminals[0]
            assert terminal.decision_variant == expected_variant
            rows = _permission_rows(tmp_path / "permission-events.jsonl")
            response_rows = [row for row in rows if row["event"] == "response_sent"]
            assert len(response_rows) == 1
            assert response_rows[0]["evidence"]["decision_variant"] == expected_variant
        finally:
            coordinator.shutdown(timeout=1.0)

    asyncio.run(run())


class _CloseProbeProcess:
    def __init__(self) -> None:
        self.returncode: int | None = None
        self.kill_calls = 0

    def kill(self) -> None:
        self.kill_calls += 1
        self.returncode = 0


def test_preclose_decision_cancelled_future_reconciles_terminal_wire_evidence(
    tmp_path: Path,
) -> None:
    async def run() -> None:
        first_target = tmp_path / "prior.txt"
        current_target = tmp_path / "current.txt"
        first_target.write_text("prior")
        current_target.write_text("current")
        transport, _unused_coordinator, sent = _bridge_setup(tmp_path)

        audit_path = tmp_path / "permission-events.jsonl"
        blocking_channel = _BlockingTerminalChannel()
        coordinator, channel = _real_coordinator(tmp_path, channel=blocking_channel)
        bridge = AcpOperatorPermissionBridge(
            coordinator=coordinator,
            persona="test-persona",
            protected_paths=[],
        )
        transport._operator_permission_bridge = bridge

        decision_enqueued = threading.Event()
        observed_request_ids: list[str] = []
        original_put_nowait = coordinator._commands.put_nowait

        def observed_put_nowait(command: Any) -> None:
            result = original_put_nowait(command)
            decision = getattr(command, "decision", None)
            if getattr(decision, "request_id", None) in observed_request_ids:
                decision_enqueued.set()
            return result

        coordinator._commands.put_nowait = observed_put_nowait  # type: ignore[method-assign]

        release_first_write = asyncio.Event()

        async def controlled_send(payload: dict[str, Any], **kw: Any) -> None:
            sent.append(payload)
            if payload.get("id") == 41:
                await release_first_write.wait()

        transport._send = controlled_send  # type: ignore[method-assign]
        decision_task: asyncio.Task[Any] | None = None
        try:
            _add_foreground_prompt(transport)
            await transport._handle_request(_permission_message(41, first_target))
            await _wait_until(lambda: len(channel.prompts) == 1)
            first_snapshot = channel.prompts[0]
            first_result = coordinator.apply_decision(
                OperatorPermissionDecision(
                    schema=PERMISSION_DECISION_SCHEMA,
                    action="allow_once",
                    scope="once",
                    request_id=first_snapshot.request_id,
                    operator_chat_id=111222333,
                    operator_user_id=444555666,
                    telegram_message_id=first_snapshot.telegram_message_id or 1001,
                )
            )
            assert first_result.status == "accepted"
            await _wait_until(lambda: any(item["id"] == 41 for item in sent))

            await transport._handle_request(_permission_message(42, current_target))
            await _wait_until(lambda: len(channel.prompts) == 2)
            current_snapshot = channel.prompts[1]
            release_first_write.set()
            await _wait_until(blocking_channel.render_started.is_set)

            observed_request_ids.append(current_snapshot.request_id)
            current_decision = OperatorPermissionDecision(
                schema=PERMISSION_DECISION_SCHEMA,
                action="allow_once",
                scope="once",
                request_id=current_snapshot.request_id,
                operator_chat_id=111222333,
                operator_user_id=444555666,
                telegram_message_id=current_snapshot.telegram_message_id or 1001,
            )
            decision_task = asyncio.create_task(
                asyncio.to_thread(coordinator.apply_decision, current_decision)
            )
            await _wait_until(decision_enqueued.is_set)

            current_task: asyncio.Task[None] | None = None
            current_future: asyncio.Future[OperatorPermissionResolution] | None = None
            for task, state in transport._operator_permission_task_entries(transport.generation):
                future = state.coordinator_future
                if future is not None and not future.done():
                    current_task = task
                    current_future = future
                    break
            assert current_task is not None
            assert current_future is not None

            with transport._state._lock:
                transport._state._active_prompts.clear()
            await transport.close()

            assert current_future.cancelled()
            assert current_task.cancelled()
            assert not any(item["id"] == 42 for item in sent)

            blocking_channel.release_render.set()
            assert decision_task is not None
            decision_result = await asyncio.wait_for(decision_task, timeout=2.0)
            assert decision_result.status == "accepted"
            assert decision_result.authority_state == "approved_once"

            await _wait_until(
                lambda: any(
                    row["request_id"] == current_snapshot.request_id
                    and row["event"] in {"terminal_render_applied", "terminal_render_failed"}
                    for row in _permission_rows(audit_path)
                )
            )

            assert any(
                request.request_id == current_snapshot.request_id
                for request, _state in channel.terminals
            )
            rows = _permission_rows(audit_path)
            current_rows = [row for row in rows if row["request_id"] == current_snapshot.request_id]
            outcome_rows = [
                row
                for row in current_rows
                if row["event"] in {"response_sent", "response_send_failed"}
            ]
            assert len(outcome_rows) == 1
            assert outcome_rows[0]["event"] == "response_send_failed"
            assert outcome_rows[0]["authority_state"] == "approved_once"
            assert outcome_rows[0]["acp_wire_outcome"] == "write_failed"
            assert outcome_rows[0]["evidence"]["failure_kind"] == "future_cancelled"
            render_rows = [
                row
                for row in current_rows
                if row["event"] in {"terminal_render_applied", "terminal_render_failed"}
            ]
            assert len(render_rows) == 1
            assert render_rows[0]["event"] == "terminal_render_applied"
            assert not any(item["id"] == 42 for item in sent)

            terminal_row = coordinator._terminal[current_snapshot.request_id]
            assert terminal_row.authority_state == "approved_once"
            assert terminal_row.acp_wire_outcome == "write_failed"
            assert terminal_row.telegram_render_state == "terminal_applied"
        finally:
            blocking_channel.release_render.set()
            if decision_task is not None and not decision_task.done():
                decision_task.cancel()
            await asyncio.to_thread(coordinator.shutdown, 1.0)

    asyncio.run(run())


def test_close_after_decision_precheck_open_stopped_loop_finalizes_wire_evidence(
    tmp_path: Path,
) -> None:
    target = tmp_path / "notes.txt"
    target.write_text("hello")
    audit_path = tmp_path / "permission-events.jsonl"
    client = _FakeClient(_profile(tmp_path))
    coordinator, channel = _real_coordinator(tmp_path)
    bridge = AcpOperatorPermissionBridge(
        coordinator=coordinator,
        persona="test-persona",
        protected_paths=[],
    )
    transport = AcpTransport(client, operator_permission_bridge=bridge)
    generation = 5
    transport.generation = generation
    sent: list[dict[str, Any]] = []

    async def fake_send(payload: dict[str, Any], **kw: Any) -> None:
        sent.append(payload)
        on_wire_written = kw.get("on_wire_written")
        if on_wire_written is not None:
            on_wire_written()

    transport._send = fake_send  # type: ignore[method-assign]
    _add_foreground_prompt(transport)

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    resolve_entered = threading.Event()
    release_resolve = threading.Event()
    precheck_states: list[tuple[bool, bool, bool]] = []
    original_resolve_future = OperatorPermissionCoordinator._resolve_future

    def controlled_resolve_future(
        future_loop: asyncio.AbstractEventLoop,
        future: asyncio.Future[OperatorPermissionResolution],
        resolution: OperatorPermissionResolution,
        *,
        on_future_cancelled: Any = None,
    ) -> bool:
        precheck_states.append(
            (future.cancelled(), future_loop.is_running(), future_loop.is_closed())
        )
        resolve_entered.set()
        if not release_resolve.wait(timeout=3.0):
            raise RuntimeError("test resolution seam was not released")
        return original_resolve_future(
            future_loop,
            future,
            resolution,
            on_future_cancelled=on_future_cancelled,
        )

    coordinator._resolve_future = controlled_resolve_future  # type: ignore[method-assign]
    apply_results: list[Any] = []
    apply_errors: list[BaseException] = []
    decision_thread: threading.Thread | None = None
    close_future: Any = None
    try:
        thread.start()
        schedule = asyncio.run_coroutine_threadsafe(
            transport._handle_request(_permission_message(51, target)),
            loop,
        )
        schedule.result(timeout=2.0)
        _wait_until_sync(lambda: len(channel.prompts) == 1)
        _wait_until_sync(
            lambda: any(
                state.coordinator_future is not None
                for _task, state in transport._operator_permission_task_entries(generation)
            )
        )
        task, state = next(iter(transport._operator_permission_task_entries(generation)))
        coordinator_future = state.coordinator_future
        assert coordinator_future is not None
        assert not coordinator_future.done()
        snapshot = channel.prompts[0]
        decision = OperatorPermissionDecision(
            schema=PERMISSION_DECISION_SCHEMA,
            action="allow_once",
            scope="once",
            request_id=snapshot.request_id,
            operator_chat_id=111222333,
            operator_user_id=444555666,
            telegram_message_id=snapshot.telegram_message_id or 1001,
        )

        def apply_decision() -> None:
            try:
                apply_results.append(coordinator.apply_decision(decision))
            except BaseException as exc:  # noqa: BLE001 - asserted in the controlling thread
                apply_errors.append(exc)

        decision_thread = threading.Thread(target=apply_decision, daemon=True)
        decision_thread.start()
        assert resolve_entered.wait(timeout=2.0)
        assert precheck_states == [(False, True, False)]

        with transport._state._lock:
            transport._state._active_prompts.clear()
        close_future = asyncio.run_coroutine_threadsafe(transport.close(), loop)
        close_future.result(timeout=4.0)
        assert coordinator_future.cancelled()
        assert task.cancelled()
        assert generation in transport._operator_permission_cancelled_generations

        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=2.0)
        assert not thread.is_alive()
        assert not loop.is_running()
        assert not loop.is_closed()

        release_resolve.set()
        decision_thread.join(timeout=2.0)
        assert not decision_thread.is_alive()
        assert apply_errors == []
        assert len(apply_results) == 1
        assert apply_results[0].status == "accepted"
        assert apply_results[0].authority_state == "approved_once"
        assert coordinator_future.cancelled()
        assert not loop.is_running()
        assert not loop.is_closed()

        terminal_row = coordinator._terminal[snapshot.request_id]
        _wait_until_sync(lambda: terminal_row.acp_wire_outcome == "write_failed")
        _wait_until_sync(lambda: len(channel.terminals) == 1)

        rows = _permission_rows(audit_path)
        current_rows = [row for row in rows if row["request_id"] == snapshot.request_id]
        outcome_rows = [
            row for row in current_rows if row["event"] in {"response_sent", "response_send_failed"}
        ]
        assert len(outcome_rows) == 1
        assert outcome_rows[0]["event"] == "response_send_failed"
        assert outcome_rows[0]["authority_state"] == "approved_once"
        assert outcome_rows[0]["acp_wire_outcome"] == "write_failed"
        assert outcome_rows[0]["evidence"]["failure_kind"] == "future_cancelled"
        render_rows = [
            row
            for row in current_rows
            if row["event"] in {"terminal_render_applied", "terminal_render_failed"}
        ]
        assert len(render_rows) == 1
        assert render_rows[0]["event"] == "terminal_render_applied"
        assert terminal_row.authority_state == "approved_once"
        assert terminal_row.telegram_render_state == "terminal_applied"
        assert not any(item["id"] == 51 for item in sent)
    finally:
        release_resolve.set()
        if close_future is not None and not close_future.done():
            close_future.cancel()
        if loop.is_running():
            try:
                loop.call_soon_threadsafe(loop.stop)
            except RuntimeError:
                pass
        if thread.is_alive() and threading.current_thread() is not thread:
            thread.join(timeout=2.0)
        if not loop.is_closed() and not loop.is_running():
            loop.close()
        coordinator.shutdown(timeout=1.0)


def test_detached_uncancelled_bridge_task_on_stopped_loop_is_finalized(tmp_path: Path) -> None:
    target = tmp_path / "notes.txt"
    target.write_text("hello")
    audit_path = tmp_path / "permission-events.jsonl"
    client = _FakeClient(_profile(tmp_path))
    coordinator, channel = _real_coordinator(tmp_path)
    bridge = AcpOperatorPermissionBridge(
        coordinator=coordinator,
        persona="test-persona",
        protected_paths=[],
    )
    transport = AcpTransport(client, operator_permission_bridge=bridge)
    generation = 6
    transport.generation = generation
    sent: list[dict[str, Any]] = []

    async def fake_send(payload: dict[str, Any], **kw: Any) -> None:
        sent.append(payload)

    transport._send = fake_send  # type: ignore[method-assign]
    _add_foreground_prompt(transport)

    loop = asyncio.new_event_loop()
    loop_exited = threading.Event()
    release_runner = threading.Event()

    def run_loop() -> None:
        loop.run_forever()
        loop_exited.set()
        release_runner.wait(timeout=5.0)

    thread = threading.Thread(target=run_loop, daemon=True)
    detached_task: asyncio.Task[None] | None = None
    try:
        thread.start()
        schedule = asyncio.run_coroutine_threadsafe(
            transport._handle_request(_permission_message(52, target)),
            loop,
        )
        schedule.result(timeout=2.0)
        _wait_until_sync(lambda: len(channel.prompts) == 1)
        _wait_until_sync(
            lambda: any(
                state.coordinator_future is not None
                for _task, state in transport._operator_permission_task_entries(generation)
            )
        )
        task, state = next(iter(transport._operator_permission_task_entries(generation)))
        detached_task = task
        coordinator_future = state.coordinator_future
        assert coordinator_future is not None
        snapshot = channel.prompts[0]

        loop.call_soon_threadsafe(loop.stop)
        assert loop_exited.wait(timeout=2.0)
        assert thread.is_alive()
        assert not loop.is_running()
        assert not loop.is_closed()

        result = coordinator.apply_decision(
            OperatorPermissionDecision(
                schema=PERMISSION_DECISION_SCHEMA,
                action="allow_once",
                scope="once",
                request_id=snapshot.request_id,
                operator_chat_id=111222333,
                operator_user_id=444555666,
                telegram_message_id=snapshot.telegram_message_id or 1001,
            )
        )
        assert result.status == "accepted"
        assert not coordinator_future.done()

        transport._invalidate_operator_permission_generation(generation)
        transport._cancel_stale_operator_permission_tasks(generation, loop, thread)

        assert transport._operator_permission_tasks == {}
        assert state.coordinator_future is None
        assert not task.done()
        terminal_row = coordinator._terminal[snapshot.request_id]
        _wait_until_sync(lambda: terminal_row.acp_wire_outcome == "write_failed")
        _wait_until_sync(lambda: len(channel.terminals) == 1)

        rows = _permission_rows(audit_path)
        outcome_rows = [
            row
            for row in rows
            if row["request_id"] == snapshot.request_id
            and row["event"] in {"response_sent", "response_send_failed"}
        ]
        assert len(outcome_rows) == 1
        assert outcome_rows[0]["event"] == "response_send_failed"
        assert outcome_rows[0]["acp_wire_outcome"] == "write_failed"
        assert outcome_rows[0]["evidence"]["failure_kind"] == "transport_closed"
        assert terminal_row.telegram_render_state == "terminal_applied"
        assert not any(item["id"] == 52 for item in sent)
    finally:
        release_runner.set()
        if thread.is_alive() and threading.current_thread() is not thread:
            thread.join(timeout=2.0)
        if not loop.is_closed() and not loop.is_running():
            if detached_task is not None and not detached_task.done():
                detached_task.cancel()
                try:
                    loop.run_until_complete(detached_task)
                except asyncio.CancelledError:
                    pass
            loop.close()
        coordinator.shutdown(timeout=1.0)


def test_client_close_after_forced_loop_stop_cancels_real_operator_authority(
    tmp_path: Path,
) -> None:
    target = tmp_path / "notes.txt"
    target.write_text("hello")
    audit_path = tmp_path / "permission-events.jsonl"
    substrate = _profile(tmp_path)
    coordinator, channel = _real_coordinator(tmp_path)
    bridge = AcpOperatorPermissionBridge(
        coordinator=coordinator,
        persona="test-persona",
        protected_paths=[],
    )
    client = AcpClient(
        agent_bin="/bin/true",
        substrate=substrate,
        permission_mode="normal",
        operator_permission_bridge=bridge,
    )
    transport = client._transport
    generation = 7
    transport.generation = generation
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    proc = _CloseProbeProcess()
    sent: list[dict[str, Any]] = []
    ready_sentinel_executed = threading.Event()

    async def fake_send(payload: dict[str, Any], **kw: Any) -> None:
        sent.append(payload)

    transport._send = fake_send  # type: ignore[method-assign]
    client._loop = loop
    client._thread = thread
    client._proc = proc  # type: ignore[assignment]
    client._initialized = True
    _add_foreground_prompt(transport)
    close_completed = False
    try:
        thread.start()

        async def submit_request() -> None:
            await transport._handle_request(_permission_message(31, target))

        asyncio.run_coroutine_threadsafe(submit_request(), loop).result(timeout=2.0)
        _wait_until_sync(lambda: len(channel.prompts) == 1)
        assert transport._operator_permission_tasks
        _task, state = next(iter(transport._operator_permission_tasks.items()))
        coordinator_future = state.coordinator_future
        assert coordinator_future is not None
        assert not coordinator_future.done()

        def stop_and_queue_sentinel() -> None:
            loop.stop()
            loop.call_soon(ready_sentinel_executed.set)

        loop.call_soon_threadsafe(stop_and_queue_sentinel)
        thread.join(timeout=2.0)
        assert not thread.is_alive()
        assert not loop.is_running()
        assert not ready_sentinel_executed.is_set()

        client.close()
        close_completed = True

        assert not ready_sentinel_executed.is_set()
        assert proc.kill_calls == 1
        assert generation in transport._operator_permission_cancelled_generations
        _wait_until_sync(lambda: generation in coordinator._cancelled_generations)
        assert transport._operator_permission_tasks == {}
        assert state.coordinator_future is None
        assert loop.is_closed()
        assert not any(item["id"] == 31 for item in sent)

        snapshot = channel.prompts[0]
        result = coordinator.apply_decision(
            OperatorPermissionDecision(
                schema=PERMISSION_DECISION_SCHEMA,
                action="allow_once",
                scope="once",
                request_id=snapshot.request_id,
                operator_chat_id=111222333,
                operator_user_id=444555666,
                telegram_message_id=snapshot.telegram_message_id or 1001,
            )
        )
        assert result.status == "already_terminal"
        assert result.authority_state == "cancelled_transport"
        assert result.decision is None
        terminal_row = coordinator._terminal[snapshot.request_id]
        assert terminal_row.authority_state == "cancelled_transport"
        assert terminal_row.decision is None
        assert terminal_row.acp_wire_outcome == "not_applicable"
        assert terminal_row.telegram_render_state == "terminal_applied"
        assert terminal_row.loop is None
        assert terminal_row.future is None
        assert len(channel.terminals) == 1
        rows = _permission_rows(audit_path)
        current_rows = [row for row in rows if row["request_id"] == snapshot.request_id]
        assert not any(
            row["event"] in {"response_sent", "response_send_failed"} for row in current_rows
        )
        render_rows = [
            row
            for row in current_rows
            if row["event"] in {"terminal_render_applied", "terminal_render_failed"}
        ]
        assert len(render_rows) == 1
        assert render_rows[0]["event"] == "terminal_render_applied"
        assert not any(item["id"] == 31 for item in sent)
    finally:
        if not close_completed:
            client.close()
        if loop.is_running():
            try:
                loop.call_soon_threadsafe(loop.stop)
            except RuntimeError:
                pass
        if thread.is_alive() and threading.current_thread() is not thread:
            thread.join(timeout=2.0)
        if not loop.is_closed() and not loop.is_running():
            loop.close()
        coordinator.shutdown(timeout=1.0)


def test_never_started_client_close_invalidates_operator_generation(tmp_path: Path) -> None:
    coordinator = _FakeCoordinator()
    bridge = AcpOperatorPermissionBridge(
        coordinator=coordinator,
        persona="test-persona",
        protected_paths=[],
    )
    client = AcpClient(
        agent_bin="/bin/true",
        substrate=_profile(tmp_path),
        permission_mode="normal",
        operator_permission_bridge=bridge,
    )

    client.close()
    client.close()

    assert coordinator.cancelled_generations == [0]
    assert coordinator.finalized_generations == [0]
    assert 0 in client._transport._operator_permission_cancelled_generations
    assert client._transport._operator_permission_tasks == {}


def test_watchdog_recovery_after_decision_precheck_open_stopped_loop_finalizes(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """Watchdog recovery must not depend on a later close/ensure-start boundary."""
    (
        target,
        client,
        transport,
        watchdog,
        coordinator,
        channel,
        loop,
        thread,
        proc,
        sent,
    ) = _watchdog_harness(tmp_path, monkeypatch, generation=8)
    generation = transport.generation
    audit_path = tmp_path / "permission-events.jsonl"
    resolve_entered = threading.Event()
    release_resolve = threading.Event()
    precheck_states: list[tuple[bool, bool, bool]] = []
    original_resolve_future = OperatorPermissionCoordinator._resolve_future

    def controlled_resolve_future(
        future_loop: asyncio.AbstractEventLoop,
        future: asyncio.Future[OperatorPermissionResolution],
        resolution: OperatorPermissionResolution,
        *,
        on_future_cancelled: Any = None,
    ) -> bool:
        precheck_states.append(
            (future.cancelled(), future_loop.is_running(), future_loop.is_closed())
        )
        resolve_entered.set()
        if not release_resolve.wait(timeout=3.0):
            raise RuntimeError("test resolution seam was not released")
        return original_resolve_future(
            future_loop,
            future,
            resolution,
            on_future_cancelled=on_future_cancelled,
        )

    coordinator._resolve_future = controlled_resolve_future  # type: ignore[method-assign]
    task: asyncio.Task[None] | None = None
    decision_thread: threading.Thread | None = None
    apply_results: list[Any] = []
    apply_errors: list[BaseException] = []
    try:
        thread.start()
        task, state = _submit_watchdog_permission_request(
            transport,
            channel,
            loop,
            target,
            req_id=71,
            generation=generation,
        )
        coordinator_future = state.coordinator_future
        assert coordinator_future is not None
        assert not coordinator_future.done()
        snapshot = channel.prompts[0]
        decision = _decision_for_snapshot(snapshot)

        def apply_decision() -> None:
            try:
                apply_results.append(coordinator.apply_decision(decision))
            except BaseException as exc:  # noqa: BLE001 - asserted in the controlling thread
                apply_errors.append(exc)

        decision_thread = threading.Thread(target=apply_decision, daemon=True)
        decision_thread.start()
        assert resolve_entered.wait(timeout=2.0)
        assert precheck_states == [(False, True, False)]

        with transport._state._lock:
            transport._state._active_prompts.clear()
        _prime_watchdog_deadline(client)
        watchdog._stall_recovery("inflight_deadline", proc, generation)

        assert proc.kill_calls == 1
        assert generation in transport._operator_permission_cancelled_generations
        assert transport._operator_permission_tasks == {}
        assert state.coordinator_future is None or state.coordinator_future.done()

        release_resolve.set()
        decision_thread.join(timeout=2.0)
        assert not decision_thread.is_alive()
        assert apply_errors == []
        assert len(apply_results) == 1
        assert apply_results[0].status == "accepted"
        assert apply_results[0].authority_state == "approved_once"
        assert not loop.is_closed()

        terminal_row = coordinator._terminal[snapshot.request_id]
        _wait_until_sync(lambda: terminal_row.acp_wire_outcome == "write_failed")
        _wait_until_sync(lambda: len(channel.terminals) == 1)

        rows = _permission_rows(audit_path)
        current_rows = [row for row in rows if row["request_id"] == snapshot.request_id]
        outcome_rows = [
            row for row in current_rows if row["event"] in {"response_sent", "response_send_failed"}
        ]
        assert len(outcome_rows) == 1
        assert outcome_rows[0]["event"] == "response_send_failed"
        assert outcome_rows[0]["authority_state"] == "approved_once"
        assert outcome_rows[0]["acp_wire_outcome"] == "write_failed"
        assert outcome_rows[0]["evidence"]["failure_kind"] in {
            "future_cancelled",
            "transport_closed",
        }
        render_rows = [
            row
            for row in current_rows
            if row["event"] in {"terminal_render_applied", "terminal_render_failed"}
        ]
        assert len(render_rows) == 1
        assert render_rows[0]["event"] == "terminal_render_applied"
        assert terminal_row.authority_state == "approved_once"
        assert terminal_row.telegram_render_state == "terminal_applied"
        assert not any(item["id"] == 71 for item in sent)
    finally:
        release_resolve.set()
        if decision_thread is not None and decision_thread.is_alive():
            decision_thread.join(timeout=1.0)
        _cleanup_watchdog_loop(loop, thread, task)
        coordinator.shutdown(timeout=1.0)


def test_watchdog_recovery_after_invalidation_loop_stop_before_bridge_self_report(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """A resolved future that cannot wake its bridge task still gets terminal evidence."""
    (
        target,
        client,
        transport,
        watchdog,
        coordinator,
        channel,
        loop,
        thread,
        proc,
        sent,
    ) = _watchdog_harness(tmp_path, monkeypatch, generation=9)
    generation = transport.generation
    audit_path = tmp_path / "permission-events.jsonl"

    def invalidate_resolve_and_stop(
        future_loop: asyncio.AbstractEventLoop,
        future: asyncio.Future[OperatorPermissionResolution],
        resolution: OperatorPermissionResolution,
        *,
        on_future_cancelled: Any = None,
    ) -> bool:
        def complete_then_stop_before_task_wakeup() -> None:
            transport._invalidate_operator_permission_generation(generation)
            if not future.done():
                future.set_result(resolution)
            future_loop.stop()

        try:
            future_loop.call_soon_threadsafe(complete_then_stop_before_task_wakeup)
        except RuntimeError:
            return False
        return True

    coordinator._resolve_future = invalidate_resolve_and_stop  # type: ignore[method-assign]
    task: asyncio.Task[None] | None = None
    try:
        thread.start()
        task, state = _submit_watchdog_permission_request(
            transport,
            channel,
            loop,
            target,
            req_id=72,
            generation=generation,
        )
        coordinator_future = state.coordinator_future
        assert coordinator_future is not None
        snapshot = channel.prompts[0]

        result = coordinator.apply_decision(_decision_for_snapshot(snapshot))
        assert result.status == "accepted"
        _wait_until_sync(lambda: coordinator_future.done())
        _wait_until_sync(lambda: not loop.is_running())
        thread.join(timeout=2.0)
        assert not thread.is_alive()
        assert not task.done()
        assert generation in transport._operator_permission_cancelled_generations
        assert transport._operator_permission_task_entries(generation)
        terminal_row = coordinator._terminal[snapshot.request_id]

        def outcome_rows() -> list[dict[str, Any]]:
            return [
                row
                for row in _permission_rows(audit_path)
                if row["request_id"] == snapshot.request_id
                and row["event"] in {"response_sent", "response_send_failed"}
            ]

        def render_rows() -> list[dict[str, Any]]:
            return [
                row
                for row in _permission_rows(audit_path)
                if row["request_id"] == snapshot.request_id
                and row["event"] in {"terminal_render_applied", "terminal_render_failed"}
            ]

        _wait_until_sync(lambda: len(outcome_rows()) == 1)
        _wait_until_sync(lambda: len(render_rows()) == 1)
        prewatchdog_outcomes = outcome_rows()
        prewatchdog_renders = render_rows()
        assert prewatchdog_outcomes[0]["event"] == "response_send_failed"
        assert prewatchdog_outcomes[0]["acp_wire_outcome"] == "write_failed"
        assert prewatchdog_outcomes[0]["evidence"]["failure_kind"] == "transport_closed"
        assert prewatchdog_renders[0]["event"] == "terminal_render_applied"
        assert len(channel.terminals) == 1

        with transport._state._lock:
            transport._state._active_prompts.clear()
        _prime_watchdog_deadline(client)
        watchdog._stall_recovery("inflight_deadline", proc, generation)

        assert proc.kill_calls == 1
        assert transport._operator_permission_tasks == {}
        assert state.coordinator_future is None or state.coordinator_future.done()
        assert terminal_row.acp_wire_outcome == "write_failed"
        assert len(channel.terminals) == 1

        final_outcomes = outcome_rows()
        final_renders = render_rows()
        assert len(final_outcomes) == 1
        assert len(final_renders) == 1
        assert final_outcomes == prewatchdog_outcomes
        assert final_renders == prewatchdog_renders
        assert final_outcomes[0]["event"] == "response_send_failed"
        assert final_outcomes[0]["acp_wire_outcome"] == "write_failed"
        assert final_outcomes[0]["evidence"]["failure_kind"] == "transport_closed"
        assert terminal_row.authority_state == "approved_once"
        assert terminal_row.telegram_render_state == "terminal_applied"
        assert not any(item["id"] == 72 for item in sent)
    finally:
        _cleanup_watchdog_loop(loop, thread, task)
        coordinator.shutdown(timeout=1.0)


def test_watchdog_recovery_wedged_loop_detaches_and_finalizes(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """Undrainable cancellation on a wedged loop still detaches and finalizes deterministically."""
    (
        target,
        client,
        transport,
        watchdog,
        coordinator,
        channel,
        loop,
        thread,
        proc,
        sent,
    ) = _watchdog_harness(tmp_path, monkeypatch, generation=10)
    generation = transport.generation
    audit_path = tmp_path / "permission-events.jsonl"
    wedge_entered = threading.Event()
    release_wedge = threading.Event()
    task: asyncio.Task[None] | None = None

    def occupy_loop() -> None:
        wedge_entered.set()
        while not release_wedge.is_set():
            time.sleep(0.005)

    try:
        thread.start()
        task, state = _submit_watchdog_permission_request(
            transport,
            channel,
            loop,
            target,
            req_id=73,
            generation=generation,
        )
        coordinator_future = state.coordinator_future
        assert coordinator_future is not None
        snapshot = channel.prompts[0]

        loop.call_soon_threadsafe(occupy_loop)
        assert wedge_entered.wait(timeout=2.0)
        result = coordinator.apply_decision(_decision_for_snapshot(snapshot))
        assert result.status == "accepted"
        assert not coordinator_future.done()

        with transport._state._lock:
            transport._state._active_prompts.clear()
        _prime_watchdog_deadline(client)
        recovery_errors: list[BaseException] = []

        def run_recovery() -> None:
            try:
                watchdog._stall_recovery("inflight_deadline", proc, generation)
            except BaseException as exc:  # noqa: BLE001 - asserted in the controlling thread
                recovery_errors.append(exc)

        recovery_thread = threading.Thread(target=run_recovery, daemon=True)
        recovery_thread.start()
        recovery_thread.join(timeout=5.0)
        assert not recovery_thread.is_alive()
        assert recovery_errors == []

        assert proc.kill_calls == 1
        assert transport._operator_permission_tasks == {}
        assert state.coordinator_future is None
        terminal_row = coordinator._terminal[snapshot.request_id]
        _wait_until_sync(lambda: terminal_row.acp_wire_outcome == "write_failed")
        _wait_until_sync(lambda: len(channel.terminals) == 1)

        rows = _permission_rows(audit_path)
        outcome_rows = [
            row
            for row in rows
            if row["request_id"] == snapshot.request_id
            and row["event"] in {"response_sent", "response_send_failed"}
        ]
        assert len(outcome_rows) == 1
        assert outcome_rows[0]["event"] == "response_send_failed"
        assert outcome_rows[0]["acp_wire_outcome"] == "write_failed"
        assert outcome_rows[0]["evidence"]["failure_kind"] == "transport_closed"
        assert terminal_row.authority_state == "approved_once"
        assert terminal_row.telegram_render_state == "terminal_applied"
        assert not any(item["id"] == 73 for item in sent)
    finally:
        release_wedge.set()
        _cleanup_watchdog_loop(loop, thread, task)
        coordinator.shutdown(timeout=1.0)


def test_watchdog_finalization_preserves_buffered_response_written(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """A write that linearizes before watchdog invalidation remains exactly one success."""
    (
        target,
        client,
        transport,
        watchdog,
        coordinator,
        channel,
        loop,
        thread,
        proc,
        _sent,
    ) = _watchdog_harness(tmp_path, monkeypatch, generation=11)
    generation = transport.generation
    audit_path = tmp_path / "permission-events.jsonl"
    client._control_timeout = 10.0
    stdin = proc.stdin
    stdin.drain_started = asyncio.Event()
    stdin.release_drain = asyncio.Event()
    del transport._send  # type: ignore[attr-defined]  # restore the real write-boundary method
    task: asyncio.Task[None] | None = None
    try:
        thread.start()
        task, _state = _submit_watchdog_permission_request(
            transport,
            channel,
            loop,
            target,
            req_id=74,
            generation=generation,
        )
        snapshot = channel.prompts[0]
        command_order: list[str] = []
        original_put_nowait = coordinator._commands.put_nowait

        def observed_put_nowait(command: Any) -> None:
            result = original_put_nowait(command)
            if (
                getattr(command, "request_id", None) == snapshot.request_id
                and getattr(command, "outcome", None) == "response_written"
            ):
                command_order.append("response_written")
            elif getattr(command, "generation", None) == generation:
                command_name = type(command).__name__
                if command_name == "_CancelTransportCommand":
                    command_order.append("cancel")
                elif command_name == "_FinalizeTransportCommand":
                    command_order.append("finalize")
            return result

        coordinator._commands.put_nowait = observed_put_nowait  # type: ignore[method-assign]
        result = coordinator.apply_decision(_decision_for_snapshot(snapshot))
        assert result.status == "accepted"
        assert stdin.drain_started is not None
        _wait_until_sync(lambda: stdin.drain_started.is_set())
        assert len(stdin.writes) == 1
        assert command_order == ["response_written"]

        with transport._state._lock:
            transport._state._active_prompts.clear()
        _prime_watchdog_deadline(client)
        watchdog._stall_recovery("inflight_deadline", proc, generation)

        assert command_order == ["response_written", "cancel", "finalize"]
        terminal_row = coordinator._terminal[snapshot.request_id]
        _wait_until_sync(lambda: terminal_row.acp_wire_outcome == "response_written")
        _wait_until_sync(lambda: len(channel.terminals) == 1)

        rows = _permission_rows(audit_path)
        outcome_rows = [
            row
            for row in rows
            if row["request_id"] == snapshot.request_id
            and row["event"] in {"response_sent", "response_send_failed"}
        ]
        assert len(outcome_rows) == 1
        assert outcome_rows[0]["event"] == "response_sent"
        assert outcome_rows[0]["acp_wire_outcome"] == "response_written"
        assert not any(
            row["request_id"] == snapshot.request_id and row["event"] == "response_send_failed"
            for row in rows
        )
        assert terminal_row.authority_state == "approved_once"
        assert terminal_row.telegram_render_state == "terminal_applied"
        wire_payloads = [json.loads(write) for write in stdin.writes]
        assert sum(1 for item in wire_payloads if item["id"] == 74) == 1
    finally:
        if loop.is_running():
            try:
                loop.call_soon_threadsafe(loop.stop)
            except RuntimeError:
                pass
        if thread.is_alive() and threading.current_thread() is not thread:
            thread.join(timeout=2.0)
        if stdin.release_drain is not None and not thread.is_alive():
            stdin.release_drain.set()
        _cleanup_watchdog_loop(loop, thread, task)
        coordinator.shutdown(timeout=1.0)


@pytest.mark.parametrize(
    "stop_scenario",
    ["stopped_at_entry", "stop_wins_after_cleanup_post"],
)
def test_watchdog_recovery_never_drives_queued_static_after_stop(
    tmp_path: Path,
    monkeypatch: Any,
    stop_scenario: str,
) -> None:
    """Queued abandoned-loop work must never execute on the recovery thread."""
    (
        target,
        client,
        transport,
        watchdog,
        coordinator,
        channel,
        loop,
        thread,
        proc,
        _sent,
    ) = _watchdog_harness(tmp_path, monkeypatch, generation=12)
    generation = transport.generation
    audit_path = tmp_path / "permission-events.jsonl"
    static_target = tmp_path / "static.txt"
    static_target.write_text("static")
    client.substrate = _profile(tmp_path, [static_target])
    static_msg = _permission_message(76, static_target)
    static_msg["params"]["options"] = [{"optionId": "reject-static", "kind": "reject_once"}]
    assert static_msg["params"]["toolCall"]["kind"] == "read"
    assert static_msg["params"]["toolCall"]["name"] == "read"
    assert Path(static_msg["params"]["toolCall"]["rawInput"]["path"]).is_absolute()
    assert not client.substrate.dynamic_permission_prefilter(static_msg["params"])
    scoped_read_path = client.substrate._scoped_read_permission_path(static_msg["params"])
    assert scoped_read_path == static_target.resolve()
    assert scoped_read_path in client.substrate.read_file_allowlist
    del transport._send  # type: ignore[attr-defined]  # restore the real write-boundary method

    entered_static_resolve = threading.Event()
    release_static = threading.Event()
    allow_owner_exit = threading.Event()
    armed = threading.Event()
    owner_callback_finished = threading.Event()
    recovery_done = threading.Event()
    cleanup_posted = threading.Event()
    static_task: asyncio.Task[None] | None = None
    task: asyncio.Task[None] | None = None
    recovery_thread: threading.Thread | None = None
    recovery_stop_handle: asyncio.Handle | None = None
    recovery_errors: list[BaseException] = []

    try:
        thread.start()
        task, state = _submit_watchdog_permission_request(
            transport,
            channel,
            loop,
            target,
            req_id=75,
            generation=generation,
        )
        coordinator_future = state.coordinator_future
        assert coordinator_future is not None
        assert not coordinator_future.done()
        snapshot = channel.prompts[0]

        original_resolve = Path.resolve

        def controlled_resolve(self: Path, *args: Any, **kwargs: Any) -> Path:
            if self == static_target:
                entered_static_resolve.set()
                if not release_static.wait(timeout=10.0):
                    raise TimeoutError("test static resolution gate was not released")
            return original_resolve(self, *args, **kwargs)

        monkeypatch.setattr(Path, "resolve", controlled_resolve)

        def stop_and_queue_static() -> None:
            nonlocal static_task
            loop.stop()
            static_task = loop.create_task(transport._handle_request(static_msg))
            armed.set()
            if stop_scenario == "stop_wins_after_cleanup_post":
                allow_owner_exit.wait(timeout=5.0)
            owner_callback_finished.set()

        loop.call_soon_threadsafe(stop_and_queue_static)
        assert armed.wait(timeout=2.0)
        if stop_scenario == "stopped_at_entry":
            thread.join(timeout=2.0)
            assert not thread.is_alive()
            assert not loop.is_running()
        else:
            assert thread.is_alive()
            assert loop.is_running()
            assert not owner_callback_finished.is_set()
        assert not loop.is_closed()
        assert not entered_static_resolve.is_set()

        result = coordinator.apply_decision(_decision_for_snapshot(snapshot))
        assert result.status == "accepted"
        assert not coordinator_future.done()
        terminal_row = coordinator._terminal[snapshot.request_id]
        assert terminal_row.authority_state == "approved_once"
        assert terminal_row.acp_wire_outcome == "not_attempted"
        assert terminal_row.telegram_render_state == "initial"
        assert channel.terminals == []
        assert proc.stdin.writes == []

        with transport._state._lock:
            transport._state._active_prompts.clear()
        _prime_watchdog_deadline(client)

        def run_recovery() -> None:
            try:
                watchdog._stall_recovery("inflight_deadline", proc, generation)
            except BaseException as exc:  # noqa: BLE001 - asserted in the controlling thread
                recovery_errors.append(exc)
            finally:
                recovery_done.set()

        recovery_thread = threading.Thread(target=run_recovery, daemon=True)
        if stop_scenario == "stop_wins_after_cleanup_post":
            original_call_soon_threadsafe = loop.call_soon_threadsafe

            def observed_call_soon_threadsafe(
                callback: Any, *args: Any, **kwargs: Any
            ) -> asyncio.Handle:
                nonlocal recovery_stop_handle
                handle = original_call_soon_threadsafe(callback, *args, **kwargs)
                if threading.current_thread() is recovery_thread:
                    if callback == loop.stop and recovery_stop_handle is None:
                        recovery_stop_handle = handle
                    elif recovery_stop_handle is not None and not cleanup_posted.is_set():
                        cleanup_posted.set()
                return handle

            loop.call_soon_threadsafe = observed_call_soon_threadsafe  # type: ignore[method-assign]

        recovery_thread.start()
        if stop_scenario == "stop_wins_after_cleanup_post":
            assert cleanup_posted.wait(timeout=2.0)
            allow_owner_exit.set()

        assert recovery_done.wait(timeout=2.0)
        recovery_thread.join(timeout=1.0)
        assert not recovery_thread.is_alive()
        thread.join(timeout=2.0)
        assert not thread.is_alive()
        assert recovery_errors == []
        assert client._lifecycle_lock.acquire(timeout=0.5)
        client._lifecycle_lock.release()

        assert not entered_static_resolve.is_set()
        assert not loop.is_closed()
        assert not loop.is_running()
        assert proc.kill_calls == 1
        assert generation in transport._operator_permission_cancelled_generations
        assert transport._operator_permission_task_entries(generation) == []
        assert state.coordinator_future is None
        assert not coordinator_future.done()
        assert not task.done()
        assert not state.response_attempted
        assert proc.stdin.writes == []

        def outcome_rows() -> list[dict[str, Any]]:
            return [
                row
                for row in _permission_rows(audit_path)
                if row["request_id"] == snapshot.request_id
                and row["event"] in {"response_sent", "response_send_failed"}
            ]

        def render_rows() -> list[dict[str, Any]]:
            return [
                row
                for row in _permission_rows(audit_path)
                if row["request_id"] == snapshot.request_id
                and row["event"] in {"terminal_render_applied", "terminal_render_failed"}
            ]

        _wait_until_sync(lambda: len(outcome_rows()) == 1)
        _wait_until_sync(lambda: len(render_rows()) == 1)
        outcomes = outcome_rows()
        renders = render_rows()
        assert len(outcomes) == 1
        assert outcomes[0]["event"] == "response_send_failed"
        assert outcomes[0]["authority_state"] == "approved_once"
        assert outcomes[0]["acp_wire_outcome"] == "write_failed"
        assert outcomes[0]["evidence"]["failure_kind"] == "transport_closed"
        assert not any(row["event"] == "response_sent" for row in _permission_rows(audit_path))
        assert len(channel.terminals) == 1
        assert len(renders) == 1
        assert renders[0]["event"] == "terminal_render_applied"
        assert terminal_row.authority_state == "approved_once"
        assert terminal_row.acp_wire_outcome == "write_failed"
        assert terminal_row.telegram_render_state == "terminal_applied"
    finally:
        release_static.set()
        allow_owner_exit.set()
        if recovery_thread is not None:
            recovery_thread.join(timeout=5.0)
        if thread.is_alive() and threading.current_thread() is not thread:
            thread.join(timeout=2.0)
        owner_exited = not thread.is_alive()
        recovery_exited = recovery_thread is None or not recovery_thread.is_alive()
        if owner_exited and recovery_exited and not loop.is_closed() and not loop.is_running():
            if recovery_stop_handle is not None:
                recovery_stop_handle.cancel()
            pending_tasks: list[asyncio.Task[None]] = []
            if static_task is not None and not static_task.done():
                static_task.cancel()
                pending_tasks.append(static_task)
            if task is not None and not task.done():
                task.cancel()
                pending_tasks.append(task)
            if pending_tasks:

                async def dispose_fixture_tasks() -> None:
                    await asyncio.gather(*pending_tasks, return_exceptions=True)

                loop.run_until_complete(dispose_fixture_tasks())
        if not loop.is_closed() and not loop.is_running():
            loop.close()
        coordinator.shutdown(timeout=1.0)


_FAKE_AGY_CHILD = r"""
import json
import os
import sys

CAPTURE_PATH = sys.argv[1]
REQUESTED_PATH = sys.argv[2]
SESSION_ID = "fake-agy-operator-session"
ALLOW_OPTION = "opt-allow-read-001"
REJECT_OPTION = "opt-reject-read-001"
next_permission_id = 9100
permission_to_prompt = {}


def write_message(payload):
    sys.stdout.write(json.dumps(payload, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def capture(event, payload):
    with open(CAPTURE_PATH, "a", encoding="utf-8") as stream:
        stream.write(json.dumps({"event": event, "payload": payload}, sort_keys=True) + "\n")
        stream.flush()


def config_options(model_value):
    return [
        {
            "id": "model",
            "name": "Model",
            "currentValue": model_value,
            "options": [{"value": "integration-model", "name": "Integration model"}],
        }
    ]


while True:
    line = sys.stdin.buffer.readline()
    if not line:
        break
    try:
        message = json.loads(line.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        continue
    method = message.get("method")
    request_id = message.get("id")

    if method == "initialize":
        write_message(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {
                    "protocolVersion": 1,
                    "agentInfo": {
                        "name": "fake-agy",
                        "title": "Antigravity integration fixture",
                        "version": "1.0",
                    },
                    "capabilities": {},
                },
            }
        )
    elif method == "session/new":
        write_message(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {
                    "sessionId": SESSION_ID,
                    "configOptions": config_options("integration-model"),
                },
            }
        )
    elif method == "session/set_config_option":
        params = message.get("params") or {}
        value = params.get("value", "integration-model")
        write_message(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {"configOptions": config_options(value)},
            }
        )
    elif method == "session/prompt":
        permission_id = next_permission_id
        next_permission_id += 1
        permission_to_prompt[str(permission_id)] = request_id
        permission_request = {
            "jsonrpc": "2.0",
            "id": permission_id,
            "method": "session/request_permission",
            "params": {
                "sessionId": SESSION_ID,
                "toolCall": {
                    "toolCallId": "toolu_operator_integration",
                    "title": "Read file",
                    "kind": "read",
                    "name": "read_file",
                    "rawInput": {
                        "file_path": REQUESTED_PATH,
                        "model_note": "child-controlled-freeform-not-audit-evidence",
                    },
                    "locations": [{"path": REQUESTED_PATH}],
                },
                "options": [
                    {"optionId": ALLOW_OPTION, "kind": "allow_once"},
                    {"optionId": REJECT_OPTION, "kind": "reject_once"},
                    {"optionId": "opt-reject-always-001", "kind": "reject_always"},
                ],
            },
        }
        capture("permission_request", permission_request)
        write_message(permission_request)
    elif method is None and request_id is not None and str(request_id) in permission_to_prompt:
        capture("permission_response", message)
        outcome = ((message.get("result") or {}).get("outcome") or {})
        approved = outcome.get("outcome") == "selected" and outcome.get("optionId") == ALLOW_OPTION
        write_message(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": SESSION_ID,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": "approved" if approved else "denied"},
                    },
                },
            }
        )
        write_message(
            {
                "jsonrpc": "2.0",
                "id": permission_to_prompt.pop(str(request_id)),
                "result": {"stopReason": "end_turn"},
            }
        )
    elif method is not None:
        write_message(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {"code": -32601, "message": "method not found"},
            }
        )
"""


class _IntegrationRecordingChannel:
    """External Telegram seam fake: no network, real exact render validation."""

    def __init__(self) -> None:
        self.prompts: list[tuple[Any, str, int]] = []
        self.terminals: list[tuple[Any, Any, str]] = []
        self._next_message_id = 7301

    def send_prompt(self, snapshot: Any) -> int:
        from diploid_agent.transport.telegram.approval_adapter import render_initial_prompt

        text = render_initial_prompt(snapshot)
        message_id = self._next_message_id
        self._next_message_id += 1
        self.prompts.append((snapshot, text, message_id))
        return message_id

    def apply_terminal(self, snapshot: Any, state: Any) -> str:
        from diploid_agent.transport.telegram.approval_adapter import render_terminal_prompt

        text = render_terminal_prompt(snapshot, state, operator_user_id=434343)
        self.terminals.append((snapshot, state, text))
        return "applied"


def _integration_decision(
    snapshot: Any, message_id: int, action: str
) -> OperatorPermissionDecision:
    return OperatorPermissionDecision(
        schema=PERMISSION_DECISION_SCHEMA,
        request_id=snapshot.request_id,
        action=action,
        scope="once",
        operator_chat_id=424242,
        operator_user_id=434343,
        telegram_message_id=message_id,
        callback_query_id=f"integration-{action}",
    )


def _capture_events(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_real_subprocess_exact_read_permission_round_trip_and_deny(tmp_path: Path) -> None:
    """Drive a real JSON-RPC stdio child through transport, bridge, and coordinator.

    Only the external Telegram network seam is fake. The first approval proves
    no persistent positive grant by requiring a second operator decision; the
    second denial asserts the exact reject_once wire literal and denied variant.
    """
    target_dir = tmp_path / "target-parent"
    target_dir.mkdir()
    target = target_dir / "operator-target.txt"
    target.write_text("operator integration target", encoding="utf-8")
    alias_dir = target_dir / "alias-spelling"
    alias_dir.mkdir()
    requested = str(alias_dir / ".." / target.name)
    canonical = target.resolve()

    child_path = tmp_path / "fake_agy_child.py"
    child_path.write_text(_FAKE_AGY_CHILD, encoding="utf-8")
    capture_path = tmp_path / "fake-child-capture.jsonl"
    audit_path = tmp_path / "permission-events.jsonl"

    config = OperatorPermissionsConfig(
        enabled=True,
        dynamic_read_file=True,
        operator_chat_id=424242,
        operator_user_id=434343,
        request_ttl_seconds=30.0,
        repeat_suppression_seconds=30.0,
    )
    channel = _IntegrationRecordingChannel()
    coordinator = OperatorPermissionCoordinator(
        config=config,
        audit_log=PermissionEventsLog(audit_path),
        channel=channel,
    )
    bridge = AcpOperatorPermissionBridge(
        coordinator=coordinator,
        persona="integration-persona",
        protected_paths=[],
    )
    profile = AgySubstrateProfile(
        seat_root=tmp_path / "seat",
        state_layout="isolated-seat",
        containment="none",
    )
    client = AcpClient(
        model="integration-model",
        permission_mode="normal",
        timeout=8.0,
        startup_timeout=5.0,
        control_timeout=5.0,
        watchdog_interval=60.0,
        watchdog_timeout=60.0,
        agent_bin=sys.executable,
        start_args=[str(child_path), str(capture_path), requested],
        substrate=profile,
        operator_permission_bridge=bridge,
    )

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        create_future = executor.submit(
            client.create_session,
            "first operator integration turn",
            cwd=tmp_path,
            timeout=8.0,
            chat_id=424242,
            lane_class=LANE_FOREGROUND_CHAT,
        )
        _wait_until_sync(lambda: len(channel.prompts) == 1, timeout=5.0)
        first_snapshot, first_text, first_message_id = channel.prompts[0]
        assert first_snapshot.requested_path == requested
        assert first_snapshot.canonical_path == str(canonical)
        assert first_snapshot.origin_chat_id == 424242
        assert first_snapshot.lane_class == LANE_FOREGROUND_CHAT
        assert first_snapshot.allow_callback_data.startswith("perm:v1:a:")
        assert first_snapshot.deny_callback_data.startswith("perm:v1:d:")
        assert first_snapshot.telegram_message_id is None
        assert "Action: read file once" in first_text
        assert requested in first_text
        assert str(canonical) in first_text
        assert "child-controlled-freeform-not-audit-evidence" not in first_text

        first_decision = coordinator.apply_decision(
            _integration_decision(first_snapshot, first_message_id, "allow_once")
        )
        assert first_decision.status == "accepted"
        first_result = create_future.result(timeout=8.0)
        assert first_result.session_id == "fake-agy-operator-session"
        assert first_result.reply == "approved"
        assert first_result.stop_reason == "end_turn"
        _wait_until_sync(lambda: len(channel.terminals) == 1, timeout=5.0)

        followup_future = executor.submit(
            client.send_message,
            first_result.session_id,
            "second operator integration turn",
            timeout=8.0,
            chat_id=424242,
            lane_class=LANE_FOREGROUND_CHAT,
        )
        # An allow_once decision creates no positive persistent grant: the exact
        # same read target prompts again with a fresh authority request.
        _wait_until_sync(lambda: len(channel.prompts) == 2, timeout=5.0)
        second_snapshot, _second_text, second_message_id = channel.prompts[1]
        assert second_snapshot.request_id != first_snapshot.request_id
        assert second_snapshot.fingerprint == first_snapshot.fingerprint

        second_decision = coordinator.apply_decision(
            _integration_decision(second_snapshot, second_message_id, "deny")
        )
        assert second_decision.status == "accepted"
        second_result = followup_future.result(timeout=8.0)
        assert second_result.reply == "denied"
        assert second_result.stop_reason == "end_turn"
        _wait_until_sync(lambda: len(channel.terminals) == 2, timeout=5.0)

        events = _capture_events(capture_path)
        permission_requests = [
            event["payload"] for event in events if event["event"] == "permission_request"
        ]
        permission_responses = [
            event["payload"] for event in events if event["event"] == "permission_response"
        ]
        assert len(permission_requests) == 2
        assert len(permission_responses) == 2
        assert [response["id"] for response in permission_responses] == [
            request["id"] for request in permission_requests
        ]
        assert permission_responses[0]["result"] == {
            "outcome": {"outcome": "selected", "optionId": "opt-allow-read-001"}
        }
        assert permission_responses[1]["result"] == {
            "outcome": {"outcome": "selected", "optionId": "opt-reject-read-001"}
        }

        assert len(channel.terminals) == 2
        first_terminal_snapshot, first_terminal, first_terminal_text = channel.terminals[0]
        second_terminal_snapshot, second_terminal, second_terminal_text = channel.terminals[1]
        assert first_terminal_snapshot.telegram_message_id == first_message_id
        assert first_terminal.authority_state == "approved_once"
        assert first_terminal.acp_wire_outcome == "response_written"
        assert "Decision: APPROVED ONCE" in first_terminal_text
        assert second_terminal_snapshot.telegram_message_id == second_message_id
        assert second_terminal.authority_state == "denied"
        assert second_terminal.acp_wire_outcome == "response_written"
        assert "Decision: DENIED" in second_terminal_text

        rows = _permission_rows(audit_path)
        assert [row["event"] for row in rows] == [
            "request_received",
            "prompt_send_started",
            "prompt_sent",
            "decision_accepted",
            "response_sent",
            "terminal_render_applied",
            "request_received",
            "prompt_send_started",
            "prompt_sent",
            "decision_accepted",
            "response_sent",
            "terminal_render_applied",
        ]
        assert len({row["request_id"] for row in rows}) == 2
        for row in rows:
            assert row["schema"] == "operator-permission-event/v1"
            assert row["scope"] == "once"
            assert row["lane_class"] == "foreground_chat"
            assert row["origin_chat_id"] == 424242
            assert row["persona"] == "integration-persona"
            assert row["acp_wire_outcome"] in {"not_attempted", "response_written"}
        first_rows = [row for row in rows if row["request_id"] == first_snapshot.request_id]
        second_rows = [row for row in rows if row["request_id"] == second_snapshot.request_id]
        assert [
            row["event"]
            for row in first_rows
            if row["event"] in {"response_sent", "response_send_failed"}
        ] == ["response_sent"]
        assert [
            row["event"]
            for row in second_rows
            if row["event"] in {"response_sent", "response_send_failed"}
        ] == ["response_sent"]
        first_decision_row = next(row for row in first_rows if row["event"] == "decision_accepted")
        assert first_decision_row["authority_state"] == "approved_once"
        assert first_decision_row["evidence"]["decision"] == "allow_once"
        assert first_decision_row["evidence"]["telegram_message_id"] == first_message_id
        second_decision_row = next(
            row for row in second_rows if row["event"] == "decision_accepted"
        )
        assert second_decision_row["authority_state"] == "denied"
        assert second_decision_row["evidence"]["decision"] == "deny"
        second_response_row = next(row for row in second_rows if row["event"] == "response_sent")
        assert second_response_row["evidence"]["decision_variant"] == "denied_via_reject_once"

        audit_text = audit_path.read_text(encoding="utf-8")
        assert "child-controlled-freeform-not-audit-evidence" not in audit_text
        assert "rawInput" not in audit_text
        assert "toolCall" not in audit_text
        assert "options" not in audit_text
    finally:
        try:
            client.close()
        finally:
            coordinator.shutdown(timeout=2.0)
            executor.shutdown(wait=True, cancel_futures=True)


def test_assessment_missing_conflicting_directory_and_special_file_fail_closed(
    tmp_path: Path,
) -> None:
    target = tmp_path / "notes.txt"
    target.write_text("hello")
    other = tmp_path / "other.txt"
    other.write_text("other")
    directory = tmp_path / "directory-target"
    directory.mkdir()
    special = tmp_path / "fifo-target"
    os.mkfifo(special)
    profile = _profile(tmp_path)

    missing = _params(target, tool_overrides={"rawInput": {}, "locations": []})
    conflicting_location = _params(
        target,
        tool_overrides={
            "rawInput": {"path": str(target)},
            "locations": [{"path": str(other)}],
        },
    )
    directory_params = _params(directory)
    special_params = _params(special)

    for params in (missing, conflicting_location, directory_params, special_params):
        assessed = profile.assess_permission(params)
        assert assessed.classification != "dynamic_candidate"
        outcome = assessed.decision["outcome"]
        assert outcome["outcome"] in {"selected", "cancelled"}
        if outcome["outcome"] == "selected":
            assert outcome["optionId"] == "reject-exact"


def test_assessment_path_evidence_error_matrix_fail_closed(tmp_path: Path) -> None:
    target = tmp_path / "notes.txt"
    target.write_text("hello")
    other = tmp_path / "other.txt"
    other.write_text("other")
    profile = _profile(tmp_path)

    malformed_cases: list[tuple[dict[str, Any], str]] = [
        ({"rawInput": None}, "malformed_raw_input"),
        ({"rawInput": []}, "malformed_raw_input"),
        ({"rawInput": {"path": None}}, "malformed_path_evidence"),
        ({"rawInput": {"path": ""}}, "malformed_path_evidence"),
        ({"rawInput": {"path": "relative.txt"}}, "malformed_path_evidence"),
        ({"locations": None}, "malformed_locations"),
        ({"locations": {}}, "malformed_locations"),
        ({"locations": ["not-a-location"]}, "malformed_location"),
        ({"locations": [{}]}, "malformed_location"),
        ({"locations": [{"path": None}]}, "malformed_path_evidence"),
        ({"locations": [{"path": "relative.txt"}]}, "malformed_path_evidence"),
    ]
    for overrides, expected_reason in malformed_cases:
        assessed = profile.assess_permission(_params(target, tool_overrides=overrides))
        assert assessed.classification == "invalid_or_ambiguous"
        assert assessed.reason == expected_reason
        assert assessed.requested_path is None
        outcome = assessed.decision["outcome"]
        assert outcome["outcome"] in {"selected", "cancelled"}
        assert outcome.get("optionId") != "allow-exact"

    missing = profile.assess_permission(
        _params(target, tool_overrides={"rawInput": {}, "locations": []})
    )
    assert missing.classification == "invalid_or_ambiguous"
    assert missing.reason == "missing_path_evidence"

    conflicting_cases = [
        {"rawInput": {"path": str(target), "file_path": str(other)}},
        {"rawInput": {"path": str(target)}, "locations": [{"path": str(other)}]},
        {
            "rawInput": {},
            "locations": [{"path": str(target)}, {"path": str(other)}],
        },
    ]
    for overrides in conflicting_cases:
        assessed = profile.assess_permission(_params(target, tool_overrides=overrides))
        assert assessed.classification == "invalid_or_ambiguous"
        assert assessed.reason == "conflicting_path_evidence"
        assert assessed.decision["outcome"].get("optionId") != "allow-exact"


def test_static_allowlist_preserves_absent_tool_name_tolerance(tmp_path: Path) -> None:
    target = tmp_path / "allowed.txt"
    target.write_text("hello")
    profile = _profile(tmp_path, [target])
    params = _params(target, tool_overrides={"name": None})

    assessed = profile.assess_permission(params)

    assert assessed.classification == "static_allow"
    assert assessed.decision["outcome"] == {"outcome": "selected", "optionId": "allow-exact"}


@pytest.mark.parametrize("extension", [".pem", ".key", ".p12", ".pfx", ".kdbx", ".asc"])
def test_assessment_key_material_extensions_are_hard_denied(tmp_path: Path, extension: str) -> None:
    target = tmp_path / f"credential{extension}"
    target.write_text("not a real credential")
    profile = _profile(tmp_path)

    assessed = profile.assess_permission(_params(target))

    assert assessed.classification == "protected_deny"
    assert assessed.decision["outcome"].get("optionId") != "allow-exact"
