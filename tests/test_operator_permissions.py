"""Tests for the in-memory operator permission coordinator core."""

from __future__ import annotations

import asyncio
import json
import re
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest

from diploid_agent.config import OperatorPermissionsConfig
from diploid_agent.metrics import MetricsCollector
from diploid_agent.runtime import operator_permissions, permission_events
from diploid_agent.runtime.operator_permissions import (
    PERMISSION_DECISION_SCHEMA,
    OperatorPermissionCandidate,
    OperatorPermissionCoordinator,
    OperatorPermissionDecision,
    OperatorPermissionRequestSnapshot,
    OperatorPermissionTerminalState,
    operator_permission_fingerprint,
    operator_repeat_suppression_key,
)
from diploid_agent.runtime.permission_events import (
    PermissionAcpWireOutcome,
    PermissionAuthorityState,
    PermissionEventsLog,
    PermissionTelegramRenderState,
)

OPERATOR_CHAT_ID = 111222333
OPERATOR_USER_ID = 444555666


@dataclass(frozen=True, slots=True)
class SentPrompt:
    snapshot: OperatorPermissionRequestSnapshot
    message_id: int


class FakeChannel:
    def __init__(
        self,
        *,
        send_error: Exception | None = None,
        render_error: Exception | None = None,
        render_result: str = "applied",
        order: list[str] | None = None,
    ) -> None:
        self.send_error = send_error
        self.render_error = render_error
        self.render_result = render_result
        self.order = order
        self._lock = threading.Lock()
        self._prompts: list[SentPrompt] = []
        self._terminals: list[
            tuple[OperatorPermissionRequestSnapshot, OperatorPermissionTerminalState]
        ] = []
        self._next_message_id = 1000

    def send_prompt(self, request: OperatorPermissionRequestSnapshot) -> int:
        if self.order is not None:
            self.order.append("channel:send_prompt")
        if self.send_error is not None:
            raise self.send_error
        with self._lock:
            message_id = self._next_message_id
            self._next_message_id += 1
            self._prompts.append(SentPrompt(snapshot=request, message_id=message_id))
            return message_id

    def apply_terminal(
        self,
        request: OperatorPermissionRequestSnapshot,
        state: OperatorPermissionTerminalState,
    ) -> str:
        with self._lock:
            self._terminals.append((request, state))
        if self.render_error is not None:
            raise self.render_error
        return self.render_result

    def prompt_count(self) -> int:
        with self._lock:
            return len(self._prompts)

    def prompt_at(self, index: int) -> SentPrompt:
        with self._lock:
            return self._prompts[index]

    def terminal_count(self) -> int:
        with self._lock:
            return len(self._terminals)

    def terminal_at(
        self, index: int
    ) -> tuple[OperatorPermissionRequestSnapshot, OperatorPermissionTerminalState]:
        with self._lock:
            return self._terminals[index]


class BlockingSendChannel(FakeChannel):
    def __init__(self) -> None:
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()

    def send_prompt(self, request: OperatorPermissionRequestSnapshot) -> int:
        self.entered.set()
        if not self.release.wait(timeout=2.0):
            raise TimeoutError("test channel send was not released")
        return super().send_prompt(request)


class SelectiveAuditLog:
    def __init__(
        self,
        path: Path,
        *,
        fail_events: set[str] | None = None,
        order: list[str] | None = None,
    ) -> None:
        self._log = PermissionEventsLog(path)
        self.fail_events = fail_events or set()
        self.order = order

    def append_durable(self, event: str, **kwargs: Any) -> dict[str, Any]:
        if self.order is not None:
            self.order.append(f"audit:{event}:start")
        if event in self.fail_events:
            raise OSError("simulated audit failure")
        row = self._log.append_durable(event, **kwargs)  # type: ignore[arg-type]
        if self.order is not None:
            self.order.append(f"audit:{event}:complete")
        return row


def make_candidate(**overrides: Any) -> OperatorPermissionCandidate:
    data: dict[str, Any] = {
        "persona": "test-pilot",
        "substrate": "agy",
        "action_class": "read_file",
        "requested_path": "/tmp/requested.txt",
        "canonical_path": "/tmp/canonical.txt",
        "origin_chat_id": OPERATOR_CHAT_ID,
        "lane_class": "foreground_chat",
        "session_id": "session-1",
        "transport_generation": 1,
    }
    data.update(overrides)
    return OperatorPermissionCandidate(**data)


def decision_for(prompt: SentPrompt, **overrides: Any) -> OperatorPermissionDecision:
    data: dict[str, Any] = {
        "schema": PERMISSION_DECISION_SCHEMA,
        "action": "allow_once",
        "scope": "once",
        "request_id": prompt.snapshot.request_id,
        "operator_chat_id": OPERATOR_CHAT_ID,
        "operator_user_id": OPERATOR_USER_ID,
        "telegram_message_id": prompt.message_id,
        "callback_query_id": "callback-1",
    }
    data.update(overrides)
    return OperatorPermissionDecision(**data)


@pytest.fixture
def coordinator_factory(tmp_path: Path):
    coordinators: list[OperatorPermissionCoordinator] = []

    def factory(
        *,
        channel: FakeChannel | None = None,
        audit_log: object | None = None,
        ttl: float = 1.0,
        suppression: float = 1.0,
        metrics: MetricsCollector | None = None,
        monotonic: object | None = None,
    ) -> OperatorPermissionCoordinator:
        path = tmp_path / "permission-events.jsonl"
        config = OperatorPermissionsConfig(
            enabled=True,
            dynamic_read_file=True,
            request_ttl_seconds=ttl,
            repeat_suppression_seconds=suppression,
            operator_chat_id=OPERATOR_CHAT_ID,
            operator_user_id=OPERATOR_USER_ID,
            audit_path=path,
        )
        coordinator = OperatorPermissionCoordinator(
            config=config,
            audit_log=audit_log or PermissionEventsLog(path),  # type: ignore[arg-type]
            channel=channel or FakeChannel(),
            metrics=metrics or MetricsCollector(),
            monotonic=monotonic,  # type: ignore[arg-type]
        )
        coordinators.append(coordinator)
        return coordinator

    yield factory
    for coordinator in coordinators:
        coordinator.shutdown(timeout=1.0)


def read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


async def wait_for_condition(predicate, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.002)
    raise AssertionError("condition was not met before timeout")


async def submit_for_prompt(
    coordinator: OperatorPermissionCoordinator,
    channel: FakeChannel,
    candidate: OperatorPermissionCandidate,
):
    before = channel.prompt_count()
    future = coordinator.submit_candidate(asyncio.get_running_loop(), candidate)
    await wait_for_condition(lambda: channel.prompt_count() == before + 1)
    return future, channel.prompt_at(before)


async def submit_resolution(
    coordinator: OperatorPermissionCoordinator,
    candidate: object,
):
    future = coordinator.submit_candidate(asyncio.get_running_loop(), candidate)  # type: ignore[arg-type]
    return await asyncio.wait_for(future, timeout=2.0)


async def apply_decision(
    coordinator: OperatorPermissionCoordinator,
    decision: OperatorPermissionDecision,
):
    return await asyncio.to_thread(coordinator.apply_decision, decision)


async def approve_prompt(
    coordinator: OperatorPermissionCoordinator,
    future: asyncio.Future,
    prompt: SentPrompt,
):
    result = await apply_decision(coordinator, decision_for(prompt))
    assert result.status == "accepted"
    resolution = await asyncio.wait_for(future, timeout=2.0)
    return result, resolution


async def test_request_ids_are_opaque_short_and_distinct(
    coordinator_factory, tmp_path: Path
) -> None:
    channel = FakeChannel()
    coordinator = coordinator_factory(channel=channel)
    candidate = make_candidate()

    first_future, first_prompt = await submit_for_prompt(coordinator, channel, candidate)
    await approve_prompt(coordinator, first_future, first_prompt)
    second_future, second_prompt = await submit_for_prompt(coordinator, channel, candidate)
    await approve_prompt(coordinator, second_future, second_prompt)

    first_id = first_prompt.snapshot.request_id
    second_id = second_prompt.snapshot.request_id
    assert first_id != second_id
    for prompt in (first_prompt, second_prompt):
        request_id = prompt.snapshot.request_id
        assert re.fullmatch(r"[A-Za-z0-9_-]{32}", request_id)
        assert len(request_id.encode("utf-8")) <= 53
        assert len(prompt.snapshot.allow_callback_data.encode("utf-8")) <= 64
        assert len(prompt.snapshot.deny_callback_data.encode("utf-8")) <= 64
        assert prompt.snapshot.allow_callback_data == f"perm:v1:a:{request_id}"
        assert prompt.snapshot.deny_callback_data == f"perm:v1:d:{request_id}"
        assert candidate.canonical_path not in request_id
        assert candidate.session_id not in request_id


def test_fingerprint_includes_provenance_and_suppression_key_is_exactly_scoped() -> None:
    base = make_candidate()
    other_session = replace(base, session_id="session-2")
    other_lane = replace(base, lane_class="unknown")
    other_origin = replace(base, origin_chat_id=999000111)
    other_requested = replace(base, requested_path="/tmp/other-requested.txt")
    other_generation = replace(base, transport_generation=2)
    other_path = replace(base, canonical_path="/tmp/other-canonical.txt")

    assert operator_permission_fingerprint(base) != operator_permission_fingerprint(other_session)
    assert operator_permission_fingerprint(base) != operator_permission_fingerprint(other_lane)
    assert operator_permission_fingerprint(base) != operator_permission_fingerprint(other_origin)
    assert operator_permission_fingerprint(base) != operator_permission_fingerprint(other_path)
    assert operator_permission_fingerprint(base) == operator_permission_fingerprint(
        replace(base, origin_chat_id=str(OPERATOR_CHAT_ID))
    )
    assert operator_permission_fingerprint(base) == operator_permission_fingerprint(other_requested)
    assert operator_permission_fingerprint(base) == operator_permission_fingerprint(
        other_generation
    )

    base_key = operator_repeat_suppression_key(base)
    assert base_key == operator_repeat_suppression_key(other_session)
    assert base_key == operator_repeat_suppression_key(other_lane)
    assert base_key == operator_repeat_suppression_key(other_origin)
    assert base_key == operator_repeat_suppression_key(other_requested)
    assert base_key == operator_repeat_suppression_key(other_generation)
    assert base_key != operator_repeat_suppression_key(other_path)


async def test_request_audit_precedes_prompt_send(coordinator_factory, tmp_path: Path) -> None:
    order: list[str] = []
    audit = SelectiveAuditLog(tmp_path / "permission-events.jsonl", order=order)
    channel = FakeChannel(order=order)
    coordinator = coordinator_factory(channel=channel, audit_log=audit)

    future, prompt = await submit_for_prompt(coordinator, channel, make_candidate())
    await approve_prompt(coordinator, future, prompt)

    assert order.index("audit:request_received:complete") < order.index("channel:send_prompt")


async def test_submission_is_nonblocking_while_channel_io_is_blocked(
    coordinator_factory,
) -> None:
    channel = BlockingSendChannel()
    coordinator = coordinator_factory(channel=channel)

    future = coordinator.submit_candidate(asyncio.get_running_loop(), make_candidate())
    await wait_for_condition(channel.entered.is_set)
    await asyncio.sleep(0.02)
    assert channel.prompt_count() == 0
    assert not future.done()

    channel.release.set()
    await wait_for_condition(lambda: channel.prompt_count() == 1)
    await approve_prompt(coordinator, future, channel.prompt_at(0))


async def test_request_audit_failure_prevents_prompt_send(
    coordinator_factory, tmp_path: Path
) -> None:
    audit = SelectiveAuditLog(
        tmp_path / "permission-events.jsonl", fail_events={"request_received"}
    )
    channel = FakeChannel()
    coordinator = coordinator_factory(channel=channel, audit_log=audit)

    resolution = await submit_resolution(coordinator, make_candidate())

    assert resolution.authority_state == "unavailable"
    assert resolution.reason == "request_audit_failed"
    assert channel.prompt_count() == 0


async def test_pending_cap_and_duplicate_while_pending_are_busy_suppressed(
    coordinator_factory, tmp_path: Path
) -> None:
    channel = FakeChannel()
    coordinator = coordinator_factory(channel=channel)
    first_candidate = make_candidate()
    first_future, first_prompt = await submit_for_prompt(coordinator, channel, first_candidate)
    assert coordinator.pending_count() == 1

    duplicate_future = coordinator.submit_candidate(asyncio.get_running_loop(), first_candidate)
    other_future = coordinator.submit_candidate(
        asyncio.get_running_loop(), make_candidate(canonical_path="/tmp/other.txt")
    )
    duplicate = await asyncio.wait_for(duplicate_future, timeout=2.0)
    other = await asyncio.wait_for(other_future, timeout=2.0)

    assert duplicate.authority_state == "busy_suppressed"
    assert duplicate.reason == "duplicate_pending"
    assert other.authority_state == "busy_suppressed"
    assert other.reason == "pending_cap"
    assert channel.prompt_count() == 1

    rows = read_rows(tmp_path / "permission-events.jsonl")
    suppressed = [row for row in rows if row["event"] == "suppressed_repeat"]
    assert len(suppressed) == 2
    assert {row["authority_state"] for row in suppressed} == {"busy_suppressed"}
    assert {row["evidence"]["error_kind"] for row in suppressed} == {
        "duplicate_pending",
        "pending_cap",
    }
    await approve_prompt(coordinator, first_future, first_prompt)
    assert coordinator.pending_count() == 0


async def test_exact_binding_approval_resolves_future_and_terminal_render(
    coordinator_factory, tmp_path: Path
) -> None:
    channel = FakeChannel()
    coordinator = coordinator_factory(channel=channel)
    future, prompt = await submit_for_prompt(
        coordinator,
        channel,
        make_candidate(origin_chat_id=str(OPERATOR_CHAT_ID)),
    )

    result, resolution = await approve_prompt(coordinator, future, prompt)
    assert channel.terminal_count() == 0
    coordinator.record_response_outcome(prompt.snapshot.request_id, "response_written")
    await wait_for_condition(lambda: channel.terminal_count() == 1)

    assert result.authority_state == "approved_once"
    assert resolution.authority_state == "approved_once"
    assert resolution.decision == "allow_once"
    assert resolution.reason == "operator_decision"
    terminal_request, terminal_state = channel.terminal_at(0)
    assert terminal_request.telegram_message_id == prompt.message_id
    assert terminal_request.authority_state == "pending"
    assert terminal_request.telegram_render_state == "initial"
    assert terminal_state.authority_state == "approved_once"
    assert terminal_state.acp_wire_outcome == "response_written"
    rows = read_rows(tmp_path / "permission-events.jsonl")
    accepted = [row for row in rows if row["event"] == "decision_accepted"]
    assert len(accepted) == 1
    assert accepted[0]["authority_state"] == "approved_once"
    assert accepted[0]["acp_wire_outcome"] == "not_attempted"
    assert accepted[0]["telegram_render_state"] == "initial"
    response_rows = [row for row in rows if row["event"] == "response_sent"]
    assert len(response_rows) == 1
    assert response_rows[0]["acp_wire_outcome"] == "response_written"
    assert any(row["event"] == "terminal_render_applied" for row in rows)


@pytest.mark.parametrize(
    "variant",
    ["denied_via_reject_once", "denied_via_cancelled"],
)
async def test_denied_response_written_records_exact_variant_in_state_audit_and_render(
    coordinator_factory, tmp_path: Path, variant: str
) -> None:
    channel = FakeChannel()
    coordinator = coordinator_factory(channel=channel)
    future, prompt = await submit_for_prompt(coordinator, channel, make_candidate())

    result = await apply_decision(coordinator, decision_for(prompt, action="deny"))
    resolution = await asyncio.wait_for(future, timeout=2.0)
    assert result.status == "accepted"
    assert resolution.authority_state == "denied"

    coordinator.record_response_outcome(
        prompt.snapshot.request_id,
        "response_written",
        decision_variant=variant,
    )
    await wait_for_condition(lambda: channel.terminal_count() == 1)

    _request, terminal = channel.terminal_at(0)
    assert terminal.decision_variant == variant
    terminal_row = coordinator._terminal[prompt.snapshot.request_id]
    assert terminal_row.decision_variant == variant
    rows = read_rows(tmp_path / "permission-events.jsonl")
    response_rows = [row for row in rows if row["event"] == "response_sent"]
    assert len(response_rows) == 1
    assert response_rows[0]["evidence"]["decision_variant"] == variant


async def test_denied_write_failure_does_not_store_or_audit_a_child_response_variant(
    coordinator_factory, tmp_path: Path
) -> None:
    channel = FakeChannel()
    coordinator = coordinator_factory(channel=channel)
    future, prompt = await submit_for_prompt(coordinator, channel, make_candidate())

    result = await apply_decision(coordinator, decision_for(prompt, action="deny"))
    assert result.status == "accepted"
    await asyncio.wait_for(future, timeout=2.0)
    coordinator.record_response_outcome(
        prompt.snapshot.request_id,
        "write_failed",
        failure_kind="write_error",
        decision_variant="denied_via_reject_once",
    )
    await wait_for_condition(lambda: channel.terminal_count() == 1)

    _request, terminal = channel.terminal_at(0)
    assert terminal.decision_variant is None
    terminal_row = coordinator._terminal[prompt.snapshot.request_id]
    assert terminal_row.decision_variant is None
    rows = read_rows(tmp_path / "permission-events.jsonl")
    failure_rows = [row for row in rows if row["event"] == "response_send_failed"]
    assert len(failure_rows) == 1
    assert "decision_variant" not in failure_rows[0].get("evidence", {})


async def test_response_variant_validation_rejects_unknown_machine_values(
    coordinator_factory, tmp_path: Path
) -> None:
    channel = FakeChannel()
    coordinator = coordinator_factory(channel=channel)
    future, prompt = await submit_for_prompt(coordinator, channel, make_candidate())

    result = await apply_decision(coordinator, decision_for(prompt, action="deny"))
    assert result.status == "accepted"
    await asyncio.wait_for(future, timeout=2.0)
    coordinator.record_response_outcome(
        prompt.snapshot.request_id,
        "response_written",
        decision_variant="denied_via_typo",
    )
    await wait_for_condition(lambda: channel.terminal_count() == 1)

    _request, terminal = channel.terminal_at(0)
    assert terminal.decision_variant is None
    terminal_row = coordinator._terminal[prompt.snapshot.request_id]
    assert terminal_row.decision_variant is None
    rows = read_rows(tmp_path / "permission-events.jsonl")
    response_rows = [row for row in rows if row["event"] == "response_sent"]
    assert len(response_rows) == 1
    assert "decision_variant" not in response_rows[0].get("evidence", {})


async def test_decision_audit_is_durable_before_future_resolution(
    coordinator_factory, tmp_path: Path
) -> None:
    decision_audit_started = threading.Event()
    release_decision_audit = threading.Event()

    class BlockingDecisionAuditLog(SelectiveAuditLog):
        def append_durable(self, event: str, **kwargs: Any) -> dict[str, Any]:
            if event == "decision_accepted":
                decision_audit_started.set()
                if not release_decision_audit.wait(timeout=2.0):
                    raise OSError("test decision audit was not released")
            return super().append_durable(event, **kwargs)

    audit = BlockingDecisionAuditLog(tmp_path / "permission-events.jsonl")
    channel = FakeChannel()
    coordinator = coordinator_factory(channel=channel, audit_log=audit)
    future, prompt = await submit_for_prompt(coordinator, channel, make_candidate())
    decision = decision_for(prompt)

    apply_task = asyncio.create_task(asyncio.to_thread(coordinator.apply_decision, decision))
    try:
        await wait_for_condition(decision_audit_started.is_set)
        await asyncio.sleep(0.02)
        assert not future.done()
    finally:
        release_decision_audit.set()

    result = await apply_task
    resolution = await asyncio.wait_for(future, timeout=2.0)
    assert result.status == "accepted"
    assert resolution.authority_state == "approved_once"


async def test_wrong_chat_user_message_unknown_replay_and_unsupported_decisions_never_grant(
    coordinator_factory,
) -> None:
    channel = FakeChannel()
    metrics = MetricsCollector()
    coordinator = coordinator_factory(channel=channel, metrics=metrics)
    future, prompt = await submit_for_prompt(coordinator, channel, make_candidate())
    valid = decision_for(prompt)

    malformed_result = await apply_decision(
        coordinator,
        object.__new__(OperatorPermissionDecision),  # type: ignore[arg-type]
    )
    assert malformed_result.status == "forbidden"
    assert not future.done()

    forbidden_decisions = [
        replace(valid, operator_chat_id=999000111),
        replace(valid, operator_user_id=999000111),
        replace(valid, telegram_message_id=prompt.message_id + 1),
        replace(valid, action="deny", scope="session"),  # type: ignore[arg-type]
    ]
    for decision in forbidden_decisions:
        result = await apply_decision(coordinator, decision)
        assert result.status == "forbidden"
        assert not future.done()

    unknown = await apply_decision(coordinator, replace(valid, request_id="Z" * 32))
    assert unknown.status == "unknown"
    assert not future.done()

    accepted, resolution = await approve_prompt(coordinator, future, prompt)
    assert accepted.status == "accepted"
    assert resolution.authority_state == "approved_once"

    replay = await apply_decision(coordinator, valid)
    assert replay.status == "already_terminal"
    assert replay.authority_state == "approved_once"
    assert metrics.get("operator_permission_approvals_total") == 1.0
    assert metrics.get("operator_permission_forbidden_decisions_total") >= 4.0


class ManualClock:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._now = 0.0

    def __call__(self) -> float:
        with self._lock:
            return self._now

    def advance(self, seconds: float) -> None:
        with self._lock:
            self._now += seconds


async def test_concurrent_duplicate_decisions_have_first_terminal_wins_idempotence(
    coordinator_factory,
) -> None:
    channel = FakeChannel()
    metrics = MetricsCollector()
    coordinator = coordinator_factory(channel=channel, metrics=metrics)
    future, prompt = await submit_for_prompt(coordinator, channel, make_candidate())
    decision = decision_for(prompt)

    first, second = await asyncio.gather(
        asyncio.to_thread(coordinator.apply_decision, decision),
        asyncio.to_thread(coordinator.apply_decision, decision),
    )
    resolution = await asyncio.wait_for(future, timeout=2.0)

    statuses = sorted(result.status for result in (first, second))
    assert statuses == ["accepted", "already_terminal"]
    assert resolution.authority_state == "approved_once"
    assert metrics.get("operator_permission_approvals_total") == 1.0


async def test_expired_click_loses_even_when_expiry_worker_has_not_yet_woken(
    coordinator_factory, tmp_path: Path
) -> None:
    clock = ManualClock()
    channel = FakeChannel()
    metrics = MetricsCollector()
    coordinator = coordinator_factory(
        channel=channel,
        metrics=metrics,
        ttl=0.03,
        suppression=0.5,
        monotonic=clock,
    )
    future, prompt = await submit_for_prompt(coordinator, channel, make_candidate())

    clock.advance(1.0)
    late = await apply_decision(coordinator, decision_for(prompt))
    resolution = await asyncio.wait_for(future, timeout=2.0)

    assert late.status == "expired"
    assert resolution.authority_state == "expired"
    assert resolution.decision is None
    assert metrics.get("operator_permission_expiries_total") == 1.0
    assert metrics.get("operator_permission_approvals_total") == 0.0

    replay = await apply_decision(coordinator, decision_for(prompt))
    assert replay.status == "expired"


async def test_denial_binds_repeat_suppression_immediately(
    coordinator_factory, tmp_path: Path
) -> None:
    channel = FakeChannel()
    coordinator = coordinator_factory(channel=channel, suppression=5.0)
    candidate = make_candidate()
    future, prompt = await submit_for_prompt(coordinator, channel, candidate)

    deny = await apply_decision(coordinator, decision_for(prompt, action="deny"))
    resolution = await asyncio.wait_for(future, timeout=2.0)
    assert deny.status == "accepted"
    assert resolution.authority_state == "denied"
    assert resolution.decision == "deny"

    repeat = await submit_resolution(coordinator, replace(candidate, session_id="session-2"))
    assert repeat.authority_state == "busy_suppressed"
    assert repeat.reason == "repeat_suppression"
    assert channel.prompt_count() == 1
    rows = read_rows(tmp_path / "permission-events.jsonl")
    assert any(row["event"] == "suppressed_repeat" for row in rows)


async def test_first_expiry_allows_one_retry_and_second_expiry_binds_suppression(
    coordinator_factory,
) -> None:
    channel = FakeChannel()
    coordinator = coordinator_factory(channel=channel, ttl=0.05, suppression=5.0)
    candidate = make_candidate()

    first_future, _first_prompt = await submit_for_prompt(coordinator, channel, candidate)
    first = await asyncio.wait_for(first_future, timeout=2.0)
    assert first.authority_state == "expired"

    second_future, _second_prompt = await submit_for_prompt(coordinator, channel, candidate)
    second = await asyncio.wait_for(second_future, timeout=2.0)
    assert second.authority_state == "expired"
    assert channel.prompt_count() == 2

    suppressed = await submit_resolution(coordinator, replace(candidate, session_id="session-2"))
    assert suppressed.authority_state == "busy_suppressed"
    assert suppressed.reason == "repeat_suppression"
    assert channel.prompt_count() == 2


async def test_transport_cancellation_does_not_reset_expiry_streak(
    coordinator_factory,
) -> None:
    channel = FakeChannel()
    coordinator = coordinator_factory(channel=channel, ttl=0.05, suppression=5.0)
    candidate = make_candidate(transport_generation=1)

    first_future, _first_prompt = await submit_for_prompt(coordinator, channel, candidate)
    assert (await asyncio.wait_for(first_future, timeout=2.0)).authority_state == "expired"

    cancelled_future, _cancelled_prompt = await submit_for_prompt(
        coordinator,
        channel,
        replace(candidate, transport_generation=2, session_id="session-2"),
    )
    coordinator.cancel_transport_generation(2)
    assert (await asyncio.wait_for(cancelled_future, timeout=2.0)).authority_state == (
        "cancelled_transport"
    )

    second_expiry_future, _second_expiry_prompt = await submit_for_prompt(
        coordinator,
        channel,
        replace(candidate, transport_generation=3, session_id="session-3"),
    )
    assert (await asyncio.wait_for(second_expiry_future, timeout=2.0)).authority_state == "expired"

    suppressed = await submit_resolution(
        coordinator,
        replace(candidate, transport_generation=4, session_id="session-4"),
    )
    assert suppressed.authority_state == "busy_suppressed"
    assert suppressed.reason == "repeat_suppression"


async def test_approval_resets_expiry_streak_and_creates_no_positive_cache(
    coordinator_factory,
) -> None:
    channel = FakeChannel()
    coordinator = coordinator_factory(channel=channel, ttl=0.05, suppression=5.0)
    candidate = make_candidate()

    first_future, _first_prompt = await submit_for_prompt(coordinator, channel, candidate)
    assert (await asyncio.wait_for(first_future, timeout=2.0)).authority_state == "expired"

    approved_future, approved_prompt = await submit_for_prompt(coordinator, channel, candidate)
    _result, approved = await approve_prompt(coordinator, approved_future, approved_prompt)
    assert approved.authority_state == "approved_once"

    no_cache_future, _no_cache_prompt = await submit_for_prompt(coordinator, channel, candidate)
    assert channel.prompt_count() == 3
    assert (await asyncio.wait_for(no_cache_future, timeout=2.0)).authority_state == "expired"

    retry_future, retry_prompt = await submit_for_prompt(coordinator, channel, candidate)
    assert channel.prompt_count() == 4
    await approve_prompt(coordinator, retry_future, retry_prompt)


async def test_repeat_suppression_is_memory_only_in_a_new_coordinator(
    coordinator_factory,
) -> None:
    first_channel = FakeChannel()
    second_channel = FakeChannel()
    first = coordinator_factory(channel=first_channel, suppression=30.0)
    second = coordinator_factory(channel=second_channel, suppression=30.0)
    candidate = make_candidate()
    first_future, first_prompt = await submit_for_prompt(first, first_channel, candidate)
    deny = await apply_decision(first, decision_for(first_prompt, action="deny"))
    assert deny.status == "accepted"
    assert (await asyncio.wait_for(first_future, timeout=2.0)).authority_state == "denied"

    second_future, _second_prompt = await submit_for_prompt(second, second_channel, candidate)
    assert second_channel.prompt_count() == 1
    await approve_prompt(second, second_future, second_channel.prompt_at(0))


async def test_new_coordinator_does_not_rehydrate_pending_audit_authority(
    coordinator_factory,
) -> None:
    first_channel = FakeChannel()
    second_channel = FakeChannel()
    first = coordinator_factory(channel=first_channel)
    second = coordinator_factory(channel=second_channel)
    future, prompt = await submit_for_prompt(first, first_channel, make_candidate())

    result = await apply_decision(second, decision_for(prompt))

    assert result.status == "unknown"
    assert not future.done()
    first.shutdown(timeout=1.0)
    resolution = await asyncio.wait_for(future, timeout=2.0)
    assert resolution.authority_state == "cancelled_shutdown"


async def test_transport_generation_cancellation_is_fail_closed_and_generation_bound(
    coordinator_factory, tmp_path: Path
) -> None:
    channel = FakeChannel()
    coordinator = coordinator_factory(channel=channel)
    future, _prompt = await submit_for_prompt(
        coordinator, channel, make_candidate(transport_generation=7)
    )

    coordinator.cancel_transport_generation(7)
    resolution = await asyncio.wait_for(future, timeout=2.0)

    assert resolution.authority_state == "cancelled_transport"
    assert resolution.decision is None
    late = await submit_resolution(coordinator, make_candidate(transport_generation=7))
    assert late.authority_state == "cancelled_transport"
    assert channel.prompt_count() == 1
    rows = read_rows(tmp_path / "permission-events.jsonl")
    assert any(row["event"] == "cancelled_transport" for row in rows)


async def test_shutdown_cancels_pending_and_late_submissions_fail_closed(
    coordinator_factory, tmp_path: Path
) -> None:
    channel = FakeChannel()
    coordinator = coordinator_factory(channel=channel)
    future, _prompt = await submit_for_prompt(coordinator, channel, make_candidate())

    await asyncio.to_thread(coordinator.shutdown)
    resolution = await asyncio.wait_for(future, timeout=2.0)

    assert resolution.authority_state == "cancelled_shutdown"
    assert resolution.decision is None
    late = await submit_resolution(coordinator, make_candidate())
    assert late.authority_state == "cancelled_shutdown"
    assert channel.prompt_count() == 1
    rows = read_rows(tmp_path / "permission-events.jsonl")
    assert any(row["event"] == "cancelled_shutdown" for row in rows)


async def test_decision_audit_failure_prevents_grant(coordinator_factory, tmp_path: Path) -> None:
    audit = SelectiveAuditLog(
        tmp_path / "permission-events.jsonl", fail_events={"decision_accepted"}
    )
    channel = FakeChannel()
    metrics = MetricsCollector()
    coordinator = coordinator_factory(channel=channel, audit_log=audit, metrics=metrics)
    future, prompt = await submit_for_prompt(coordinator, channel, make_candidate())

    result = await apply_decision(coordinator, decision_for(prompt))
    resolution = await asyncio.wait_for(future, timeout=2.0)

    assert result.status == "unavailable"
    assert resolution.authority_state == "unavailable"
    assert resolution.decision is None
    assert resolution.reason == "decision_audit_failed"
    assert metrics.get("operator_permission_approvals_total") == 0.0
    rows = read_rows(tmp_path / "permission-events.jsonl")
    assert not any(row["event"] == "decision_accepted" for row in rows)


async def test_terminal_render_failure_does_not_reverse_authority_or_resolution(
    coordinator_factory, tmp_path: Path
) -> None:
    channel = FakeChannel(render_error=RuntimeError("simulated render failure"))
    coordinator = coordinator_factory(channel=channel)
    future, prompt = await submit_for_prompt(coordinator, channel, make_candidate())

    result = await apply_decision(coordinator, decision_for(prompt))
    resolution = await asyncio.wait_for(future, timeout=2.0)
    assert channel.terminal_count() == 0
    coordinator.record_response_outcome(prompt.snapshot.request_id, "response_written")
    await wait_for_condition(lambda: channel.terminal_count() == 1)

    assert result.status == "accepted"
    assert resolution.authority_state == "approved_once"
    assert resolution.decision == "allow_once"
    _request, terminal = channel.terminal_at(0)
    assert terminal.authority_state == "approved_once"
    rows = read_rows(tmp_path / "permission-events.jsonl")
    render_failures = [row for row in rows if row["event"] == "terminal_render_failed"]
    assert len(render_failures) == 1
    assert render_failures[0]["telegram_render_state"] == "render_failed"
    assert render_failures[0]["evidence"]["failure_kind"] == "render_failed"


async def test_send_failure_is_fail_closed_and_counted(coordinator_factory, tmp_path: Path) -> None:
    channel = FakeChannel(send_error=RuntimeError("simulated channel failure"))
    metrics = MetricsCollector()
    coordinator = coordinator_factory(channel=channel, metrics=metrics)

    resolution = await submit_resolution(coordinator, make_candidate())

    assert resolution.authority_state == "prompt_send_failed"
    assert resolution.reason == "send_prompt_failed"
    assert metrics.get("operator_permission_send_failures_total") == 1.0
    rows = read_rows(tmp_path / "permission-events.jsonl")
    text = json.dumps(rows)
    events = [row["event"] for row in rows]
    assert events[:2] == ["request_received", "prompt_send_started"]
    assert "prompt_send_failed" in events
    assert "simulated channel failure" not in text


async def test_malformed_and_ineligible_candidates_fail_closed_without_prompt_or_audit(
    coordinator_factory, tmp_path: Path
) -> None:
    channel = FakeChannel()
    metrics = MetricsCollector()
    coordinator = coordinator_factory(channel=channel, metrics=metrics)
    base = make_candidate()
    malformed = [
        "not-a-candidate",
        object.__new__(OperatorPermissionCandidate),
        replace(base, action_class="write_file"),  # type: ignore[arg-type]
        replace(base, canonical_path="relative/path.txt"),
        replace(base, origin_chat_id=0),
    ]
    ineligible = [
        *(
            replace(base, lane_class=lane_class)
            for lane_class in (
                "system_background",
                "continuation_or_resumed",
                "automation",
                "memory_background",
                "task_subagent",
                "unknown",
            )
        ),
        replace(base, origin_chat_id=999000111),
    ]

    for candidate in [*malformed, *ineligible]:
        resolution = await submit_resolution(coordinator, candidate)
        assert resolution.authority_state == "unavailable"
        assert resolution.decision is None

    assert channel.prompt_count() == 0
    assert metrics.get("operator_permission_malformed_candidates_total") == float(len(malformed))
    assert metrics.get("operator_permission_ineligible_candidates_total") == float(len(ineligible))
    assert read_rows(tmp_path / "permission-events.jsonl") == []


def test_response_failure_hook_is_counted(coordinator_factory) -> None:
    metrics = MetricsCollector()
    coordinator = coordinator_factory(metrics=metrics)

    coordinator.record_response_failure()
    coordinator.record_response_failure()

    assert metrics.get("operator_permission_response_failures_total") == 2.0


async def test_audit_rows_use_schema_scope_state_tuples_and_no_raw_payloads(
    coordinator_factory, tmp_path: Path
) -> None:
    channel = FakeChannel()
    coordinator = coordinator_factory(channel=channel)
    future, prompt = await submit_for_prompt(coordinator, channel, make_candidate())
    await approve_prompt(coordinator, future, prompt)

    rows = read_rows(tmp_path / "permission-events.jsonl")
    assert rows
    authority_states = set(PermissionAuthorityState.__args__)
    wire_outcomes = set(PermissionAcpWireOutcome.__args__)
    render_states = set(PermissionTelegramRenderState.__args__)
    for row in rows:
        assert row["schema"] == permission_events.PERMISSION_AUDIT_SCHEMA
        assert row["scope"] == "once"
        assert row["authority_state"] in authority_states
        assert row["acp_wire_outcome"] in wire_outcomes
        assert row["telegram_render_state"] in render_states
        assert row["acp_wire_outcome"] == "not_attempted"
        evidence = row.get("evidence", {})
        assert set(evidence) <= permission_events._ALLOWED_EVIDENCE_KEYS
        assert all(not isinstance(value, (dict, list, tuple)) for value in evidence.values())
        for forbidden_key in ("raw_payload", "payload", "params", "tool_call", "model_text"):
            assert forbidden_key not in evidence
            assert forbidden_key not in row

    by_event = {row["event"]: row for row in rows}
    assert by_event["request_received"]["telegram_render_state"] == "not_applicable"
    assert by_event["prompt_sent"]["telegram_render_state"] == "initial"
    assert by_event["decision_accepted"]["authority_state"] == "approved_once"
    assert by_event["decision_accepted"]["telegram_render_state"] == "initial"


async def test_conflicting_allow_then_deny_uses_first_terminal_decision(
    coordinator_factory,
) -> None:
    channel = FakeChannel()
    coordinator = coordinator_factory(channel=channel)
    future, prompt = await submit_for_prompt(coordinator, channel, make_candidate())

    allow = await apply_decision(coordinator, decision_for(prompt, action="allow_once"))
    deny_after_allow = await apply_decision(coordinator, decision_for(prompt, action="deny"))
    resolution = await asyncio.wait_for(future, timeout=2.0)

    assert allow.status == "accepted"
    assert deny_after_allow.status == "already_terminal"
    assert deny_after_allow.authority_state == "approved_once"
    assert deny_after_allow.decision == "allow_once"
    assert resolution.authority_state == "approved_once"
    assert resolution.decision == "allow_once"


async def test_decision_commit_starting_before_expiry_is_serialization_ordered(
    coordinator_factory, tmp_path: Path
) -> None:
    decision_audit_started = threading.Event()
    release_decision_audit = threading.Event()

    class BlockingDecisionAuditLog(SelectiveAuditLog):
        def append_durable(self, event: str, **kwargs: Any) -> dict[str, Any]:
            if event == "decision_accepted":
                decision_audit_started.set()
                if not release_decision_audit.wait(timeout=2.0):
                    raise OSError("test decision audit was not released")
            return super().append_durable(event, **kwargs)

    clock = ManualClock()
    audit = BlockingDecisionAuditLog(tmp_path / "permission-events.jsonl")
    channel = FakeChannel()
    coordinator = coordinator_factory(
        channel=channel,
        audit_log=audit,
        ttl=0.03,
        monotonic=clock,
    )
    future, prompt = await submit_for_prompt(coordinator, channel, make_candidate())

    apply_task = asyncio.create_task(
        asyncio.to_thread(coordinator.apply_decision, decision_for(prompt))
    )
    try:
        await wait_for_condition(decision_audit_started.is_set)
        clock.advance(1.0)
        await asyncio.sleep(0.02)
        assert not future.done()
    finally:
        release_decision_audit.set()

    result = await apply_task
    resolution = await asyncio.wait_for(future, timeout=2.0)
    assert result.status == "accepted"
    assert resolution.authority_state == "approved_once"


async def test_active_repeat_suppression_survives_capacity_pressure(
    coordinator_factory, monkeypatch
) -> None:
    monkeypatch.setattr(operator_permissions, "_REPEAT_STATE_LIMIT", 4)
    channel = FakeChannel()
    coordinator = coordinator_factory(channel=channel, suppression=30.0)
    target = make_candidate(canonical_path="/tmp/denied-target.txt")

    target_future, target_prompt = await submit_for_prompt(coordinator, channel, target)
    deny = await apply_decision(coordinator, decision_for(target_prompt, action="deny"))
    assert deny.status == "accepted"
    assert (await asyncio.wait_for(target_future, timeout=2.0)).authority_state == "denied"

    for index in range(8):
        candidate = make_candidate(
            canonical_path=f"/tmp/approved-pressure-{index}.txt",
            session_id=f"pressure-{index}",
        )
        future, prompt = await submit_for_prompt(coordinator, channel, candidate)
        await approve_prompt(coordinator, future, prompt)

    repeat = await submit_resolution(
        coordinator,
        replace(target, session_id="after-capacity-pressure"),
    )
    assert repeat.authority_state == "busy_suppressed"
    assert repeat.reason == "repeat_suppression"
    assert channel.prompt_count() == 9


async def test_repeat_state_capacity_fails_closed_without_evicting_active_suppression(
    coordinator_factory, monkeypatch
) -> None:
    monkeypatch.setattr(operator_permissions, "_REPEAT_STATE_LIMIT", 4)
    channel = FakeChannel()
    coordinator = coordinator_factory(channel=channel, suppression=30.0)

    first_prompt: SentPrompt | None = None
    for index in range(4):
        candidate = make_candidate(
            canonical_path=f"/tmp/denied-pressure-{index}.txt",
            session_id=f"denied-pressure-{index}",
        )
        future, prompt = await submit_for_prompt(coordinator, channel, candidate)
        if first_prompt is None:
            first_prompt = prompt
        deny = await apply_decision(coordinator, decision_for(prompt, action="deny"))
        assert deny.status == "accepted"
        assert (await asyncio.wait_for(future, timeout=2.0)).authority_state == "denied"

    overflow = await submit_resolution(
        coordinator,
        make_candidate(canonical_path="/tmp/capacity-overflow.txt", session_id="overflow"),
    )
    assert overflow.authority_state == "busy_suppressed"
    assert overflow.reason == "repeat_state_capacity"
    assert channel.prompt_count() == 4

    assert first_prompt is not None
    first_repeat = await submit_resolution(
        coordinator,
        make_candidate(canonical_path="/tmp/denied-pressure-0.txt", session_id="retry"),
    )
    assert first_repeat.authority_state == "busy_suppressed"
    assert first_repeat.reason == "repeat_suppression"


async def test_submission_intake_is_bounded_and_overflow_fails_closed(
    coordinator_factory, monkeypatch
) -> None:
    monkeypatch.setattr(operator_permissions, "_SUBMISSION_INTAKE_LIMIT", 2)
    channel = BlockingSendChannel()
    metrics = MetricsCollector()
    coordinator = coordinator_factory(channel=channel, metrics=metrics)

    first_future = coordinator.submit_candidate(asyncio.get_running_loop(), make_candidate())
    await wait_for_condition(channel.entered.is_set)
    second_future = coordinator.submit_candidate(
        asyncio.get_running_loop(), make_candidate(canonical_path="/tmp/queued-second.txt")
    )
    overflow_futures = [
        coordinator.submit_candidate(
            asyncio.get_running_loop(),
            make_candidate(canonical_path=f"/tmp/intake-overflow-{index}.txt"),
        )
        for index in range(5)
    ]

    overflow_resolutions = [
        await asyncio.wait_for(future, timeout=2.0) for future in overflow_futures
    ]
    assert {resolution.authority_state for resolution in overflow_resolutions} == {
        "busy_suppressed"
    }
    assert {resolution.reason for resolution in overflow_resolutions} == {"submission_queue_full"}
    assert not first_future.done()
    assert not second_future.done()
    assert metrics.get("operator_permission_intake_overflow_total") == 5.0

    channel.release.set()
    await wait_for_condition(lambda: channel.prompt_count() == 1)
    second = await asyncio.wait_for(second_future, timeout=2.0)
    assert second.authority_state == "busy_suppressed"
    assert second.reason == "pending_cap"
    await approve_prompt(coordinator, first_future, channel.prompt_at(0))


async def test_write_failure_outcome_is_audited_and_wire_aware_render_still_applies(
    coordinator_factory, tmp_path: Path
) -> None:
    channel = FakeChannel()
    metrics = MetricsCollector()
    coordinator = coordinator_factory(channel=channel, metrics=metrics)
    future, prompt = await submit_for_prompt(coordinator, channel, make_candidate())

    await approve_prompt(coordinator, future, prompt)
    assert channel.terminal_count() == 0
    coordinator.record_response_outcome(
        prompt.snapshot.request_id,
        "write_failed",
        failure_kind="transport_closed",
    )
    await wait_for_condition(lambda: channel.terminal_count() == 1)

    _request, terminal = channel.terminal_at(0)
    assert terminal.acp_wire_outcome == "write_failed"
    rows = read_rows(tmp_path / "permission-events.jsonl")
    failure_rows = [row for row in rows if row["event"] == "response_send_failed"]
    assert len(failure_rows) == 1
    assert failure_rows[0]["acp_wire_outcome"] == "write_failed"
    assert failure_rows[0]["evidence"]["failure_kind"] == "transport_closed"
    assert any(row["event"] == "terminal_render_applied" for row in rows)
    assert metrics.get("operator_permission_response_failures_total") == 1.0


async def test_already_cancelled_future_is_reconciled_when_owning_loop_never_runs(
    coordinator_factory, tmp_path: Path
) -> None:
    channel = FakeChannel()
    coordinator = coordinator_factory(channel=channel)
    owning_loop = asyncio.new_event_loop()
    try:
        future = coordinator.submit_candidate(owning_loop, make_candidate())
        await wait_for_condition(lambda: channel.prompt_count() == 1)
        prompt = channel.prompt_at(0)
        future.cancel()

        result = await apply_decision(coordinator, decision_for(prompt))

        assert result.status == "accepted"
        assert future.cancelled()
        await wait_for_condition(lambda: channel.terminal_count() == 1)
        rows = read_rows(tmp_path / "permission-events.jsonl")
        outcome_rows = [
            row
            for row in rows
            if row["request_id"] == prompt.snapshot.request_id
            and row["event"] in {"response_sent", "response_send_failed"}
        ]
        assert len(outcome_rows) == 1
        assert outcome_rows[0]["event"] == "response_send_failed"
        assert outcome_rows[0]["acp_wire_outcome"] == "write_failed"
        assert outcome_rows[0]["evidence"]["failure_kind"] == "future_cancelled"
        _request, terminal = channel.terminal_at(0)
        assert terminal.acp_wire_outcome == "write_failed"
    finally:
        owning_loop.close()


async def test_transport_finalization_is_inert_before_generation_cancellation(
    coordinator_factory, tmp_path: Path
) -> None:
    channel = FakeChannel()
    coordinator = coordinator_factory(channel=channel)
    future, prompt = await submit_for_prompt(coordinator, channel, make_candidate())
    await approve_prompt(coordinator, future, prompt)

    coordinator.finalize_transport_generation(1)
    coordinator.record_response_outcome(prompt.snapshot.request_id, "response_written")
    await wait_for_condition(lambda: channel.terminal_count() == 1)

    rows = read_rows(tmp_path / "permission-events.jsonl")
    outcome_rows = [
        row
        for row in rows
        if row["request_id"] == prompt.snapshot.request_id
        and row["event"] in {"response_sent", "response_send_failed"}
    ]
    assert len(outcome_rows) == 1
    assert outcome_rows[0]["event"] == "response_sent"
    assert outcome_rows[0]["acp_wire_outcome"] == "response_written"
    assert not any(row["event"] == "response_send_failed" for row in rows)


async def test_pending_future_loop_accepts_but_never_runs_is_finalized(
    coordinator_factory, tmp_path: Path
) -> None:
    channel = FakeChannel()
    metrics = MetricsCollector()
    coordinator = coordinator_factory(channel=channel, metrics=metrics)
    owning_loop = asyncio.new_event_loop()
    try:
        future = coordinator.submit_candidate(owning_loop, make_candidate())
        await wait_for_condition(lambda: channel.prompt_count() == 1)
        prompt = channel.prompt_at(0)

        result = await apply_decision(coordinator, decision_for(prompt))

        assert result.status == "accepted"
        assert not future.done()
        assert not owning_loop.is_running()
        assert not owning_loop.is_closed()
        terminal_row = coordinator._terminal[prompt.snapshot.request_id]
        assert terminal_row.acp_wire_outcome == "not_attempted"
        assert terminal_row.telegram_render_state == "initial"

        coordinator.cancel_transport_generation(1)
        coordinator.finalize_transport_generation(1)
        coordinator.finalize_transport_generation(1)
        coordinator.record_response_outcome(
            prompt.snapshot.request_id,
            "write_failed",
            failure_kind="loop_closed",
        )
        replay_result = await apply_decision(coordinator, decision_for(prompt))
        assert replay_result.status == "already_terminal"
        assert replay_result.authority_state == "approved_once"
        assert replay_result.decision == "allow_once"
        await wait_for_condition(lambda: channel.terminal_count() == 1)

        rows = read_rows(tmp_path / "permission-events.jsonl")
        outcome_rows = [
            row
            for row in rows
            if row["request_id"] == prompt.snapshot.request_id
            and row["event"] in {"response_sent", "response_send_failed"}
        ]
        assert len(outcome_rows) == 1
        assert outcome_rows[0]["event"] == "response_send_failed"
        assert outcome_rows[0]["acp_wire_outcome"] == "write_failed"
        assert outcome_rows[0]["evidence"]["failure_kind"] == "transport_closed"
        render_rows = [
            row
            for row in rows
            if row["request_id"] == prompt.snapshot.request_id
            and row["event"] in {"terminal_render_applied", "terminal_render_failed"}
        ]
        assert len(render_rows) == 1
        assert terminal_row.authority_state == "approved_once"
        assert terminal_row.acp_wire_outcome == "write_failed"
        assert terminal_row.telegram_render_state == "terminal_applied"
        assert terminal_row.loop is None
        assert terminal_row.future is None
        assert metrics.get("operator_permission_response_failures_total") == 1.0
        assert not future.done()
    finally:
        owning_loop.close()


async def test_terminal_churn_cannot_orphan_delayed_operator_wire_outcome(
    coordinator_factory, monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(operator_permissions, "_TERMINAL_STATE_LIMIT", 4)
    channel = FakeChannel()
    coordinator = coordinator_factory(channel=channel)
    target = make_candidate(canonical_path="/tmp/approved-delayed-target.txt")

    target_future, target_prompt = await submit_for_prompt(coordinator, channel, target)
    await approve_prompt(coordinator, target_future, target_prompt)

    blocker = make_candidate(
        canonical_path="/tmp/pending-blocker.txt",
        session_id="pending-blocker",
    )
    _blocker_future, _blocker_prompt = await submit_for_prompt(coordinator, channel, blocker)
    for index in range(12):
        duplicate = await submit_resolution(
            coordinator,
            replace(blocker, session_id=f"duplicate-pressure-{index}"),
        )
        assert duplicate.authority_state == "busy_suppressed"

    coordinator.record_response_outcome(target_prompt.snapshot.request_id, "response_written")
    await wait_for_condition(lambda: channel.terminal_count() == 1)

    terminal_request, terminal_state = channel.terminal_at(0)
    assert terminal_request.request_id == target_prompt.snapshot.request_id
    assert terminal_state.acp_wire_outcome == "response_written"
    rows = read_rows(tmp_path / "permission-events.jsonl")
    assert any(
        row["event"] == "response_sent" and row["request_id"] == target_prompt.snapshot.request_id
        for row in rows
    )
    assert any(
        row["event"] == "terminal_render_applied"
        and row["request_id"] == target_prompt.snapshot.request_id
        for row in rows
    )


async def test_terminal_state_capacity_backpressures_new_prompts_without_evicting_evidence(
    coordinator_factory, monkeypatch
) -> None:
    monkeypatch.setattr(operator_permissions, "_TERMINAL_STATE_LIMIT", 2)
    channel = FakeChannel()
    coordinator = coordinator_factory(channel=channel)

    for index in range(2):
        future, prompt = await submit_for_prompt(
            coordinator,
            channel,
            make_candidate(
                canonical_path=f"/tmp/unresolved-terminal-{index}.txt",
                session_id=f"unresolved-terminal-{index}",
            ),
        )
        await approve_prompt(coordinator, future, prompt)

    suppressed = await submit_resolution(
        coordinator,
        make_candidate(canonical_path="/tmp/terminal-capacity.txt", session_id="capacity"),
    )
    assert suppressed.authority_state == "busy_suppressed"
    assert suppressed.reason == "terminal_state_capacity"
    assert channel.prompt_count() == 2


async def test_prompt_send_started_audit_failure_prevents_prompt_display(
    coordinator_factory, tmp_path: Path
) -> None:
    audit = SelectiveAuditLog(
        tmp_path / "permission-events.jsonl", fail_events={"prompt_send_started"}
    )
    channel = FakeChannel()
    coordinator = coordinator_factory(channel=channel, audit_log=audit)

    resolution = await submit_resolution(coordinator, make_candidate())

    assert resolution.authority_state == "unavailable"
    assert resolution.reason == "prompt_start_audit_failed"
    assert channel.prompt_count() == 0
    rows = read_rows(tmp_path / "permission-events.jsonl")
    assert [row["event"] for row in rows] == ["request_received"]


async def test_already_cancelled_generation_wire_state_is_not_applicable_and_not_overwritten(
    coordinator_factory, tmp_path: Path
) -> None:
    channel = FakeChannel()
    coordinator = coordinator_factory(channel=channel)
    coordinator.cancel_transport_generation(7)

    resolution = await submit_resolution(coordinator, make_candidate(transport_generation=7))
    assert resolution.authority_state == "cancelled_transport"
    assert resolution.request_id is not None
    terminal_row = coordinator._terminal[resolution.request_id]
    assert terminal_row.loop is None
    assert terminal_row.future is None

    coordinator.record_response_outcome(resolution.request_id, "response_written")
    unknown_probe = OperatorPermissionDecision(
        schema=PERMISSION_DECISION_SCHEMA,
        action="allow_once",
        scope="once",
        request_id="Z" * 32,
        operator_chat_id=OPERATOR_CHAT_ID,
        operator_user_id=OPERATOR_USER_ID,
        telegram_message_id=1,
    )
    probe_result = await apply_decision(coordinator, unknown_probe)
    assert probe_result.status == "unknown"

    rows = read_rows(tmp_path / "permission-events.jsonl")
    cancelled = [row for row in rows if row["event"] == "cancelled_transport"]
    assert cancelled
    assert all(row["acp_wire_outcome"] == "not_applicable" for row in cancelled)
    assert not any(row["event"] in {"response_sent", "response_send_failed"} for row in rows)


async def test_already_cancelled_generation_with_closed_loop_does_not_write_loop_failure(
    coordinator_factory, tmp_path: Path
) -> None:
    channel = FakeChannel()
    coordinator = coordinator_factory(channel=channel)
    coordinator.cancel_transport_generation(7)
    closed_loop = asyncio.new_event_loop()
    try:
        future = coordinator.submit_candidate(
            closed_loop,
            make_candidate(transport_generation=7),
        )
    finally:
        closed_loop.close()

    assert not future.done()
    path = tmp_path / "permission-events.jsonl"
    await wait_for_condition(
        lambda: any(row["event"] == "cancelled_transport" for row in read_rows(path))
    )
    rows = read_rows(path)
    cancelled = [row for row in rows if row["event"] == "cancelled_transport"]
    assert cancelled
    assert all(row["acp_wire_outcome"] == "not_applicable" for row in cancelled)
    assert not any(row["event"] == "response_send_failed" for row in rows)
