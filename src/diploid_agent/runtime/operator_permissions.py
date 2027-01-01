"""In-memory operator permission coordinator core.

This module is deliberately not wired into runtime construction. It owns pending
permission authority for one operator channel while keeping audit, ACP wire, and
Telegram render evidence separate.

T5 runtime integration constraints: close and finalize every front ACP transport
generation before coordinator shutdown, and preserve exactly one front-transport
generation namespace per coordinator. Any future multi-client/shared-coordinator
use must either enforce that singleton or namespace generations by transport
identity before construction.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import queue
import re
import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, Protocol, cast

from diploid_agent.config import OperatorPermissionsConfig
from diploid_agent.lanes import LANE_CLASSES, LANE_FOREGROUND_CHAT, LaneClass
from diploid_agent.metrics import MetricsCollector
from diploid_agent.runtime.permission_events import (
    PermissionAcpWireOutcome,
    PermissionAuditEvent,
    PermissionAuthorityState,
    PermissionEventsLog,
    PermissionTelegramRenderState,
)

PERMISSION_DECISION_SCHEMA = "operator-permission-decision/v1"
OperatorPermissionAction = Literal["allow_once", "deny"]
OperatorPermissionDecisionVariant = Literal[
    "denied_via_reject_once",
    "denied_via_cancelled",
]
TerminalRenderResult = Literal["applied", "render_failed"]
OperatorPermissionDecisionStatus = Literal[
    "accepted",
    "already_terminal",
    "expired",
    "unknown",
    "forbidden",
    "unavailable",
]

_CALLBACK_ALLOW_PREFIX = "perm:v1:a:"
_CALLBACK_DENY_PREFIX = "perm:v1:d:"
_CALLBACK_ID_BYTES_LIMIT = 53
_MACHINE_CODE_RE = re.compile(r"^[a-z0-9][a-z0-9_:-]{0,79}$")
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,128}$")
_MAX_TEXT_CHARS = 256
_MAX_PATH_CHARS = 8192
_TERMINAL_STATE_LIMIT = 1024
_REPEAT_STATE_LIMIT = 4096
_CANCELLED_GENERATION_LIMIT = 256
_SUBMISSION_INTAKE_LIMIT = 8


@dataclass(frozen=True, slots=True)
class OperatorPermissionCandidate:
    """Canonical scalar evidence for one dynamic exact-read permission request."""

    persona: str
    substrate: str
    action_class: Literal["read_file"]
    requested_path: str
    canonical_path: str
    origin_chat_id: str | int
    lane_class: LaneClass
    session_id: str | None
    transport_generation: int


@dataclass(frozen=True, slots=True)
class OperatorPermissionDecision:
    """Strict decision evidence shape for the future HTTP control endpoint."""

    schema: Literal["operator-permission-decision/v1"]
    action: Literal["allow_once", "deny"]
    scope: Literal["once"]
    request_id: str
    operator_chat_id: int
    operator_user_id: int
    telegram_message_id: int
    callback_query_id: str | None = None


@dataclass(frozen=True, slots=True)
class OperatorPermissionRequestSnapshot:
    """Sanitized immutable request evidence exposed to the channel seam."""

    request_id: str
    fingerprint: str
    persona: str
    substrate: str
    action_class: Literal["read_file"]
    requested_path: str
    canonical_path: str
    origin_chat_id: int
    lane_class: LaneClass
    session_id: str | None
    transport_generation: int
    expires_at: datetime
    scope: Literal["once"]
    allow_callback_data: str
    deny_callback_data: str
    telegram_message_id: int | None
    authority_state: PermissionAuthorityState
    acp_wire_outcome: PermissionAcpWireOutcome
    telegram_render_state: PermissionTelegramRenderState


@dataclass(frozen=True, slots=True)
class OperatorPermissionTerminalState:
    """Terminal authority evidence passed to the non-authoritative renderer."""

    request_id: str
    authority_state: PermissionAuthorityState
    acp_wire_outcome: PermissionAcpWireOutcome
    terminal_at: datetime
    decision: OperatorPermissionAction | None
    reason: str
    scope: Literal["once"] = "once"
    decision_variant: OperatorPermissionDecisionVariant | None = None


@dataclass(frozen=True, slots=True)
class OperatorPermissionResolution:
    """Structured fail-closed resolution consumed by the future ACP bridge."""

    request_id: str | None
    authority_state: PermissionAuthorityState
    decision: OperatorPermissionAction | None
    reason: str
    fingerprint: str | None = None
    suppression_key: str | None = None


@dataclass(frozen=True, slots=True)
class OperatorPermissionDecisionResult:
    """Authoritative result for the future HTTP decision endpoint."""

    status: OperatorPermissionDecisionStatus
    request_id: str | None
    authority_state: PermissionAuthorityState | None = None
    decision: OperatorPermissionAction | None = None


class OperatorPermissionChannel(Protocol):
    """Narrow runtime-to-Telegram channel seam; T6 provides the real adapter."""

    def send_prompt(self, request: OperatorPermissionRequestSnapshot) -> int:
        """Send the initial prompt and return its exact Telegram message id."""
        ...

    def apply_terminal(
        self,
        request: OperatorPermissionRequestSnapshot,
        state: OperatorPermissionTerminalState,
    ) -> TerminalRenderResult:
        """Best-effort terminal render; render evidence never changes authority."""
        ...


class UnavailableOperatorPermissionChannel:
    """Fail-closed T5 channel used until the T6 Telegram adapter exists."""

    def send_prompt(self, request: OperatorPermissionRequestSnapshot) -> int:
        raise RuntimeError("operator permission channel is unavailable")

    def apply_terminal(
        self,
        request: OperatorPermissionRequestSnapshot,
        state: OperatorPermissionTerminalState,
    ) -> TerminalRenderResult:
        return "render_failed"


@dataclass(slots=True)
class _RequestState:
    candidate: OperatorPermissionCandidate
    request_id: str
    fingerprint: str
    suppression_key: str
    expires_mono: float
    expires_at: datetime
    loop: asyncio.AbstractEventLoop | None
    future: asyncio.Future[OperatorPermissionResolution] | None
    snapshot: OperatorPermissionRequestSnapshot
    authority_state: PermissionAuthorityState = "received"
    acp_wire_outcome: PermissionAcpWireOutcome = "not_attempted"
    telegram_render_state: PermissionTelegramRenderState = "not_applicable"
    telegram_message_id: int | None = None
    decision: OperatorPermissionAction | None = None
    decision_variant: OperatorPermissionDecisionVariant | None = None
    terminal_reason: str | None = None
    terminal_at: datetime | None = None
    terminal_reserved: bool = False

    def retire_delivery(self) -> None:
        """Drop the row's private delivery references after transport reconciliation."""
        self.loop = None
        self.future = None


@dataclass(slots=True)
class _RepeatState:
    suppressed_until: float = 0.0
    expiry_streak: int = 0
    last_expiry: float | None = None


@dataclass(slots=True)
class _SubmitCommand:
    candidate: object
    loop: asyncio.AbstractEventLoop
    future: asyncio.Future[OperatorPermissionResolution]


@dataclass(slots=True)
class _DecisionCommand:
    decision: object
    done: threading.Event = field(default_factory=threading.Event)
    result: OperatorPermissionDecisionResult | None = None


@dataclass(slots=True)
class _CancelTransportCommand:
    generation: object


@dataclass(slots=True)
class _FinalizeTransportCommand:
    generation: object


@dataclass(slots=True)
class _ResponseOutcomeCommand:
    request_id: object
    outcome: object
    failure_kind: object = None
    decision_variant: object = None


@dataclass(slots=True)
class _ShutdownCommand:
    pass


def _hash_parts(label: str, parts: list[object]) -> str:
    encoded = json.dumps([label, *parts], ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def operator_permission_fingerprint(candidate: OperatorPermissionCandidate) -> str:
    """Return the audit/correlation fingerprint, including provenance."""
    return _hash_parts(
        "operator-permission-fingerprint/v1",
        [
            candidate.persona,
            candidate.substrate,
            candidate.action_class,
            candidate.canonical_path,
            _canonical_origin_chat_id(candidate.origin_chat_id),
            candidate.session_id,
            candidate.lane_class,
        ],
    )


def operator_repeat_suppression_key(candidate: OperatorPermissionCandidate) -> str:
    """Return the repeat key over exactly persona/action class/canonical path."""
    return _hash_parts(
        "operator-permission-repeat/v1",
        [candidate.persona, candidate.action_class, candidate.canonical_path],
    )


def _callback_data(action: OperatorPermissionAction, request_id: str) -> str:
    prefix = _CALLBACK_ALLOW_PREFIX if action == "allow_once" else _CALLBACK_DENY_PREFIX
    return f"{prefix}{request_id}"


def _clean_machine_text(value: object, *, length: int = _MAX_TEXT_CHARS) -> bool:
    return (
        isinstance(value, str)
        and bool(value)
        and len(value) <= length
        and "\x00" not in value
        and not any(ord(ch) < 32 or ord(ch) == 127 for ch in value)
    )


def _canonical_origin_chat_id(value: str | int) -> str | int:
    if isinstance(value, str):
        try:
            parsed = int(value, 10)
        except ValueError:
            return value
        if parsed != 0 and str(parsed) == value:
            return parsed
    return value


def _candidate_shape_error(candidate: object) -> str | None:
    if type(candidate) is not OperatorPermissionCandidate:
        return "bad_type"
    persona = getattr(candidate, "persona", None)
    substrate = getattr(candidate, "substrate", None)
    action_class = getattr(candidate, "action_class", None)
    requested_path = getattr(candidate, "requested_path", None)
    canonical_path = getattr(candidate, "canonical_path", None)
    origin_chat_id = getattr(candidate, "origin_chat_id", None)
    lane_class = getattr(candidate, "lane_class", None)
    session_id = getattr(candidate, "session_id", None)
    transport_generation = getattr(candidate, "transport_generation", None)

    if not _clean_machine_text(persona, length=128):
        return "persona"
    if not isinstance(substrate, str) or not _MACHINE_CODE_RE.fullmatch(substrate):
        return "substrate"
    if action_class != "read_file":
        return "action_class"
    if (
        not isinstance(requested_path, str)
        or not requested_path
        or len(requested_path) > _MAX_PATH_CHARS
        or "\x00" in requested_path
    ):
        return "requested_path"
    if (
        not isinstance(canonical_path, str)
        or not canonical_path
        or len(canonical_path) > _MAX_PATH_CHARS
        or "\x00" in canonical_path
        or not Path(canonical_path).is_absolute()
    ):
        return "canonical_path"
    if isinstance(origin_chat_id, bool) or not isinstance(origin_chat_id, (str, int)):
        return "origin_chat_id"
    if isinstance(origin_chat_id, int) and origin_chat_id == 0:
        return "origin_chat_id"
    if isinstance(origin_chat_id, str) and not _clean_machine_text(origin_chat_id):
        return "origin_chat_id"
    if lane_class not in LANE_CLASSES:
        return "lane_class"
    if session_id is not None and not _clean_machine_text(session_id):
        return "session_id"
    if (
        isinstance(transport_generation, bool)
        or not isinstance(transport_generation, int)
        or transport_generation < 0
    ):
        return "transport_generation"
    return None


def _decision_shape_error(decision: object) -> str | None:
    if type(decision) is not OperatorPermissionDecision:
        return "bad_type"
    schema = getattr(decision, "schema", None)
    action = getattr(decision, "action", None)
    scope = getattr(decision, "scope", None)
    request_id = getattr(decision, "request_id", None)
    operator_chat_id = getattr(decision, "operator_chat_id", None)
    operator_user_id = getattr(decision, "operator_user_id", None)
    telegram_message_id = getattr(decision, "telegram_message_id", None)
    callback_query_id = getattr(decision, "callback_query_id", None)

    if schema != PERMISSION_DECISION_SCHEMA:
        return "schema"
    if action not in ("allow_once", "deny"):
        return "action"
    if scope != "once":
        return "scope"
    if not isinstance(request_id, str) or not _REQUEST_ID_RE.fullmatch(request_id):
        return "request_id"
    for field_name, value in (
        ("operator_chat_id", operator_chat_id),
        ("operator_user_id", operator_user_id),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value == 0:
            return field_name
    if (
        isinstance(telegram_message_id, bool)
        or not isinstance(telegram_message_id, int)
        or telegram_message_id <= 0
    ):
        return "telegram_message_id"
    if callback_query_id is not None and not _clean_machine_text(callback_query_id):
        return "callback_query_id"
    return None


class OperatorPermissionCoordinator:
    """Exclusive in-memory authority for pending operator-permission requests."""

    def __init__(
        self,
        *,
        config: OperatorPermissionsConfig,
        audit_log: PermissionEventsLog,
        channel: OperatorPermissionChannel,
        metrics: MetricsCollector | None = None,
        monotonic: Callable[[], float] | None = None,
    ) -> None:
        if config.max_pending_per_chat != 1:
            raise ValueError("operator permission coordinator requires max_pending_per_chat=1")
        self._config = config
        self._audit_log = audit_log
        self._channel = channel
        self._metrics = metrics
        self._monotonic = monotonic or time.monotonic
        self._commands: queue.Queue[object] = queue.Queue()
        self._state_lock = threading.RLock()
        self._accepting = True
        self._pending: dict[str, _RequestState] = {}
        self._terminal: OrderedDict[str, _RequestState] = OrderedDict()
        self._repeat: OrderedDict[str, _RepeatState] = OrderedDict()
        self._cancelled_generations: OrderedDict[int, None] = OrderedDict()
        self._terminal_reservations = 0
        self._queued_submissions = 0
        self._worker = threading.Thread(
            target=self._worker_main,
            name="operator-permission-coordinator",
            daemon=True,
        )
        self._worker.start()

    def submit_candidate(
        self,
        loop: asyncio.AbstractEventLoop,
        candidate: OperatorPermissionCandidate,
    ) -> asyncio.Future[OperatorPermissionResolution]:
        """Create an ACP-loop future and enqueue canonical work without blocking."""
        if not isinstance(loop, asyncio.AbstractEventLoop):
            raise TypeError("operator permission submission requires an asyncio loop")
        future: asyncio.Future[OperatorPermissionResolution] = loop.create_future()
        command = _SubmitCommand(candidate=candidate, loop=loop, future=future)
        accepted = False
        overflow = False
        with self._state_lock:
            if self._accepting and self._worker.is_alive():
                if self._queued_submissions >= _SUBMISSION_INTAKE_LIMIT:
                    overflow = True
                else:
                    self._queued_submissions += 1
                    self._commands.put_nowait(command)
                    accepted = True
        if overflow:
            self._inc("operator_permission_intake_overflow_total")
            self._resolve_future(
                loop,
                future,
                OperatorPermissionResolution(
                    request_id=None,
                    authority_state="busy_suppressed",
                    decision=None,
                    reason="submission_queue_full",
                ),
            )
        elif not accepted:
            self._resolve_future(
                loop,
                future,
                OperatorPermissionResolution(
                    request_id=None,
                    authority_state="cancelled_shutdown",
                    decision=None,
                    reason="coordinator_shutdown",
                ),
            )
        return future

    def apply_decision(self, decision: object) -> OperatorPermissionDecisionResult:
        """Apply strict decision evidence through the coordinator worker."""
        command = _DecisionCommand(decision=decision)
        accepted = False
        with self._state_lock:
            if self._accepting and self._worker.is_alive():
                self._commands.put_nowait(command)
                accepted = True
        if not accepted:
            return OperatorPermissionDecisionResult(
                status="unavailable",
                request_id=None,
                authority_state="unavailable",
            )
        command.done.wait()
        return command.result or OperatorPermissionDecisionResult(
            status="unavailable",
            request_id=None,
            authority_state="unavailable",
        )

    def cancel_transport_generation(self, generation: int) -> None:
        """Cancel all pending authority bound to one ACP transport generation."""
        with self._state_lock:
            if self._accepting and self._worker.is_alive():
                self._commands.put_nowait(_CancelTransportCommand(generation=generation))

    def finalize_transport_generation(self, generation: int) -> None:
        """Reconcile terminal wire evidence for one invalidated transport generation.

        The caller must fence and enqueue cancellation for the generation first;
        there is no drain or detach prerequisite. Generation-bound writes report
        success at the generation-checked ``stdin.write()`` acceptance boundary,
        so a successful write that linearized before invalidation is already
        enqueued ahead of reconciliation. That boundary is not drain completion,
        kernel handoff, child receipt, or child consumption. Because this is a
        coordinator command, first-write-wins makes repeated finalization
        idempotent.
        """
        with self._state_lock:
            if self._accepting and self._worker.is_alive():
                self._commands.put_nowait(_FinalizeTransportCommand(generation=generation))

    def record_response_outcome(
        self,
        request_id: str,
        outcome: Literal["response_written", "write_failed"],
        *,
        failure_kind: str | None = None,
        decision_variant: str | None = None,
    ) -> None:
        """Record the ACP response outcome for one terminal request.

        T4 calls this after attempting the exactly-once wire write.
        ``response_written`` means the generation-checked ``stdin.write()`` call
        accepted the response bytes into the transport buffer; it is not drain
        completion, child receipt, or child consumption. The worker owns the
        audit append and any wire-aware terminal render; this method is
        deliberately nonblocking for the ACP loop.
        """
        with self._state_lock:
            if self._accepting and self._worker.is_alive():
                self._commands.put_nowait(
                    _ResponseOutcomeCommand(
                        request_id=request_id,
                        outcome=outcome,
                        failure_kind=failure_kind,
                        decision_variant=decision_variant,
                    )
                )

    def shutdown(self, timeout: float | None = None) -> None:
        """Stop intake, cancel pending requests fail-closed, and join the worker.

        T5 must close/finalize all front transport generations before calling
        this. Shutdown scans pending rows only; it cannot enqueue post-shutdown
        wire reconciliation for rows already terminal.
        """
        with self._state_lock:
            if self._accepting:
                self._accepting = False
                self._commands.put_nowait(_ShutdownCommand())
        if threading.current_thread() is not self._worker:
            self._worker.join(timeout)

    def record_response_failure(self) -> None:
        """Count an uncorrelated ACP response-write failure.

        T4 must not call this hook for a failure it also reports through
        ``record_response_outcome``; correlated terminal outcomes already own
        the same counter increment.
        """
        self._inc("operator_permission_response_failures_total")

    def pending_count(self) -> int:
        """Return current in-memory pending depth without exposing path evidence."""
        with self._state_lock:
            return len(self._pending)

    def health_snapshot(self) -> dict[str, int | bool]:
        """Return privacy-bounded lifecycle and retention evidence for health."""
        with self._state_lock:
            return {
                "accepting": self._accepting,
                "worker_alive": self._worker.is_alive(),
                "pending": len(self._pending),
                "retained_terminal": len(self._terminal),
                "cancelled_generations": len(self._cancelled_generations),
            }

    def _inc(self, name: str) -> None:
        if self._metrics is not None:
            self._metrics.inc(name)

    def _worker_main(self) -> None:
        while True:
            self._expire_due()
            timeout = self._next_expiry_timeout()
            try:
                command = self._commands.get(timeout=timeout)
            except queue.Empty:
                continue
            try:
                if isinstance(command, _SubmitCommand):
                    self._process_submission(command)
                elif isinstance(command, _DecisionCommand):
                    self._process_decision_command(command)
                elif isinstance(command, _CancelTransportCommand):
                    self._process_cancel_transport(command)
                elif isinstance(command, _FinalizeTransportCommand):
                    self._process_finalize_transport(command)
                elif isinstance(command, _ResponseOutcomeCommand):
                    self._process_response_outcome(command)
                elif isinstance(command, _ShutdownCommand):
                    self._process_shutdown()
                    break
            except Exception:  # noqa: BLE001 — one bad command must not kill authority ownership
                self._recover_command_failure(command)
            finally:
                if isinstance(command, _SubmitCommand):
                    with self._state_lock:
                        self._queued_submissions = max(0, self._queued_submissions - 1)

    def _recover_command_failure(self, command: object) -> None:
        if isinstance(command, _SubmitCommand):
            self._resolve_future(
                command.loop,
                command.future,
                OperatorPermissionResolution(
                    request_id=None,
                    authority_state="unavailable",
                    decision=None,
                    reason="coordinator_error",
                ),
            )
        elif isinstance(command, _DecisionCommand) and not command.done.is_set():
            command.result = OperatorPermissionDecisionResult(
                status="unavailable",
                request_id=None,
                authority_state="unavailable",
            )
            command.done.set()

    def _next_expiry_timeout(self) -> float | None:
        with self._state_lock:
            expiries = [row.expires_mono for row in self._pending.values()]
        if not expiries:
            return None
        return max(0.0, min(expiries) - self._monotonic())

    def _process_submission(self, command: _SubmitCommand) -> None:
        candidate = command.candidate
        shape_error = _candidate_shape_error(candidate)
        if shape_error is not None:
            self._inc("operator_permission_malformed_candidates_total")
            self._resolve_future(
                command.loop,
                command.future,
                OperatorPermissionResolution(
                    request_id=None,
                    authority_state="unavailable",
                    decision=None,
                    reason="malformed_candidate",
                ),
            )
            return

        candidate = cast(OperatorPermissionCandidate, candidate)
        candidate = replace(
            candidate,
            origin_chat_id=_canonical_origin_chat_id(candidate.origin_chat_id),
        )
        if (
            candidate.origin_chat_id != self._config.operator_chat_id
            or candidate.lane_class != LANE_FOREGROUND_CHAT
        ):
            self._inc("operator_permission_ineligible_candidates_total")
            self._resolve_future(
                command.loop,
                command.future,
                OperatorPermissionResolution(
                    request_id=None,
                    authority_state="unavailable",
                    decision=None,
                    reason="ineligible_candidate",
                ),
            )
            return

        fingerprint = operator_permission_fingerprint(candidate)
        suppression_key = operator_repeat_suppression_key(candidate)
        request_id = self._new_request_id()
        now = self._monotonic()
        expires_mono = now + self._config.request_ttl_seconds
        expires_at = datetime.now(UTC) + timedelta(seconds=self._config.request_ttl_seconds)
        snapshot = self._make_snapshot(
            candidate,
            request_id=request_id,
            fingerprint=fingerprint,
            expires_at=expires_at,
        )
        row = _RequestState(
            candidate=candidate,
            request_id=request_id,
            fingerprint=fingerprint,
            suppression_key=suppression_key,
            expires_mono=expires_mono,
            expires_at=expires_at,
            loop=command.loop,
            future=command.future,
            snapshot=snapshot,
        )
        self._inc("operator_permission_requests_total")

        if candidate.transport_generation in self._cancelled_generations:
            row.authority_state = "cancelled_transport"
            row.acp_wire_outcome = "not_applicable"
            row.terminal_reason = "transport_generation_already_cancelled"
            row.terminal_at = datetime.now(UTC)
            self._append_row_audit(
                row,
                "cancelled_transport",
                evidence={"cancelled_at": row.terminal_at},
            )
            self._remember_terminal(row)
            self._resolve_row(row)
            row.retire_delivery()
            return

        suppression_reason: str | None = None
        with self._state_lock:
            duplicate_pending = any(
                pending.suppression_key == suppression_key for pending in self._pending.values()
            )
            pending_same_chat = any(
                pending.candidate.origin_chat_id == candidate.origin_chat_id
                for pending in self._pending.values()
            )
            repeat = self._repeat.get(suppression_key)
            if repeat is not None:
                self._repeat.move_to_end(suppression_key)
            if duplicate_pending:
                suppression_reason = "duplicate_pending"
            elif pending_same_chat:
                suppression_reason = "pending_cap"
            elif repeat is not None and repeat.suppressed_until > now:
                suppression_reason = "repeat_suppression"
            elif self._repeat_state_locked(suppression_key, create=True) is None:
                suppression_reason = "repeat_state_capacity"
            elif not self._terminal_capacity_available_locked():
                suppression_reason = "terminal_state_capacity"
            else:
                row.terminal_reserved = True
                self._terminal_reservations += 1
                self._pending[request_id] = row

        if suppression_reason is not None:
            row.authority_state = "busy_suppressed"
            row.terminal_reason = suppression_reason
            row.terminal_at = datetime.now(UTC)
            self._inc("operator_permission_busy_suppressed_total")
            self._append_row_audit(
                row,
                "suppressed_repeat",
                evidence={"error_kind": suppression_reason},
            )
            self._remember_terminal(row)
            self._resolve_row(row)
            return

        received = self._append_row_audit(
            row,
            "request_received",
            authority_state="received",
            telegram_render_state="not_applicable",
            evidence={"expires_at": row.expires_at},
        )
        if not received:
            if self._commit_terminal(row, "unavailable", "request_audit_failed"):
                self._resolve_row(row)
            return

        send_started = self._append_row_audit(
            row,
            "prompt_send_started",
            authority_state="received",
            telegram_render_state="not_applicable",
            evidence={"expires_at": row.expires_at},
        )
        if not send_started:
            if self._commit_terminal(row, "unavailable", "prompt_start_audit_failed"):
                self._resolve_row(row)
            return

        message_id: int | None = None
        send_failed = False
        try:
            send_result = self._channel.send_prompt(row.snapshot)
            if (
                isinstance(send_result, bool)
                or not isinstance(send_result, int)
                or send_result <= 0
            ):
                send_failed = True
            else:
                message_id = send_result
        except Exception:  # noqa: BLE001 — channel failure is fail-closed evidence
            send_failed = True

        if send_failed or message_id is None:
            row.telegram_render_state = "render_failed"
            if self._commit_terminal(row, "prompt_send_failed", "send_prompt_failed"):
                self._inc("operator_permission_send_failures_total")
                self._append_row_audit(
                    row,
                    "prompt_send_failed",
                    evidence={"error_kind": "send_prompt_failed"},
                )
                self._resolve_row(row)
            return

        row.telegram_message_id = message_id
        row.snapshot = replace(
            row.snapshot,
            telegram_message_id=message_id,
            authority_state="pending",
            telegram_render_state="initial",
        )
        row.authority_state = "pending"
        row.telegram_render_state = "initial"
        self._append_row_audit(
            row,
            "prompt_sent",
            evidence={
                "expires_at": row.expires_at,
                "telegram_message_id": message_id,
            },
        )
        self._expire_due()

    def _process_decision_command(self, command: _DecisionCommand) -> None:
        result, _render_row = self._decision_core(command.decision)
        command.result = result
        command.done.set()

    def _decision_core(
        self, decision_object: object
    ) -> tuple[OperatorPermissionDecisionResult, _RequestState | None]:
        shape_error = _decision_shape_error(decision_object)
        if shape_error is not None:
            self._inc("operator_permission_forbidden_decisions_total")
            self._append_unbound_decision_audit(decision_object, "malformed_decision")
            return (
                OperatorPermissionDecisionResult(status="forbidden", request_id=None),
                None,
            )

        decision_object = cast(OperatorPermissionDecision, decision_object)
        self._expire_due()
        with self._state_lock:
            row = self._pending.get(decision_object.request_id)
            terminal = self._terminal.get(decision_object.request_id)
            if terminal is not None:
                self._terminal.move_to_end(decision_object.request_id)

        if row is None:
            if terminal is not None:
                self._append_row_audit(
                    terminal,
                    "decision_after_terminal",
                    evidence=self._decision_evidence(terminal, decision_object, "after_terminal"),
                )
                status: OperatorPermissionDecisionStatus = (
                    "expired" if terminal.authority_state == "expired" else "already_terminal"
                )
                return (
                    OperatorPermissionDecisionResult(
                        status=status,
                        request_id=terminal.request_id,
                        authority_state=terminal.authority_state,
                        decision=terminal.decision,
                    ),
                    None,
                )
            self._inc("operator_permission_forbidden_decisions_total")
            self._append_unbound_decision_audit(decision_object, "unknown_request")
            return (
                OperatorPermissionDecisionResult(
                    status="unknown",
                    request_id=decision_object.request_id,
                ),
                None,
            )

        binding_valid = (
            decision_object.operator_chat_id == self._config.operator_chat_id
            and decision_object.operator_user_id == self._config.operator_user_id
            and row.telegram_message_id is not None
            and decision_object.telegram_message_id == row.telegram_message_id
        )
        if not binding_valid:
            self._inc("operator_permission_forbidden_decisions_total")
            self._append_row_audit(
                row,
                "decision_rejected",
                evidence=self._decision_evidence(row, decision_object, "binding_mismatch"),
            )
            return (
                OperatorPermissionDecisionResult(
                    status="forbidden",
                    request_id=row.request_id,
                    authority_state=row.authority_state,
                ),
                None,
            )

        target_state: PermissionAuthorityState = (
            "approved_once" if decision_object.action == "allow_once" else "denied"
        )
        decided_at = datetime.now(UTC)
        accepted = self._append_row_audit(
            row,
            "decision_accepted",
            authority_state=target_state,
            evidence=self._decision_evidence(
                row,
                decision_object,
                None,
                decided_at=decided_at,
            ),
        )
        if not accepted:
            if self._commit_terminal(row, "unavailable", "decision_audit_failed"):
                self._append_row_audit(
                    row,
                    "decision_rejected",
                    evidence=self._decision_evidence(
                        row,
                        decision_object,
                        "decision_audit_failed",
                    ),
                )
                self._resolve_row(row)
                return (
                    OperatorPermissionDecisionResult(
                        status="unavailable",
                        request_id=row.request_id,
                        authority_state="unavailable",
                    ),
                    row,
                )
            return (
                OperatorPermissionDecisionResult(
                    status="already_terminal",
                    request_id=row.request_id,
                    authority_state=row.authority_state,
                    decision=row.decision,
                ),
                None,
            )

        if self._commit_terminal(row, target_state, "operator_decision", decision_object.action):
            row.terminal_at = decided_at
            if decision_object.action == "allow_once":
                self._inc("operator_permission_approvals_total")
                self._reset_expiry_streak(row.suppression_key)
            else:
                self._inc("operator_permission_denials_total")
                self._bind_denial_suppression(row.suppression_key)
            self._resolve_row(row)
            return (
                OperatorPermissionDecisionResult(
                    status="accepted",
                    request_id=row.request_id,
                    authority_state=target_state,
                    decision=decision_object.action,
                ),
                row,
            )

        return (
            OperatorPermissionDecisionResult(
                status="already_terminal",
                request_id=row.request_id,
                authority_state=row.authority_state,
                decision=row.decision,
            ),
            None,
        )

    def _process_response_outcome(self, command: _ResponseOutcomeCommand) -> None:
        request_id = command.request_id
        outcome = command.outcome
        failure_kind = command.failure_kind
        decision_variant = command.decision_variant
        if not isinstance(request_id, str) or not _REQUEST_ID_RE.fullmatch(request_id):
            return
        if outcome not in ("response_written", "write_failed"):
            return
        if failure_kind is not None and (
            not isinstance(failure_kind, str) or not _MACHINE_CODE_RE.fullmatch(failure_kind)
        ):
            failure_kind = "write_failed"

        with self._state_lock:
            row = self._terminal.get(request_id)
        if row is not None:
            self._record_response_outcome_row(
                row,
                outcome,
                failure_kind=failure_kind,
                decision_variant=decision_variant,
            )

    def _record_response_outcome_row(
        self,
        row: _RequestState,
        outcome: Literal["response_written", "write_failed"],
        *,
        failure_kind: str | None = None,
        decision_variant: object = None,
    ) -> None:
        exact_denied_variants = {"denied_via_reject_once", "denied_via_cancelled"}
        validated_variant = (
            decision_variant
            if (
                outcome == "response_written"
                and row.authority_state == "denied"
                and row.decision == "deny"
                and isinstance(decision_variant, str)
                and decision_variant in exact_denied_variants
            )
            else None
        )
        with self._state_lock:
            if row.acp_wire_outcome != "not_attempted":
                return
            row.acp_wire_outcome = outcome
            row.decision_variant = cast(OperatorPermissionDecisionVariant | None, validated_variant)

        evidence: dict[str, Any] = {}
        if outcome == "write_failed":
            self._inc("operator_permission_response_failures_total")
            evidence["failure_kind"] = failure_kind or "write_failed"
        elif row.authority_state == "denied" and row.decision_variant in {
            "denied_via_reject_once",
            "denied_via_cancelled",
        }:
            evidence["decision_variant"] = row.decision_variant
        self._append_row_audit(
            row,
            "response_sent" if outcome == "response_written" else "response_send_failed",
            evidence=evidence,
        )
        if row.telegram_render_state == "initial":
            self._render_terminal(row)

    def _process_cancel_transport(self, command: _CancelTransportCommand) -> None:
        generation = command.generation
        if isinstance(generation, bool) or not isinstance(generation, int) or generation < 0:
            return
        self._remember_cancelled_generation(generation)
        with self._state_lock:
            rows = [
                row
                for row in self._pending.values()
                if row.candidate.transport_generation == generation
            ]
        for row in rows:
            if self._commit_terminal(row, "cancelled_transport", "transport_generation_cancelled"):
                row.terminal_at = datetime.now(UTC)
                row.acp_wire_outcome = "not_applicable"
                self._append_row_audit(
                    row,
                    "cancelled_transport",
                    evidence={"cancelled_at": row.terminal_at},
                )
                self._resolve_row(row)
                self._render_terminal(row)

    def _process_finalize_transport(self, command: _FinalizeTransportCommand) -> None:
        generation = command.generation
        if isinstance(generation, bool) or not isinstance(generation, int) or generation < 0:
            return
        if generation not in self._cancelled_generations:
            return
        with self._state_lock:
            rows = [
                row
                for row in self._terminal.values()
                if row.candidate.transport_generation == generation
            ]
        for row in rows:
            if row.acp_wire_outcome == "not_attempted":
                self._record_response_outcome_row(
                    row,
                    "write_failed",
                    failure_kind=self._finalized_transport_failure_kind(row),
                )
        for row in rows:
            row.retire_delivery()

    @staticmethod
    def _finalized_transport_failure_kind(row: _RequestState) -> str:
        future = row.future
        loop = row.loop
        assert future is not None
        assert loop is not None
        if future.cancelled():
            return "future_cancelled"
        if loop.is_closed():
            return "loop_closed"
        return "transport_closed"

    def _process_shutdown(self) -> None:
        with self._state_lock:
            rows = list(self._pending.values())
        for row in rows:
            if self._commit_terminal(row, "cancelled_shutdown", "coordinator_shutdown"):
                row.terminal_at = datetime.now(UTC)
                row.acp_wire_outcome = "not_applicable"
                self._append_row_audit(
                    row,
                    "cancelled_shutdown",
                    evidence={"cancelled_at": row.terminal_at},
                )
                self._resolve_row(row)
                self._render_terminal(row)

    def _expire_due(self) -> None:
        now = self._monotonic()
        due: list[_RequestState] = []
        with self._state_lock:
            rows = list(self._pending.values())
        for row in rows:
            if row.expires_mono <= now and self._commit_terminal(row, "expired", "ttl_expired"):
                due.append(row)
        for row in due:
            self._inc("operator_permission_expiries_total")
            self._note_expiry(row.suppression_key, now)
            row.terminal_at = datetime.now(UTC)
            self._append_row_audit(
                row,
                "expired",
                evidence={"expired_at": row.terminal_at},
            )
            self._resolve_row(row)

    @staticmethod
    def _terminal_row_protected(row: _RequestState) -> bool:
        """Whether terminal wire/render evidence for an operator-visible row is unresolved."""
        return row.telegram_message_id is not None and row.acp_wire_outcome == "not_attempted"

    def _terminal_capacity_available_locked(self) -> bool:
        protected = sum(1 for row in self._terminal.values() if self._terminal_row_protected(row))
        return protected + self._terminal_reservations < _TERMINAL_STATE_LIMIT

    def _terminal_eviction_victim_locked(self) -> str | None:
        """Choose the lowest-priority replay-retention row, never protected evidence."""
        for key, row in self._terminal.items():
            if row.telegram_message_id is None and row.acp_wire_outcome != "not_attempted":
                return key
        for key, row in self._terminal.items():
            if row.telegram_message_id is None:
                return key
        for key, row in self._terminal.items():
            if not self._terminal_row_protected(row):
                return key
        return None

    def _insert_terminal_locked(self, row: _RequestState) -> bool:
        if row.request_id in self._terminal:
            self._terminal.move_to_end(row.request_id)
            return True
        if row.terminal_reserved:
            row.terminal_reserved = False
            self._terminal_reservations = max(0, self._terminal_reservations - 1)
        while len(self._terminal) >= _TERMINAL_STATE_LIMIT:
            victim = self._terminal_eviction_victim_locked()
            if victim is None:
                # Reservation accounting should make this unreachable for an
                # operator-visible row. Prefer defensive over-retention to losing
                # wire/render evidence; non-prompt replay rows may be dropped.
                if row.telegram_message_id is not None:
                    break
                return False
            del self._terminal[victim]
        self._terminal[row.request_id] = row
        self._terminal.move_to_end(row.request_id)
        return True

    def _commit_terminal(
        self,
        row: _RequestState,
        authority_state: PermissionAuthorityState,
        reason: str,
        decision: OperatorPermissionAction | None = None,
    ) -> bool:
        with self._state_lock:
            existing = self._pending.pop(row.request_id, None)
            if existing is not row:
                return False
            row.authority_state = authority_state
            row.decision = decision
            row.terminal_reason = reason
            row.terminal_at = datetime.now(UTC)
            self._insert_terminal_locked(row)
            return True

    def _remember_terminal(self, row: _RequestState) -> None:
        with self._state_lock:
            if row.request_id in self._pending:
                return
            self._insert_terminal_locked(row)

    def _resolve_row(self, row: _RequestState) -> None:
        def report_cancelled_future() -> None:
            self.record_response_outcome(
                row.request_id,
                "write_failed",
                failure_kind="future_cancelled",
            )

        loop = row.loop
        future = row.future
        assert loop is not None
        assert future is not None
        future_already_cancelled = future.cancelled()
        scheduled = self._resolve_future(
            loop,
            future,
            OperatorPermissionResolution(
                request_id=row.request_id,
                authority_state=row.authority_state,
                decision=row.decision,
                reason=row.terminal_reason or "completed",
                fingerprint=row.fingerprint,
                suppression_key=row.suppression_key,
            ),
            on_future_cancelled=report_cancelled_future,
        )
        if future_already_cancelled and row.acp_wire_outcome == "not_attempted":
            self._record_response_outcome_row(row, "write_failed", failure_kind="future_cancelled")
        elif not scheduled and row.acp_wire_outcome == "not_attempted":
            self._record_response_outcome_row(row, "write_failed", failure_kind="loop_closed")

    @staticmethod
    def _resolve_future(
        loop: asyncio.AbstractEventLoop,
        future: asyncio.Future[OperatorPermissionResolution],
        resolution: OperatorPermissionResolution,
        *,
        on_future_cancelled: Callable[[], None] | None = None,
    ) -> bool:
        def complete() -> None:
            if future.cancelled():
                if on_future_cancelled is not None:
                    on_future_cancelled()
                return
            if not future.done():
                future.set_result(resolution)

        try:
            loop.call_soon_threadsafe(complete)
        except RuntimeError:
            return False
        return True

    def _render_terminal(self, row: _RequestState) -> None:
        if row.telegram_message_id is None or row.terminal_at is None:
            return
        terminal = OperatorPermissionTerminalState(
            request_id=row.request_id,
            authority_state=row.authority_state,
            acp_wire_outcome=row.acp_wire_outcome,
            terminal_at=row.terminal_at,
            decision=row.decision,
            reason=row.terminal_reason or "completed",
            decision_variant=row.decision_variant,
        )
        try:
            result = self._channel.apply_terminal(row.snapshot, terminal)
        except Exception:  # noqa: BLE001 — render evidence must never alter authority
            result = "render_failed"
        render_state: PermissionTelegramRenderState = (
            "terminal_applied" if result == "applied" else "render_failed"
        )
        with self._state_lock:
            row.telegram_render_state = render_state
        evidence: dict[str, Any] = {}
        if render_state == "render_failed":
            evidence["failure_kind"] = "render_failed"
        self._append_row_audit(
            row,
            "terminal_render_applied"
            if render_state == "terminal_applied"
            else "terminal_render_failed",
            evidence=evidence,
        )

    def _make_snapshot(
        self,
        candidate: OperatorPermissionCandidate,
        *,
        request_id: str,
        fingerprint: str,
        expires_at: datetime,
    ) -> OperatorPermissionRequestSnapshot:
        return OperatorPermissionRequestSnapshot(
            request_id=request_id,
            fingerprint=fingerprint,
            persona=candidate.persona,
            substrate=candidate.substrate,
            action_class=candidate.action_class,
            requested_path=candidate.requested_path,
            canonical_path=candidate.canonical_path,
            origin_chat_id=candidate.origin_chat_id,
            lane_class=candidate.lane_class,
            session_id=candidate.session_id,
            transport_generation=candidate.transport_generation,
            expires_at=expires_at,
            scope="once",
            allow_callback_data=_callback_data("allow_once", request_id),
            deny_callback_data=_callback_data("deny", request_id),
            telegram_message_id=None,
            authority_state="received",
            acp_wire_outcome="not_attempted",
            telegram_render_state="not_applicable",
        )

    def _new_request_id(self) -> str:
        while True:
            request_id = secrets.token_urlsafe(24)
            if len(request_id.encode("utf-8")) <= _CALLBACK_ID_BYTES_LIMIT:
                with self._state_lock:
                    if request_id not in self._pending and request_id not in self._terminal:
                        return request_id

    def _repeat_state_locked(
        self, suppression_key: str, *, create: bool = False
    ) -> _RepeatState | None:
        state = self._repeat.get(suppression_key)
        if state is not None:
            self._repeat.move_to_end(suppression_key)
            return state
        if not create:
            return None

        now = self._monotonic()
        pending_keys = {row.suppression_key for row in self._pending.values()}
        while len(self._repeat) >= _REPEAT_STATE_LIMIT:
            victim: str | None = None
            for key, entry in self._repeat.items():
                active_suppression = entry.suppressed_until > now
                relevant_expiry = (
                    entry.last_expiry is not None
                    and now - entry.last_expiry <= self._config.repeat_suppression_seconds
                )
                if key in pending_keys or active_suppression or relevant_expiry:
                    continue
                victim = key
                break
            if victim is None:
                return None
            del self._repeat[victim]

        state = _RepeatState()
        self._repeat[suppression_key] = state
        return state

    def _terminal_repeat_state(self, suppression_key: str) -> _RepeatState:
        """Return terminal state for an accepted row, preserving active suppression.

        Accepted rows reserve their key at admission and pending keys are never
        eviction victims. This forceful fallback is therefore only defensive;
        losing a terminal denial/expiry key would weaken the anti-spam invariant.
        """
        with self._state_lock:
            state = self._repeat.get(suppression_key)
            if state is None:
                state = _RepeatState()
                self._repeat[suppression_key] = state
            self._repeat.move_to_end(suppression_key)
            return state

    def _reset_expiry_streak(self, suppression_key: str) -> None:
        state = self._terminal_repeat_state(suppression_key)
        state.expiry_streak = 0
        state.last_expiry = None

    def _bind_denial_suppression(self, suppression_key: str) -> None:
        state = self._terminal_repeat_state(suppression_key)
        state.suppressed_until = self._monotonic() + self._config.repeat_suppression_seconds
        state.expiry_streak = 0
        state.last_expiry = None

    def _note_expiry(self, suppression_key: str, now: float) -> None:
        state = self._terminal_repeat_state(suppression_key)
        if (
            state.last_expiry is not None
            and state.expiry_streak > 0
            and now - state.last_expiry <= self._config.repeat_suppression_seconds
        ):
            state.expiry_streak += 1
        else:
            state.expiry_streak = 1
        state.last_expiry = now
        if state.expiry_streak >= 2:
            state.suppressed_until = now + self._config.repeat_suppression_seconds

    def _remember_cancelled_generation(self, generation: int) -> None:
        self._cancelled_generations[generation] = None
        self._cancelled_generations.move_to_end(generation)
        while len(self._cancelled_generations) > _CANCELLED_GENERATION_LIMIT:
            self._cancelled_generations.popitem(last=False)

    def _base_evidence(self, row: _RequestState) -> dict[str, Any]:
        evidence: dict[str, Any] = {
            "action_class": row.candidate.action_class,
            "backend": self._config.backend,
            "canonical_path": row.candidate.canonical_path,
            "requested_path": row.candidate.requested_path,
            "substrate": row.candidate.substrate,
            "suppression_key": row.suppression_key,
            "transport_generation": row.candidate.transport_generation,
        }
        if row.candidate.session_id is not None:
            evidence["session_id"] = row.candidate.session_id
        return evidence

    def _decision_evidence(
        self,
        row: _RequestState,
        decision: OperatorPermissionDecision,
        error_kind: str | None,
        *,
        decided_at: datetime | None = None,
    ) -> dict[str, Any]:
        evidence = self._base_evidence(row)
        evidence.update(
            {
                "decision": decision.action,
                "operator_chat_id": decision.operator_chat_id,
                "operator_user_id": decision.operator_user_id,
                "telegram_message_id": decision.telegram_message_id,
            }
        )
        if decision.callback_query_id is not None:
            evidence["callback_query_id"] = decision.callback_query_id
        if error_kind is not None:
            evidence["error_kind"] = error_kind
        if decided_at is not None:
            evidence["decided_at"] = decided_at
        return evidence

    def _append_row_audit(
        self,
        row: _RequestState,
        event: PermissionAuditEvent,
        *,
        authority_state: PermissionAuthorityState | None = None,
        telegram_render_state: PermissionTelegramRenderState | None = None,
        evidence: dict[str, Any] | None = None,
    ) -> bool:
        merged_evidence = self._base_evidence(row)
        if evidence:
            merged_evidence.update(evidence)
        try:
            self._audit_log.append_durable(
                event,
                request_id=row.request_id,
                fingerprint=row.fingerprint,
                persona=row.candidate.persona,
                origin_chat_id=row.candidate.origin_chat_id,
                lane_class=row.candidate.lane_class,
                authority_state=authority_state or row.authority_state,
                acp_wire_outcome=row.acp_wire_outcome,
                telegram_render_state=telegram_render_state or row.telegram_render_state,
                evidence=merged_evidence,
            )
        except Exception:  # noqa: BLE001 — audit durability failure is fail-closed evidence
            return False
        return True

    def _append_unbound_decision_audit(self, decision: object, error_kind: str) -> None:
        request_id = "malformed-request"
        action: object = None
        operator_chat_id: object = None
        operator_user_id: object = None
        telegram_message_id: object = None
        callback_query_id: object = None
        if type(decision) is OperatorPermissionDecision:
            raw_request_id = getattr(decision, "request_id", None)
            if isinstance(raw_request_id, str) and _REQUEST_ID_RE.fullmatch(raw_request_id):
                request_id = raw_request_id
            action_value = getattr(decision, "action", None)
            action = action_value if action_value in ("allow_once", "deny") else None
            operator_chat_id = getattr(decision, "operator_chat_id", None)
            operator_user_id = getattr(decision, "operator_user_id", None)
            telegram_message_id = getattr(decision, "telegram_message_id", None)
            callback_query_id = getattr(decision, "callback_query_id", None)

        evidence: dict[str, Any] = {"error_kind": error_kind}
        if action is not None:
            evidence["decision"] = action
        for key, value in (
            ("operator_chat_id", operator_chat_id),
            ("operator_user_id", operator_user_id),
            ("telegram_message_id", telegram_message_id),
        ):
            if isinstance(value, int) and not isinstance(value, bool):
                evidence[key] = value
        if isinstance(callback_query_id, str) and _clean_machine_text(callback_query_id):
            evidence["callback_query_id"] = callback_query_id

        try:
            self._audit_log.append_durable(
                "decision_rejected",
                request_id=request_id,
                fingerprint="unbound-decision",
                persona="unknown",
                origin_chat_id="unknown",
                lane_class="unknown",
                authority_state="unavailable",
                acp_wire_outcome="not_applicable",
                telegram_render_state="not_applicable",
                evidence=evidence,
            )
        except Exception:  # noqa: BLE001 — rejection evidence must never become a grant
            return
