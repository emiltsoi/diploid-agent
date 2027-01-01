"""Dataclasses used by the ACP client."""

from __future__ import annotations

import asyncio
import dataclasses
import time
from collections import deque
from collections.abc import Callable
from typing import Any

from diploid_agent.lanes import LANE_UNKNOWN, LaneClass

# Bound the per-prompt update buffer.  `devin acp` session/update payloads can
# carry raw tool output (observed 87-274 KB each) and a prompt may run for
# hours, so an unbounded list accumulates real memory.  The retained tail is
# telemetry -- the live on_update callback sees every update -- so dropping the
# oldest entries is safe.
_PROMPT_UPDATES_MAXLEN = 256

ACP_CONTEXT_USAGE_SOURCE = "server_reported_usage_update"


@dataclasses.dataclass(frozen=True)
class AcpContextUsage:
    """Privacy-safe latest server-reported context usage for one ACP session.

    Only the scalar usage measurements and observation metadata are retained.
    In particular, the wire update's ``_meta`` payload and all message/tool
    content are deliberately outside this type. ``freshness`` is ``"fresh"``
    only while the measurement is known to belong to the live session transport
    and no model/thought-level mutation has since been initiated; otherwise it
    is ``"stale"`` and ``staleness_reason`` records the first degradation.
    """

    session_id: str
    size: int
    used: int
    observed_at_wall: float
    observed_at_monotonic: float
    transport_generation: int
    freshness: str = "fresh"
    staleness_reason: str | None = None
    source: str = ACP_CONTEXT_USAGE_SOURCE

    @property
    def is_fresh(self) -> bool:
        """Whether this frozen read-time snapshot is classified as live truth.

        Freshness is deliberately immutable once emitted. Callers making a
        later pressure/reporting decision must re-read the client accessor so
        transport-generation and liveness degradation are re-evaluated instead
        of relying on a retained object.
        """
        return self.freshness == "fresh"

    def with_staleness(self, reason: str) -> AcpContextUsage:
        """Return a stale copy, preserving the first staleness cause."""
        if not self.is_fresh:
            return self
        return dataclasses.replace(self, freshness="stale", staleness_reason=reason)


@dataclasses.dataclass(frozen=True)
class AcpCompactionEvent:
    """Privacy-safe structural compaction lifecycle event."""

    session_id: str
    status: str
    sequence: int
    transport_generation: int
    observed_at_monotonic: float
    observed_at_wall: float


@dataclasses.dataclass
class AcpPromptResult:
    """Result of a single `session/prompt` turn."""

    reply: str
    session_id: str | None = None
    # The model the session is actually serving after this call — the
    # requested model when the child accepted it, or the session's
    # configOptions currentValue when the set was rejected. None on paths
    # that never resolved one (e.g. a prompt that never started).
    model: str | None = None
    # The session's server-reported thought_level after this call — the
    # applied value after clamping, or the configOptions currentValue when
    # no pin was needed. None when never pinned nor observed.
    applied_effort: str | None = None
    stop_reason: str | None = None
    usage: dict[str, Any] | None = None
    cancelled: bool = False
    partial: bool = False
    timed_out: bool = False
    updates: list[dict[str, Any]] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class AcpCompactionResult:
    """Classified result of one deliberate compaction request.

    ``completed`` means completion was observed after the request was written
    to the ACP transport, never that the request is proven to have caused it;
    the wire carries no trigger or request-correlation field.
    """

    session_id: str
    outcome: str
    invocation_result: AcpPromptResult
    events: list[AcpCompactionEvent] = dataclasses.field(default_factory=list)
    error: str | None = None


@dataclasses.dataclass
class _CompactionWaiter:
    """Internal waiter registered before sending a deliberate compaction request."""

    session_id: str
    transport_generation: int
    future: asyncio.Future[AcpCompactionEvent]
    overlapping_prompt: bool = False
    invocation_sequence: int | None = None


@dataclasses.dataclass
class _Prompt:
    """In-flight ACP prompt state."""

    session_id: str
    prompt_id: int
    text: str
    future: asyncio.Future[dict[str, Any]]
    cancel_done: asyncio.Future[None]
    soft_timeout: float | None = None
    started_at: float = dataclasses.field(default_factory=time.monotonic)
    chunks: list[str] = dataclasses.field(default_factory=list)
    updates: deque[dict[str, Any]] = dataclasses.field(
        default_factory=lambda: deque(maxlen=_PROMPT_UPDATES_MAXLEN)
    )
    on_chunk: Callable[[str], None] | None = None
    on_update: Callable[[dict[str, Any]], None] | None = None
    capture_output: bool = True
    cancelled: bool = False
    timed_out: bool = False
    chat_id: str | None = None
    lane_class: LaneClass = LANE_UNKNOWN
