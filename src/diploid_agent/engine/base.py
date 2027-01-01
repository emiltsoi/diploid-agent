"""Base AgentEngine protocol for diploid-agent."""

from __future__ import annotations

import abc
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from diploid_agent.lanes import LANE_UNKNOWN, LaneClass


@dataclass
class TurnRequest:
    """A request to run one prompt turn against an agent engine."""

    prompt: str
    cwd: Path
    model: str | None = None
    mcp_servers: list[dict[str, Any]] | None = None
    soft_timeout: float | None = None
    timeout: float | None = None
    chat_id: str | None = None
    background: bool = False  # best-effort work (e.g. memory summaries); a
    # background timeout must not poison the shared ACP transport
    lane_class: LaneClass = LANE_UNKNOWN


@dataclass
class TurnResult:
    """Result of one prompt turn. Mirrors AcpPromptResult."""

    reply: str
    session_id: str | None = None
    # The model the session actually serves — may differ from the requested
    # model when the engine rejected the switch and kept its current model.
    model: str | None = None
    # Server-reported thought_level after clamping; None when unknown.
    applied_effort: str | None = None
    stop_reason: str | None = None
    usage: dict[str, Any] | None = None
    cancelled: bool = False
    partial: bool = False
    timed_out: bool = False
    updates: list[dict[str, Any]] = field(default_factory=list)


class AgentEngine(abc.ABC):
    """Abstract protocol for an agent backend.

    The canonical implementation is `AcpEngine`, which speaks ACP over
    stdio. Other implementations can drop in by satisfying this interface.
    """

    @abc.abstractmethod
    def prompt(
        self,
        request: TurnRequest,
        *,
        session_id: str | None = None,
        on_chunk: Callable[[str], None] | None = None,
        on_update: Callable[[dict[str, Any]], None] | None = None,
    ) -> TurnResult:
        """Send a prompt and return the result.

        If `session_id` is None, the engine should create a new session.
        If `session_id` is provided, the engine should continue the session.
        """

    @abc.abstractmethod
    def cancel(self, session_id: str) -> None:
        """Cancel an in-flight turn."""

    @abc.abstractmethod
    def list_models(self) -> list[str]:
        """Return the list of models the engine supports."""

    @abc.abstractmethod
    def session_alive(self, session_id: str) -> bool:
        """Return True if the session can still be used."""

    def resume_session(
        self,
        session_id: str,
        *,
        cwd: Path | None = None,
        model: str | None = None,
        mcp_servers: list[dict[str, Any]] | None = None,
        timeout: float | None = None,
    ) -> str:
        """Resume a persisted agent session and return the active session id.

        The default implementation assumes the session is already available.
        """
        return session_id

    def set_session_model(self, session_id: str, model: str) -> str:
        """Switch the model on a live session, keeping its context.

        Returns the model id actually applied. Engines that cannot switch a
        session's model in place raise ``NotImplementedError`` so callers can
        fall back to starting a fresh session.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support in-place model switching"
        )

    def compact_session(
        self,
        session_id: str,
        *,
        timeout: float | None = None,
        wait_timeout: float = 30.0,
    ) -> Any:
        """Request compaction on a live session and return classified evidence.

        Engines without a compaction lifecycle primitive raise
        ``NotImplementedError``. A ``completed`` outcome means completion was
        observed after the request, not proven causation.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support compaction requests")

    def set_session_config_option(
        self,
        session_id: str,
        config_id: str,
        value: str,
        *,
        fallback_to_requested: bool = True,
    ) -> str | None:
        """Set an arbitrary config option on a live session, keeping its context.

        Returns the option's effective value as reported by the server.
        ``fallback_to_requested=False`` returns ``None`` when the response
        carries no observable value — required for durable truth stamping,
        where an unobserved application is unknown rather than the request.
        Engines that cannot set session config options in place raise
        ``NotImplementedError``.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support in-place config options")

    @abc.abstractmethod
    def close(self) -> None:
        """Close the engine and release resources."""

    def restart(self, reason: str | None = None, chat_id: str | None = None) -> None:
        """Restart the underlying transport, if supported."""
        return

    def is_stale_session_error(self, exc: BaseException) -> bool:
        """Return True if the exception indicates a stale session."""
        return False

    def is_transport_error(self, exc: BaseException) -> bool:
        """Return True if the exception indicates a transport-level failure."""
        return False

    def is_fatal_acp_error(self, exc: BaseException) -> bool:
        """Return True if the exception indicates an unrecoverable ACP error."""
        return False

    def is_acp_error(self, exc: BaseException) -> bool:
        """Return True if the exception is an ACP-specific error."""
        return False

    def health(self) -> bool:
        """Return True if the engine is healthy enough to accept prompts."""
        return True

    def transport_started(self) -> bool:
        """Return True once the underlying transport has initialized.

        Engines without a lazily-started transport report True (there is no
        idle-but-healthy state to distinguish); health reporting uses False
        to mark a not-yet-used transport as idle rather than failed.
        """
        return True

    def model_context_window(self, model: str) -> int | None:
        """Return the model's context-window size in tokens, if known."""
        return None

    def latest_context_usage(self, session_id: str) -> Any | None:
        """Return the latest server-reported context-usage snapshot, if any.

        Engines that do not expose server occupancy truth return ``None``.
        Implementations should return only privacy-safe scalar measurements
        for the exact session; runtime normalization validates shape and
        provenance before use.
        """
        return None
