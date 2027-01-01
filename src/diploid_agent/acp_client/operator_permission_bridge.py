"""Asynchronous bridge between ACP permission requests and operator authority."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from diploid_agent.acp_client.errors import AcpTransportError
from diploid_agent.acp_client.substrate import AgyPermissionAssessment
from diploid_agent.lanes import LaneClass

if TYPE_CHECKING:
    from diploid_agent.runtime.operator_permissions import OperatorPermissionResolution

logger = logging.getLogger(__name__)

_CANCELLED_RESULT: dict[str, Any] = {"outcome": {"outcome": "cancelled"}}


@dataclass(frozen=True, slots=True)
class AcpPermissionProvenance:
    """Trusted harness provenance for one ACP permission request."""

    origin_chat_id: str | int
    lane_class: LaneClass
    session_id: str
    transport_generation: int


@dataclass(slots=True)
class OperatorPermissionBridgeTaskState:
    """Lifecycle evidence shared by the bridge task and transport teardown."""

    generation: int
    coordinator_future: asyncio.Future[OperatorPermissionResolution] | None = None
    response_attempted: bool = False
    outcome_reported: bool = False


class AcpOperatorPermissionBridge:
    """Submit exact-read candidates and write their bounded ACP response.

    The bridge is deliberately narrow: it trusts only harness-injected persona
    identity plus provenance captured by the transport, never child-supplied
    chat, lane, or persona fields.
    """

    def __init__(
        self,
        *,
        coordinator: Any,
        persona: str,
        protected_paths: Iterable[str | Path],
    ) -> None:
        if not isinstance(persona, str) or not persona.strip():
            raise ValueError("operator permission bridge requires a non-empty persona")
        self._coordinator = coordinator
        self._persona = persona
        self._protected_paths = tuple(protected_paths)

    def cancel_transport_generation(self, generation: int) -> None:
        """Cancel pending authority bound to one ACP transport generation."""
        self._coordinator.cancel_transport_generation(generation)

    def finalize_transport_generation(self, generation: int) -> None:
        """Reconcile terminal wire evidence after invalidation.

        Cancellation is fenced and enqueued first; there is no drain or detach
        prerequisite.
        """
        self._coordinator.finalize_transport_generation(generation)

    async def handle_permission_request(
        self,
        *,
        transport: Any,
        req_id: Any,
        params: dict[str, Any],
        provenance: AcpPermissionProvenance | None,
        state: OperatorPermissionBridgeTaskState,
    ) -> None:
        """Assess, submit, and answer one request on the owning ACP loop."""
        resolution: OperatorPermissionResolution | None = None
        result: dict[str, Any] = _CANCELLED_RESULT
        assessment: AgyPermissionAssessment | None = None
        substrate = getattr(transport, "_substrate", None) or getattr(
            transport._client, "substrate", None
        )
        try:
            assessment = await asyncio.to_thread(
                substrate.assess_permission,
                params,
                protected_paths=self._protected_paths,
            )
            result, resolution = await self._decision_result(
                transport=transport,
                substrate=substrate,
                assessment=assessment,
                provenance=provenance,
                state=state,
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("ACP operator permission assessment failed; failing closed")

        generation_invalidated = state.generation in getattr(
            transport, "_operator_permission_cancelled_generations", set()
        )
        generation_mismatch = (
            provenance is not None and provenance.transport_generation != transport.generation
        )
        if generation_invalidated or generation_mismatch:
            if resolution is not None and getattr(resolution, "authority_state", None) not in {
                "cancelled_transport",
                "cancelled_shutdown",
            }:
                self._record_write_outcome(
                    state,
                    resolution,
                    success=False,
                    failure_kind="generation_mismatch",
                )
            return

        if state.response_attempted:
            return
        state.response_attempted = True
        decision_variant = (
            self._denied_response_variant(assessment, resolution, result)
            if assessment is not None
            else None
        )

        def mark_response_written() -> None:
            self._record_write_outcome(
                state,
                resolution,
                success=True,
                decision_variant=decision_variant,
            )

        try:
            await transport._respond(
                req_id,
                result,
                write_generation=state.generation,
                on_wire_written=mark_response_written,
            )
        except asyncio.CancelledError:
            self._record_write_outcome(
                state,
                resolution,
                success=False,
                failure_kind="cancelled",
            )
            raise
        except Exception as exc:  # noqa: BLE001 - every wire failure must be reported fail-closed
            logger.warning("ACP operator permission response write failed: %s", type(exc).__name__)
            self._record_write_outcome(
                state,
                resolution,
                success=False,
                failure_kind=self._write_failure_kind(exc),
            )
        else:
            self._record_write_outcome(
                state,
                resolution,
                success=True,
                decision_variant=decision_variant,
            )

    async def _decision_result(
        self,
        *,
        transport: Any,
        substrate: Any,
        assessment: AgyPermissionAssessment,
        provenance: AcpPermissionProvenance | None,
        state: OperatorPermissionBridgeTaskState,
    ) -> tuple[dict[str, Any], OperatorPermissionResolution | None]:
        if assessment.classification != "dynamic_candidate" or provenance is None:
            decision = assessment.decision
            return (decision if isinstance(decision, dict) else _CANCELLED_RESULT), None

        invalidated_generations = getattr(
            transport, "_operator_permission_cancelled_generations", set()
        )
        if (
            state.generation in invalidated_generations
            or provenance.transport_generation != transport.generation
        ):
            return _CANCELLED_RESULT, None

        substrate_name = getattr(substrate, "name", None)
        if not isinstance(substrate_name, str) or not substrate_name:
            substrate_name = "agy"
        from diploid_agent.runtime.operator_permissions import OperatorPermissionCandidate

        candidate = OperatorPermissionCandidate(
            persona=self._persona,
            substrate=substrate_name,
            action_class="read_file",
            requested_path=assessment.requested_path or "",
            canonical_path=str(assessment.canonical_path or ""),
            origin_chat_id=provenance.origin_chat_id,
            lane_class=provenance.lane_class,
            session_id=provenance.session_id,
            transport_generation=provenance.transport_generation,
        )
        try:
            loop = asyncio.get_running_loop()
            future = self._coordinator.submit_candidate(loop, candidate)
        except Exception:
            logger.exception("ACP operator permission submission failed; failing closed")
            return self._strict_denial_response(assessment), None
        state.coordinator_future = future
        try:
            resolution = await future
        except asyncio.CancelledError:
            task = asyncio.current_task()
            if task is not None and task.cancelling():
                resolved = self._resolution_if_done(future)
                request_id = getattr(resolved, "request_id", None)
                if isinstance(request_id, str) and request_id:
                    self._record_write_outcome(
                        state,
                        resolved,
                        success=False,
                        failure_kind="cancelled",
                    )
                raise
            return self._strict_denial_response(assessment), None
        return self._response_for_resolution(assessment, resolution), resolution

    @staticmethod
    def _resolution_if_done(
        future: asyncio.Future[OperatorPermissionResolution],
    ) -> OperatorPermissionResolution | None:
        if not future.done() or future.cancelled():
            return None
        try:
            return future.result()
        except Exception:  # noqa: BLE001 - an exceptional future carries no usable correlation
            return None

    @staticmethod
    def _strict_denial_response(assessment: AgyPermissionAssessment) -> dict[str, Any]:
        if assessment.reject_once_option_id is not None:
            return {
                "outcome": {
                    "outcome": "selected",
                    "optionId": assessment.reject_once_option_id,
                }
            }
        return _CANCELLED_RESULT

    @staticmethod
    def _response_for_resolution(
        assessment: AgyPermissionAssessment,
        resolution: OperatorPermissionResolution,
    ) -> dict[str, Any]:
        if (
            getattr(resolution, "authority_state", None) == "approved_once"
            and getattr(resolution, "decision", None) == "allow_once"
            and assessment.allow_once_option_id is not None
        ):
            return {
                "outcome": {
                    "outcome": "selected",
                    "optionId": assessment.allow_once_option_id,
                }
            }
        return AcpOperatorPermissionBridge._strict_denial_response(assessment)

    @staticmethod
    def _denied_response_variant(
        assessment: AgyPermissionAssessment,
        resolution: OperatorPermissionResolution | None,
        result: dict[str, Any],
    ) -> str | None:
        """Return positive exact child-response evidence for an operator denial."""
        if (
            getattr(resolution, "authority_state", None) != "denied"
            or getattr(resolution, "decision", None) != "deny"
        ):
            return None
        outcome = result.get("outcome") if isinstance(result, dict) else None
        if not isinstance(outcome, dict):
            return None
        reject_once_id = assessment.reject_once_option_id
        if (
            outcome.get("outcome") == "selected"
            and reject_once_id is not None
            and outcome.get("optionId") == reject_once_id
        ):
            return "denied_via_reject_once"
        if outcome.get("outcome") == "cancelled" and "optionId" not in outcome:
            return "denied_via_cancelled"
        return None

    @staticmethod
    def _write_failure_kind(exc: Exception) -> str:
        if isinstance(exc, TimeoutError):
            return "write_timeout"
        if isinstance(exc, AcpTransportError):
            message = str(exc).lower()
            if "generation invalidated" in message:
                return "generation_mismatch"
            if any(
                marker in message
                for marker in ("terminated", "closed", "not running", "reader stopped")
            ):
                return "transport_closed"
            return "transport_error"
        if isinstance(exc, (BrokenPipeError, ConnectionError, OSError)):
            return "transport_io"
        return "write_error"

    def _record_write_outcome(
        self,
        state: OperatorPermissionBridgeTaskState,
        resolution: OperatorPermissionResolution | None,
        *,
        success: bool,
        failure_kind: str | None = None,
        decision_variant: str | None = None,
    ) -> None:
        """Record exactly-once evidence for the generation-checked write boundary.

        A successful ``response_written`` outcome means ``stdin.write()`` accepted
        the response bytes while the transport generation was still valid. It is
        not drain completion, child receipt, or child-consumption proof.
        """
        if state.outcome_reported:
            return
        state.outcome_reported = True
        request_id = getattr(resolution, "request_id", None) if resolution is not None else None
        try:
            if isinstance(request_id, str) and request_id:
                outcome_kwargs: dict[str, str] = {}
                if success and decision_variant is not None:
                    outcome_kwargs["decision_variant"] = decision_variant
                self._coordinator.record_response_outcome(
                    request_id,
                    "response_written" if success else "write_failed",
                    failure_kind=None if success else failure_kind or "write_failed",
                    **outcome_kwargs,
                )
            elif not success:
                self._coordinator.record_response_failure()
        except Exception:
            logger.exception("Could not report ACP operator permission wire outcome")
