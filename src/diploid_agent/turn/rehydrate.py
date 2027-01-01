"""TurnRehydrate: stale-session recovery and prompt rehydration."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import Any

from diploid_agent.engine import TurnRequest, TurnResult
from diploid_agent.lanes import LANE_CONTINUATION_OR_RESUMED
from diploid_agent.models import ActiveTurn, ChatResult, PartialTurn, SessionRecord, WakeEvent
from diploid_agent.plugins.contexts import PromptContext, RehydrationReason
from diploid_agent.turn.base import TurnComponent
from diploid_agent.turn.utils import join_notices

logger = logging.getLogger(__name__)


class TurnRehydrate(TurnComponent):
    """Recover from stale ACP sessions by resuming or re-creating them."""

    def _mark_record_error(self, record: SessionRecord | None) -> None:
        """Persist ``last_stop_reason = 'error'`` under the runtime lock."""
        if record is None:
            return
        with self._lock:
            record.last_stop_reason = "error"
            append_record = getattr(self.runtime, "append_record", None)
            if callable(append_record):
                append_record(record)

    def _is_fatal_error(self, exc: Exception) -> bool:
        return self.runtime.engine.is_fatal_acp_error(exc) or (
            not isinstance(exc, TimeoutError)
            and self.runtime.engine.is_acp_error(exc)
            and not self.runtime.engine.is_stale_session_error(exc)
            and not self.runtime.engine.is_transport_error(exc)
        )

    def _reset_active_stream_buffers(self, chat_id: str) -> None:
        """Clear partial stream buffers before retrying a turn attempt."""
        with self._lock:
            active = self.runtime._active_turns.get(chat_id)
            if active is not None:
                active.reset_stream_buffers()

    def _active_partial(self, chat_id: str) -> PartialTurn | None:
        """Return a PartialTurn snapshot of the in-flight turn, if any."""
        active: ActiveTurn | None = self.runtime._active_turns.get(chat_id)
        if active is None:
            return None
        record = self.runtime.active_record(chat_id)
        return PartialTurn.from_active(active, record)

    def _persisted_partial(self, chat_id: str, user_message: str) -> PartialTurn | None:
        """Load a persisted interrupted-turn snapshot for the same user message.

        The continuity plugin writes ``chat_active_turn.json`` while a turn
        streams and promotes a leftover to ``chat_interrupted_turn.json`` on the
        next wake. When the harness process itself died mid-turn, the in-process
        ``ActiveTurn`` is fresh, so the on-disk snapshot is the only record of
        what the interrupted turn had already produced.
        """
        chat_dir = self.runtime.chat_dir(chat_id)
        for name in ("chat_interrupted_turn.json", "chat_active_turn.json"):
            try:
                data = json.loads((chat_dir / name).read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(data, dict):
                continue
            partial = PartialTurn.from_persisted(chat_id, data, user_message)
            if partial is not None:
                return partial
        return None

    def _interrupted_turn_anchor(
        self,
        chat_id: str,
        reason: RehydrationReason | None,
        user_message: str = "",
    ) -> str | None:
        """Build an interrupted-turn anchor for the in-flight or persisted turn."""
        partial = self._active_partial(chat_id)
        if partial is None or not (
            partial.message_text
            or partial.thought_text
            or partial.last_side_effect
            or partial.side_effects
        ):
            # The live turn has produced nothing yet — a leftover on-disk
            # snapshot from a previous attempt at the same message is the
            # better record of what was lost.
            persisted = self._persisted_partial(chat_id, user_message)
            if persisted is not None:
                partial = persisted
        return self.context_builder.interrupted_turn_anchor(partial, reason)

    def _rehydrate(
        self,
        chat_id: str,
        user_message: str,
        old_record: SessionRecord | None,
        use_model: str,
        *,
        reply_to: str | None = None,
        reply_to_is_bot: bool | None = None,
        reply_to_message_id: int | None = None,
        continuation_anchor: str | None = None,
        wake_event: WakeEvent | None = None,
        other_instance_running: bool = False,
        on_chunk: Callable[[str], None],
        on_update: Callable[[dict[str, Any]], None],
        restart_first: bool = False,
        log_prefix: str = "Rehydrating",
        rehydration_reason: RehydrationReason | None = None,
        allow_resume: bool = True,
    ) -> tuple[TurnResult, str, PromptContext] | ChatResult:
        """Resume a persisted ACP session if possible, otherwise start a new one.

        ``allow_resume=False`` skips both the resume attempt and the
        session_alive probe — used when the caller already crossed a
        deliberate session boundary or knows the session is unreachable.
        """
        if rehydration_reason is None:
            rehydration_reason = (
                RehydrationReason.RESTART if restart_first else RehydrationReason.STALE
            )
        interrupted_anchor = self._interrupted_turn_anchor(
            chat_id, rehydration_reason, user_message
        )
        if self.runtime.lifecycle_log is not None:
            self.runtime.lifecycle_log.write(
                "rehydrate.start",
                chat_id=chat_id,
                reason=rehydration_reason.value,
                detail={
                    "log_prefix": log_prefix,
                    "restart_first": restart_first,
                    "interrupted_anchor": bool(interrupted_anchor),
                },
            )
        if restart_first:
            logger.warning("%s; restarting ACP transport for %s", log_prefix, chat_id)
            self.runtime._snapshot_plugin_states(chat_id)
            try:
                self.runtime.engine.restart(reason=log_prefix, chat_id=chat_id)
                self.runtime._record_restart_memory(chat_id, reason=log_prefix)
            except Exception:
                logger.exception("Failed to restart ACP transport for %s", chat_id)
                if self.runtime.lifecycle_log is not None:
                    self.runtime.lifecycle_log.write(
                        "rehydrate.transport_restart_failure",
                        chat_id=chat_id,
                        reason=rehydration_reason.value,
                    )
                return ChatResult(
                    reply="Could not restart the ACP transport.",
                    notice="The agent is unavailable after a transport restart failure.",
                )

        resumed_id: str | None = None
        resume_attempted = False
        can_resume = allow_resume and self.controller.session._can_resume_record(
            chat_id, old_record
        )
        if self.runtime.config.engine.acp_resume_enabled and can_resume:
            assert old_record is not None  # can_resume implies a record with session_id
            resume_attempted = True
            self.runtime._restore_plugin_states(chat_id)
            # After a transport restart the old session is likely gone from the
            # fresh child; give session/load a short budget instead of stalling
            # for the full acp_resume_timeout.
            resume_timeout = (
                self.runtime.config.engine.acp_resume_after_restart_timeout
                if restart_first
                else None
            )
            try:
                logger.warning(
                    "%s; attempting ACP session resume for %s (timeout=%s)",
                    log_prefix,
                    chat_id,
                    resume_timeout if resume_timeout is not None else "default",
                )
                resumed_id = self.runtime.call_engine_unlocked(
                    self.runtime.engine.resume_session,
                    old_record.session_id,
                    cwd=self.runtime.chat_dir(chat_id),
                    model=use_model,
                    mcp_servers=self.runtime._mcp_skills._active_mcp_servers(chat_id),
                    timeout=resume_timeout,
                )
            except (RuntimeError, TimeoutError) as exc:
                resumed_id = None
                logger.warning("%s: ACP session resume failed for %s: %s", log_prefix, chat_id, exc)
                if self.runtime.lifecycle_log is not None:
                    self.runtime.lifecycle_log.write(
                        "rehydrate.resume.failure",
                        chat_id=chat_id,
                        session_id=old_record.session_id,
                        reason=rehydration_reason.value,
                        detail={"error": str(exc), "resume_timeout": resume_timeout},
                    )
            else:
                logger.warning("Resumed ACP session %s for %s", resumed_id, chat_id)
                if self.runtime.lifecycle_log is not None:
                    self.runtime.lifecycle_log.write(
                        "rehydrate.resume.success",
                        chat_id=chat_id,
                        session_id=resumed_id,
                        reason=rehydration_reason.value,
                    )
                reconcile_notice = None
                try:
                    report = self.controller.reconcile.reconcile_after_resume(
                        chat_id, resumed_id, old_record
                    )
                    if report is not None and report.count:
                        reconcile_notice = (
                            f"adopted {report.count} externally-driven turn(s) on resume"
                        )
                except Exception:
                    logger.exception("post-resume reconcile failed for %s", chat_id)
                pctx = self.runtime.context_builder.build_follow_up(
                    chat_id,
                    user_message,
                    old_record,
                    reply_to=reply_to,
                    reply_to_is_bot=reply_to_is_bot,
                    reply_to_message_id=reply_to_message_id,
                    continuation_anchor=continuation_anchor,
                    interrupted_turn=interrupted_anchor,
                    rehydrated=True,
                    rehydration_reason=RehydrationReason.RESUMED,
                    wake_event=wake_event,
                    other_instance_running=other_instance_running,
                )
                pctx.notice = join_notices(pctx.notice, reconcile_notice)
                follow_model = pctx.model or use_model
                request = TurnRequest(
                    prompt=pctx.prompt,
                    cwd=self.runtime.chat_dir(chat_id),
                    model=follow_model,
                    mcp_servers=None,
                    soft_timeout=self.runtime.config.engine.soft_timeout,
                    timeout=self.runtime.config.engine.timeout,
                    chat_id=chat_id,
                    lane_class=LANE_CONTINUATION_OR_RESUMED,
                )
                self._reset_active_stream_buffers(chat_id)
                try:
                    result = self.runtime.call_engine_unlocked(
                        self.runtime.engine.prompt,
                        request,
                        session_id=resumed_id,
                        on_chunk=on_chunk,
                        on_update=on_update,
                    )
                    return result, resumed_id, pctx
                except (RuntimeError, TimeoutError) as exc:
                    if self._is_fatal_error(exc):
                        logger.exception(
                            "Unrecoverable ACP error prompting resumed session for %s", chat_id
                        )
                        self._mark_record_error(old_record)
                        if self.runtime.lifecycle_log is not None:
                            self.runtime.lifecycle_log.write(
                                "rehydrate.resume.prompt_error",
                                chat_id=chat_id,
                                session_id=resumed_id,
                                reason=rehydration_reason.value,
                                detail={"error": str(exc)},
                            )
                        return ChatResult(
                            reply=f"Could not continue: {exc}",
                            notice="An ACP configuration error prevented the turn from completing.",
                        )
                    logger.warning(
                        "%s: prompt failed on resumed session %s for %s: %s",
                        log_prefix,
                        resumed_id,
                        chat_id,
                        exc,
                    )
                    if self.runtime.lifecycle_log is not None:
                        self.runtime.lifecycle_log.write(
                            "rehydrate.resume.prompt_failure",
                            chat_id=chat_id,
                            session_id=resumed_id,
                            reason=rehydration_reason.value,
                            detail={"error": str(exc)},
                        )

        # If resume was not attempted and we did not just restart the transport,
        # probe the old ACP session directly. Skip session_alive when the
        # transport was just restarted for a stall or when resume_session
        # already failed — the fresh/unreachable child won't have it live.
        # can_resume implies old_record carries a session_id.
        if can_resume and not resumed_id and not restart_first and not resume_attempted:
            try:
                logger.warning(
                    "%s; probing ACP session %s for %s",
                    log_prefix,
                    old_record.session_id,
                    chat_id,
                )
                alive = self.runtime.call_engine_unlocked(
                    self.runtime.engine.session_alive,
                    old_record.session_id,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "%s: ACP session alive probe failed for %s: %s",
                    log_prefix,
                    chat_id,
                    exc,
                )
                alive = False

            if alive:
                logger.warning(
                    "ACP session %s is still alive for %s",
                    old_record.session_id,
                    chat_id,
                )
                if self.runtime.lifecycle_log is not None:
                    self.runtime.lifecycle_log.write(
                        "rehydrate.session_alive.success",
                        chat_id=chat_id,
                        session_id=old_record.session_id,
                        reason=rehydration_reason.value,
                    )
                pctx = self.runtime.context_builder.build_follow_up(
                    chat_id,
                    user_message,
                    old_record,
                    reply_to=reply_to,
                    reply_to_is_bot=reply_to_is_bot,
                    reply_to_message_id=reply_to_message_id,
                    continuation_anchor=continuation_anchor,
                    interrupted_turn=interrupted_anchor,
                    rehydrated=True,
                    rehydration_reason=RehydrationReason.RESUMED,
                    wake_event=wake_event,
                    other_instance_running=other_instance_running,
                )
                follow_model = pctx.model or use_model
                request = TurnRequest(
                    prompt=pctx.prompt,
                    cwd=self.runtime.chat_dir(chat_id),
                    model=follow_model,
                    mcp_servers=None,
                    soft_timeout=self.runtime.config.engine.soft_timeout,
                    timeout=self.runtime.config.engine.timeout,
                    chat_id=chat_id,
                    lane_class=LANE_CONTINUATION_OR_RESUMED,
                )
                self._reset_active_stream_buffers(chat_id)
                try:
                    result = self.runtime.call_engine_unlocked(
                        self.runtime.engine.prompt,
                        request,
                        session_id=old_record.session_id,
                        on_chunk=on_chunk,
                        on_update=on_update,
                    )
                    return result, old_record.session_id, pctx
                except (RuntimeError, TimeoutError) as exc:
                    if self._is_fatal_error(exc):
                        logger.exception(
                            "Unrecoverable ACP error prompting live session for %s", chat_id
                        )
                        self._mark_record_error(old_record)
                        if self.runtime.lifecycle_log is not None:
                            self.runtime.lifecycle_log.write(
                                "rehydrate.session_alive.error",
                                chat_id=chat_id,
                                session_id=old_record.session_id,
                                reason=rehydration_reason.value,
                                detail={"error": str(exc)},
                            )
                        return ChatResult(
                            reply=f"Could not continue: {exc}",
                            notice="An ACP configuration error prevented the turn from completing.",
                        )
                    logger.warning(
                        "%s: prompt failed on live session %s for %s: %s",
                        log_prefix,
                        old_record.session_id,
                        chat_id,
                        exc,
                    )
                    if self.runtime.lifecycle_log is not None:
                        self.runtime.lifecycle_log.write(
                            "rehydrate.session_alive.failure",
                            chat_id=chat_id,
                            session_id=old_record.session_id,
                            reason=rehydration_reason.value,
                            detail={"error": str(exc)},
                        )

        self.runtime._restore_plugin_states(chat_id)
        pctx = self.runtime.context_builder.build_first(
            chat_id,
            user_message,
            old_record,
            model=use_model,
            reply_to=reply_to,
            reply_to_is_bot=reply_to_is_bot,
            reply_to_message_id=reply_to_message_id,
            continuation_anchor=continuation_anchor,
            interrupted_turn=interrupted_anchor,
            wake_event=wake_event,
            other_instance_running=other_instance_running,
            rehydrated=True,
            rehydration_reason=rehydration_reason,
        )
        model = pctx.model or use_model

        for attempt in range(2):
            self._reset_active_stream_buffers(chat_id)
            try:
                result, session_id = self.runtime.call_engine_unlocked(
                    self.runtime._prompts._start_new_session,
                    chat_id,
                    pctx.prompt,
                    model,
                    on_chunk=on_chunk,
                    on_update=on_update,
                    lane_class=LANE_CONTINUATION_OR_RESUMED,
                )
                if self.runtime.lifecycle_log is not None:
                    self.runtime.lifecycle_log.write(
                        "rehydrate.new_session.success",
                        chat_id=chat_id,
                        session_id=session_id,
                        reason=rehydration_reason.value,
                    )
                return result, session_id, pctx
            except (RuntimeError, TimeoutError) as exc:
                if self._is_fatal_error(exc):
                    logger.exception(
                        "Unrecoverable ACP error during %s for %s", log_prefix, chat_id
                    )
                    self._mark_record_error(old_record)
                    if self.runtime.lifecycle_log is not None:
                        self.runtime.lifecycle_log.write(
                            "rehydrate.new_session.error",
                            chat_id=chat_id,
                            reason=rehydration_reason.value,
                            detail={"error": str(exc)},
                        )
                    return ChatResult(
                        reply=f"Could not continue: {exc}",
                        notice="An ACP configuration error prevented the turn from completing.",
                    )

                logger.warning(
                    "%s: ACP call failed for %s (attempt %d): %s",
                    log_prefix,
                    chat_id,
                    attempt + 1,
                    exc,
                )

                if attempt == 0:
                    self.runtime._snapshot_plugin_states(chat_id)
                    try:
                        self.runtime.engine.restart(reason=log_prefix, chat_id=chat_id)
                        self.runtime._record_restart_memory(chat_id, reason=log_prefix)
                    except Exception:
                        logger.exception("Failed to restart ACP transport for %s", chat_id)
                        self._mark_record_error(old_record)
                        if self.runtime.lifecycle_log is not None:
                            self.runtime.lifecycle_log.write(
                                "rehydrate.transport_restart_failure",
                                chat_id=chat_id,
                                reason=rehydration_reason.value,
                                detail={"attempt": attempt + 1},
                            )
                        return ChatResult(
                            reply="Could not restart the ACP transport.",
                            notice="The agent is unavailable after a transport restart failure.",
                        )
                    continue

                logger.error(
                    "%s: ACP transport still unresponsive for %s after retry", log_prefix, chat_id
                )
                self._mark_record_error(old_record)
                if self.runtime.lifecycle_log is not None:
                    self.runtime.lifecycle_log.write(
                        "rehydrate.new_session.exhausted",
                        chat_id=chat_id,
                        reason=rehydration_reason.value,
                        detail={"error": str(exc), "attempts": attempt + 1},
                    )
                return ChatResult(
                    reply="The ACP transport is not responding after multiple attempts.",
                    notice="Please check the agent configuration and try again.",
                )
