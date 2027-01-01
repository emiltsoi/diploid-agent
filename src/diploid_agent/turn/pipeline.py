"""Shared per-turn ACP pipeline for TurnProcess and TurnDispatch.

``_call_engine`` runs the engine invocation half of a turn (before/after
engine hooks, ACP error classification, stale/empty-reply rehydration) and
``_finalize_turn`` runs the recording half (metrics, record mutation,
before_record_turn, memory write, turn hooks, ChatResult assembly). Callers
supply their divergent bits as parameters or small hooks.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from diploid_agent.acp_client import AcpSessionStaleError
from diploid_agent.context_window import context_usage_payload
from diploid_agent.engine import TurnRequest, TurnResult
from diploid_agent.lanes import LANE_UNKNOWN, LaneClass
from diploid_agent.manual_fold import (
    ManualFoldError,
    consume_pending_restoration,
    transition_pending_restoration,
)
from diploid_agent.models import ActiveTurn, ChatResult, SessionRecord, final_segment_reply
from diploid_agent.plugins.base import TurnInfo
from diploid_agent.plugins.contexts import (
    EngineCallContext,
    EngineResultContext,
    RecordTurnContext,
    SessionArchiveContext,
    TurnErrorContext,
)
from diploid_agent.turn.base import TurnComponent
from diploid_agent.turn.stream import TurnStream
from diploid_agent.turn.utils import join_notices

logger = logging.getLogger(__name__)


@dataclass
class EngineCallOutcome:
    """Result of ``_call_engine`` once the turn's reply is settled."""

    result: TurnResult
    session_id: str | None
    reply: str
    use_model: str
    is_new: bool
    rehydrate_notice: str | None
    memory_flags: dict[str, bool] = field(default_factory=dict)
    prompt_chars: int = 0


class TurnPipeline(TurnComponent):
    """Shared engine-call + finalize spine for the per-turn ACP loop."""

    def _call_engine(
        self,
        *,
        chat_id: str,
        user_message: str,
        prompt: str,
        use_model: str,
        record: SessionRecord | None,
        old_record: SessionRecord | None,
        is_new: bool,
        force_new_session: bool,
        session_resync: bool = False,
        active: ActiveTurn,
        stream: TurnStream,
        memory_flags: dict[str, bool],
        lane_class: LaneClass = LANE_UNKNOWN,
        request_timeout: float | None = None,
        rehydrate_kwargs: dict[str, Any] | None = None,
        manual_fold_pending: Any | None = None,
    ) -> EngineCallOutcome | ChatResult:
        """Run the engine call with hooks, error classification, and rehydration.

        Returns an ``EngineCallOutcome`` on success or a ``ChatResult`` when the
        turn must end early (plugin short-circuit is still an outcome; ACP error
        returns and rehydrate bail-outs are ChatResults).
        """
        rehydrate_kwargs = rehydrate_kwargs or {}
        rehydrate_notice: str | None = None
        session_id: str | None = None
        request: TurnRequest | None = None
        executed_prompt_chars = 0
        reply = ""

        def _apply_after_engine_call(
            cur_result: TurnResult, cur_session_id: str | None
        ) -> tuple[TurnResult, str | None, str]:
            result_ctx = self.runtime._plugins.after_engine_call(
                chat_id,
                EngineResultContext(
                    chat_id=chat_id,
                    record=record,
                    result=cur_result,
                    reply=cur_result.reply,
                    usage=cur_result.usage,
                    stop_reason=cur_result.stop_reason,
                ),
            )
            updated = result_ctx.result
            updated.reply = result_ctx.reply
            updated.usage = result_ctx.usage
            updated.stop_reason = result_ctx.stop_reason
            updated_sid = updated.session_id or cur_session_id
            active.session_id = updated.session_id
            return updated, updated_sid, active.final_reply_text(updated.reply)

        # A deliberate session boundary (model/skills change, context-pressure
        # fresh) means old_record was already abandoned — rehydrate must not
        # resurrect it. A failed resync means the session is unreachable, so
        # re-attempting resume inside rehydrate only stalls.
        resync_failed = False
        allow_resume = not (is_new or force_new_session)
        try:
            request = TurnRequest(
                prompt=prompt,
                cwd=self.runtime.chat_dir(chat_id),
                model=use_model,
                mcp_servers=(
                    self.runtime._mcp_skills._active_mcp_servers(chat_id)
                    if is_new or force_new_session
                    else None
                ),
                soft_timeout=self.runtime.config.engine.soft_timeout,
                timeout=request_timeout,
                chat_id=chat_id,
                lane_class=lane_class,
            )
            executed_prompt_chars = len(request.prompt) if request.prompt else 0
            call_ctx = self.runtime._plugins.before_engine_call(
                chat_id,
                EngineCallContext(
                    chat_id=chat_id,
                    request=request,
                    session_id=(None if is_new or force_new_session else old_record.session_id),
                    record=record,
                    on_chunk=stream.on_chunk,
                    on_update=stream.on_update,
                ),
            )
            engine_request: TurnRequest | None = None
            if not isinstance(call_ctx, ChatResult):
                if call_ctx.request is None:
                    raise TypeError("before_engine_call must preserve a TurnRequest")
                plugin_context = call_ctx
                plugin_request = plugin_context.request
                engine_request = TurnRequest(
                    prompt=plugin_request.prompt,
                    cwd=plugin_request.cwd,
                    model=plugin_request.model,
                    mcp_servers=plugin_request.mcp_servers,
                    soft_timeout=plugin_request.soft_timeout,
                    timeout=plugin_request.timeout,
                    chat_id=chat_id,
                    background=plugin_request.background,
                    lane_class=lane_class,
                )
                call_ctx = EngineCallContext(
                    chat_id=chat_id,
                    request=engine_request,
                    session_id=plugin_context.session_id,
                    record=record,
                    on_chunk=plugin_context.on_chunk,
                    on_update=plugin_context.on_update,
                )
            if isinstance(call_ctx, ChatResult):
                if manual_fold_pending is not None:
                    notice = (
                        call_ctx.notice
                        or "A plugin short-circuited the turn before engine invocation."
                    )
                    notice += (
                        " Manual-fold restoration was not delivered and remains pending; "
                        "no post-fold session was created."
                    )
                    return ChatResult(reply=call_ctx.reply, notice=notice)
                result = TurnResult(
                    reply=call_ctx.reply,
                    session_id=call_ctx.session_id,
                    stop_reason=None,
                    usage=None,
                    cancelled=False,
                    partial=False,
                )
                is_short_circuit = True
            else:
                is_short_circuit = False
                if engine_request and engine_request.prompt:
                    executed_prompt_chars = len(engine_request.prompt)
                if is_new or force_new_session:
                    if manual_fold_pending is not None:
                        try:
                            transition_pending_restoration(
                                self.runtime.chat_dir(chat_id),
                                manual_fold_pending.fold_id,
                                "uncertain",
                                failure="engine prompt invocation started",
                            )
                        except (ManualFoldError, OSError) as exc:
                            return ChatResult(
                                reply="Manual-fold restoration could not be armed safely.",
                                notice=(
                                    f"{exc}. The prompt was not dispatched; the pending injection remains armed."
                                ),
                            )
                    result = self.runtime.call_engine_unlocked(
                        self.runtime.engine.prompt,
                        engine_request,
                        on_chunk=call_ctx.on_chunk,
                        on_update=call_ctx.on_update,
                    )
                    active.session_id = result.session_id
                    session_id = result.session_id
                else:
                    resumed_id: str | None = None
                    if (
                        session_resync
                        and old_record is not None
                        and old_record.session_id
                        # A plugin may redirect the prompt to a different
                        # session — resyncing old_record's session then would
                        # only waste a transport restart.
                        and call_ctx.session_id in (None, old_record.session_id)
                    ):
                        # MCP drift on a live session: resume_session restarts
                        # the transport when the server list differs and
                        # reloads the session via session/resume→load, so the
                        # new MCP set applies without losing history. On
                        # failure the session is unreachable — fall through to
                        # rehydrate without re-attempting resume.
                        try:
                            resumed_id = self.runtime.call_engine_unlocked(
                                self.runtime.engine.resume_session,
                                old_record.session_id,
                                cwd=self.runtime.chat_dir(chat_id),
                                model=use_model,
                                mcp_servers=self.runtime._mcp_skills._active_mcp_servers(chat_id),
                                timeout=self.runtime.config.engine.acp_resume_timeout,
                            )
                        except (RuntimeError, TimeoutError) as exc:
                            resync_failed = True
                            logger.warning("ACP session resync failed for %s: %s", chat_id, exc)
                            if self.runtime.lifecycle_log is not None:
                                self.runtime.lifecycle_log.write(
                                    "session.resync.failure",
                                    chat_id=chat_id,
                                    session_id=old_record.session_id,
                                    detail={"error": str(exc)},
                                )
                            if self.runtime.engine.is_transport_error(exc):
                                # A resync timeout is our own budget expiring —
                                # treat it as "session unusable" (stale-class)
                                # rather than poisoning a healthy transport.
                                raise AcpSessionStaleError(
                                    "session/resume",
                                    {"message": (f"session resync failed for {chat_id}: {exc}")},
                                ) from exc
                            raise
                        if resumed_id:
                            # session/load replays history into _session_replay;
                            # rehydrate's reconcile is the adopting consumer.
                            # Discarding here is safe — the next resume replays
                            # full history again — and keeps this replay from
                            # contaminating a later drain on the same session.
                            self.runtime.call_engine_unlocked(
                                self.runtime.engine.drain_session_replay, resumed_id
                            )
                        if self.runtime.lifecycle_log is not None:
                            self.runtime.lifecycle_log.write(
                                "session.resync",
                                chat_id=chat_id,
                                session_id=old_record.session_id,
                            )
                    result = self.runtime.call_engine_unlocked(
                        self.runtime.engine.prompt,
                        engine_request,
                        session_id=call_ctx.session_id or resumed_id or old_record.session_id,
                        on_chunk=call_ctx.on_chunk,
                        on_update=call_ctx.on_update,
                    )
                    session_id = result.session_id or old_record.session_id
                reply = active.final_reply_text(result.reply)

            result_ctx = self.runtime._plugins.after_engine_call(
                chat_id,
                EngineResultContext(
                    chat_id=chat_id,
                    record=record,
                    result=result,
                    reply=result.reply,
                    usage=result.usage,
                    stop_reason=result.stop_reason,
                ),
            )
            if is_short_circuit:
                result = result_ctx.result
                session_id = result_ctx.result.session_id or session_id
            else:
                result = result_ctx.result
                result.reply = result_ctx.reply
                result.usage = result_ctx.usage
                result.stop_reason = result_ctx.stop_reason
                session_id = result.session_id or session_id
            reply = active.final_reply_text(result.reply)
        except (RuntimeError, TimeoutError, ValueError, KeyError) as exc:
            if isinstance(exc, (ValueError, KeyError)):
                logger.exception(
                    "Unexpected %s during ACP call for %s", type(exc).__name__, chat_id
                )
                if record is not None:
                    with self._lock:
                        record.last_stop_reason = "error"
                        self.runtime.append_record(record)
                self._emit_turn_error(chat_id, record, user_message, exc)
                return ChatResult(
                    reply=f"Unexpected error: {exc}",
                    notice="The turn stopped due to an unexpected error.",
                )
            if isinstance(exc, TimeoutError) or self.runtime.engine.is_transport_error(exc):
                log_prefix = "ACP transport unresponsive"
                restart_first = True
            elif self.runtime.engine.is_stale_session_error(exc):
                stale_id = old_record.session_id if old_record else "unknown"
                logger.warning("ACP session %s stale; rehydrating for %s", stale_id, chat_id)
                log_prefix = "ACP session stale"
                restart_first = False
            elif self.runtime.engine.is_acp_error(exc):
                logger.exception("Unrecoverable ACP error for %s", chat_id)
                if record is not None:
                    with self._lock:
                        record.last_stop_reason = "error"
                        self.runtime.append_record(record)
                return ChatResult(
                    reply=f"Could not continue: {exc}",
                    notice="An ACP error prevented the turn from completing.",
                )
            else:
                logger.exception("Unexpected RuntimeError during ACP call for %s", chat_id)
                if record is not None:
                    with self._lock:
                        record.last_stop_reason = "error"
                        self.runtime.append_record(record)
                return ChatResult(
                    reply=f"Unexpected error: {exc}",
                    notice="The turn stopped due to an unexpected error.",
                )

            if manual_fold_pending is not None:
                return ChatResult(
                    reply=f"Could not complete the first post-fold prompt: {exc}",
                    notice=(
                        "Manual-fold restoration delivery is uncertain because the engine invocation had begun. "
                        "Automatic rehydration was suppressed; inspect /fold status and use /fold recover after operator review."
                    ),
                )

            ret = self.rehydrate._rehydrate(
                chat_id,
                user_message,
                old_record,
                use_model,
                on_chunk=stream.on_chunk,
                on_update=stream.on_update,
                restart_first=restart_first,
                log_prefix=log_prefix,
                allow_resume=allow_resume and not resync_failed,
                **rehydrate_kwargs,
            )
            if isinstance(ret, ChatResult):
                return ret
            result, session_id, pctx = ret
            rehydrate_notice = join_notices(rehydrate_notice, pctx.notice)
            memory_flags = pctx.memory_flags
            use_model = pctx.model or use_model
            is_new = session_id != (old_record.session_id if old_record else None)
            executed_prompt_chars = len(pctx.prompt) if pctx.prompt else 0
            result, session_id, reply = _apply_after_engine_call(result, session_id)

        if manual_fold_pending is not None and not result.reply and not result.partial:
            rehydrate_notice = join_notices(
                rehydrate_notice,
                "The first post-fold engine reply was empty; automatic rehydration was suppressed "
                "because the restoration invocation already returned and was marked delivered.",
            )
        # A terminal empty reply is not, by itself, evidence of a stale ACP
        # session. The real ACP client already treats the ambiguous shape
        # (empty text plus missing stopReason) as stale before returning; an
        # empty result that survives that boundary carries terminal evidence
        # and must not be re-prompted as counterfeit interruption recovery.
        empty_terminal_reply = (
            not result.reply
            and not result.partial
            and manual_fold_pending is None
            and bool(result.stop_reason)
        )
        if empty_terminal_reply:
            empty_id = session_id or (old_record.session_id if old_record else "unknown")
            side_effect_statuses = sorted(
                {
                    str(effect.get("status"))[:40]
                    for effect in active.side_effects
                    if isinstance(effect, dict) and effect.get("status")
                }
            )
            detail = {
                "stop_reason": result.stop_reason,
                "lane_class": lane_class,
                "retained_side_effect_count": len(active.side_effects),
                "retained_side_effect_statuses": side_effect_statuses,
                "automatic_rehydration": "suppressed_terminal_empty_reply",
            }
            logger.warning(
                "ACP session %s returned an empty terminal reply (stop_reason=%s) for %s; "
                "automatic rehydration suppressed",
                empty_id,
                result.stop_reason,
                chat_id,
            )
            if self.runtime.lifecycle_log is not None:
                self.runtime.lifecycle_log.write(
                    "turn.empty_terminal_reply",
                    chat_id=chat_id,
                    session_id=None if empty_id == "unknown" else empty_id,
                    model=result.model or use_model,
                    reason=result.stop_reason,
                    detail=detail,
                )
            rehydrate_notice = join_notices(
                rehydrate_notice,
                "The turn ended without assistant text. No additional automatic retry was performed.",
            )
        elif not result.reply and not result.partial and manual_fold_pending is None:
            empty_id = session_id or (old_record.session_id if old_record else "unknown")
            logger.warning(
                "ACP session %s returned an empty reply without terminal evidence; "
                "rehydrating for %s",
                empty_id,
                chat_id,
            )
            ret = self.rehydrate._rehydrate(
                chat_id,
                user_message,
                old_record,
                use_model,
                on_chunk=stream.on_chunk,
                on_update=stream.on_update,
                restart_first=False,
                log_prefix="ACP empty-reply rehydration",
                # Only the still-active session may be resumed — a prior
                # rehydrate that produced a new session means old_record's
                # session was already superseded.
                allow_resume=allow_resume
                and session_id == (old_record.session_id if old_record else None),
                **rehydrate_kwargs,
            )
            if isinstance(ret, ChatResult):
                return ret
            result, session_id, pctx = ret
            rehydrate_notice = join_notices(rehydrate_notice, pctx.notice)
            memory_flags = pctx.memory_flags
            use_model = pctx.model or use_model
            is_new = session_id != (old_record.session_id if old_record else None)
            executed_prompt_chars = len(pctx.prompt) if pctx.prompt else 0
            result, session_id, reply = _apply_after_engine_call(result, session_id)

        return EngineCallOutcome(
            result=result,
            session_id=session_id,
            reply=reply,
            use_model=use_model,
            is_new=is_new,
            rehydrate_notice=rehydrate_notice,
            memory_flags=memory_flags,
            prompt_chars=executed_prompt_chars,
        )

    def _finalize_turn(
        self,
        *,
        chat_id: str,
        user_message: str,
        old_record: SessionRecord | None,
        outcome: EngineCallOutcome,
        turn_number: int,
        session_number: int,
        previous_updated_at: float,
        continue_word: str,
        turn_start: float,
        force_new_session: bool = False,
        label: str | None = None,
        inheritance_record: SessionRecord | None = None,
        system_note: str | None = None,
        budget_notice: str | None = None,
        notice: str | None = None,
        manual_fold_pending: Any | None = None,
        after_turn_end: Callable[[], None] | None = None,
        after_append: Callable[[], None] | None = None,
        after_result: Callable[[ChatResult, SessionRecord], None] | None = None,
    ) -> tuple[ChatResult, SessionRecord]:
        """Record the completed turn and build its ChatResult.

        Returns ``(chat_result, record)`` — the record may be a *new* object
        when the turn crossed an ACP session boundary, so callers rebind their
        local. ``after_turn_end`` runs inside the record lock right after
        ``on_turn_end``; ``after_append`` right after ``append_record``;
        ``after_result`` after the ChatResult is assembled.
        """
        result = outcome.result
        reply = outcome.reply
        is_new = outcome.is_new
        record_is_new = is_new or force_new_session
        session_id = outcome.session_id
        # Stamp the model the session actually serves — a rejected
        # set_config_option leaves the session on its previous model, and
        # result.model carries that effective value back from the engine.
        use_model = result.model or outcome.use_model
        memory_flags = outcome.memory_flags
        rehydrate_notice = outcome.rehydrate_notice

        partial: str | None = None
        if result.partial:
            partial = self.runtime._prompts._partial_notice(result, continue_word=continue_word)
            notice = partial if notice is None else f"{notice}\n\n{partial}"
        if rehydrate_notice:
            notice = rehydrate_notice if notice is None else f"{rehydrate_notice}\n\n{notice}"

        latency = time.perf_counter() - turn_start
        context_usage = self.runtime._latest_server_context_usage(session_id)
        turn_flags: list[str] = []
        if is_new:
            turn_flags.append("new_session")
        if force_new_session:
            turn_flags.append("context_rebuild")

        # Allocate the new session_number (and archive the old session) BEFORE
        # recording turn metrics / turns.jsonl so the ledger never pairs the
        # old session_number with the new session_id.
        if record_is_new and not is_new:
            with self._lock:
                if old_record is not None:
                    self.runtime._plugins.before_session_archive(
                        chat_id,
                        SessionArchiveContext(chat_id=chat_id, old_record=old_record),
                    )
                    self.runtime.archive_active_session(chat_id, old_record)
                session_number = self.runtime.next_session_number(chat_id)

        turn_metrics = self.runtime._runtime_metrics._record_turn_metrics(
            chat_id,
            turn_number,
            use_model,
            result.usage,
            latency,
            prompt_chars=outcome.prompt_chars,
            context_usage=context_usage,
            session_number=session_number,
            session_id=session_id,
            flags=turn_flags,
        )

        mcp_names = self.runtime._mcp_skills._active_mcp_server_names(chat_id)
        skill_names = self.runtime._mcp_skills._active_skill_names(chat_id)
        with self._lock:
            # `force_new_session` (context-pressure fresh mode) also crosses an
            # ACP session boundary even though it took the follow-up prompt
            # path — give it a new record so session_number tracks real ACP
            # sessions instead of mutating the old record's session_id.
            if record_is_new:
                record = self.runtime._prompts._create_record(
                    chat_id,
                    session_number,
                    session_id,
                    use_model,
                    reply,
                    memory_flags,
                    label=(
                        label
                        if label is not None
                        else self.runtime.context_builder.generate_label(chat_id, user_message)
                    ),
                )
                record.pending_turn_number = turn_number
                # Server-reported effort truth observed at creation — may be
                # None when never pinned nor observed; unknown stays unknown.
                record.applied_effort = result.applied_effort
                record.enabled_mcp_servers = mcp_names
                record.enabled_skills = sorted(skill_names)
                control_plane_source = old_record if old_record is not None else inheritance_record
                if control_plane_source is not None:
                    if old_record is None and inheritance_record is not None:
                        record.parent = inheritance_record.session_number
                    # Per-chat config survives implicit and manual-fold session
                    # boundaries — otherwise the next turn's default union
                    # re-adds a disabled MCP and toggles silently reset. Copy
                    # rather than alias: the source record's containers must
                    # not be mutated by later writes on the new record.
                    record.disabled_mcp_servers = list(
                        control_plane_source.disabled_mcp_servers or []
                    )
                    record.disabled_skills = list(control_plane_source.disabled_skills or [])
                    record.plugin_overrides = dict(control_plane_source.plugin_overrides or {})
                self.runtime.chat_state(chat_id).sessions[record.session_number] = record
            else:
                record = old_record
                record.enabled_mcp_servers = mcp_names
                record.enabled_skills = sorted(skill_names)
                record.session_id = session_id
                record.model = use_model
                # Legacy records carry no effort field: re-stamp only when
                # truth was actually observed this turn — never erase a known
                # value with an unobserved one.
                if result.applied_effort is not None:
                    record.applied_effort = result.applied_effort

            if record is not None and context_usage is not None:
                # Persist the same privacy-safe snapshot that went into turn
                # metrics, stripping process-local monotonic/generation fields.
                persisted_usage = context_usage_payload(context_usage, persisted=True)
                if persisted_usage is not None:
                    record.server_context_usage = persisted_usage

            record.consume_turn_number()
            record.updated_at = time.time()
            record.cumulative_metrics = self.runtime._runtime_metrics._per_chat_metrics[
                chat_id
            ].get("cumulative", {})
            if not result.partial:
                record.last_stop_reason = "completed"
            elif (active := self.runtime._active_turns.get(chat_id)) is not None and active.stopped:
                record.last_stop_reason = "stopped"
            elif result.cancelled:
                record.last_stop_reason = "cancelled"
            elif result.stop_reason:
                record.last_stop_reason = result.stop_reason
            else:
                record.last_stop_reason = "timeout"

            record_ctx = self.runtime._plugins.before_record_turn(
                chat_id,
                RecordTurnContext(
                    chat_id=chat_id,
                    record=record,
                    turn_number=record.turn_number,
                    reply=reply,
                    notice=notice,
                    memory_flags=memory_flags,
                    metrics=turn_metrics,
                ),
            )
            record.turn_number = record_ctx.turn_number
            record.last_turn_metrics = (
                record_ctx.metrics if record_ctx.metrics is not None else turn_metrics
            )
            # The first turn on a new ACP session is the cleanest
            # prompt_chars/input_tokens sample — later turns accumulate
            # history in input_tokens and the ratio collapses.
            if record_is_new and record.first_turn_metrics is None and record.last_turn_metrics:
                record.first_turn_metrics = dict(record.last_turn_metrics)
            record.persona_memory_exceeded = (record_ctx.memory_flags or {}).get(
                "persona_memory_exceeded", False
            )
            record.chat_memory_exceeded = (record_ctx.memory_flags or {}).get(
                "chat_memory_exceeded", False
            )
            reply = record_ctx.reply

            # Preserve the split between rehydrate/transition notices
            # (non-deferred) and the partial/timeout notice (deferred by
            # auto-continue). If a plugin explicitly rewrote the combined
            # notice, treat the whole thing as non-deferred and let the plugin
            # own it.
            turn_notice = rehydrate_notice
            turn_partial = partial
            combined = join_notices(rehydrate_notice, partial)
            if record_ctx.notice is not None and record_ctx.notice != combined:
                turn_notice = record_ctx.notice
                turn_partial = None

            # Collect plugin memory items since the previous turn.
            extra_items = self.runtime._plugins.memory_items(chat_id, since=previous_updated_at)

            assistant_notice = join_notices(turn_notice, turn_partial)
            self.runtime._memory_manager(chat_id).record_turn(
                user_message=user_message,
                reply=reply,
                model=use_model,
                session_number=record.session_number,
                turn_number=record.turn_number,
                extra_items=extra_items,
                notice=assistant_notice,
                system_note=system_note,
                final_segment=final_segment_reply(result, reply),
            )

            turn = TurnInfo(
                chat_id=chat_id,
                session_id=record.session_id,
                session_number=record.session_number,
                turn_number=record.turn_number,
                updated_at=record.updated_at,
                last_stop_reason=record.last_stop_reason,
                user_message=user_message,
                reply=reply,
                notice=turn_notice,
                partial_notice=turn_partial,
            )
            self.runtime._plugins.on_turn_end(chat_id, turn)

            if after_turn_end is not None:
                after_turn_end()

            transition = self.runtime._prompts._check_chat_memory_transition(chat_id, record)
            if transition:
                turn.notice = join_notices(turn.notice, transition)

            self.runtime.append_record(record)
            if manual_fold_pending is not None:
                if result.partial and not result.reply.strip():
                    # Do not mark restoration delivery completed on an empty
                    # timed-out/cancelled partial reply.
                    turn.notice = join_notices(
                        turn.notice,
                        "Manual-fold delivery was not marked completed because the "
                        "first post-fold prompt returned an empty partial result. "
                        "Inspect /fold status.",
                    )
                else:
                    try:
                        consume_pending_restoration(
                            self.runtime.chat_dir(chat_id),
                            manual_fold_pending.fold_id,
                        )
                    except (ManualFoldError, OSError) as exc:
                        return (
                            ChatResult(
                                reply="Manual-fold delivery evidence could not be completed safely.",
                                notice=(
                                    f"{exc}. The engine invocation returned and the post-fold "
                                    "session record was persisted, but completion bookkeeping "
                                    "failed; the marker remains fail-closed. Inspect /fold status."
                                ),
                                session_id=record.session_id,
                                session_number=record.session_number,
                                turn_number=record.turn_number,
                            ),
                            record,
                        )
            if after_append is not None:
                after_append()

            turn.reply = reply
            turn.turn_number = record.turn_number
            self.runtime._plugins.after_turn(chat_id, turn)
            chat_result = ChatResult(
                reply=reply,
                notice=join_notices(budget_notice, turn.notice, turn.partial_notice),
                session_id=record.session_id,
                session_number=record.session_number,
                turn_number=record.turn_number,
                metrics=record.last_turn_metrics,
            )
            if after_result is not None:
                after_result(chat_result, record)
        return chat_result, record

    def _emit_turn_error(
        self,
        chat_id: str,
        record: SessionRecord | None,
        user_message: str,
        exc: Exception,
    ) -> None:
        """Fire the on_turn_error plugin hook for a turn failure."""
        self.runtime._plugins.on_turn_error(
            chat_id,
            TurnErrorContext(
                chat_id=chat_id,
                record=record,
                user_message=user_message,
                exception=exc,
                now=time.time(),
            ),
        )

    def _cleanup_turn(self, chat_id: str, record: SessionRecord | None) -> ActiveTurn | None:
        """Pop the active turn, emit on_sleeping, and wake stream waiters."""
        with self._lock:
            active = self.runtime._active_turns.get(chat_id)
            self.runtime._active_turns.pop(chat_id, None)
            self.runtime._typing.on_turn_finished(chat_id)
            self.runtime._plugins.on_sleeping(chat_id, record, reason="turn_end")
        if active is not None:
            with active._condition:
                active._condition.notify_all()
        return active
