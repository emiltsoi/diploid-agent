"""TurnProcess: per-turn ACP loop and helpers."""

from __future__ import annotations

import json
import logging
import time

from diploid_agent.lanes import (
    LANE_CONTINUATION_OR_RESUMED,
    LANE_UNKNOWN,
    LaneClass,
)
from diploid_agent.manual_fold import (
    RESTORATION_SENTINEL,
    ManualFoldError,
    PendingRestoration,
    read_pending_restoration,
)
from diploid_agent.models import (
    ActiveTurn,
    ChatResult,
    PartialTurn,
    SessionRecord,
    WakeEvent,
)
from diploid_agent.plugins.contexts import (
    RehydrationReason,
    TurnStartContext,
)
from diploid_agent.turn.notifier import _NotifyStream, _OutboxHeartbeat
from diploid_agent.turn.pipeline import TurnPipeline
from diploid_agent.turn.stream import TurnStream

logger = logging.getLogger(__name__)


class TurnProcess(TurnPipeline):
    """Main per-turn ACP loop for a single chat."""

    def _receipt_store(self):
        """Shared receipt/1 store (harness process) or None when disabled."""
        try:
            from diploid_agent.runtime.receipt_support import mesh_receipt_store

            return mesh_receipt_store(self.runtime.config, self.runtime.sessions_root)
        except Exception:  # noqa: BLE001 — receipt support must never break turns
            return None

    def _receipt_metas(self, wake_event) -> list[dict] | None:
        """Envelope dicts for a mesh/mesh_digest wake — digest fans out (C-5)."""
        if wake_event is None or getattr(wake_event, "reason", None) not in (
            "mesh",
            "mesh_digest",
        ):
            return None
        try:
            from diploid_mesh.receipts import mesh_message_metas

            metas = mesh_message_metas(wake_event.payload or {}, wake_event.reason)
            return metas or None
        except Exception:  # noqa: BLE001 — receipt support must never break turns
            return None

    def _receipt_write(self, metas, state: str, *, session: str) -> None:
        """Append one receipt row per carried message. Never raises."""
        if not metas:
            return
        store = self._receipt_store()
        if store is None:
            return
        try:
            from diploid_mesh.receipts import KIND_MESSAGE, make_row

            agent = self.runtime.config.harness.mesh.agent_name or "diploid-0"
            for m in metas:
                mid = m.get("message_id")
                if not mid:
                    continue
                store.append(
                    make_row(
                        message_id=mid,
                        target_agent=m.get("recipient") or agent,
                        state=state,
                        session=session,
                        sender=m.get("sender") or "",
                        reply=m.get("reply") or "no",
                        ref=m.get("ref"),
                        kind=KIND_MESSAGE,
                    )
                )
        except Exception:
            logger.exception("receipt row write failed")

    def _has_pending_continuation(self, chat_id: str, wake_event: WakeEvent | None = None) -> bool:
        """Return True if another auto-continue wake is pending for this chat."""
        exclude_id = wake_event.id if wake_event else None
        for event in self.runtime.wake_queue.pending(chat_id=chat_id):
            if event.id == exclude_id:
                continue
            if event.reason == "auto_continue" and not event.silent:
                return True
        return False

    def _manual_fold_control_plane_parent(
        self, chat_id: str, pending: PendingRestoration
    ) -> tuple[SessionRecord | None, str | None]:
        """Resolve the folded source record for a validated pending restoration."""
        parent = self.runtime.chat_state(chat_id).sessions.get(pending.source_session_number)
        if (
            parent is not None
            and parent.manual_folded
            and parent.chat_id == chat_id
            and parent.session_id == pending.source_session_id
        ):
            return parent, None
        return None, (
            "The pending restoration's folded source session is missing, mismatched, "
            "or not marked manual_folded. The pending injection was not consumed and "
            "no session was created. Inspect /fold status, repair state, or use /fold cancel."
        )

    def process(
        self,
        chat_id: str,
        user_message: str,
        *,
        model: str | None = None,
        reply_to: str | None = None,
        reply_to_is_bot: bool | None = None,
        reply_to_message_id: int | None = None,
        wake_event: WakeEvent | None = None,
        other_instance_running: bool = False,
        notify: bool = True,
        lane_class: LaneClass = LANE_UNKNOWN,
    ) -> ChatResult:
        """Run the turn and clear any manual-fold control-plane scope it owns."""
        control_plane_scope: dict[str, object] = {}
        try:
            return self._process_impl(
                chat_id,
                user_message,
                model=model,
                reply_to=reply_to,
                reply_to_is_bot=reply_to_is_bot,
                reply_to_message_id=reply_to_message_id,
                wake_event=wake_event,
                other_instance_running=other_instance_running,
                notify=notify,
                lane_class=lane_class,
                control_plane_scope=control_plane_scope,
            )
        finally:
            scoped_token = control_plane_scope.get("token")
            if scoped_token is not None:
                self.runtime.clear_manual_fold_control_plane_parent(chat_id, scoped_token)

    def _process_impl(
        self,
        chat_id: str,
        user_message: str,
        *,
        model: str | None = None,
        reply_to: str | None = None,
        reply_to_is_bot: bool | None = None,
        reply_to_message_id: int | None = None,
        wake_event: WakeEvent | None = None,
        other_instance_running: bool = False,
        notify: bool = True,
        lane_class: LaneClass = LANE_UNKNOWN,
        control_plane_scope: dict[str, object],
    ) -> ChatResult:
        """Send a message to the persona session and return the reply.

        The RLock is released while the ACP call is in flight so `stop` can
        acquire it and request cancellation.
        """
        notifier_stream: _NotifyStream | None = None
        with self.runtime._lock:
            if self.runtime._restart_draining.is_set():
                return ChatResult(
                    reply=(
                        "The service is draining for a restart; "
                        "please send your message again in a moment."
                    ),
                    notice="Restart in progress; your turn was not started.",
                )
            if chat_id in self.runtime._session_ops:
                return ChatResult(
                    reply="A session operation is in progress for this chat.",
                    notice="Please retry in a moment.",
                )
            if chat_id in self.runtime._active_turns:
                return ChatResult(
                    reply="A turn is already in progress for this chat.",
                    notice="Send /stop to cancel it, or wait for it to finish.",
                )

            record = self.runtime.active_record(chat_id)
            try:
                pending_restoration = read_pending_restoration(self.runtime.chat_dir(chat_id))
            except ManualFoldError as exc:
                return ChatResult(
                    reply="Manual-fold restoration state is unsafe; the turn was not started.",
                    notice=str(exc),
                )
            if pending_restoration is not None and record is not None:
                if pending_restoration.lifecycle_state == "uncertain":
                    notice = (
                        "An uncertain manual-fold restoration exists alongside a live session record. "
                        "Inspect /fold status; resolve the live session before using /fold recover. "
                        "/fold cancel refuses uncertain delivery state."
                    )
                else:
                    notice = (
                        "A pending restoration exists alongside a live session record. "
                        "Use /fold status and /fold cancel if you intend to discard the pending injection."
                    )
                return ChatResult(
                    reply="Manual-fold state is inconsistent; the turn was not started.",
                    notice=notice,
                )
            if (
                pending_restoration is not None
                and pending_restoration.lifecycle_state == "uncertain"
            ):
                return ChatResult(
                    reply="Manual-fold restoration delivery is uncertain; the turn was not started.",
                    notice=(
                        "The first post-fold engine invocation started but delivery was not proven. "
                        "Inspect /fold status; use /fold recover to re-arm the validated bundle after operator inspection."
                    ),
                )
            control_plane_parent: SessionRecord | None = None
            if pending_restoration is not None:
                control_plane_parent, parent_error = self._manual_fold_control_plane_parent(
                    chat_id, pending_restoration
                )
                if parent_error is not None or control_plane_parent is None:
                    return ChatResult(
                        reply="Manual-fold control-plane state is unsafe; the turn was not started.",
                        notice=parent_error
                        or "The pending restoration's folded source session could not be resolved.",
                    )
                token = self.runtime.set_manual_fold_control_plane_parent(
                    chat_id, control_plane_parent
                )
                control_plane_scope["token"] = token
            current_model = self.runtime._prompts.model(
                record if record is not None else control_plane_parent
            )
            route = self.runtime._prompts.resolve_model(chat_id, user_message, record)
            if route.budget_exceeded:
                return ChatResult(reply="", notice=route.notice)
            budget_notice = route.notice
            if model is None:
                if (
                    record is None
                    and control_plane_parent is not None
                    and control_plane_parent.model
                    and route.model == self.runtime.config.engine.model
                ):
                    current_model = control_plane_parent.model
                else:
                    current_model = route.model
            start_ctx = self.runtime._plugins.before_turn(
                chat_id,
                TurnStartContext(
                    chat_id=chat_id,
                    user_message=user_message,
                    model=model or current_model,
                    record=record,
                    reply_to=reply_to,
                    reply_to_is_bot=reply_to_is_bot,
                    reply_to_message_id=reply_to_message_id,
                    now=time.time(),
                ),
            )
            if isinstance(start_ctx, ChatResult):
                return start_ctx

            user_message = start_ctx.user_message
            use_model = start_ctx.model or current_model
            reply_to = start_ctx.reply_to
            reply_to_is_bot = start_ctx.reply_to_is_bot
            reply_to_message_id = start_ctx.reply_to_message_id

            self.runtime._mcp_skills.match_and_activate_skills(chat_id, user_message)
            active_skill_names = self.runtime._mcp_skills._active_skill_names(chat_id)

            notice: str | None = None
            memory_flags: dict[str, bool] = {}
            continuation_anchor = self.runtime.context_builder.continuation_anchor(
                record, user_message
            )

            hard_timeout_before = record is not None and record.last_stop_reason == "timeout"
            model_changed = record is not None and use_model != current_model
            previous_skills = set(record.enabled_skills or []) if record else set()
            skills_changed = record is not None and previous_skills != active_skill_names
            # MCP drift on a live session is resolved in _call_engine via a
            # resume-based resync (transport restart + session/load) rather
            # than a session/new rebuild.
            mcp_changed = self.runtime._mcp_skills._mcp_record_drifted(chat_id, record)
            force_new_session = False

            continue_word = (
                self.runtime.config.engine.continuation_triggers[0].capitalize()
                if self.runtime.config.engine.continuation_triggers
                else "Continue"
            )

            if (
                hard_timeout_before
                and not self.runtime.config.engine.acp_timeout_auto_resend
                and not self.runtime.context_builder.is_continuation_message(user_message)
            ):
                return ChatResult(
                    reply=(
                        f"The previous turn was interrupted by the hard time limit and did not "
                        f"complete. Reply `{continue_word}` to retry it, or send a new message to "
                        f"start fresh."
                    ),
                    notice="Waiting for confirmation before resending the interrupted turn.",
                    session_id=record.session_id,
                    session_number=record.session_number,
                    turn_number=record.turn_number,
                )

            resend_system_note: str | None = None
            if hard_timeout_before:
                resend_system_note = (
                    "Resuming the previous turn after it was interrupted by a hard timeout."
                )

            if record is None or model_changed or hard_timeout_before or skills_changed:
                if record and (model_changed or hard_timeout_before or skills_changed):
                    self.runtime.archive_active_session(chat_id, record)
                self.runtime._restore_plugin_states(chat_id)
                timeout_interrupted_turn: str | None = None
                if hard_timeout_before and record is not None:
                    is_cont = self.runtime.context_builder.is_continuation_message(user_message)
                    partial = None
                    if is_cont:
                        chat_dir = self.runtime.chat_dir(chat_id)
                        for snap_name in ("chat_interrupted_turn.json", "chat_active_turn.json"):
                            try:
                                data = json.loads(
                                    (chat_dir / snap_name).read_text(encoding="utf-8")
                                )
                            except (OSError, json.JSONDecodeError):
                                continue
                            if not isinstance(data, dict):
                                continue
                            try:
                                snap_session = int(data.get("session_number") or 0)
                            except (TypeError, ValueError):
                                continue
                            if snap_session == record.session_number:
                                snap_msg = data.get("user_message")
                                if isinstance(snap_msg, str):
                                    partial = PartialTurn.from_persisted(chat_id, data, snap_msg)
                                    if partial is not None:
                                        break
                    else:
                        partial = self.controller.rehydrate._persisted_partial(
                            chat_id, user_message
                        )
                    if partial is not None and (
                        partial.session_number == 0
                        or partial.session_number == record.session_number
                    ):
                        timeout_interrupted_turn = (
                            self.runtime.context_builder.interrupted_turn_anchor(
                                partial, RehydrationReason.TIMEOUT
                            )
                        )
                pctx = self.runtime.context_builder.build_first(
                    chat_id,
                    user_message,
                    record,
                    model=use_model,
                    reply_to=reply_to,
                    reply_to_is_bot=reply_to_is_bot,
                    reply_to_message_id=reply_to_message_id,
                    continuation_anchor=continuation_anchor,
                    interrupted_turn=timeout_interrupted_turn,
                    wake_event=wake_event,
                    other_instance_running=other_instance_running,
                    rehydrated=hard_timeout_before or pending_restoration is not None,
                    rehydration_reason=(
                        RehydrationReason.TIMEOUT
                        if hard_timeout_before
                        else RehydrationReason.FRESH
                        if pending_restoration is not None
                        else None
                    ),
                    manual_fold_restoration=(
                        pending_restoration.restoration_text if pending_restoration else None
                    ),
                )
                if hard_timeout_before and self.runtime.lifecycle_log is not None:
                    self.runtime.lifecycle_log.write(
                        "rehydrate.timeout",
                        chat_id=chat_id,
                        reason=RehydrationReason.TIMEOUT.value,
                    )
                prompt = pctx.prompt
                notice = pctx.notice
                memory_flags = pctx.memory_flags
                use_model = pctx.model or use_model
                if pending_restoration is not None and (
                    pending_restoration.restoration_text not in prompt
                    or prompt.count(RESTORATION_SENTINEL) != 1
                ):
                    return ChatResult(
                        reply="Manual-fold restoration could not be embedded safely.",
                        notice=(
                            "The pending injection was not consumed and no session mutation "
                            "was performed. Inspect prompt slot policy or use /fold cancel."
                        ),
                    )
                session_number = self.runtime.next_session_number(chat_id)
                cwd = self.runtime.chat_dir(chat_id)
                cwd.mkdir(parents=True, exist_ok=True)
                self.runtime.skills.sync_to_chat(chat_id, cwd, active_skill_names)
                active = ActiveTurn(chat_id, None, user_message, time.time())
                active.seed_from_wake(wake_event)
                self.runtime._active_turns[chat_id] = active
                is_new = True
                old_record: SessionRecord | None = record
            else:
                self.runtime.skills.refresh_to_chat(
                    chat_id, self.runtime.chat_dir(chat_id), active_skill_names
                )
                pctx = self.runtime.context_builder.build_follow_up(
                    chat_id,
                    user_message,
                    record,
                    reply_to=reply_to,
                    reply_to_is_bot=reply_to_is_bot,
                    reply_to_message_id=reply_to_message_id,
                    continuation_anchor=continuation_anchor,
                    wake_event=wake_event,
                    other_instance_running=other_instance_running,
                )
                prompt = pctx.prompt
                use_model = pctx.model or use_model
                force_new_session = pctx.force_new_session
                active = ActiveTurn(chat_id, record.session_id, user_message, time.time())
                active.seed_from_wake(wake_event)
                self.runtime._active_turns[chat_id] = active
                is_new = False
                session_number = record.session_number
                old_record = record

            # Reserve a turn number up front and persist it on same-session
            # turns. Do NOT stamp pending_turn_number onto an archived old
            # record when crossing an implicit new-session boundary.
            # Wrap immediately so any append_record failure still cleans up
            # _active_turns[chat_id].
            turn_number = 1
            previous_updated_at = 0.0
            try:
                if record is not None:
                    previous_updated_at = record.updated_at if record.turn_number > 0 else 0.0
                    if not is_new:
                        turn_number = record.reserve_turn_number()
                        self.runtime.append_record(record)
            except Exception as exc:
                self._cleanup_turn(chat_id, record)
                self._emit_turn_error(chat_id, record, user_message, exc)
                raise

        outbox_heartbeat: _OutboxHeartbeat | None = None
        chat_result: ChatResult | None = None
        turn_start = time.perf_counter()
        _rc_metas = self._receipt_metas(wake_event)

        try:
            telegram_config = self.runtime.config.harness.telegram
            notifier_stream = _NotifyStream(
                self.controller,
                chat_id,
                notify,
                telegram_config.stream_thoughts,
                telegram_config.min_edit_message_interval,
                wake_event=wake_event,
            )
            notifier_stream.start()

            if notify and self.runtime._outbox_delivery_enabled:
                outbox_heartbeat = _OutboxHeartbeat(self.runtime, chat_id, active)
                outbox_heartbeat.start()

            stream = TurnStream(self.runtime, chat_id)

            # Start inside the try so the finally's _cleanup_turn always
            # drains the count; a failure before this point leaves nothing.
            self.runtime._events.append(
                chat_id,
                "turn_started",
                {
                    "session_number": session_number,
                    "turn_number": turn_number,
                    "user_message": user_message,
                },
            )
            if _rc_metas:
                # receipt/1: the session is beginning a turn with this mesh
                # message — write past every refusal gate, pre-_call_engine.
                self._receipt_write(_rc_metas, "turn_started", session=chat_id)
            if wake_event is not None:
                self.runtime._typing.on_turn_started(chat_id)
                # Visible wake turns get a stream display; silent wakes stay
                # typing-only. emit_turn_started no-ops without outbox delivery.
                if notify and not wake_event.silent:
                    self.runtime._outbox.emit_turn_started(
                        chat_id,
                        session_number=session_number,
                        turn_number=turn_number,
                        user_message=user_message,
                    )
            turn_lane_class = lane_class
            if (
                self.runtime.context_builder.is_continuation_message(user_message)
                or hard_timeout_before
                or pending_restoration is not None
                or force_new_session
            ):
                turn_lane_class = LANE_CONTINUATION_OR_RESUMED
            outcome = self._call_engine(
                chat_id=chat_id,
                user_message=user_message,
                prompt=prompt,
                use_model=use_model,
                record=record,
                old_record=old_record,
                is_new=is_new,
                force_new_session=force_new_session,
                session_resync=mcp_changed and self.runtime.config.engine.acp_resume_enabled,
                active=active,
                stream=stream,
                memory_flags=memory_flags,
                lane_class=turn_lane_class,
                request_timeout=self.runtime.config.engine.timeout,
                manual_fold_pending=pending_restoration,
                rehydrate_kwargs={
                    "reply_to": reply_to,
                    "reply_to_is_bot": reply_to_is_bot,
                    "reply_to_message_id": reply_to_message_id,
                    "continuation_anchor": continuation_anchor,
                    "wake_event": wake_event,
                    "other_instance_running": other_instance_running,
                },
            )
            if isinstance(outcome, ChatResult):
                if _rc_metas:
                    # Engine path aborted before finalize (ACP error,
                    # transport dead, rehydrate/fold early return).
                    self._receipt_write(_rc_metas, "turn_aborted", session=chat_id)
                chat_result = outcome
            else:

                def _set_continuation(cr: ChatResult, _record: SessionRecord) -> None:
                    cr.continuation = self._has_pending_continuation(chat_id, wake_event)

                chat_result, record = self._finalize_turn(
                    chat_id=chat_id,
                    user_message=user_message,
                    old_record=old_record,
                    outcome=outcome,
                    turn_number=turn_number,
                    session_number=session_number,
                    previous_updated_at=previous_updated_at,
                    continue_word=continue_word,
                    turn_start=turn_start,
                    force_new_session=force_new_session,
                    inheritance_record=control_plane_parent,
                    system_note=resend_system_note,
                    budget_notice=budget_notice,
                    notice=notice,
                    manual_fold_pending=pending_restoration,
                    after_result=_set_continuation,
                )
                if _rc_metas:
                    # consume_turn_number() ran — record.last_stop_reason is THIS
                    # turn's truth: completed vs stopped/cancelled/timeout/error.
                    self._receipt_write(
                        _rc_metas,
                        (
                            "turn_completed"
                            if getattr(record, "last_stop_reason", None) == "completed"
                            else "turn_aborted"
                        ),
                        session=chat_id,
                    )
        except Exception as exc:
            self._emit_turn_error(chat_id, record, user_message, exc)
            raise
        finally:
            if outbox_heartbeat is not None:
                outbox_heartbeat.stop()
            self._cleanup_turn(chat_id, record)
            if notifier_stream is not None:
                notifier_stream.finish(
                    chat_result if chat_result is not None else ChatResult(reply="")
                )

        if chat_result is not None:
            event_session_number = (
                chat_result.session_number
                if chat_result.session_number is not None
                else (record.session_number if record is not None else session_number)
            )
            event_turn_number = (
                chat_result.turn_number
                if chat_result.turn_number is not None
                else (record.turn_number if record is not None else turn_number)
            )
            self.runtime._events.append(
                chat_id,
                "result",
                {
                    "session_number": event_session_number,
                    "turn_number": event_turn_number,
                    "reply": chat_result.reply,
                    "notice": chat_result.notice,
                },
            )
        if notify and chat_result is not None and self.runtime._outbox_delivery_enabled:
            self.runtime._deliver_chat_result(chat_id, chat_result)

        return chat_result
