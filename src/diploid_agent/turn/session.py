"""TurnSession: per-chat session lifecycle helpers."""

from __future__ import annotations

import contextlib
import logging
import time
from typing import Any

from diploid_agent.acp_client.errors import AcpModelError
from diploid_agent.acp_client.utils import _normalize_model
from diploid_agent.engine import TurnRequest
from diploid_agent.lanes import LANE_CONTINUATION_OR_RESUMED, LANE_SYSTEM_BACKGROUND
from diploid_agent.locking import locked
from diploid_agent.manual_fold import (
    ManualFoldError,
    cancel_pending_restoration,
    manual_fold_status,
    pending_path,
    read_pending_restoration,
    recover_pending_restoration,
    write_manual_fold,
    write_pending_marker,
)
from diploid_agent.models import ChatResult, SessionRecord, WakeEvent
from diploid_agent.plugins.contexts import (
    RehydrationReason,
    SessionActiveContext,
    SessionArchiveContext,
    SessionClearContext,
    SessionStartContext,
)
from diploid_agent.turn.base import TurnComponent

logger = logging.getLogger(__name__)


class TurnSession(TurnComponent):
    """Session management for a single chat."""

    def _session_op_busy(
        self, chat_id: str, *, queue: dict[str, Any] | None = None
    ) -> ChatResult | None:
        """Refusal while a turn or another session op is in flight for the chat.

        Session ops release the runtime lock for their ACP calls
        (``_call_unlocked``); without this gate a turn or a second op could
        slip into that window and overwrite the session record mid-flight.

        With ``queue`` set, a closed gate parks the request as a
        ``session_op`` wake instead of refusing — the wake retries until the
        chat goes idle and then replays the op (``run_session_op``).
        """
        with self._lock:
            if (
                chat_id not in self.runtime._active_turns
                and chat_id not in self.runtime._session_ops
            ):
                return None
        if queue is not None:
            return self._queue_session_op(chat_id, queue)
        return ChatResult(
            reply="A turn or session operation is in progress for this chat.",
            notice="Wait for it to finish, then retry.",
        )

    def _queue_session_op(self, chat_id: str, op: dict[str, Any]) -> ChatResult:
        """Park a session op behind the active turn as a ``session_op`` wake.

        At most one parked op per chat — a second request is refused rather
        than stacked, because only the latest session boundary would matter
        anyway. The wake shares the ``user_request`` retry cadence
        (``retry_after`` 2s), so it replays within seconds of the chat going
        idle, and it persists across restarts like other queued wakes.
        """
        wake_queue = self.runtime.wake_queue
        if wake_queue is None:
            return ChatResult(
                reply="A turn or session operation is in progress for this chat.",
                notice="Wait for it to finish, then retry.",
            )
        for event in wake_queue.pending(chat_id=chat_id):
            if event.reason == "session_op":
                return ChatResult(
                    reply="A session operation is already queued for this chat.",
                    notice="It will run when the current turn finishes.",
                )
        wake_queue.enqueue(
            WakeEvent(
                id="",
                chat_id=chat_id,
                reason="session_op",
                priority=10,
                scheduled_at=time.time(),
                created_at=time.time(),
                payload={**op, "retry_after": 2.0},
                silent=True,
                ready=True,
            )
        )
        label = op.get("label") or "Session change"
        return ChatResult(
            reply=f"{label} queued — it will run when the current turn finishes.",
            notice="The session operation was parked behind the active turn.",
        )

    @contextlib.contextmanager
    def _hold_session_op(self, chat_id: str):
        """Mark a session-mutating op as in-flight for the chat.

        Keeps the busy gate at ``process``/``continue_turn``/other session ops
        closed across this op's ``_call_unlocked`` windows.
        """
        with self._lock:
            if chat_id in self.runtime._session_ops:
                raise RuntimeError(f"Session operation already in progress for {chat_id}")
            self.runtime._session_ops.add(chat_id)
        try:
            yield
        finally:
            with self._lock:
                self.runtime._session_ops.discard(chat_id)

    def _can_resume_record(
        self,
        chat_id: str,
        record: SessionRecord,
        *,
        expected_skills: set[str] | None = None,
    ) -> bool:
        """Return True if the ACP session for this record can be resumed.

        Model drift is absorbed by the mode/model re-apply resume performs
        (``session/set_config_option``), and MCP drift by the transport
        restart ``resume_session`` triggers when the server list differs.
        Only a skills-set change — skills are discovered at session start —
        or a prior hard timeout still forces ``session/new``.

        ``expected_skills`` overrides the baseline the record is compared
        against (e.g. ``/branch`` compares the source session's skill set,
        not the active record's).
        """
        if not record or not record.session_id:
            return False
        if record.last_stop_reason == "timeout":
            return False
        current_skills = sorted(
            expected_skills
            if expected_skills is not None
            else self.runtime._mcp_skills._active_skill_names(chat_id)
        )
        # None means the field predates tracking — "unknown", not "empty" —
        # so it cannot prove drift; only a known mismatch blocks resume.
        return record.enabled_skills is None or sorted(record.enabled_skills) == current_skills

    def _finalize_session_activation(
        self,
        chat_id: str,
        record: SessionRecord,
        reply: str,
        system_message: str,
        reply_prefix: str,
        notice: str | None = None,
    ) -> ChatResult:
        """Record the turn, append the record, notify plugins, and return the result."""
        record.consume_turn_number()
        record.updated_at = time.time()
        self.runtime._memory_manager(chat_id).record_turn(
            user_message=f"[system: {system_message}]",
            reply=reply,
            model=record.model,
            session_number=record.session_number,
            turn_number=record.turn_number,
            notice=notice,
        )

        transition = self.runtime._prompts._check_chat_memory_transition(chat_id, record)
        if transition:
            notice = transition if notice is None else f"{notice}\n\n{transition}"

        self.runtime.append_record(record)
        self.runtime.prune_and_compact(chat_id)
        self.runtime._plugins.after_session_active(
            chat_id,
            SessionActiveContext(chat_id=chat_id, record=record),
        )
        return ChatResult(
            reply=f"{reply_prefix}\n\n{reply.strip()}",
            notice=notice,
            session_id=record.session_id,
            session_number=record.session_number,
            turn_number=record.turn_number,
        )

    def _pending_fold_refusal(self, chat_id: str) -> ChatResult | None:
        """Refuse session creation or switching while a manual-fold restoration is pending."""
        marker = pending_path(self.runtime.chat_dir(chat_id))
        if marker.exists() or marker.is_symlink():
            return ChatResult(
                reply="Cannot start or change sessions while a manual-fold restoration is pending.",
                notice=(
                    "Use /fold cancel to clear the pending restoration, "
                    "or send a normal turn first."
                ),
            )
        return None

    def _start_fresh_session(
        self,
        chat_id: str,
        *,
        desired_model: str,
        kind: str,
        label: str,
        system_message: str,
        reply_prefix: str,
        old_model: str | None = None,
        clear_active: bool = False,
        plugin_overrides: dict[str, bool] | None = None,
        effort: str | None = None,
    ) -> ChatResult:
        """Archive any active session and start a fresh ACP session for the chat."""
        record = self.runtime.active_record(chat_id)
        current_model = self.runtime._prompts.model(record)
        if (
            record
            and _normalize_model(desired_model) == _normalize_model(current_model)
            and kind == "switch_model"
            and effort is None
        ):
            return ChatResult(reply=f"Already using model `{desired_model}` for this chat.")

        use_model = desired_model or current_model

        user_message = (
            "Continue the conversation as your true self. "
            "Acknowledge that you are ready to continue. "
            "Do not claim to know the name of the model serving you. "
            "Do not sign your reply."
        )
        session_number = self.runtime.next_session_number(chat_id)
        start_ctx = self.runtime._plugins.before_session_start(
            chat_id,
            SessionStartContext(
                chat_id=chat_id,
                kind=kind,
                user_message=user_message,
                model=use_model,
                session_number=session_number,
                old_model=old_model,
                skill_names=set(self.runtime._mcp_skills._active_skill_names(chat_id)),
                mcp_servers=self.runtime._mcp_skills._active_mcp_servers(chat_id),
            ),
        )
        if isinstance(start_ctx, ChatResult):
            return start_ctx
        use_model = start_ctx.model or use_model
        user_message = start_ctx.user_message
        effective_mcp_servers = (
            start_ctx.mcp_servers
            if start_ctx.mcp_servers is not None
            else self.runtime._mcp_skills._active_mcp_servers(chat_id)
        )
        effective_skill_names = (
            set(start_ctx.skill_names)
            if start_ctx.skill_names is not None
            else set(self.runtime._mcp_skills._active_skill_names(chat_id))
        )

        # Destructive archive/clear only runs after before_session_start approves.
        if record:
            self.runtime._plugins.before_session_archive(
                chat_id,
                SessionArchiveContext(chat_id=chat_id, old_record=record),
            )
            self.runtime.archive_active_session(chat_id, record)

        if clear_active:
            self.runtime._plugins.before_session_clear(
                chat_id,
                SessionClearContext(chat_id=chat_id, old_record=record),
            )
            self.runtime.clear_active_session(chat_id)

        pctx = self.runtime.context_builder.build_first(
            chat_id,
            user_message,
            record,
            model=use_model,
            skill_names=effective_skill_names,
            mcp_names=None,
        )
        prompt = pctx.prompt
        notice = pctx.notice
        memory_flags = pctx.memory_flags
        use_model = pctx.model or use_model

        result, session_id = self.runtime._call_unlocked(
            self.runtime._prompts._start_new_session,
            chat_id,
            prompt,
            use_model,
            mcp_servers=effective_mcp_servers,
            skill_names=effective_skill_names,
            lane_class=LANE_SYSTEM_BACKGROUND,
        )
        reply = result.reply
        # The child may have rejected the requested model and kept its own —
        # record what the session actually serves, not what was asked for.
        use_model = result.model or use_model

        applied_effort: str | None = None
        # Failure taxonomy for truth stamping. ``pin_definitely_not_applied``
        # is only provable when the server itself refused the value; anything
        # else — timeout, transport failure, a lost response — is ambiguous:
        # the pin may have been applied before the failure surfaced, so
        # creation-time truth is stale evidence and must not persist.
        pin_definitely_not_applied = False
        pin_outcome_ambiguous = False
        if effort is not None and session_id:
            try:
                applied_effort = self.runtime._call_unlocked(
                    self.runtime.engine.set_session_config_option,
                    session_id,
                    "thought_level",
                    effort,
                    fallback_to_requested=False,
                )
            except AcpModelError as exc:
                pin_definitely_not_applied = True
                logger.warning("Effort pin rejected on fresh session for %s: %s", chat_id, exc)
                reply += (
                    f"\n\n(Could not pin effort `{effort}`: {exc} — "
                    "the session runs its default thought_level.)"
                )
            except Exception as exc:  # noqa: BLE001
                pin_outcome_ambiguous = True
                logger.warning(
                    "Effort pin outcome unknown on fresh session for %s: %s", chat_id, exc
                )
                reply += (
                    f"\n\n(Effort pin `{effort}` may or may not have applied: {exc} — "
                    "check the session config options if it matters.)"
                )
            if applied_effort is not None and applied_effort != effort:
                reply += f"\n\n(Effort clamped to `{applied_effort}` instead of `{effort}`.)"

        new_record = self.runtime._prompts._create_record(
            chat_id,
            session_number,
            session_id,
            use_model,
            reply,
            memory_flags,
            label=label,
        )
        # Server-reported effort truth, strictly observational: an observed
        # explicit --effort pin wins (it happens after creation and overrides
        # the client default). A pin the server definitely refused never
        # applied, so creation-time truth still stands — and likewise when no
        # pin was requested at all. An accepted-but-unobserved pin or an
        # ambiguous failure leaves the value genuinely unknown: creation truth
        # may have been overridden, the requested value is unverified — None,
        # never inference.
        if applied_effort is not None:
            new_record.applied_effort = applied_effort
        elif pin_definitely_not_applied or (effort is None and not pin_outcome_ambiguous):
            new_record.applied_effort = result.applied_effort
        new_record.enabled_mcp_servers = (
            sorted(s["name"] for s in start_ctx.mcp_servers)
            if start_ctx.mcp_servers is not None
            else self.runtime._mcp_skills._active_mcp_server_names(chat_id)
        )
        # Per-chat MCP disables are explicit config (like plugin_overrides)
        # and survive the session boundary — otherwise the default-server
        # union in _active_mcp_server_names would re-add them. Copy the list
        # so later writes can't mutate the archived record.
        if record is not None:
            new_record.disabled_mcp_servers = list(record.disabled_mcp_servers or [])
            new_record.disabled_skills = list(record.disabled_skills or [])
        new_record.enabled_skills = sorted(effective_skill_names)
        # The synthetic activation prompt is the first sample of this ACP
        # session's context; stash it so _chars_per_token can calibrate from a
        # prompt that session history has not yet diluted. Not routed through
        # _record_turn_metrics — the synthetic turn does not count as usage.
        if result.usage:
            new_record.first_turn_metrics = {
                "input_tokens": result.usage.get("inputTokens")
                or result.usage.get("input_tokens", 0),
                "prompt_chars": len(prompt),
            }
        context_usage = self.runtime._latest_server_context_usage(session_id)
        if context_usage is not None:
            new_record.server_context_usage = dict(context_usage)
        if plugin_overrides is not None:
            new_record.plugin_overrides = dict(plugin_overrides)
        elif record is not None and record.plugin_overrides is not None:
            new_record.plugin_overrides = dict(record.plugin_overrides)

        self.runtime.chat_state(chat_id).sessions[new_record.session_number] = new_record
        return self._finalize_session_activation(
            chat_id,
            new_record,
            reply,
            system_message,
            reply_prefix,
            notice=notice,
        )

    @locked
    def switch_model(
        self,
        chat_id: str,
        model: str,
        *,
        in_place: bool = False,
        effort: str | None = None,
        queue_on_busy: bool = True,
    ) -> ChatResult:
        """Switch the model for a chat.

        By default this archives the active session and starts a fresh ACP
        session on the new model (see docs/model-switching.md). With
        ``in_place=True`` and a live session on record, the model is instead
        changed on the existing ACP session via ``session/set_config_option``
        — the session id and context survive, but no persona/memory
        re-injection runs. ``effort`` additionally pins the session's
        ``thought_level`` config axis (e.g. ``max``) on the resulting session,
        in place or after a fresh start.
        """
        if self.runtime._restart_draining.is_set():
            return ChatResult(
                reply="The service is draining for a restart; please retry in a moment.",
                notice="Restart in progress; the model was not switched.",
            )
        queue = (
            {
                "op": "switch_model",
                "model": model,
                "in_place": in_place,
                "effort": effort,
                "label": f"Switch to model `{model}`",
            }
            if queue_on_busy
            else None
        )
        if (busy := self._session_op_busy(chat_id, queue=queue)) is not None:
            return busy
        with self._hold_session_op(chat_id):
            if (refusal := self._pending_fold_refusal(chat_id)) is not None:
                return refusal
            record = self.runtime.active_record(chat_id)
            current_model = self.runtime._prompts.model(record)
            if in_place and record is not None and record.session_id:
                return self._switch_model_in_place(
                    chat_id, record, model, current_model, effort=effort
                )
            effort_txt = f" at effort `{effort}`" if effort else ""
            return self._start_fresh_session(
                chat_id,
                desired_model=model,
                kind="switch_model",
                label=f"switched to {model}",
                system_message=f"switched to model {model}{effort_txt}",
                reply_prefix=f"Now running on model `{model}`{effort_txt}.",
                old_model=current_model,
                effort=effort,
            )

    def _switch_model_in_place(
        self,
        chat_id: str,
        record: SessionRecord,
        model: str,
        current_model: str,
        *,
        effort: str | None = None,
    ) -> ChatResult:
        """Apply a model change to the live ACP session, no session boundary.

        The caller holds the chat's ``_session_ops`` marker, so no turn or
        other session op can interleave with the ACP call or the record write.
        """
        desired = _normalize_model(model)
        if desired == _normalize_model(current_model) and effort is None:
            return ChatResult(reply=f"Already using model `{desired}` for this chat.")
        try:
            applied = self.runtime._call_unlocked(
                self.runtime.engine.set_session_model, record.session_id, desired
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("In-place model switch failed for %s: %s", chat_id, exc)
            return ChatResult(
                reply=f"Could not switch to `{desired}` in place: {exc}",
                notice=(
                    "The live session's model state may be inconsistent; "
                    "retry the switch or use a fresh-session model switch."
                ),
            )
        applied_effort: str | None = None
        if effort is not None:
            try:
                applied_effort = self.runtime._call_unlocked(
                    self.runtime.engine.set_session_config_option,
                    record.session_id,
                    "thought_level",
                    effort,
                    fallback_to_requested=False,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("In-place effort pin failed for %s: %s", chat_id, exc)
                if self.runtime.active_record(chat_id) is record:
                    record.model = applied or desired
                    record.updated_at = time.time()
                    self.runtime.append_record(record)
                return ChatResult(
                    reply=(
                        f"Model switched to `{applied or desired}`, but could not "
                        f"pin effort `{effort}`: {exc}"
                    ),
                    notice=(
                        "The live session's thought_level may be unset; "
                        "retry with --effort or check the session config options."
                    ),
                )
        if self.runtime.active_record(chat_id) is not record:
            return ChatResult(
                reply=f"Applied `{applied or desired}`, but the active session changed mid-switch.",
                notice="Retry the model switch to update the current session.",
            )
        record.model = applied or desired
        if effort is not None:
            record.applied_effort = applied_effort
        record.updated_at = time.time()
        self.runtime.append_record(record)
        # Display uses best-known (requested when unobserved — the pin did not
        # error, so acceptance is a reasonable claim in user-facing text); the
        # durable record above stays strictly observational.
        display_effort = applied_effort or effort
        effort_txt = f", effort `{display_effort}`" if display_effort else ""
        self.runtime.record_system_note(
            chat_id, f"[model switched to {record.model} in place{effort_txt}]"
        )
        if self.runtime.lifecycle_log is not None:
            self.runtime.lifecycle_log.write(
                "model.switch_in_place",
                chat_id=chat_id,
                session_id=record.session_id,
                model=record.model,
                detail={"thought_level": applied_effort} if applied_effort else None,
            )
        return ChatResult(
            reply=f"Now running on model `{record.model}`{effort_txt} (same session).",
            session_id=record.session_id,
            session_number=record.session_number,
            turn_number=record.turn_number,
        )

    @locked
    def new_session(
        self, chat_id: str, model: str | None = None, *, queue_on_busy: bool = True
    ) -> ChatResult:
        """Start a fresh ACP session for a chat, clearing the active context."""
        if self.runtime._restart_draining.is_set():
            return ChatResult(
                reply="The service is draining for a restart; please retry in a moment.",
                notice="Restart in progress; a new session was not started.",
            )
        queue = {"op": "new", "model": model, "label": "New session"} if queue_on_busy else None
        if (busy := self._session_op_busy(chat_id, queue=queue)) is not None:
            return busy
        with self._hold_session_op(chat_id):
            if (refusal := self._pending_fold_refusal(chat_id)) is not None:
                return refusal
            record = self.runtime.active_record(chat_id)
            plugin_overrides = record.plugin_overrides if record else None
            return self._start_fresh_session(
                chat_id,
                desired_model=model or self.runtime._prompts.model(record),
                kind="new",
                label="new session",
                system_message="new session started",
                reply_prefix="New session started.",
                clear_active=True,
                plugin_overrides=plugin_overrides,
            )

    @staticmethod
    def _format_manual_fold_status(status: dict[str, Any]) -> str:
        lines = ["Manual fold status:"]
        pending = status.get("pending")
        if pending:
            state = pending.get("lifecycle_state", "pending")
            lines.append(
                "- pending restoration: "
                f"{pending['fold_id']} created {pending['created_at']} "
                f"state={state} rearm_count={pending.get('rearm_count', 0)} "
                f"(sha256 {pending['restoration_sha256']})"
            )
            if pending.get("failure"):
                lines.append(f"  failure: {pending['failure']}")
            if state == "uncertain":
                lines.append(
                    "  next safe action: inspect the fold artifact/session state, then use "
                    "/fold recover to re-arm validated delivery; /fold cancel refuses uncertain state"
                )
        else:
            lines.append("- pending restoration: none")
        last = status.get("last_fold")
        if last:
            degradation = last["degradation"]
            lines.append(
                "- last fold: "
                f"{last['fold_id']} from session {last['session_number']} "
                f"created {last['created_at']}; degradation={degradation['state']} "
                f"overflow={degradation['overflow']}; next_safe_action={last['next_safe_action']}"
            )
            lines.append(f"  artifact: {last['manifest_path']}")
        else:
            lines.append("- last fold: none")
        delivery = status.get("delivery")
        if delivery:
            lines.append(
                "- delivery: "
                f"{delivery['state']} at {delivery['created_at']} "
                f"rearm_count={delivery.get('rearm_count', 0)}"
            )
            if delivery.get("failure"):
                lines.append(f"  delivery failure: {delivery['failure']}")
        for error in status.get("errors") or []:
            lines.append(f"- error: {error}")
        return "\n".join(lines)

    @locked
    def manual_fold(self, chat_id: str, action: str = "fold") -> ChatResult:
        """Operator-invoked harness-managed session fold.

        ``fold`` builds a deterministic restoration artifact, archives the
        current session, and stages the bundle for exactly one injection into
        the next user-started session. It never invokes substrate ``/compact``.
        ``status`` is read-only; ``cancel`` removes only the pending injection
        marker and deliberately does not reopen or undo an archived fold.
        """
        action = (action or "fold").strip().lower()
        chat_dir = self.runtime.chat_dir(chat_id)

        if action == "status":
            return ChatResult(reply=self._format_manual_fold_status(manual_fold_status(chat_dir)))
        if action == "cancel":
            if (busy := self._session_op_busy(chat_id, queue=None)) is not None:
                return busy
            with self._hold_session_op(chat_id):
                try:
                    pending = read_pending_restoration(chat_dir)
                    if pending is not None and pending.lifecycle_state == "uncertain":
                        return ChatResult(
                            reply="Refusing to cancel an uncertain manual-fold restoration.",
                            notice=(
                                "Dispatch already began, so cancellation cannot truthfully erase the uncertainty. "
                                "Inspect /fold status and use /fold recover to re-arm validated delivery."
                            ),
                        )
                    existed = cancel_pending_restoration(chat_dir)
                except ManualFoldError as exc:
                    return ChatResult(
                        reply="Could not cancel the pending manual fold.", notice=str(exc)
                    )
            if existed:
                return ChatResult(
                    reply="Pending manual-fold restoration cleared.",
                    notice="An already-folded session remains archived; cancellation does not undo the fold.",
                )
            return ChatResult(reply="No pending manual-fold restoration to cancel.")
        if action == "recover":
            if self.runtime._restart_draining.is_set():
                return ChatResult(
                    reply="Manual-fold recovery refused because the service is draining for restart.",
                    notice="No recovery state was mutated. Retry after the restart settles.",
                )
            if (busy := self._session_op_busy(chat_id, queue=None)) is not None:
                return busy
            with self._hold_session_op(chat_id):
                if self.runtime.active_record(chat_id) is not None:
                    return ChatResult(
                        reply="Manual-fold recovery refused while a live session record exists.",
                        notice=(
                            "Resolve or archive the live session first; recovery does not undo the original fold "
                            "or resurrect the archived session."
                        ),
                    )
                try:
                    recovered = recover_pending_restoration(chat_dir)
                except ManualFoldError as exc:
                    return ChatResult(reply="Manual-fold recovery failed closed.", notice=str(exc))
                return ChatResult(
                    reply=f"Manual-fold restoration re-armed for fold {recovered.fold_id}.",
                    notice=(
                        "The next ordinary prompt will attempt exactly one validated delivery. "
                        "Recovery does not undo the original fold or resurrect the archived session."
                    ),
                )
        if action != "fold":
            return ChatResult(
                reply="Unknown /fold action.",
                notice="Use /fold, /fold status, /fold cancel, or /fold recover.",
            )

        if self.runtime._restart_draining.is_set():
            return ChatResult(
                reply="Manual fold refused because the service is draining for restart.",
                notice="No fold state was mutated. Retry after the restart settles.",
            )
        if (busy := self._session_op_busy(chat_id, queue=None)) is not None:
            busy.notice = (busy.notice or "") + " Manual fold is refused rather than queued."
            return busy

        with self._hold_session_op(chat_id):
            record = self.runtime.active_record(chat_id)
            if record is None or not record.session_id:
                return ChatResult(
                    reply="Manual fold refused: no active ACP session record is available.",
                    notice="No fold state was mutated.",
                )
            try:
                if read_pending_restoration(chat_dir) is not None:
                    return ChatResult(
                        reply="A manual-fold restoration is already pending.",
                        notice="Send the next ordinary prompt to consume it, or use /fold cancel.",
                    )
                mgr = self.runtime._memory_manager(chat_id)
                estimator = self.runtime.context_builder._token_estimator
                window_resolution = estimator.context_window_resolution(record)
                artifact = write_manual_fold(
                    chat_id=chat_id,
                    chat_dir=chat_dir,
                    record=record,
                    self_state_path=chat_dir / "chat_self_state.md",
                    chat_memory_path=mgr.chat_memory_path or chat_dir / "chat_MEMORY.md",
                    promoted_memory_path=mgr.promoted_memory_path,
                    open_items_path=chat_dir / "chat_open_items.jsonl",
                    persona_memory_path=mgr.persona_memory_path,
                    config=self.runtime.config.harness.manual_fold,
                    context_window=window_resolution.tokens,
                    chars_per_token=estimator.chars_per_token(record.model, record),
                    window_source=window_resolution.source,
                )
            except ManualFoldError as exc:
                return ChatResult(reply="Manual fold failed closed.", notice=str(exc))

            # Archive, clear, and persist manual_folded BEFORE writing pending.json
            # so a crash can never leave both pending.json and a live active record.
            try:
                self.runtime._plugins.before_session_archive(
                    chat_id,
                    SessionArchiveContext(chat_id=chat_id, old_record=record),
                )
                self.runtime.archive_active_session(chat_id, record)
                self.runtime._plugins.before_session_clear(
                    chat_id,
                    SessionClearContext(chat_id=chat_id, old_record=record),
                )
                self.runtime.clear_active_session(chat_id)
                prior_manual_folded = record.manual_folded
                prior_updated_at = record.updated_at
                record.manual_folded = True
                record.updated_at = time.time()
                try:
                    self.runtime.append_record(record)
                except Exception:
                    record.manual_folded = prior_manual_folded
                    record.updated_at = prior_updated_at
                    raise
            except Exception as exc:  # noqa: BLE001 — pending.json was never armed
                return ChatResult(
                    reply="Manual fold failed while archiving the active session.",
                    notice=f"Pending restoration was not armed: {exc}",
                )

            try:
                write_pending_marker(chat_dir, artifact)
            except Exception as exc:  # noqa: BLE001 — session is already archived/folded
                return ChatResult(
                    reply="Session was folded and archived, but pending restoration could not be armed.",
                    notice=(
                        f"Artifact written at {artifact.manifest_path}, "
                        f"but pending.json failed: {exc}"
                    ),
                    session_id=record.session_id,
                    session_number=record.session_number,
                    turn_number=record.turn_number,
                )

            if self.runtime.lifecycle_log is not None:
                self.runtime.lifecycle_log.write(
                    "manual_fold",
                    chat_id=chat_id,
                    session_id=record.session_id,
                    model=record.model,
                    detail={
                        "fold_id": artifact.fold_id,
                        "session_number": record.session_number,
                        "manifest_sha256": artifact.manifest_sha256,
                        "restoration_sha256": artifact.restoration_sha256,
                        "degradation": artifact.manifest["degradation"],
                        "next_safe_action": artifact.manifest["next_safe_action"],
                        "substrate_compact_invoked": False,
                    },
                )

            degradation = artifact.manifest["degradation"]
            return ChatResult(
                reply=(
                    f"Manual fold complete for session {record.session_number}.\n"
                    f"Fold: {artifact.fold_id}\n"
                    f"Artifact: {artifact.manifest_path}\n"
                    f"restoration sha256: {artifact.restoration_sha256}\n"
                    "Send any ordinary prompt next; the bundle will be injected exactly once."
                ),
                notice=(
                    f"degradation={degradation['state']}; "
                    f"next_safe_action={artifact.manifest['next_safe_action']}. "
                    "Substrate /compact was not invoked. /fold status shows state; "
                    "/fold cancel clears only the pending injection."
                ),
                session_id=record.session_id,
                session_number=record.session_number,
                turn_number=record.turn_number,
            )

    @locked
    def resume_session(
        self, chat_id: str, session_number: int, *, queue_on_busy: bool = True
    ) -> ChatResult:
        """Resume an archived session as the active one."""
        if self.runtime._restart_draining.is_set():
            return ChatResult(
                reply="The service is draining for a restart; please retry in a moment.",
                notice="Restart in progress; session was not resumed.",
            )
        queue = (
            {
                "op": "resume",
                "session_number": session_number,
                "label": f"Resume of session {session_number}",
            }
            if queue_on_busy
            else None
        )
        if (busy := self._session_op_busy(chat_id, queue=queue)) is not None:
            return busy
        with self._hold_session_op(chat_id):
            if (refusal := self._pending_fold_refusal(chat_id)) is not None:
                return refusal
            return self._resume_session(chat_id, session_number)

    def _resume_session(self, chat_id: str, session_number: int) -> ChatResult:
        state = self.runtime.chat_state(chat_id)
        source = state.sessions.get(session_number)
        if source is None:
            return ChatResult(reply=f"Session {session_number} not found for this chat.")

        active = self.runtime.active_record(chat_id)
        if active and active.session_number == session_number:
            return ChatResult(reply=f"Session {session_number} is already active.")

        archive_path = self.runtime.archive_dir(chat_id, session_number)
        if not archive_path.exists():
            return ChatResult(
                reply=f"Archive directory for session {session_number} is missing; cannot resume.",
                notice="The active session was left unchanged.",
            )

        # Archive the current active session before replacing it.
        if active:
            self.runtime._plugins.before_session_archive(
                chat_id,
                SessionArchiveContext(chat_id=chat_id, old_record=active),
            )
            self.runtime.archive_active_session(chat_id, active)

        # Copy the source session into the active directory.
        self.runtime.copy_session_dir(archive_path, self.runtime.chat_dir(chat_id))

        source_mcp_names = (
            list(source.enabled_mcp_servers)
            if source.enabled_mcp_servers is not None
            else self.runtime._mcp_skills._default_mcp_names()
        )
        source_skill_names = (
            set(source.enabled_skills)
            if source.enabled_skills is not None
            else self.runtime._mcp_skills._active_skill_names(chat_id)
        )

        resumed_id: str | None = None
        reply = ""
        memory_flags: dict[str, bool] = {}
        use_model = source.model

        # A record rejected by consistency rules (e.g. timeout-flagged or no
        # session_id) must not be resumed or revived by session_alive.
        can_resume = self._can_resume_record(chat_id, source, expected_skills=source_skill_names)
        if self.runtime.config.engine.acp_resume_enabled and can_resume:
            self.runtime._restore_plugin_states(chat_id)
            try:
                logger.debug("Attempting ACP session resume for %s", source.session_id)
                resumed_id = self.runtime._call_unlocked(
                    self.runtime.engine.resume_session,
                    source.session_id,
                    cwd=self.runtime.chat_dir(chat_id),
                    model=source.model,
                    mcp_servers=self.runtime.mcp.enabled_servers(chat_id, source_mcp_names),
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to resume ACP session %s: %s", source.session_id, exc)

        if resumed_id:
            # session/load replays history into _session_replay; rehydrate's
            # reconcile is the adopting consumer. Discard here so this
            # session's replay can't contaminate a later drain.
            self.runtime._call_unlocked(self.runtime.engine.drain_session_replay, resumed_id)

        if not resumed_id:
            if can_resume:
                try:
                    alive = self.runtime._call_unlocked(
                        self.runtime.engine.session_alive, source.session_id
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Failed to probe ACP session %s: %s", source.session_id, exc)
                    alive = False
            else:
                alive = False

            if alive:
                source.updated_at = time.time()
                source.cwd = str(self.runtime.chat_dir(chat_id))
                source.enabled_mcp_servers = source_mcp_names
                source.enabled_skills = sorted(source_skill_names)
                source.last_stop_reason = "completed"
                self.runtime.skills.sync_to_chat(
                    chat_id, self.runtime.chat_dir(chat_id), source_skill_names
                )
                self.runtime.chat_state(chat_id).sessions[source.session_number] = source
                reply = "Resumed existing session."
            else:
                user_message = "Continue the conversation as your true self."
                start_ctx = self.runtime._plugins.before_session_start(
                    chat_id,
                    SessionStartContext(
                        chat_id=chat_id,
                        kind="resume",
                        user_message=user_message,
                        model=source.model,
                        session_number=source.session_number,
                        skill_names=source_skill_names,
                        mcp_servers=self.runtime.mcp.enabled_servers(chat_id, source_mcp_names),
                    ),
                )
                if isinstance(start_ctx, ChatResult):
                    return start_ctx
                use_model = start_ctx.model or source.model
                user_message = start_ctx.user_message
                effective_mcp_servers = (
                    start_ctx.mcp_servers
                    if start_ctx.mcp_servers is not None
                    else self.runtime.mcp.enabled_servers(chat_id, source_mcp_names)
                )
                effective_skill_names = (
                    set(start_ctx.skill_names)
                    if start_ctx.skill_names is not None
                    else source_skill_names
                )

                self.runtime._restore_plugin_states(chat_id)
                pctx = self.runtime.context_builder.build_first(
                    chat_id,
                    user_message,
                    source,
                    model=use_model,
                    skill_names=effective_skill_names,
                    mcp_names=None,
                    rehydrated=True,
                    rehydration_reason=RehydrationReason.STALE,
                )
                prompt = pctx.prompt
                memory_flags = pctx.memory_flags
                use_model = pctx.model or use_model

                source.reserve_turn_number()
                self.runtime.append_record(source)

                result, session_id = self.runtime._call_unlocked(
                    self.runtime._prompts._start_new_session,
                    chat_id,
                    prompt,
                    use_model,
                    mcp_servers=effective_mcp_servers,
                    skill_names=effective_skill_names,
                    lane_class=LANE_CONTINUATION_OR_RESUMED,
                )
                reply = result.reply
                source.session_id = session_id
                source.updated_at = time.time()
                source.cwd = str(self.runtime.chat_dir(chat_id))
                source.chat_memory_exceeded = memory_flags.get("chat_memory_exceeded", False)
                source.persona_memory_exceeded = memory_flags.get("persona_memory_exceeded", False)
                source.enabled_mcp_servers = (
                    sorted(s["name"] for s in start_ctx.mcp_servers)
                    if start_ctx.mcp_servers is not None
                    else source_mcp_names
                )
                source.enabled_skills = sorted(effective_skill_names)
                source.model = result.model or use_model
                source.applied_effort = result.applied_effort
                source.last_stop_reason = result.stop_reason or "completed"
        else:
            # ACP resume succeeded; send a follow-up on the resumed session.
            user_message = "Continue the conversation as your true self."
            start_ctx = self.runtime._plugins.before_session_start(
                chat_id,
                SessionStartContext(
                    chat_id=chat_id,
                    kind="resume",
                    user_message=user_message,
                    model=source.model,
                    session_number=source.session_number,
                    skill_names=source_skill_names,
                    mcp_servers=self.runtime.mcp.enabled_servers(chat_id, source_mcp_names),
                ),
            )
            if isinstance(start_ctx, ChatResult):
                return start_ctx
            use_model = start_ctx.model or source.model
            user_message = start_ctx.user_message
            effective_skill_names = (
                set(start_ctx.skill_names)
                if start_ctx.skill_names is not None
                else source_skill_names
            )

            pctx = self.runtime.context_builder.build_follow_up(
                chat_id,
                user_message,
                source,
                skill_names=effective_skill_names,
                rehydrated=True,
                rehydration_reason=RehydrationReason.RESUMED,
            )
            prompt = pctx.prompt
            memory_flags = pctx.memory_flags
            use_model = pctx.model or use_model

            source.reserve_turn_number()
            self.runtime.append_record(source)

            request = TurnRequest(
                prompt=prompt,
                cwd=self.runtime.chat_dir(chat_id),
                model=use_model,
                mcp_servers=None,
                timeout=self.runtime.config.engine.timeout,
                soft_timeout=self.runtime.config.engine.soft_timeout,
                chat_id=chat_id,
                lane_class=LANE_CONTINUATION_OR_RESUMED,
            )
            result = self.runtime.call_engine_unlocked(
                self.runtime.engine.prompt,
                request,
                session_id=resumed_id,
            )
            reply = result.reply
            source.session_id = resumed_id
            source.updated_at = time.time()
            source.cwd = str(self.runtime.chat_dir(chat_id))
            source.chat_memory_exceeded = memory_flags.get("chat_memory_exceeded", False)
            source.persona_memory_exceeded = memory_flags.get("persona_memory_exceeded", False)
            source.enabled_mcp_servers = (
                sorted(s["name"] for s in start_ctx.mcp_servers)
                if start_ctx.mcp_servers is not None
                else source_mcp_names
            )
            source.enabled_skills = sorted(effective_skill_names)
            source.model = result.model or use_model
            source.applied_effort = result.applied_effort
            source.last_stop_reason = result.stop_reason or "completed"
            self.runtime.skills.sync_to_chat(
                chat_id, self.runtime.chat_dir(chat_id), effective_skill_names
            )

        return self._finalize_session_activation(
            chat_id,
            source,
            reply,
            "resumed session",
            f"Resumed session {session_number}.",
        )

    @locked
    def branch_session(
        self, chat_id: str, session_number: int, *, queue_on_busy: bool = True
    ) -> ChatResult:
        """Branch from an archived session, creating a new active session."""
        if self.runtime._restart_draining.is_set():
            return ChatResult(
                reply="The service is draining for a restart; please retry in a moment.",
                notice="Restart in progress; session was not branched.",
            )
        queue = (
            {
                "op": "branch",
                "session_number": session_number,
                "label": f"Branch of session {session_number}",
            }
            if queue_on_busy
            else None
        )
        if (busy := self._session_op_busy(chat_id, queue=queue)) is not None:
            return busy
        with self._hold_session_op(chat_id):
            if (refusal := self._pending_fold_refusal(chat_id)) is not None:
                return refusal
            return self._branch_session(chat_id, session_number)

    def _branch_session(self, chat_id: str, session_number: int) -> ChatResult:
        state = self.runtime.chat_state(chat_id)
        source = state.sessions.get(session_number)
        if source is None:
            return ChatResult(reply=f"Session {session_number} not found for this chat.")

        archive_path = self.runtime.archive_dir(chat_id, session_number)
        if not archive_path.exists():
            return ChatResult(
                reply=f"Archive directory for session {session_number} is missing; cannot branch.",
                notice="The active session was left unchanged.",
            )

        user_message = "Continue the conversation as your true self."
        new_number = self.runtime.next_session_number(chat_id)
        start_ctx = self.runtime._plugins.before_session_start(
            chat_id,
            SessionStartContext(
                chat_id=chat_id,
                kind="branch",
                user_message=user_message,
                model=source.model,
                session_number=new_number,
                skill_names=set(source.enabled_skills)
                if source.enabled_skills is not None
                else set(self.runtime._mcp_skills._active_skill_names(chat_id)),
                mcp_servers=self.runtime.mcp.enabled_servers(
                    chat_id,
                    source.enabled_mcp_servers
                    if source.enabled_mcp_servers is not None
                    else self.runtime._mcp_skills._default_mcp_names(),
                ),
            ),
        )
        if isinstance(start_ctx, ChatResult):
            return start_ctx
        use_model = start_ctx.model or source.model
        user_message = start_ctx.user_message

        source_mcp_names = (
            sorted(s["name"] for s in start_ctx.mcp_servers)
            if start_ctx.mcp_servers is not None
            else list(source.enabled_mcp_servers)
            if source.enabled_mcp_servers is not None
            else self.runtime._mcp_skills._default_mcp_names()
        )
        source_skill_names = (
            set(start_ctx.skill_names)
            if start_ctx.skill_names is not None
            else set(source.enabled_skills)
            if source.enabled_skills is not None
            else set(self.runtime._mcp_skills._active_skill_names(chat_id))
        )
        effective_mcp_servers = (
            start_ctx.mcp_servers
            if start_ctx.mcp_servers is not None
            else self.runtime.mcp.enabled_servers(chat_id, source_mcp_names)
        )

        active = self.runtime.active_record(chat_id)
        if active:
            self.runtime._plugins.before_session_archive(
                chat_id,
                SessionArchiveContext(chat_id=chat_id, old_record=active),
            )
            self.runtime.archive_active_session(chat_id, active)

        # Copy the source session into the active directory.
        self.runtime.copy_session_dir(archive_path, self.runtime.chat_dir(chat_id))

        # Never resume source.session_id in place on the server: doing so mutates
        # the parent session's ACP history and breaks branch isolation. Always
        # start a fresh ACP session seeded with the branched source context.
        pctx = self.runtime.context_builder.build_first(
            chat_id,
            user_message,
            source,
            model=use_model,
            skill_names=source_skill_names,
            mcp_names=None,
            rehydrated=True,
            rehydration_reason=RehydrationReason.STALE,
        )
        prompt = pctx.prompt
        notice = pctx.notice
        memory_flags = pctx.memory_flags
        use_model = pctx.model or use_model
        result, session_id = self.runtime._call_unlocked(
            self.runtime._prompts._start_new_session,
            chat_id,
            prompt,
            use_model,
            mcp_servers=effective_mcp_servers,
            skill_names=source_skill_names,
            lane_class=LANE_CONTINUATION_OR_RESUMED,
        )
        reply = result.reply
        use_model = result.model or use_model

        new_record = self.runtime._prompts._create_record(
            chat_id,
            new_number,
            session_id,
            use_model,
            reply,
            memory_flags,
            parent=session_number,
            label=f"branch of {session_number}",
        )
        new_record.applied_effort = result.applied_effort
        new_record.enabled_mcp_servers = list(source_mcp_names)
        new_record.disabled_mcp_servers = list(source.disabled_mcp_servers or [])
        new_record.enabled_skills = sorted(source_skill_names)
        new_record.disabled_skills = list(source.disabled_skills or [])
        new_record.plugin_overrides = dict(source.plugin_overrides or {})
        self.runtime.chat_state(chat_id).sessions[new_record.session_number] = new_record
        return self._finalize_session_activation(
            chat_id,
            new_record,
            reply,
            "branched session",
            f"Branched from session {session_number}.",
            notice=notice,
        )
