"""TurnSession: per-chat session lifecycle helpers."""

from __future__ import annotations

import contextlib
import logging
import time
from typing import Any

from diploid_agent.acp_client.errors import AcpModelError
from diploid_agent.acp_client.utils import _normalize_model
from diploid_agent.engine import TurnRequest
from diploid_agent.locking import locked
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
        if chat_id not in self.runtime._active_turns and chat_id not in self.runtime._session_ops:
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
        self.runtime._session_ops.add(chat_id)
        try:
            yield
        finally:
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
        if record and desired_model == current_model and kind == "switch_model" and effort is None:
            return ChatResult(reply=f"Already using model `{desired_model}` for this chat.")

        use_model = desired_model or current_model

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

        pctx = self.runtime.context_builder.build_first(
            chat_id,
            user_message,
            record,
            model=use_model,
            skill_names=start_ctx.skill_names,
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
            mcp_servers=start_ctx.mcp_servers
            or self.runtime._mcp_skills._active_mcp_servers(chat_id),
            skill_names=start_ctx.skill_names
            or set(self.runtime._mcp_skills._active_skill_names(chat_id)),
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
        new_record.enabled_mcp_servers = self.runtime._mcp_skills._active_mcp_server_names(chat_id)
        # Per-chat MCP disables are explicit config (like plugin_overrides)
        # and survive the session boundary — otherwise the default-server
        # union in _active_mcp_server_names would re-add them. Copy the list
        # so later writes can't mutate the archived record.
        if record is not None:
            new_record.disabled_mcp_servers = list(record.disabled_mcp_servers or [])
        new_record.enabled_skills = sorted(self.runtime._mcp_skills._active_skill_names(chat_id))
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
        if applied_effort is not None:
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
        queue = {"op": "new", "model": model, "label": "New session"} if queue_on_busy else None
        if (busy := self._session_op_busy(chat_id, queue=queue)) is not None:
            return busy
        with self._hold_session_op(chat_id):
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

    @locked
    def resume_session(
        self, chat_id: str, session_number: int, *, queue_on_busy: bool = True
    ) -> ChatResult:
        """Resume an archived session as the active one."""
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
            return self._resume_session(chat_id, session_number)

    def _resume_session(self, chat_id: str, session_number: int) -> ChatResult:
        state = self.runtime.chat_state(chat_id)
        source = state.sessions.get(session_number)
        if source is None:
            return ChatResult(reply=f"Session {session_number} not found for this chat.")

        active = self.runtime.active_record(chat_id)
        if active and active.session_number == session_number:
            return ChatResult(reply=f"Session {session_number} is already active.")

        # Archive the current active session before replacing it.
        if active:
            self.runtime._plugins.before_session_archive(
                chat_id,
                SessionArchiveContext(chat_id=chat_id, old_record=active),
            )
            self.runtime.archive_active_session(chat_id, active)

        # Copy the source session into the active directory.
        self.runtime.copy_session_dir(
            self.runtime.archive_dir(chat_id, session_number), self.runtime.chat_dir(chat_id)
        )

        source_mcp_names = (
            source.enabled_mcp_servers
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

        if self.runtime.config.engine.acp_resume_enabled:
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
            # Fall back to the legacy probe/rehydrate path — but a record
            # rejected by the consistency rules (timeout-flagged, no
            # session_id) must not be revived by the probe. The source is
            # judged by its own skill baseline: its skills are the set the
            # session actually ran with.
            can_probe = self._can_resume_record(chat_id, source, expected_skills=source_skill_names)
            if can_probe:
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

                self.runtime._restore_plugin_states(chat_id)
                pctx = self.runtime.context_builder.build_first(
                    chat_id,
                    user_message,
                    active,
                    model=use_model,
                    skill_names=start_ctx.skill_names,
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
                    mcp_servers=start_ctx.mcp_servers
                    or self.runtime.mcp.enabled_servers(chat_id, source_mcp_names),
                    skill_names=start_ctx.skill_names or source_skill_names,
                )
                reply = result.reply
                source.session_id = session_id
                source.updated_at = time.time()
                source.cwd = str(self.runtime.chat_dir(chat_id))
                source.chat_memory_exceeded = memory_flags.get("chat_memory_exceeded", False)
                source.persona_memory_exceeded = memory_flags.get("persona_memory_exceeded", False)
                source.enabled_mcp_servers = source_mcp_names
                source.enabled_skills = sorted(source_skill_names)
                source.model = result.model or use_model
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

            pctx = self.runtime.context_builder.build_follow_up(
                chat_id,
                user_message,
                source,
                skill_names=source_skill_names,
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
                soft_timeout=self.runtime.config.engine.soft_timeout,
                chat_id=chat_id,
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
            source.enabled_mcp_servers = source_mcp_names
            source.enabled_skills = sorted(source_skill_names)
            source.model = use_model
            self.runtime.skills.sync_to_chat(
                chat_id, self.runtime.chat_dir(chat_id), source_skill_names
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
            return self._branch_session(chat_id, session_number)

    def _branch_session(self, chat_id: str, session_number: int) -> ChatResult:
        state = self.runtime.chat_state(chat_id)
        source = state.sessions.get(session_number)
        if source is None:
            return ChatResult(reply=f"Session {session_number} not found for this chat.")

        active = self.runtime.active_record(chat_id)
        if active:
            self.runtime._plugins.before_session_archive(
                chat_id,
                SessionArchiveContext(chat_id=chat_id, old_record=active),
            )
            self.runtime.archive_active_session(chat_id, active)

        # Copy the source session into the active directory.
        self.runtime.copy_session_dir(
            self.runtime.archive_dir(chat_id, session_number), self.runtime.chat_dir(chat_id)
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
                else self.runtime._mcp_skills._active_skill_names(chat_id),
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
            [s["name"] for s in start_ctx.mcp_servers]
            if start_ctx.mcp_servers is not None
            else source.enabled_mcp_servers
            if source.enabled_mcp_servers is not None
            else self.runtime._mcp_skills._default_mcp_names()
        )
        source_skill_names = (
            start_ctx.skill_names
            if start_ctx.skill_names is not None
            else set(source.enabled_skills)
            if source.enabled_skills is not None
            else self.runtime._mcp_skills._active_skill_names(chat_id)
        )

        resumed_id: str | None = None
        if self.runtime.config.engine.acp_resume_enabled and self._can_resume_record(
            chat_id, source, expected_skills=source_skill_names
        ):
            try:
                logger.debug("Attempting ACP session resume for branch of %s", source.session_id)
                resumed_id = self.runtime._call_unlocked(
                    self.runtime.engine.resume_session,
                    source.session_id,
                    cwd=self.runtime.chat_dir(chat_id),
                    model=use_model,
                    mcp_servers=start_ctx.mcp_servers
                    or self.runtime.mcp.enabled_servers(chat_id, source_mcp_names),
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to resume ACP session for branch %s: %s", chat_id, exc)

        if resumed_id:
            # Same replay-discard as the switch path above — rehydrate is the
            # only site that reconciles buffered replay.
            self.runtime._call_unlocked(self.runtime.engine.drain_session_replay, resumed_id)

        if resumed_id:
            pctx = self.runtime.context_builder.build_follow_up(
                chat_id,
                user_message,
                source,
                skill_names=source_skill_names,
                rehydrated=True,
                rehydration_reason=RehydrationReason.RESUMED,
            )
            prompt = pctx.prompt
            notice = pctx.notice
            memory_flags = pctx.memory_flags
            use_model = pctx.model or use_model
            request = TurnRequest(
                prompt=prompt,
                cwd=self.runtime.chat_dir(chat_id),
                model=use_model,
                mcp_servers=None,
                soft_timeout=self.runtime.config.engine.soft_timeout,
                chat_id=chat_id,
            )
            result = self.runtime.call_engine_unlocked(
                self.runtime.engine.prompt,
                request,
                session_id=resumed_id,
            )
            session_id = resumed_id
            reply = result.reply
        else:
            pctx = self.runtime.context_builder.build_first(
                chat_id,
                user_message,
                active,
                model=use_model,
                skill_names=start_ctx.skill_names,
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
                mcp_servers=start_ctx.mcp_servers
                or self.runtime.mcp.enabled_servers(chat_id, source_mcp_names),
                skill_names=start_ctx.skill_names or source_skill_names,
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
        new_record.enabled_mcp_servers = source_mcp_names
        new_record.disabled_mcp_servers = list(source.disabled_mcp_servers or [])
        new_record.enabled_skills = sorted(source_skill_names)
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
