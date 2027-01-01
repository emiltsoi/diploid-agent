"""RuntimeIngress: public turn-entry surface and transport ingress routing."""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import TYPE_CHECKING, Any

from diploid_agent.dispatch import DispatchStatus
from diploid_agent.lanes import (
    LANE_FOREGROUND_CHAT,
    LaneClass,
    lane_for_wake,
    normalize_lane_class,
)
from diploid_agent.locking import locked
from diploid_agent.models import ChatResult, WakeEvent

if TYPE_CHECKING:
    import threading

    from diploid_agent.config import Config
    from diploid_agent.dispatch import DispatchStore
    from diploid_agent.runtime.instance import InstanceManager
    from diploid_agent.runtime.planning import RuntimePlanning
    from diploid_agent.runtime.wake_queue import WakeQueue
    from diploid_agent.transport.ingress import IngressHandler
    from diploid_agent.turn.controller import TurnController


logger = logging.getLogger(__name__)


def _mesh_digest_message(payload: dict[str, Any]) -> str:
    """Render a folded mesh digest turn: one header + every parked display."""
    items = payload.get("messages") or []
    sender = payload.get("sender", "unknown")
    n = len(items)
    header = (
        f"[mesh digest: {n} informational message{'s' if n != 1 else ''} from {sender}]"
        "\nInformational only — handle the contents locally; reply via mesh only"
        " if something genuinely requires a response."
    )
    body = "\n\n".join(str(item.get("display", "")) for item in items if isinstance(item, dict))
    return header + "\n\n" + body if body else header


class RuntimeIngress:
    """Owns the public turn-entry methods every transport calls.

    ``process``/``wake``/``continue_turn``/``dispatch`` acquire the per-chat
    instance lock and drive ``TurnController``; ``handle_ingress`` routes
    inbound HTTP to the registered protocol handler. ``AgentRuntime`` keeps
    thin delegates for the ``RuntimeAPI`` surface.
    """

    def __init__(
        self,
        *,
        config: Config,
        lock: threading.RLock,
        instance_manager: InstanceManager,
        wake_queue: WakeQueue,
        dispatch_store: DispatchStore,
        turn_controller: TurnController,
        planning: RuntimePlanning,
        ingress_handlers: dict[str, IngressHandler],
    ) -> None:
        self._config = config
        self._lock = lock
        self._instance_manager = instance_manager
        self._wake_queue = wake_queue
        self._dispatch_store = dispatch_store
        self._turn_controller = turn_controller
        self._planning = planning
        self._ingress_handlers = ingress_handlers

    def register_ingress_handler(self, protocol: str, handler: IngressHandler) -> None:
        """Register a protocol-specific inbound HTTP handler."""
        self._ingress_handlers[protocol] = handler

    async def handle_ingress(self, protocol: str, request: Any) -> Any:
        """Dispatch an inbound HTTP request to the registered handler."""
        from fastapi import HTTPException, Request, status

        if not isinstance(request, Request):
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Invalid ingress request object",
            )
        handler = self._ingress_handlers.get(protocol)
        if handler is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Unknown ingress protocol: {protocol}",
            )
        return await handler.handle(request)

    def process(
        self,
        chat_id: str,
        user_message: str,
        *,
        model: str | None = None,
        reply_to: str | None = None,
        reply_to_is_bot: bool | None = None,
        reply_to_message_id: int | None = None,
        notify: bool = True,
        lane_class: LaneClass = "unknown",
    ) -> ChatResult:
        lane_class = normalize_lane_class(lane_class)
        operator_chat_id = self._config.harness.operator_permissions.operator_chat_id
        if lane_class == LANE_FOREGROUND_CHAT and (
            operator_chat_id == 0 or chat_id != str(operator_chat_id)
        ):
            lane_class = "unknown"
        if not self._instance_manager.acquire(chat_id):
            # The chat is busy with another turn. Rather than dropping the user
            # message, queue it as a high-priority wake so it runs when the
            # current turn releases the lock.
            payload = {
                "user_message": user_message,
                "model": model,
                "reply_to": reply_to,
                "reply_to_is_bot": reply_to_is_bot,
                "reply_to_message_id": reply_to_message_id,
                "notify": True,
                "retry_after": 2.0,
            }
            if lane_class == LANE_FOREGROUND_CHAT:
                payload["lane_class"] = LANE_FOREGROUND_CHAT
                payload["chat_id"] = chat_id
            self._wake_queue.enqueue(
                WakeEvent(
                    id="",
                    chat_id=chat_id,
                    reason="user_request",
                    priority=10,
                    scheduled_at=time.time(),
                    payload=payload,
                    silent=False,
                    created_at=time.time(),
                    ready=True,
                )
            )
            return ChatResult(
                reply="I'll get back to you in a moment.",
                notice="This chat is busy; your message was queued.",
            )
        try:
            result = self._turn_controller.process(
                chat_id,
                user_message,
                model=model,
                reply_to=reply_to,
                reply_to_is_bot=reply_to_is_bot,
                reply_to_message_id=reply_to_message_id,
                notify=notify,
                other_instance_running=False,
                lane_class=lane_class,
            )
            if result is not None and reply_to_message_id is not None:
                result.reply_to_message_id = reply_to_message_id
            return result
        finally:
            self._instance_manager.release(chat_id)

    @locked
    def dispatch(
        self,
        chat_id: str,
        context: str | None = None,
    ) -> ChatResult:
        return self._turn_controller.dispatch(chat_id, context=context)

    def continue_turn(self, dispatch_id: str, result: str) -> ChatResult:
        dispatch = self._dispatch_store.get(dispatch_id)
        if dispatch is None:
            return ChatResult(reply="Unknown dispatch.")
        chat_id = dispatch.chat_id
        if not self._instance_manager.acquire(chat_id):
            return ChatResult(reply="Another instance is currently handling this chat.")
        wake_id = f"wake-{dispatch_id}"
        self._wake_queue.ready(wake_id, now=time.time())
        try:
            chat_result = self._turn_controller.continue_turn(dispatch_id, result)
            if chat_result.turn_number is not None:
                self._wake_queue.complete(wake_id)
            return chat_result
        except Exception as exc:
            self._wake_queue.fail(
                wake_id,
                retry_after=self._config.harness.waker.retry_after,
                max_retries=self._config.harness.waker.max_retries,
                last_error=str(exc),
            )
            raise
        finally:
            self._instance_manager.release(chat_id)

    def _receipt_store(self):
        """Shared receipt/1 store (harness process) or None when disabled."""
        try:
            from diploid_agent.runtime.receipt_support import mesh_receipt_store

            return mesh_receipt_store(self._config, self._config.harness.sessions_root)
        except Exception:  # noqa: BLE001 — receipt support must never break wakes
            return None

    def _receipt_close_refused(self, store, event, chat_id: str, seq0: int) -> None:
        """receipt/1 refusal/aborted terminal write for mesh wakes.

        Runs in the ``finally`` around ``TurnController.process``:
        - ``failure_seq`` advanced during the attempt => a receipt write
          failed; store state cannot prove refusal => write NOTHING and let
          the confirmation machinery answer ``unknown`` (v4 U1).
        - latest row ``delivered`` => the turn never started =>
          ``turn_aborted`` with ``session=null``.
        - latest row ``turn_started`` => started but no terminal write =>
          defensive ``turn_aborted`` with the taking session.
        """
        try:
            if store.failure_seq != seq0:
                return
            from diploid_mesh.receipts import (
                DELIVERED,
                KIND_MESSAGE,
                TURN_STARTED,
                make_row,
                mesh_message_metas,
            )

            agent = self._config.harness.mesh.agent_name or "diploid-0"
            for m in mesh_message_metas(event.payload or {}, event.reason):
                mid = m.get("message_id")
                if not mid:
                    continue
                latest = store.latest_for(mid)
                st = latest.get("state") if latest else None
                if st == DELIVERED:
                    session = None
                elif st == TURN_STARTED:
                    session = chat_id
                else:
                    continue
                store.append(
                    make_row(
                        message_id=mid,
                        target_agent=m.get("recipient") or agent,
                        state="turn_aborted",
                        session=session,
                        sender=m.get("sender") or "",
                        reply=m.get("reply") or "no",
                        ref=m.get("ref"),
                        kind=KIND_MESSAGE,
                    )
                )
        except Exception:
            logger.exception("receipt refusal-close failed")

    def wake(
        self,
        chat_id: str,
        event_id: str | None = None,
        reason: str | None = None,
        silent: bool | None = None,
    ) -> ChatResult:
        event = None
        if event_id is not None:
            event = self._wake_queue.get(event_id)
            if event is None:
                return ChatResult(reply="Unknown or already completed wake event.")
            chat_id = event.chat_id
            reason = event.reason
            if silent is None:
                silent = event.silent

        if silent is None:
            silent = False
        reason = reason or "user_request"

        if not self._instance_manager.acquire(chat_id):
            return ChatResult(reply="Chat is busy; wake re-enqueued.")

        try:
            payload = event.payload if event else {}
            if reason == "session_op":
                result = self._turn_controller.run_session_op(chat_id, payload)
                if result.reply == "Chat is busy; wake re-enqueued.":
                    # Gate still closed — the wake handler reschedules.
                    return result
                # Queued ops complete outside the turn pipeline, so nothing
                # else delivers their result — deliver it here, then return an
                # empty marker so the handler completes the wake without
                # re-delivering.
                if result.reply or result.notice:
                    self._turn_controller.runtime._outbox._log_result_event(chat_id, result)
                    self._turn_controller.runtime._deliver_chat_result(chat_id, result)
                return ChatResult(reply="")
            if reason == "plan_task_update":
                user_message = self._planning._build_plan_task_update_message(payload)
            elif reason == "plan_completed":
                user_message = self._planning._build_plan_completed_message(payload)
            elif reason == "mesh_digest":
                user_message = _mesh_digest_message(payload)
            else:
                if payload and isinstance(payload.get("user_message"), str):
                    user_message = payload["user_message"]
                else:
                    user_message = f"[system wake: {reason}]"
                    if payload:
                        user_message += f"\n{json.dumps(payload, default=str)}"

            model = payload.get("model")
            reply_to = payload.get("reply_to")
            reply_to_is_bot = payload.get("reply_to_is_bot")
            reply_to_message_id = payload.get("reply_to_message_id")
            wake_notify = payload.get("notify", not silent)
            lane_class = lane_for_wake(reason, payload, chat_id)

            if reason == "dispatch" and "dispatch_id" in payload:
                dispatch = self._dispatch_store.get(payload["dispatch_id"])
                if dispatch and dispatch.status in (
                    DispatchStatus.PENDING,
                    DispatchStatus.TIMEOUT,
                    DispatchStatus.CANCELLED,
                    DispatchStatus.FAILED,
                ):
                    return self.continue_turn(
                        payload["dispatch_id"],
                        payload.get("result", dispatch.result or ""),
                    )

            rc_store = None
            rc_seq0 = -1
            if event is not None and event.reason in ("mesh", "mesh_digest"):
                rc_store = self._receipt_store()
                if rc_store is not None:
                    rc_seq0 = rc_store.failure_seq
            try:
                result = self._turn_controller.process(
                    chat_id,
                    user_message,
                    model=model,
                    reply_to=reply_to,
                    reply_to_is_bot=reply_to_is_bot,
                    reply_to_message_id=reply_to_message_id,
                    wake_event=event,
                    notify=wake_notify,
                    other_instance_running=False,
                    lane_class=lane_class,
                )
            finally:
                if rc_store is not None and rc_seq0 >= 0:
                    self._receipt_close_refused(rc_store, event, chat_id, rc_seq0)
            if result is not None and reply_to_message_id is not None:
                result.reply_to_message_id = reply_to_message_id
            return result
        finally:
            self._instance_manager.release(chat_id)
