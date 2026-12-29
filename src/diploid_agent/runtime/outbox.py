"""Per-chat outbox queue and notification delivery."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from typing import TYPE_CHECKING, Any

from diploid_agent.models import ChatResult
from diploid_agent.notifier import NoopNotifier, Notifier, TelegramNotifier, WebhookNotifier

if TYPE_CHECKING:
    from collections.abc import Callable

    from diploid_agent.config import Config
    from diploid_agent.metrics import MetricsCollector
    from diploid_agent.models import ChatState
    from diploid_agent.runtime.event_log import EventLog


logger = logging.getLogger(__name__)

_MAX_OUTBOX_PER_CHAT = 500


def _is_telegram_chat_id(chat_id: str) -> bool:
    """Return True if ``chat_id`` looks like a real Telegram chat id."""
    stripped = chat_id.lstrip("-")
    return stripped.isdigit()


class RuntimeOutbox:
    """Per-chat outbox queue and notification delivery."""

    def __init__(
        self,
        *,
        config: Config,
        metrics: MetricsCollector,
        store: dict[str, ChatState],
        lock: threading.RLock,
        notifier_fn: Callable[[], Notifier | None],
        event_log: EventLog | None = None,
        max_outbox_per_chat: int = _MAX_OUTBOX_PER_CHAT,
    ) -> None:
        self.config = config
        self._metrics = metrics
        self._store = store
        self._lock = lock
        # Late-bound: the notifier is created after this component.
        self._notifier_fn = notifier_fn
        self._event_log = event_log
        self._max_outbox_per_chat = max_outbox_per_chat
        self._outbox_by_chat: dict[str, deque[tuple[int, Any]]] = {}
        self._outbox_seq = 0
        self._outbox_condition = threading.Condition()

    def _append_outbox_locked(self, chat_id: str, item: Any) -> None:
        """Append ``item`` to ``chat_id``'s bounded deque. Caller holds condition."""
        q = self._outbox_by_chat.get(chat_id)
        if q is None:
            q = deque(maxlen=self._max_outbox_per_chat)
            self._outbox_by_chat[chat_id] = q
        elif q.maxlen is not None and len(q) >= q.maxlen:
            logger.warning(
                "Outbox for chat %s full (%d items); dropping oldest item",
                chat_id,
                q.maxlen,
            )
        seq = self._outbox_seq
        self._outbox_seq += 1
        q.append((seq, item))
        self._outbox_condition.notify_all()

    @property
    def notifier(self) -> Notifier | None:
        return self._notifier_fn()

    def _create_notifier(self) -> Notifier:
        if self.config.harness.notifications.outbox_delivery:
            # The transport (e.g. Telegram long-poller) will consume the outbox.
            return NoopNotifier()
        if not self.config.harness.notifications.enabled:
            return NoopNotifier()
        if self.config.harness.notifications.webhook_url:
            return WebhookNotifier(self.config.harness.notifications.webhook_url)
        token = self.config.harness.telegram.token
        if token:
            return TelegramNotifier(token, metrics=self._metrics)
        return NoopNotifier()

    @property
    def _outbox_delivery_enabled(self) -> bool:
        return self.config.harness.notifications.outbox_delivery

    def _enqueue_outbox(self, chat_id: str, chat_result: ChatResult) -> None:
        """Put a final ChatResult in the outbox for the transport to deliver.

        Transient items (mesh floats, system notices) also land in the
        shared event log — a non-destructive read side for clients that
        never pop this queue.
        """
        if self._event_log is not None and getattr(chat_result, "transient", False):
            self._event_log.append(chat_id, "system", {"text": chat_result.reply or ""})
        with self._outbox_condition:
            self._append_outbox_locked(chat_id, chat_result)

    def emit_turn_started(
        self,
        chat_id: str,
        session_number: int | None = None,
        turn_number: int | None = None,
        user_message: str | None = None,
    ) -> None:
        """Queue a ``turn_started`` marker so transports can stream the turn.

        Markers only make sense when a transport is consuming the queue, so
        this is a no-op unless outbox delivery is enabled. The marker dict is
        self-describing — the same shape ``OutboxResponse`` serializes — so
        both the in-process runtime path and the HTTP route can read it.
        ``session_number``/``turn_number`` identify the turn so a grace-missed
        wake display can tombstone-match its late-arriving result.
        """
        if not self._outbox_delivery_enabled:
            return
        with self._outbox_condition:
            self._append_outbox_locked(
                chat_id,
                {
                    "kind": "turn_started",
                    "chat_id": chat_id,
                    "session_number": session_number,
                    "turn_number": turn_number,
                    "user_message": user_message,
                    "result": None,
                },
            )

    def _safe_notifier_send(
        self,
        chat_id: str,
        text: str,
        notifier: Notifier | None = None,
    ) -> None:
        """Send a notification, swallowing exceptions and logging them."""
        if not text:
            return
        notifier = notifier or self.notifier
        if notifier is None:
            return
        try:
            notifier.send(chat_id, text)
        except Exception:
            logger.exception("Failed to send notification to %s", chat_id)

    def emit_activity_mirror(self, chat_id: str, chat_result: ChatResult) -> None:
        """Mirror a result from a non-Telegram chat to the configured observer chat.

        Turns on ``mesh:*``/API chats are otherwise invisible to the operator
        — ``/chat`` callers get the reply, nobody else sees it. Mirrors arrive
        labeled ``[chat_id]`` so the observer can tell mesh traffic from
        steering. Telegram-originated chats are not mirrored (their owner
        already sees them); empty results carry nothing worth watching.
        """
        mirror = self.config.harness.notifications.mirror_chat_id
        if mirror is None or not self.config.harness.notifications.enabled:
            return
        if not chat_result.reply:
            return
        if _is_telegram_chat_id(chat_id) or str(chat_id) == str(mirror):
            return
        preview = chat_result.reply[:400]
        self._deliver_chat_result(
            str(mirror),
            ChatResult(reply=f"[{chat_id}] {preview}", transient=True),
        )

    def accept_restart_continuation_report(
        self,
        chat_id: str,
        text: str,
        *,
        wake_id: str,
        service: str | None,
        outcome: str,
        report_shape: str,
    ) -> dict[str, Any]:
        """Durably accept one continuation report, then attempt delivery.

        The strict event-log append is the operator-report acceptance point:
        it must already be fsynced before the transient outbox or notifier is
        touched. External delivery remains best-effort and is named that way
        in the returned evidence.
        """
        if self._event_log is None:
            raise RuntimeError("continuation report event log is unavailable")
        if len(text) > 4000:
            raise ValueError("continuation report exceeds the bounded operator shape")
        event = self._event_log.append_durable(
            chat_id,
            "restart_continuation_report",
            {
                "wake_id": wake_id,
                "service": service,
                "outcome": outcome,
                "report_shape": report_shape,
                "report": text,
            },
        )
        result = ChatResult(reply=text, transient=True)
        enqueue_error = None
        try:
            self._deliver_chat_result(chat_id, result)
        except Exception as exc:  # noqa: BLE001
            # The fsynced operator event above is acceptance. Telegram/outbox
            # transport is explicitly best-effort and must not invalidate it.
            enqueue_error = str(exc)
            logger.warning(
                "Best-effort continuation report delivery failed for %s: %s",
                chat_id,
                exc,
            )
        evidence = {
            "chat_id": chat_id,
            "operator_event_kind": event["kind"],
            "operator_event_seq": event["seq"],
            "operator_event_accepted_at": event["ts"],
            "outbox_enqueue_attempted": bool(self._outbox_delivery_enabled),
            "external_delivery": "best_effort",
        }
        if enqueue_error is not None:
            evidence["outbox_enqueue_error"] = enqueue_error
        return evidence

    def _deliver_chat_result(self, chat_id: str, chat_result: ChatResult) -> None:
        """Send a final ChatResult through the configured delivery channel."""
        self.emit_activity_mirror(chat_id, chat_result)
        if self._outbox_delivery_enabled:
            self._enqueue_outbox(chat_id, chat_result)
            return
        if self.config.harness.notifications.enabled and chat_result.reply:
            self._safe_notifier_send(chat_id, chat_result.reply)

    def _log_result_event(self, chat_id: str, chat_result: ChatResult) -> None:
        """Append a ``result`` event for a reply delivered outside a turn.

        Turn results are logged at their turn sites; paths that deliver a
        final ChatResult directly (session_op acks, wake-resume deliveries)
        call this first so the event stream stays complete.
        """
        if self._event_log is None:
            return
        self._event_log.append(
            chat_id,
            "result",
            {
                "session_number": chat_result.session_number,
                "turn_number": chat_result.turn_number,
                "reply": chat_result.reply,
                "notice": chat_result.notice,
            },
        )

    def float_mesh_to_telegram(
        self,
        chat_id: str,
        sender: str,
        recipient: str,
        body: str,
        action: str,
        reply: str,
        msg_id: str,
    ) -> None:
        """Mirror a sent mesh message to Telegram as a system notice if enabled."""
        if not self.config.harness.notifications.mesh_telegram_float:
            return
        if not self.config.harness.notifications.enabled:
            return

        stripped = chat_id.lstrip("-")
        if not stripped.isdigit():
            return

        text = f"System: [mesh] {sender} \u2192 {recipient}: {body}"
        if action:
            text += f" (action={action})"
        if reply:
            text += f" (reply={reply})"
        if msg_id:
            text += f" (id={msg_id})"

        chat_result = ChatResult(reply=text, transient=True)
        self._deliver_chat_result(chat_id, chat_result)

    def outbox_pop(
        self,
        chat_id: str | None = None,
        wait: float = 0.0,
        return_chat_id: bool = False,
    ) -> Any | tuple[str, Any] | None:
        """Return the next outbox item for a chat, blocking up to ``wait``.

        Items are usually ``ChatResult`` but may be marker dicts (e.g.
        ``kind: "turn_started"``). When ``return_chat_id`` is true and
        ``chat_id`` is None, the full ``(chat_id, item)`` pair is returned so
        a global outbox consumer knows which chat to deliver to.
        """
        deadline = time.monotonic() + wait if wait > 0 else 0.0
        with self._outbox_condition:
            while True:
                if chat_id is not None:
                    q = self._outbox_by_chat.get(chat_id)
                    if q:
                        _seq, item = q.popleft()
                        if not q:
                            del self._outbox_by_chat[chat_id]
                        return (chat_id, item) if return_chat_id else item
                else:
                    best_cid: str | None = None
                    best_seq: int | None = None
                    for cid, q in self._outbox_by_chat.items():
                        if q and (best_seq is None or q[0][0] < best_seq):
                            best_cid = cid
                            best_seq = q[0][0]
                    if best_cid is not None:
                        q = self._outbox_by_chat[best_cid]
                        _seq, item = q.popleft()
                        if not q:
                            del self._outbox_by_chat[best_cid]
                        return (best_cid, item) if return_chat_id else item
                if wait <= 0:
                    return None
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._outbox_condition.wait(timeout=remaining)

    def _create_direct_notifier(self) -> Notifier:
        """Create a notifier that bypasses the outbox if possible."""
        if self.config.harness.notifications.webhook_url:
            return WebhookNotifier(self.config.harness.notifications.webhook_url)
        token = self.config.harness.telegram.token
        if token:
            return TelegramNotifier(token, metrics=self._metrics)
        return NoopNotifier()

    def _send_restart_notices(self) -> None:
        """Notify recently active chats that the service has restarted.

        The notice is sent through a direct notifier (not the outbox) when
        outbox delivery is enabled, because the transport's DeliveryWorker may
        not be running yet at startup.
        """
        recent_cutoff = time.time() - 86400.0
        chat_ids: list[str] = []
        telegram_chat_ids: list[str] = []
        with self._lock:
            for chat_id, state in self._store.items():
                if not state.sessions:
                    continue
                latest = max(state.sessions.values(), key=lambda r: r.updated_at)
                if latest.updated_at >= recent_cutoff:
                    chat_ids.append(chat_id)
                    if _is_telegram_chat_id(chat_id):
                        telegram_chat_ids.append(chat_id)

        if self._event_log is not None:
            for chat_id in chat_ids:
                self._event_log.append(chat_id, "service_started", {})

        if not self.config.harness.notifications.enabled:
            return

        if not telegram_chat_ids:
            return
        chat_ids = telegram_chat_ids

        logger.info("Sending restart notice to %d recently active chat(s)", len(chat_ids))
        text = "System: service was restarted. You can resume the conversation at any time."
        notifier = self._create_direct_notifier()
        if isinstance(notifier, NoopNotifier):
            return

        for chat_id in chat_ids:
            self._safe_notifier_send(str(chat_id), text, notifier=notifier)
