"""Turn and delivery workers for the Telegram long-polling transport."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

from diploid_agent.lanes import LANE_FOREGROUND_CHAT
from diploid_agent.models import ChatResult
from diploid_agent.runtime.outbox import _is_telegram_chat_id
from diploid_agent.transport.command_handler import _coerce_chat_result
from diploid_agent.transport.interactive import extract_ask_block
from diploid_agent.transport.telegram.formatting import _REPLY_PLACEHOLDER, _error_reply
from diploid_agent.transport.telegram.models import ChatInput, WakeTombstone
from diploid_agent.transport.telegram.stream_display import StreamDisplay

if TYPE_CHECKING:
    from diploid_agent.transport.telegram.poller import TelegramPoller

logger = logging.getLogger("telegram_poll")

# Minimum wall-clock interval between two /turn status polls. The `wait`
# parameter only asks the harness to hold the request server-side; when the
# response comes back immediately (idle, stopped, error), this floor is the
# only thing preventing a hot poll loop.
_MIN_POLL_INTERVAL = 0.5


def _coerce_outbox_result(raw: Any) -> ChatResult | None:
    """Coerce one outbox payload (envelope dict or bare result) to ChatResult."""
    if raw is None:
        return None
    if isinstance(raw, ChatResult):
        return raw
    if isinstance(raw, dict):
        if "error" in raw:
            return None
        if "result" not in raw:
            return None
        raw = raw["result"]
        if raw is None:
            return None
        if isinstance(raw, ChatResult):
            return raw
    return _coerce_chat_result(raw)


def _normalize_wake_reply(text: str) -> str:
    """Normalize a reply for tombstone matching — the same treatment the
    streamed display applied, so both sides compare like-for-like."""
    display_text, _ = extract_ask_block(text or "")
    return display_text.strip()


def _is_wake_marker(raw: Any) -> str | None:
    """Return the marker's chat_id when an outbox item is a turn_started marker."""
    if isinstance(raw, dict) and raw.get("kind") == "turn_started":
        chat_id = raw.get("chat_id")
        return str(chat_id) if chat_id is not None else None
    return None


def _fetch_turn_status(poller: TelegramPoller, chat_id: int, wait: float = 0.0) -> dict[str, Any]:
    """Long-poll the harness for one chat's turn status."""
    if poller.runtime is not None:
        try:
            return poller.runtime.turn_status(str(chat_id), wait=wait)
        except Exception:
            logger.exception("Runtime turn_status failed")
            return {"chat_id": str(chat_id), "status": "idle"}

    if poller.harness_url is None:
        return {"chat_id": str(chat_id), "status": "idle"}

    try:
        resp = poller.client.get(
            f"{poller.harness_url}/turn/{chat_id}",
            params={"wait": wait},
            headers=poller._harness_headers(),
            timeout=max(wait + 30.0, 60.0),
        )
        resp.raise_for_status()
        return resp.json()
    except Exception:
        logger.exception("Harness /turn failed")
        return {"chat_id": str(chat_id), "status": "idle"}


def _result_to_dict(result: ChatResult) -> dict[str, Any]:
    """Flatten a ChatResult into the dict shape StreamDisplay.finalize expects."""
    return {
        "reply": result.reply or "",
        "notice": result.notice,
        "session_number": result.session_number,
        "turn_number": result.turn_number,
        "session_id": result.session_id,
        "continuation": getattr(result, "continuation", False),
    }


class TurnWorker(threading.Thread):
    """Run a single turn, stream partial output to Telegram, and support steering."""

    def __init__(
        self,
        poller: TelegramPoller,
        chat_input: ChatInput,
    ):
        super().__init__(daemon=True, name=f"turn-{chat_input.chat_id}")
        self.poller = poller
        self.chat_input = chat_input
        self.chat_id = chat_input.chat_id
        self._should_stop = threading.Event()
        self._running = threading.Event()

    def steer(self, chat_input: ChatInput) -> None:
        """Queue the new input and ask the worker to cancel the current turn."""
        with self.poller._worker_lock:
            self.poller._pending_inputs.setdefault(self.chat_id, deque()).append(chat_input)
        if self.is_alive() and self._running.is_set():
            self.poller._harness_stop(self.chat_id)

    def stop(self) -> None:
        """Cancel the current turn and stop the worker."""
        self._should_stop.set()
        self.poller._harness_stop(self.chat_id)

    def _take_next_message(self) -> ChatInput | None:
        if self._should_stop.is_set():
            return None
        with self.poller._worker_lock:
            queue = self.poller._pending_inputs.get(self.chat_id)
            if queue:
                return queue.popleft()
            return None

    def _harness_chat(self, chat_input: ChatInput) -> dict[str, Any]:
        if self.poller.runtime is not None:
            try:
                result = self.poller.runtime.process(
                    str(self.chat_id),
                    chat_input.text,
                    reply_to=chat_input.reply_to,
                    reply_to_is_bot=chat_input.reply_to_is_bot,
                    reply_to_message_id=chat_input.reply_to_message_id,
                    notify=False,
                    lane_class=LANE_FOREGROUND_CHAT,
                )
                return {
                    "reply": getattr(result, "reply", ""),
                    "notice": getattr(result, "notice", None),
                    "session_number": getattr(result, "session_number", None),
                    "turn_number": getattr(result, "turn_number", None),
                    "session_id": getattr(result, "session_id", None),
                    "dispatch_id": getattr(result, "dispatch_id", None),
                    "continuation": getattr(result, "continuation", False),
                }
            except Exception as exc:
                logger.exception("Runtime process failed")
                return {
                    "reply": _error_reply("Sorry, the runtime is having trouble.", exc),
                    "notice": None,
                }

        if self.poller.harness_url is None:
            return {
                "reply": "No runtime or harness URL configured.",
                "notice": None,
            }

        try:
            payload: dict[str, Any] = {
                "chat_id": str(self.chat_id),
                "message": chat_input.text,
            }
            if chat_input.reply_to:
                payload["reply_to"] = chat_input.reply_to
            if chat_input.reply_to_is_bot is not None:
                payload["reply_to_is_bot"] = chat_input.reply_to_is_bot
            if chat_input.reply_to_message_id is not None:
                payload["reply_to_message_id"] = chat_input.reply_to_message_id
            resp = self.poller.client.post(
                f"{self.poller.harness_url}/chat",
                json=payload,
                headers=self.poller._harness_headers(),
                timeout=self.poller.reply_timeout,
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            logger.exception("Harness /chat failed")
            return {
                "reply": _error_reply("Sorry, the harness is having trouble.", exc),
                "notice": None,
            }

    def _harness_turn_status(self, wait: float = 0.0) -> dict[str, Any]:
        return _fetch_turn_status(self.poller, self.chat_id, wait=wait)

    def _send_placeholder(self, text: str) -> int | None:
        return self.poller._send_message(
            self.chat_id,
            text,
            reply_to_message_id=self.chat_input.message_id,
            sweep_keyboard=False,
        )

    def _stream_turn(
        self, chat_future: Any, message_id: int | None, thought_id: int | None
    ) -> dict[str, Any]:
        """Long-poll partial status and edit the placeholder(s) until the turn completes.

        When ``intermediate_messages`` is enabled and the streamed reply pauses,
        the current placeholder is committed as a real message and a fresh
        placeholder is started below it. This makes tool-call gaps readable as
        separate Telegram messages instead of one confusing, edited block.
        """
        display = StreamDisplay(
            poller=self.poller,
            chat_id=self.chat_id,
            reply_to_message_id=self.chat_input.message_id,
            config=self.poller._live_telegram_config,
            message_id=message_id,
            thought_id=thought_id,
        )
        while not chat_future.done() and not self._should_stop.is_set():
            wait = display.next_wait()
            poll_started = time.monotonic()
            status = self._harness_turn_status(wait=wait)
            # `wait` is only a server-side long-poll hint: when the harness
            # returns instantly (idle turn, `stopped` already set, unreachable
            # server), nothing paces this loop and it would spin at network
            # speed. Enforce a real floor on the poll rate.
            poll_elapsed = time.monotonic() - poll_started
            if poll_elapsed < _MIN_POLL_INTERVAL:
                time.sleep(_MIN_POLL_INTERVAL - poll_elapsed)
            display.update(status)

        result = display.await_result(chat_future, stopped=self._should_stop.is_set())
        display.finalize(result)
        return result

    def _run_turn(self, chat_input: ChatInput) -> dict[str, Any]:
        """Run one turn with streaming.

        The thought placeholder is sent first (when enabled). The final reply
        placeholder is only created after the thought stream completes, so the
        final reply always ends up below the thought block.
        """
        thought_id: int | None = None
        message_id: int | None = None
        if self.poller._stream_thoughts_enabled(self.chat_id):
            thought_id = self._send_placeholder("Thinking...")
        else:
            message_id = self._send_placeholder("...")

        # Downloads and STT can be slow — the placeholder is already visible.
        chat_input = self.poller._ingest_attachments(chat_input)

        self.poller._save_placeholder_state(self.chat_id, message_id, thought_id)

        result: dict[str, Any] = {}
        pool = ThreadPoolExecutor(max_workers=1)
        try:

            def _run_chat_in_pool() -> dict[str, Any]:
                try:
                    return self._harness_chat(chat_input)
                finally:
                    self.poller._close_client()

            chat_future = pool.submit(_run_chat_in_pool)
            try:
                with self.poller._typing_context(self.chat_id):
                    result = self._stream_turn(chat_future, message_id, thought_id)
            except Exception:
                logger.exception("Streaming failed")
                if not chat_future.done():
                    chat_future.cancel()
                raise
        finally:
            # A user-stopped turn may leave the /chat HTTP request in flight;
            # do not park the worker thread on pool shutdown waiting for it.
            pool.shutdown(wait=not self._should_stop.is_set())
            if not result.get("continuation"):
                self.poller._remove_placeholder_state(self.chat_id)

        return result

    def run(self) -> None:
        chat_input = self.chat_input
        self._running.set()
        try:
            while chat_input:
                self._run_turn(chat_input)
                chat_input = self._take_next_message()
        finally:
            self._running.clear()
            with self.poller._worker_lock:
                active = self.poller._active_workers.get(self.chat_id)
                if active is self:
                    self.poller._active_workers.pop(self.chat_id, None)
                queue = self.poller._pending_inputs.get(self.chat_id)
                if queue and not self.poller._active_workers.get(self.chat_id):
                    next_input = queue.popleft()
                    worker = TurnWorker(self.poller, next_input)
                    self.poller._active_workers[self.chat_id] = worker
                    worker.start()
            self.poller._close_client()


class WakeDisplayWorker(threading.Thread):
    """Stream a wake-driven turn's partial reply into a Telegram placeholder.

    Registered by the poller when an outbox ``turn_started`` marker arrives;
    the turn's real ChatResult is routed here via ``finish`` so the streamed
    placeholder becomes the final message instead of double-posting. Reply
    text only in v1 — no thought placeholder.
    """

    # Upper bound for the pathological case: a crashed turn can leave
    # turn_status stuck on running with no result ever landing.
    _MAX_SECONDS = 45 * 60
    # Grace window for the routed result once status leaves "running".
    # A result landing after this window finds no display; the tombstone the
    # worker leaves on exit lets _deliver fold it into the sent bubbles
    # instead of direct-sending a duplicate.
    _RESULT_GRACE = 30.0

    def __init__(
        self,
        poller: TelegramPoller,
        chat_id: int,
        session_number: int | None = None,
        turn_number: int | None = None,
    ):
        super().__init__(daemon=True, name=f"wake-display-{chat_id}")
        self.poller = poller
        self.chat_id = chat_id
        self._session_number = session_number
        self._turn_number = turn_number
        self._result: dict[str, Any] | None = None
        self._result_event = threading.Event()
        self._stopped = threading.Event()

    def stop(self) -> None:
        """Ask the wake display worker to exit without finalizing."""
        self._stopped.set()
        self._result_event.set()

    def finish(self, result: dict[str, Any]) -> None:
        """Hand the turn's real result in for finalization."""
        with self.poller._worker_lock:
            self._result = result
            # If the worker already exited on the grace-miss path and left a
            # tombstone, this result routed here instead of through the
            # delivery-side tombstone match — remove the ghost so it cannot
            # match a later result. Keyed on this worker's own session/turn
            # so a newer turn's tombstone is never touched.
            tombstone = self.poller._wake_tombstones.get(self.chat_id)
            if (
                tombstone is not None
                and tombstone.session_number == self._session_number
                and tombstone.turn_number == self._turn_number
            ):
                self.poller._wake_tombstones.pop(self.chat_id, None)
        self._result_event.set()

    def run(self) -> None:
        display = StreamDisplay(
            poller=self.poller,
            chat_id=self.chat_id,
            reply_to_message_id=None,
            config=self.poller._live_telegram_config,
            message_id=None,
            thought_id=None,
        )
        # Show the placeholder immediately: update() only creates it once
        # reply text arrives, but a wake turn can think or run tools for
        # minutes first — the pulsing placeholder is the visible liveness
        # signal for that phase (same as TurnWorker's upfront "...").
        display.message_id = display._send_placeholder(_REPLY_PLACEHOLDER)
        if display.message_id is not None:
            display.last_text_sent = _REPLY_PLACEHOLDER
            self.poller._save_placeholder_state(self.chat_id, display.message_id, None)
        deadline = time.monotonic() + self._MAX_SECONDS
        # update() clears display_text once the status leaves "running", so
        # keep the last streamed reply for the no-routed-result fallback.
        last_display = ""
        try:
            while not self._result_event.is_set() and time.monotonic() < deadline:
                wait = display.next_wait()
                poll_started = time.monotonic()
                status = _fetch_turn_status(self.poller, self.chat_id, wait=wait)
                poll_elapsed = time.monotonic() - poll_started
                if poll_elapsed < _MIN_POLL_INTERVAL:
                    time.sleep(_MIN_POLL_INTERVAL - poll_elapsed)
                display.update(status)
                if display.display_text:
                    last_display = display.display_text
                if status.get("status") != "running":
                    break
            # The real result usually lands within moments of the status
            # leaving "running"; wait briefly, then fall back to the text we
            # already streamed so the chat still gets the reply.
            if not self._stopped.is_set():
                self._result_event.wait(self._RESULT_GRACE)
            if not self._stopped.is_set():
                result = self._result or {"reply": last_display}
                display.finalize(result)
        except Exception:
            logger.exception("WakeDisplayWorker failed for chat %s", self.chat_id)
        finally:
            with self.poller._worker_lock:
                if self.poller._wake_displays.get(self.chat_id) is self:
                    self.poller._wake_displays.pop(self.chat_id, None)
                # Grace-miss exit only: the routed result never arrived, so
                # leave a tombstone for _deliver to fold a late result into
                # the sent bubbles. A finish()-routed exit (_result set)
                # must never write one — the reply already landed.
                if self._result is None and display.final_text:
                    self.poller._wake_tombstones[self.chat_id] = WakeTombstone(
                        full_text=display.final_text,
                        last_message_id=(
                            display.final_sent_ids[-1]
                            if display.final_sent_ids
                            else display.committed_message_id
                        ),
                        last_bubble_content=display.final_last_bubble or None,
                        session_number=self._session_number,
                        turn_number=self._turn_number,
                        finalized_at=time.monotonic(),
                    )
            self.poller._remove_placeholder_state(self.chat_id)
            self.poller._close_client()


class DeliveryWorker(threading.Thread):
    """Long-poll the runtime outbox and deliver ChatResults to Telegram.

    A worker may be scoped to one chat or, when ``chat_id`` is None, act as a
    global outbox consumer that pulls the next item for *any* chat and starts
    per-chat delivery on demand. The global worker is the default starting with
    this harness; per-chat workers remain for tests and callers that need them.

    Marker routing relies on single-consumer FIFO: a ``turn_started`` marker
    always pops before its result on the same worker. Only the global worker
    is ever instantiated — if per-chat workers ever run alongside it, a result
    could route before its marker registers the display (fails open: the reply
    direct-sends after a placeholder flicker).
    """

    _POLL_WAIT = 25.0
    # Client-side floor between polls — only reached on empty results or
    # fast-fail error paths; the server-side wait paces the normal cycle.
    _EMPTY_BACKOFF = 1.0

    def __init__(self, poller: TelegramPoller, chat_id: int | None = None) -> None:
        name = "delivery-global" if chat_id is None else f"delivery-{chat_id}"
        super().__init__(daemon=True, name=name)
        self.poller = poller
        self.chat_id = chat_id
        self._next_chat_id: int | None = None
        self._should_stop = threading.Event()

    def stop(self) -> None:
        self._should_stop.set()

    def _handle_marker(self, raw: Any) -> bool:
        """Start a wake display when the item is a turn_started marker."""
        marker_chat = _is_wake_marker(raw)
        if marker_chat is None:
            return False
        if _is_telegram_chat_id(marker_chat):
            self.poller._start_wake_display(
                int(marker_chat),
                session_number=raw.get("session_number"),
                turn_number=raw.get("turn_number"),
            )
        return True

    def _fetch_outbox(self) -> ChatResult | None:
        """Poll the outbox and return the next ChatResult (or None if empty).

        ``turn_started`` markers are consumed inline and the poll repeats, so
        a marker never stalls the queued result behind the empty backoff.
        """
        while not self._should_stop.is_set():
            if self.chat_id is not None:
                raw = self.poller.command_handler.call(
                    method="outbox_pop",
                    chat_id=self.chat_id,
                    http_path="/outbox/{chat_id}",
                    http_method="GET",
                    wait=self._POLL_WAIT,
                )
                if self._handle_marker(raw):
                    continue
                return _coerce_outbox_result(raw)

            self._next_chat_id = None
            call_kwargs: dict[str, Any] = {
                "method": "outbox_pop",
                "http_path": "/outbox",
                "http_method": "GET",
                "wait": self._POLL_WAIT,
                "requires_chat_id": False,
            }
            if self.poller.runtime is not None:
                call_kwargs["return_chat_id"] = True
            raw = self.poller.command_handler.call(**call_kwargs)
            if raw is None:
                return None
            if isinstance(raw, tuple):
                if self._handle_marker(raw[1]):
                    continue
                chat_id, result = raw[0], _coerce_outbox_result(raw[1])
            elif isinstance(raw, dict):
                if "error" in raw:
                    return None
                if self._handle_marker(raw):
                    continue
                chat_id, result = raw.get("chat_id"), _coerce_outbox_result(raw)
            else:
                return _coerce_outbox_result(raw)
            if chat_id is None or not _is_telegram_chat_id(str(chat_id)):
                logger.debug("Skipping non-Telegram outbox item for chat %s", chat_id)
                return None
            self._next_chat_id = int(str(chat_id))
            return result
        return None

    def _deliver_against_tombstone(self, chat_id: int, chat_result: ChatResult) -> bool:
        """Fold or drop a late result against a grace-miss tombstone.

        Returns True when the result was handled (dropped as a pure duplicate
        or folded into the last bubble); False means the caller should
        direct-send — fail-open for every non-matching or diverged case.
        """
        tombstone = self.poller._wake_tombstone_for(chat_id)
        if tombstone is None or tombstone.last_message_id is None:
            return False
        if (
            tombstone.session_number is None
            or tombstone.session_number != chat_result.session_number
            or tombstone.turn_number != chat_result.turn_number
        ):
            return False
        incoming = _normalize_wake_reply(chat_result.reply)
        if not incoming:
            return False
        # A (session, turn) match always consumes the tombstone, whichever
        # branch the comparison lands in.
        self.poller._pop_wake_tombstone(chat_id)
        metrics = self.poller.metrics
        if incoming == tombstone.full_text:
            logger.info(
                "Dropping duplicate wake result for chat %s (tombstone finalized %.1fs ago)",
                chat_id,
                time.monotonic() - tombstone.finalized_at,
            )
            if metrics is not None:
                metrics.inc("wake_tombstone_drop_total")
            return True
        if incoming.startswith(tombstone.full_text):
            delta = incoming[len(tombstone.full_text) :]
            merged = tombstone.last_bubble_content + delta
            if tombstone.last_bubble_content and len(merged) <= 4096:
                edited = self.poller._edit_message_text(chat_id, tombstone.last_message_id, merged)
                if edited is False:
                    self.poller._send_text(
                        chat_id,
                        delta,
                        reply_to_message_id=chat_result.reply_to_message_id,
                    )
            else:
                self.poller._send_text(
                    chat_id,
                    delta,
                    reply_to_message_id=chat_result.reply_to_message_id,
                )
            logger.info(
                "Folded late wake-result tail (%d chars) for chat %s",
                len(delta),
                chat_id,
            )
            if metrics is not None:
                metrics.inc("wake_tombstone_fold_total")
            return True
        logger.warning(
            "Wake tombstone diverged for chat %s — late result does not extend the finalized text; sending directly",
            chat_id,
        )
        if metrics is not None:
            metrics.inc("wake_tombstone_diverge_total")
        return False

    def _deliver(self, chat_id: int, chat_result: ChatResult) -> None:
        """Route the result into a live wake display or send it directly."""
        handled = False
        if not chat_result.transient:
            # Lookup + finish under one lock so the worker's grace-miss exit
            # cannot interleave a tombstone write between the two — a routed
            # result must never race a ghost tombstone into existence.
            with self.poller._worker_lock:
                display = self.poller._wake_displays.get(chat_id)
                if display is not None:
                    display.finish(_result_to_dict(chat_result))
                    handled = True
            if not handled:
                handled = self._deliver_against_tombstone(chat_id, chat_result)
        if not handled:
            # Transient items (outbox heartbeat nudges, mesh floats, restart
            # and subagent notices) are not the displayed turn's result —
            # routing one to finish() would kill the stream mid-turn and
            # strand the real reply into a second direct send. They still
            # deliver as standalone messages so nothing is swallowed.
            self.poller._deliver_outbox_result(chat_id, chat_result)

    def run(self) -> None:
        try:
            while not self._should_stop.is_set() and not self.poller._stop.is_set():
                try:
                    chat_result = self._fetch_outbox()
                    if chat_result is None:
                        self._should_stop.wait(self._EMPTY_BACKOFF)
                        continue
                    if self.chat_id is not None:
                        self._deliver(self.chat_id, chat_result)
                    else:
                        chat_id = self._next_chat_id
                        if chat_id is None:
                            time.sleep(self._POLL_WAIT)
                            continue
                        self._deliver(chat_id, chat_result)
                except Exception:
                    logger.exception("DeliveryWorker error for chat %s", self.chat_id)
                    time.sleep(self._POLL_WAIT)
        finally:
            self.poller._close_client()
