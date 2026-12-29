"""Prompt-callback pump: serializes harness callbacks off the reader thread."""

from __future__ import annotations

import asyncio
import logging
import queue
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from diploid_agent.acp_client.types import AcpContextUsage

if TYPE_CHECKING:
    from diploid_agent.acp_client.state import AcpClientState

logger = logging.getLogger(__name__)

# Cap on buffered replayed-history updates per session. Generous — a resumed
# session may replay hundreds of updates — but bounded so a runaway agent
# cannot grow memory without bound.
_REPLAY_CAP = 8192


class AcpCallbackPump:
    """Serializes prompt callbacks off the transport reader thread.

    Prompt callbacks (``on_chunk``/``on_update``) are harness code that can
    block on locks or I/O.  Running them on the ACP loop starves the stdout
    reader: the pipe backs up and the child wedges on write.  Dispatch them
    on a dedicated worker thread instead.  The queue is bounded: a wedged
    callback must never backpressure the reader, so overflow drops work
    instead of blocking.
    """

    def __init__(self, state: AcpClientState) -> None:
        # Shared mutable state; a test fake without ``_state`` is used as the
        # state namespace directly (its ``_x`` attrs stand in for the fields).
        self._state = state
        self._cb_queue: queue.Queue[tuple[Callable[[Any], None], Any] | None] = queue.Queue(
            maxsize=2048
        )
        self._cb_dropped = 0
        self._cb_thread: threading.Thread | None = None

    def start(self) -> None:
        """Spawn the callback worker thread for this transport generation."""
        cb_queue: queue.Queue[tuple[Callable[[Any], None], Any] | None] = queue.Queue(maxsize=2048)
        self._cb_queue = cb_queue
        self._cb_thread = threading.Thread(
            target=self._cb_worker,
            args=(cb_queue,),
            name="acp-prompt-cb",
            daemon=True,
        )
        self._cb_thread.start()

    async def stop(self) -> None:
        """Stop the prompt-callback worker after queued callbacks drain.

        Only enqueue the sentinel when a worker actually ran -- a stale
        sentinel would make the next generation's worker exit immediately.
        The queue is bounded, so make room for the sentinel if it is full;
        the join timeout below bounds the wait even if the worker is wedged.
        """
        cb_thread = self._cb_thread
        cb_queue = self._cb_queue
        self._cb_thread = None
        if cb_thread is not None:
            try:
                cb_queue.put_nowait(None)
            except queue.Full:
                try:
                    cb_queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    cb_queue.put_nowait(None)
                except queue.Full:
                    pass
            if cb_thread.is_alive():
                await asyncio.to_thread(cb_thread.join, 2.0)
            # Drain this generation's queue so no stale callbacks or sentinel
            # linger if the worker was wedged or already dead.
            while True:
                try:
                    cb_queue.get_nowait()
                except queue.Empty:
                    break

    def _capture_context_usage(self, session_id: Any, update: Any) -> None:
        """Cache a valid ``usage_update`` as privacy-safe server context truth.

        The cache is keyed only by the exact ``sessionId`` carried by the
        ``session/update`` envelope — never by the single-active-prompt routing
        fallback — so a misrouted/foreign update cannot contaminate another
        session. Malformed measurements are ignored entirely rather than
        replacing the last valid observation. ``_meta`` is neither inspected
        nor retained.
        """
        if not isinstance(session_id, str) or not session_id:
            return
        if not isinstance(update, dict) or update.get("sessionUpdate") != "usage_update":
            return
        # Standard usage updates carry no nested session id. If one is present
        # anyway, it must exactly agree with the envelope; a conflict is not
        # usable as same-session truth.
        nested_session_id = update.get("sessionId", session_id)
        if nested_session_id != session_id:
            return
        size = update.get("size")
        used = update.get("used")
        # bool is an int subclass, but it is not an integer measurement.
        if type(size) is not int or size <= 0:
            return
        if type(used) is not int or used < 0:
            return

        with self._state._lock:
            self._state._context_usage[session_id] = AcpContextUsage(
                session_id=session_id,
                size=size,
                used=used,
                observed_at_wall=time.time(),
                observed_at_monotonic=time.monotonic(),
                transport_generation=self._state.generation,
            )

    def _route_update(self, msg: dict[str, Any]) -> None:
        """Route a `session/update` notification to its in-flight prompt."""
        params = msg.get("params") or {}
        if not isinstance(params, dict):
            return
        session_id = params.get("sessionId")
        update = params.get("update") or {}
        if not session_id or not isinstance(update, dict):
            return

        # Capture server-reported context truth centrally before choosing the
        # prompt/replay route, so prompt-time, pre-prompt, post-load, and
        # passive updates all use the same validation and exact-session keying.
        self._capture_context_usage(session_id, update)

        with self._state._lock:
            self._state._last_progress_at = time.monotonic()

        prompt = self._state._active_prompts.get(session_id)
        if prompt is None:
            # Fallback: if only one prompt is active, route to it.
            if len(self._state._active_prompts) == 1:
                prompt = next(iter(self._state._active_prompts.values()))
            else:
                # No prompt in flight — this is replayed session history
                # (e.g. during session/load). Buffer it for reconciliation
                # instead of dropping it.
                with self._state._lock:
                    buf = self._state._session_replay.setdefault(session_id, [])
                    if len(buf) < _REPLAY_CAP:
                        buf.append(update)
                    elif session_id not in self._state._replay_warned:
                        # Overflow drops the newest updates — the tail that
                        # carries external turns. Warn once per fill.
                        self._state._replay_warned.add(session_id)
                        logger.warning(
                            "Replay buffer full for session %s (%d updates); dropping newest",
                            session_id,
                            _REPLAY_CAP,
                        )
                logger.debug("Buffered replayed update for session %s", session_id)
                return

        capture_output = getattr(prompt, "capture_output", True)
        if capture_output:
            prompt.updates.append(update)
        if prompt.on_update:
            self._dispatch_cb(prompt.on_update, update)

        kind = update.get("sessionUpdate")
        if capture_output and kind in ("agent_message", "agent_message_chunk"):
            for text in self._text_from_content(update.get("content", {})):
                if text:
                    prompt.chunks.append(text)
                    if prompt.on_chunk:
                        self._dispatch_cb(prompt.on_chunk, text)

    @staticmethod
    def _text_from_content(content: Any) -> list[str]:
        """Return all text blocks from an ACP content payload."""
        if isinstance(content, list):
            return [b.get("text", "") for b in content if b.get("type") == "text"]
        if isinstance(content, dict) and content.get("type") == "text":
            return [content.get("text", "")]
        return []

    def _dispatch_cb(self, cb: Callable[[Any], None], arg: Any) -> None:
        """Queue a prompt callback for the worker thread (never on the loop).

        When no worker exists (transport never started, or already closed)
        the callback runs inline -- in that state there is no live reader to
        starve, so invocation is safe and preserves delivery for tests and
        teardown edges.
        """
        if self._cb_thread is None:
            try:
                cb(arg)
            except Exception:
                logger.exception("ACP prompt callback failed")
            return
        try:
            self._cb_queue.put_nowait((cb, arg))
        except queue.Full:
            # A wedged callback worker must never backpressure the reader.
            # Dropped chunks only degrade streamed previews; the reply text
            # is still collected in prompt.chunks.
            self._cb_dropped += 1
            if self._cb_dropped == 1 or self._cb_dropped % 100 == 0:
                logger.warning(
                    "ACP prompt callback queue full; dropped %d callbacks",
                    self._cb_dropped,
                )

    def _cb_worker(
        self,
        cb_queue: queue.Queue[tuple[Callable[[Any], None], Any] | None] | None = None,
    ) -> None:
        """Run prompt callbacks sequentially on a dedicated thread.

        ``on_chunk``/``on_update`` call into harness code that acquires
        ``runtime._lock`` and can block on slow plugin or memory work.  Doing
        that on the ACP loop would starve the stdout reader: the pipe fills,
        the child blocks on write, and the turn hangs with no error.
        """
        q = cb_queue if cb_queue is not None else self._cb_queue
        while True:
            item = q.get()
            if item is None:
                return
            cb, arg = item
            try:
                cb(arg)
            except Exception:
                logger.exception("ACP prompt callback failed")
