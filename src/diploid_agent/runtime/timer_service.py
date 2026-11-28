"""Background wake queue consumer that posts timer events to the event bus."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

from diploid_agent.config import TimerConfig
from diploid_agent.runtime.event_bus import Event

if TYPE_CHECKING:
    from diploid_agent.runtime.event_bus import EventBus
    from diploid_agent.runtime.wake_queue import WakeQueue


logger = logging.getLogger(__name__)


class TimerService:
    """Background thread that polls the wake queue and fires due chat events."""

    def __init__(
        self,
        wake_queue: WakeQueue,
        event_bus: EventBus,
        config: TimerConfig,
        maintenance_fn: Callable[[], object] | None = None,
    ) -> None:
        self._wake_queue = wake_queue
        self._event_bus = event_bus
        self._config = config
        self._thread: threading.Thread | None = None
        self._running = False
        self.maintenance_fn = maintenance_fn

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if not self._running:
            return
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self._config.interval_seconds))
            self._thread = None

    @property
    def running(self) -> bool:
        return self._running

    def _run(self) -> None:
        while self._running:
            try:
                self._tick()
            except Exception:
                logger.exception("Timer tick failed")
            time.sleep(self._config.interval_seconds)

    def _tick(self) -> None:
        if not self._config.enabled:
            return
        if self.maintenance_fn is not None:
            self.maintenance_fn()
        now = time.time()
        for event in self._wake_queue.pop_due(
            now=now,
            lease_seconds=self._config.lease_seconds,
        ):
            self._event_bus.post(
                Event(
                    type="timer.fired",
                    payload={
                        "event_id": event.id,
                        "chat_id": event.chat_id,
                        "reason": event.reason,
                        "silent": event.silent,
                    },
                )
            )
