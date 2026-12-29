"""Persistent, multi-process safe wake queue for proactive harness wake events."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from diploid_agent._compat import atomic_replace, fcntl, fsync_dir
from diploid_agent.models import WakeEvent
from diploid_agent.sanitize import sanitize_json_value

logger = logging.getLogger(__name__)

# Reasons whose pending events draw on the shared self-wake budget: agent
# self-wakes and cron turn deliveries are one accounting pool, so neither
# can stack armed interrupts on top of the other.
WAKE_BUDGET_REASON_PREFIXES = ("self_wake", "cron:")


class _TxState:
    __slots__ = ("dirty",)

    def __init__(self, dirty: bool) -> None:
        self.dirty = dirty


class WakeQueue:
    """JSONL-backed queue of wake events with cross-process locking.

    Events start as ``ready=False``. Callers mark them ready with ``.ready()``,
    the waker pops and claims due events with ``.pop_due()``, and the
    ``/wake`` endpoint consumes them with ``.complete()``. ``.complete()`` and
    ``.ready()`` are idempotent; ``.fail()`` reschedules a claimed event for
    later retry.

    Mutating operations acquire a file lock, re-read the JSONL backing file,
    apply the change, and atomically replace the file. The lock is held on a
    dedicated ``.lock`` file so the JSONL itself can be replaced without
    invalidating the lock.
    """

    def __init__(self, path: Path) -> None:
        self._path = Path(path).expanduser()
        self._lock_path = self._path.with_suffix(self._path.suffix + ".lock")
        self._quarantine_path = self._path.with_suffix(".quarantine.jsonl")
        self._in_memory: dict[str, WakeEvent] = {}
        self._lock = threading.Lock()
        self._load()

    def _load(self) -> None:
        self._in_memory = {}
        if not self._path.exists():
            return
        try:
            text = self._path.read_text(encoding="utf-8")
        except OSError:
            logger.warning("Could not read wake queue at %s", self._path)
            return
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                if not isinstance(data, dict):
                    raise TypeError("wake queue row is not an object")
                event = WakeEvent.from_dict(data)
                self._in_memory[event.id] = event
            except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
                logger.warning("Skipping malformed wake queue line")

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(asdict(e), default=str) + "\n" for e in self._in_memory.values()]
        tmp = self._path.with_suffix(self._path.suffix + ".new")
        # Durability discipline: fsync the file contents before the replace and
        # fsync the directory after it, so a crash cannot lose rows that the
        # queue already reported as accepted. ``atomic_replace`` alone is only
        # os.replace with Windows retry — it is not an fsync primitive.
        with open(tmp, "w", encoding="utf-8") as f:
            f.write("".join(lines))
            f.flush()
            os.fsync(f.fileno())
        atomic_replace(tmp, self._path)
        fsync_dir(self._path.parent)

    @contextmanager
    def _transaction(self, *, save: bool = True):
        """Acquire the cross-process lock, re-read the file, yield, then save.

        When ``save=False`` the backing file is never rewritten. When
        ``save=True`` the file is rewritten unless the caller sets
        ``tx.dirty = False`` on the yielded state object.
        """
        self._lock_path.parent.mkdir(parents=True, exist_ok=True)
        tx = _TxState(dirty=save)
        with self._lock, open(self._lock_path, "a+", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                self._load()
                yield tx
                if save and tx.dirty:
                    self._save()
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def _unique_id(self) -> str:
        return f"wake-{uuid.uuid4().hex[:12]}"

    def enqueue(self, event: WakeEvent) -> WakeEvent:
        if not event.id:
            event.id = self._unique_id()
        # Record-time scrub: a lone surrogate in a wire payload would crash the
        # utf-8 save on every retry — the observed wake-queue wedge class.
        event.payload = sanitize_json_value(event.payload)
        with self._transaction():
            self._in_memory[event.id] = event
        return event

    def enqueue_if_absent(self, event: WakeEvent) -> tuple[WakeEvent, bool]:
        """Insert ``event`` only when no row with its id exists.

        Returns ``(stored, created)``: the row that now lives under the id and
        whether this call created it. Continuation intents use deterministic
        ids, so creation must be idempotent — a retried or duplicated write
        must never overwrite an existing row (the plain ``enqueue`` overwrite
        is forbidden for them) and must be able to tell the caller whether it
        actually created anything.
        """
        if not event.id:
            event.id = self._unique_id()
        event.payload = sanitize_json_value(event.payload)
        with self._transaction() as tx:
            existing = self._in_memory.get(event.id)
            if existing is not None:
                tx.dirty = False
                return existing, False
            self._in_memory[event.id] = event
            return event, True

    def cancel_dormant(
        self,
        event_id: str,
        reason: str | None = None,
    ) -> WakeEvent | None:
        """Remove one dormant (never-armed) event by id and return it.

        The other cancel paths deliberately touch only ready rows; continuation
        intents sit dormant until boot reconciliation arms them, so schedule
        failure and expiry closeout need their own removal path. Dormant rows
        are by definition not executing, so there is no lease check — a row
        that somehow became ready or leased is left alone here.
        """
        with self._transaction() as tx:
            event = self._in_memory.get(event_id)
            if event is None or event.ready or event.leased_until is not None:
                tx.dirty = False
                return None
            if reason is not None and event.reason != reason:
                tx.dirty = False
                return None
            return self._in_memory.pop(event_id)

    def supersede_create_if_absent(
        self,
        event: WakeEvent,
        *,
        chat_id: str,
        reason: str,
        key_field: str,
        key: str,
        carry_superseded: bool = False,
    ) -> tuple[list[WakeEvent], WakeEvent, bool]:
        """Atomically supersede matching dormant rows and CAS-create ``event``.

        Restart continuation needs the matching-row scan inside the same fcntl
        transaction as removal and creation: scanning first and creating in a
        second transaction would let two concurrent restarts both observe "no
        predecessor" and both insert live intent. Matching rows
        are selected by ``chat_id`` + ``reason`` + ``payload[key_field] == key``;
        dormant unleased matches are removed together. An existing row under
        ``event.id`` is never overwritten — in that case it is returned with
        ``created=False`` and no supersession happens.
        """
        if not event.id:
            event.id = self._unique_id()
        event.payload = sanitize_json_value(event.payload)
        with self._transaction() as tx:
            existing = self._in_memory.get(event.id)
            if existing is not None:
                tx.dirty = False
                return [], existing, False
            superseded = []
            for row_id, row in list(self._in_memory.items()):
                if (
                    row.chat_id == chat_id
                    and row.reason == reason
                    and row.payload.get(key_field) == key
                    and not row.ready
                    and row.leased_until is None
                ):
                    superseded.append(self._in_memory.pop(row_id))
            if carry_superseded and superseded:
                event.payload = sanitize_json_value(
                    {
                        **event.payload,
                        "superseded": [
                            {
                                "wake_id": row.id,
                                "restart_nonce": row.payload.get("restart_nonce"),
                                "witness": row.payload.get("witness"),
                                "created_at": row.created_at,
                                "chat_id": row.chat_id,
                            }
                            for row in superseded
                        ],
                    }
                )
            self._in_memory[event.id] = event
            return superseded, event, True

    def merge_into_ready(
        self,
        event: WakeEvent,
        *,
        key: str,
        key_field: str = "plan_id",
        list_field: str = "tasks",
    ) -> WakeEvent | None:
        """Fold `event` into an already-ready, unleased event sharing its
        ``reason``, ``chat_id``, and ``payload[key_field] == key``.

        Pending bookkeeping wakes for one plan coalesce into a single digest
        event instead of one ping per task; mesh informational deliveries
        coalesce per peer the same way (``key_field="sender"``,
        ``list_field="messages"``). The named payload list is concatenated;
        every other payload key takes the newer event's value. Returns the
        absorbing event (caller must not enqueue `event`), or ``None``.
        """
        now = time.time()
        with self._transaction() as tx:
            candidates = [
                e
                for e in self._in_memory.values()
                if e.chat_id == event.chat_id
                and e.reason == event.reason
                and e.ready
                and (e.leased_until is None or e.leased_until <= now)
                and e.payload.get(key_field) == key
            ]
            if not candidates:
                tx.dirty = False
                return None
            # Newest armed digest wins if two ever coexist (e.g. a parked
            # arrival created a second digest while the first was leased);
            # the merge then stretches only that digest's own window.
            target = max(candidates, key=lambda e: e.created_at)
            merged = dict(target.payload)
            items = list(merged.get(list_field) or [])
            items.extend(event.payload.get(list_field) or [])
            merged.update({k: v for k, v in event.payload.items() if k != list_field})
            merged[list_field] = items
            target.payload = sanitize_json_value(merged)
            return target

    def get(self, event_id: str) -> WakeEvent | None:
        with self._transaction(save=False):
            return self._in_memory.get(event_id)

    def ready(
        self,
        event_id: str,
        now: float | None = None,
        payload_updates: dict | None = None,
    ) -> WakeEvent | None:
        with self._transaction() as tx:
            event = self._in_memory.get(event_id)
            if event is None:
                tx.dirty = False
                return None
            changed = False
            if payload_updates:
                updated_payload = dict(event.payload) if event.payload is not None else {}
                updated_payload.update(payload_updates)
                event.payload = sanitize_json_value(updated_payload)
                changed = True
            if not event.ready:
                event.ready = True
                event.scheduled_at = now if now is not None else time.time()
                event.leased_until = None
                changed = True
            tx.dirty = changed
            return event

    def pending(
        self,
        chat_id: str | None = None,
        now: float | None = None,
    ) -> list[WakeEvent]:
        with self._transaction(save=False):
            events = list(self._in_memory.values())
        if chat_id is not None:
            events = [e for e in events if e.chat_id == chat_id]
        if now is not None:
            events = [e for e in events if not e.ready or e.scheduled_at <= now]
        return sorted(events, key=lambda e: (-e.priority, e.scheduled_at, e.created_at))

    def pop_due(
        self,
        now: float | None = None,
        lease_seconds: float = 300.0,
    ) -> list[WakeEvent]:
        if now is None:
            now = time.time()
        with self._transaction() as tx:
            due = [
                e
                for e in self._in_memory.values()
                if e.ready
                and e.scheduled_at <= now
                and (e.leased_until is None or e.leased_until <= now)
            ]
            due = sorted(due, key=lambda e: (-e.priority, e.scheduled_at, e.created_at))
            for event in due:
                event.leased_until = now + lease_seconds
            tx.dirty = bool(due)
            return due

    def fire_now(self, event_id: str, now: float | None = None) -> WakeEvent | None:
        """Force an armed event to fire on the next tick.

        Used by flush-on-priority: an urgent delivery from a peer with a
        parked digest fires the digest without waiting out its window.
        Deliberately not ``fail()`` — no attempts increment, no retry
        backoff. Leased events are left alone (they pop on their own or
        fail forward); ``None`` when the event is absent or not ready.
        """
        if now is None:
            now = time.time()
        with self._transaction() as tx:
            event = self._in_memory.get(event_id)
            if event is None or not event.ready:
                tx.dirty = False
                return None
            if event.leased_until is not None and event.leased_until > now:
                tx.dirty = False
                return event
            event.scheduled_at = now
            return event

    def fire_matching(
        self,
        *,
        chat_id: str,
        reason: str,
        key_field: str,
        key: str,
        now: float | None = None,
    ) -> list[WakeEvent]:
        """``fire_now`` for a class of events rather than one id.

        Flush-on-priority can't name a digest by id — digest ids are
        msg_id-suffixed so a parked arrival can never overwrite an
        in-flight (leased) digest under a deterministic id. Forces every
        ready, unleased event matching ``chat_id``/``reason``/
        ``payload[key_field] == key`` to fire next tick.
        """
        if now is None:
            now = time.time()
        with self._transaction() as tx:
            fired = []
            for e in self._in_memory.values():
                if (
                    e.chat_id == chat_id
                    and e.reason == reason
                    and e.ready
                    and (e.leased_until is None or e.leased_until <= now)
                    and e.payload.get(key_field) == key
                ):
                    e.scheduled_at = now
                    fired.append(e)
            tx.dirty = bool(fired)
            return fired

    def complete(self, event_id: str) -> WakeEvent | None:
        with self._transaction() as tx:
            event = self._in_memory.pop(event_id, None)
            tx.dirty = event is not None
            return event

    def fail(
        self,
        event_id: str,
        retry_after: float,
        now: float | None = None,
        max_retries: int | None = None,
        last_error: str | None = None,
    ) -> WakeEvent | None:
        """Reschedule a claimed event for retry, or dead-letter it.

        ``max_retries`` bounds the retry count: when the next failure would
        exceed it, the event is appended to the sibling quarantine file and
        removed from the live queue instead of being rescheduled. ``None``
        preserves the legacy unbounded behavior; ``0`` quarantines on the
        first failure. ``last_error`` is recorded in the dead letter so the
        row explains itself.
        """
        if now is None:
            now = time.time()
        with self._transaction() as tx:
            event = self._in_memory.get(event_id)
            if event is None:
                tx.dirty = False
                return None
            event.attempts += 1
            if max_retries is not None and event.attempts > max_retries:
                event.leased_until = None
                self._append_quarantine(event, now=now, last_error=last_error)
                self._in_memory.pop(event_id)
                logger.error(
                    "Wake event %s quarantined after %d attempts (chat %s, reason %s): %s",
                    event.id,
                    event.attempts,
                    event.chat_id,
                    event.reason,
                    last_error,
                )
                return event
            event.scheduled_at = now + retry_after
            event.leased_until = None
            return event

    def defer(
        self,
        event_id: str,
        retry_after: float,
        now: float | None = None,
    ) -> WakeEvent | None:
        """Reschedule a claimed event without counting the retry as a failure.

        Contention — the chat being busy with another turn — is not a failure
        class: the event is healthy, the timing is wrong. Unlike ``fail()``,
        ``defer`` never increments ``attempts`` and never quarantines, so a
        long or back-to-back turn cannot burn the event's retry budget.
        Genuine errors keep ``fail()`` semantics.
        """
        if now is None:
            now = time.time()
        with self._transaction() as tx:
            event = self._in_memory.get(event_id)
            if event is None:
                tx.dirty = False
                return None
            event.scheduled_at = now + retry_after
            event.leased_until = None
            return event

    def _append_quarantine(
        self,
        event: WakeEvent,
        *,
        now: float,
        last_error: str | None,
    ) -> None:
        row = asdict(event)
        row["quarantined_at"] = now
        row["last_error"] = last_error
        self._quarantine_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._quarantine_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=str) + "\n")
            f.flush()
            os.fsync(f.fileno())
        fsync_dir(self._quarantine_path.parent)

    def quarantined(self) -> list[dict]:
        """Read the dead-letter file. Returns [] when nothing quarantined."""
        try:
            text = self._quarantine_path.read_text(encoding="utf-8")
        except OSError:
            return []
        rows = []
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                logger.warning("Skipping malformed quarantine line")
        return rows

    def snapshot_events(self) -> list[WakeEvent]:
        """Read-only copy of every queued event (pending or leased).

        Used by receipt/1 startup reconcile: a ``delivered`` receipt backed
        by any queued wake stays delivered — only wakeless rows abort.
        """
        with self._lock:
            return list(self._in_memory.values())

    def pending_count(self) -> int:
        with self._transaction(save=False):
            return sum(
                1
                for e in self._in_memory.values()
                if e.ready and (e.leased_until is None or e.leased_until <= time.time())
            )

    def due_count(self, now: float | None = None) -> int:
        if now is None:
            now = time.time()
        with self._transaction(save=False):
            return sum(
                1
                for e in self._in_memory.values()
                if e.ready
                and e.scheduled_at <= now
                and (e.leased_until is None or e.leased_until <= now)
            )

    def cancel_event(
        self,
        event_id: str,
        chat_id: str | None = None,
        now: float | None = None,
    ) -> WakeEvent | None:
        """Remove one ready, unleased event by id and return it.

        ``chat_id``, when given, scopes the removal so a caller can only
        retract events belonging to its own chat. Currently leased events are
        left alone so a wake being processed is not cancelled mid-flight.
        """
        if now is None:
            now = time.time()
        with self._transaction() as tx:
            event = self._in_memory.get(event_id)
            if (
                event is None
                or not event.ready
                or (chat_id is not None and event.chat_id != chat_id)
                or (event.leased_until is not None and event.leased_until > now)
            ):
                tx.dirty = False
                return None
            return self._in_memory.pop(event_id)

    def cancel(
        self,
        chat_id: str | None = None,
        reason: str | None = None,
        now: float | None = None,
    ) -> int:
        """Remove matching ready events and return how many were removed.

        Only events that are not currently leased are cancelled; a wake that is
        actively being processed is left alone.
        """
        if now is None:
            now = time.time()
        with self._transaction() as tx:
            to_remove = [
                event_id
                for event_id, event in self._in_memory.items()
                if event.ready
                and (chat_id is None or event.chat_id == chat_id)
                and (reason is None or event.reason == reason)
                and (event.leased_until is None or event.leased_until <= now)
            ]
            for event_id in to_remove:
                self._in_memory.pop(event_id)
            tx.dirty = bool(to_remove)
            return len(to_remove)

    def cancel_older_than(
        self,
        before: float,
        reason: str | None = None,
        now: float | None = None,
    ) -> int:
        """Remove ready events created before ``before`` and return the count.

        Currently leased events are left alone so a wake that is being
        processed is not cancelled mid-flight.
        """
        if now is None:
            now = time.time()
        with self._transaction() as tx:
            to_remove = [
                event_id
                for event_id, event in self._in_memory.items()
                if event.ready
                and event.created_at < before
                and (reason is None or event.reason == reason)
                and (event.leased_until is None or event.leased_until <= now)
            ]
            for event_id in to_remove:
                self._in_memory.pop(event_id)
            tx.dirty = bool(to_remove)
            return len(to_remove)
