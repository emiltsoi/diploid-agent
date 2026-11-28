"""Append-only terminal-outcome journal for restart continuation wakes.

Design frame v1.2 (`restart-continuation-design-v0.md` in the vault): the
durable ``restart_continue`` wake row is the intent, and this journal is the
evidence. Every continuation lifecycle ends in exactly one terminal outcome —
``cleared | obsolete | expired | escalated | dead_lettered | cancelled`` —
recorded here with its evidence before the wake completes. The runner reads
the journal before executing anything: existing terminal evidence means the
effects already happened, and the duplicate closes visible instead of
re-executing.

The file is JSONL, append-only, multi-process safe through the same fcntl
lock discipline as the wake queue, with fsync of both file and directory —
durable acceptance, not best-effort writes.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

from diploid_agent._compat import fcntl
from diploid_agent.sanitize import sanitize_json_value

logger = logging.getLogger(__name__)

TERMINAL_OUTCOMES = frozenset(
    {"cleared", "obsolete", "expired", "escalated", "dead_lettered", "cancelled"}
)


class ContinuationJournal:
    """Append-only JSONL journal of terminal continuation outcomes.

    Writers append rows inside a cross-process lock; readers scan the file
    fresh on every call — no in-memory cache, so a row written by any process
    is immediately visible to all others. The scale is small (one row per
    continuation lifecycle) so full scans are honest rather than wasteful.
    """

    def __init__(self, path: Path) -> None:
        self._path = Path(path).expanduser()
        self._lock_path = self._path.with_suffix(self._path.suffix + ".lock")
        self._lock = threading.Lock()

    def _read_rows(self) -> list[dict[str, Any]]:
        try:
            text = self._path.read_text(encoding="utf-8")
        except OSError:
            return []
        rows = []
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if isinstance(row, dict):
                    rows.append(row)
            except json.JSONDecodeError:
                logger.warning("Skipping malformed continuation journal line")
        return rows

    def _append_row_locked(self, row: dict[str, Any]) -> None:
        """Append inside the caller's held lock — never call without it."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        created = not self._path.exists()
        with open(self._path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=str) + "\n")
            f.flush()
            os.fsync(f.fileno())
        if created:
            dir_fd = os.open(self._path.parent, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)

    def terminal_outcome(self, wake_id: str) -> dict[str, Any] | None:
        """Return the first terminal row for ``wake_id``, or ``None``.

        First-write-wins: the initial terminal row is the lifecycle's truth.
        Any later rows under the same id are duplicate evidence, not truth —
        callers deciding dedupe care only whether a terminal row exists.
        """
        for row in self._read_rows():
            if row.get("wake_id") == wake_id and row.get("outcome") in TERMINAL_OUTCOMES:
                return row
        return None

    def append_terminal(
        self,
        wake_id: str,
        outcome: str,
        *,
        chat_id: str | None = None,
        restart_nonce: str | None = None,
        evidence: dict[str, Any] | None = None,
        now: float | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Append terminal evidence for ``wake_id`` exactly once.

        Returns ``(row, created)``. When a terminal row already exists for the
        wake id, the existing row is returned with ``created=False`` and
        nothing is appended — terminal outcomes are a state machine
        transition, not a log of attempts, so the first one is the only one.
        Duplicate-visible handling is the caller's own evidence row, which is
        why non-terminal rows are never dedupe-critical.
        """
        if outcome not in TERMINAL_OUTCOMES:
            raise ValueError(f"outcome must be one of {sorted(TERMINAL_OUTCOMES)}, got {outcome!r}")
        if now is None:
            now = time.time()
        row: dict[str, Any] = {
            "wake_id": wake_id,
            "outcome": outcome,
            "ts": now,
            "chat_id": chat_id,
            "restart_nonce": restart_nonce,
            "evidence": sanitize_json_value(evidence or {}),
        }
        # The dedupe check and the append share one critical section: checking
        # in one lock acquisition and appending in another would let two
        # processes both pass the check and both write terminal rows — exactly
        # the duplicated-effects seam the journal exists to prevent.
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, open(self._lock_path, "a+", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                existing = self.terminal_outcome(wake_id)
                if existing is not None:
                    return existing, False
                self._append_row_locked(row)
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        return row, True

    def rows(self) -> list[dict[str, Any]]:
        """All journal rows, oldest first — audit and test surface."""
        return self._read_rows()
