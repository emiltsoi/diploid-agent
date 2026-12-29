"""Append-only audit log for ACP transport and session lifecycle events."""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from diploid_agent._compat import atomic_replace
from diploid_agent.acp_client.errors import AcpTransportError

logger = logging.getLogger(__name__)

_TRIM_SLACK = 500
_MIN_SCOPED_TAIL_SCAN = 200


def _atomic_write_text(path: Path, content: str) -> None:
    """Atomically write ``content`` to ``path`` via a sibling temp file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        atomic_replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _parse_json_lines(lines: list[str]) -> list[dict[str, Any]]:
    """Parse JSONL lines, skipping malformed or non-object entries."""
    events: list[dict[str, Any]] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            logger.warning("Skipping malformed line in ACP lifecycle log")
            continue
        if isinstance(parsed, dict):
            events.append(parsed)
    return events


@dataclass
class AcpLifecycleEvent:
    """One entry in the ACP lifecycle audit log."""

    event: str
    timestamp: str
    chat_id: str | None = None
    session_id: str | None = None
    model: str | None = None
    reason: str | None = None
    detail: dict[str, Any] | None = None
    pid: int | None = None
    transport_gen: int | None = None


class AcpLifecycleLog:
    """Per-harness append-only JSONL log for ACP lifecycle events.

    Writes are lock-protected. Events should be small and fire-and-forget so
    they do not block the ACP control path.
    """

    def __init__(
        self,
        path: Path,
        max_lines: int = 10000,
        context: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._max_lines = max(1, max_lines)
        self._line_count: int | None = None
        # Optional provider called on every write to stamp process/transport
        # identity (pid, transport_gen) so events can be attributed to a
        # specific process and transport generation across restarts.
        self.context = context

    def _count_lines(self) -> int:
        """Count non-empty lines currently on disk."""
        if not self.path.exists():
            return 0
        count = 0
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    count += 1
        return count

    def _read_tail(self, n: int) -> list[str]:
        """Return the last ``n`` non-empty lines without loading the whole file."""
        lines: deque[str] = deque(maxlen=n)
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    lines.append(line)
        return list(lines)

    def _trim_if_needed(self) -> None:
        """Keep the log at or below ``_max_lines`` by trimming from the head."""
        if not self.path.exists():
            self._line_count = 0
            return
        with self._lock:
            # Reading max_lines + 1 lets us detect whether any trimming is needed.
            lines = self._read_tail(self._max_lines + 1)
            if len(lines) <= self._max_lines:
                self._line_count = len(lines)
                return
            trimmed = lines[-self._max_lines :]
            _atomic_write_text(self.path, "".join(trimmed))
            self._line_count = self._max_lines

    def write(
        self,
        event: str,
        *,
        chat_id: str | None = None,
        session_id: str | None = None,
        model: str | None = None,
        reason: str | None = None,
        detail: dict[str, Any] | None = None,
        pid: int | None = None,
        transport_gen: int | None = None,
    ) -> None:
        """Append a lifecycle event to the log and trim if it grew too large."""
        if self.context is not None:
            try:
                ctx = self.context() or {}
            except Exception:
                logger.debug("ACP lifecycle context provider failed", exc_info=True)
                ctx = {}
            if pid is None:
                pid = ctx.get("pid")
            if transport_gen is None:
                transport_gen = ctx.get("transport_gen")
        entry = AcpLifecycleEvent(
            event=event,
            timestamp=datetime.now(UTC).isoformat(),
            chat_id=chat_id,
            session_id=session_id,
            model=model,
            reason=reason,
            detail=detail,
            pid=pid,
            transport_gen=transport_gen,
        )
        line = json.dumps(asdict(entry), default=str, sort_keys=True) + "\n"
        with self._lock:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line)
            if self._line_count is None:
                self._line_count = self._count_lines()
            else:
                self._line_count += 1
            if self._line_count >= self._max_lines + _TRIM_SLACK:
                self._trim_if_needed()

    def recent_events(self, limit: int = 200) -> list[dict[str, Any]]:
        """Return the most recent log entries without loading the whole file."""
        if not self.path.exists():
            return []
        with self._lock:
            lines = self._read_tail(limit)
        return _parse_json_lines(lines)

    def recent_events_for(
        self,
        chat_id: str,
        event_types: list[str] | None = None,
        limit: int = 1,
    ) -> list[dict[str, Any]]:
        """Return the most recent log entries for a specific chat.

        Filters by ``chat_id`` and, optionally, by ``event`` type.  Because the
        log is stored as plain JSONL, this scans the tail of the file.
        """
        if not self.path.exists():
            return []
        types = frozenset(event_types) if event_types is not None else None
        # Read a larger tail so the filtered result is likely to contain enough
        # entries; if not, callers get fewer results.
        scan_limit = max(limit * 10, _MIN_SCOPED_TAIL_SCAN)
        with self._lock:
            lines = self._read_tail(scan_limit)
        events = _parse_json_lines(lines)
        events.reverse()
        results: list[dict[str, Any]] = []
        for event in events:
            if event.get("chat_id") != chat_id:
                continue
            if types is not None and event.get("event") not in types:
                continue
            results.append(event)
            if len(results) >= limit:
                break
        results.reverse()
        return results

    def last_wake_event_for(self, chat_id: str) -> dict[str, Any] | None:
        """Return the most recent wake-relevant lifecycle event for a chat."""
        event_types = [
            "transport.restart",
            "session.resume.success",
            "session.load.success",
            "rehydrate.resume.success",
            "rehydrate.session_alive.success",
            "rehydrate.new_session.success",
            "rehydrate.timeout",
            "rehydrate.start",
            "rehydrate.transport_restart_failure",
            "session.new",
            "session.new.success",
        ]
        events = self.recent_events_for(chat_id, event_types=event_types, limit=1)
        return events[0] if events else None


class AcpRestartHistory:
    """Persistent, per-harness restart attempt history for ACP transport backoff.

    Stores monotonic timestamps and reasons in a JSONL file so the backoff
    counter survives process restarts.  In-memory fallback when no path is
    provided (tests).  Older files that only contain a timestamp are loaded as
    ``transport_error``.
    """

    def __init__(self, path: Path | None, window: float) -> None:
        self.path = Path(path) if path is not None else None
        self._window = max(1.0, window)
        self._lock = threading.RLock()
        self._history: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        """Load existing restart timestamps from disk and prune stale ones."""
        if self.path is None or not self.path.exists():
            return
        try:
            with self._lock, self.path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    data = json.loads(line)
                    ts = float(data.get("timestamp", 0))
                    if ts > 0:
                        self._history.append(
                            {
                                "timestamp": ts,
                                "reason": data.get("reason") or "transport_error",
                            }
                        )
            self._prune()
            self._prune_file()
        except (OSError, ValueError, TypeError):
            logger.exception("Failed to load ACP restart history from %s", self.path)

    def _prune(self, now: float | None = None) -> None:
        """Drop timestamps outside the configured backoff window."""
        now = now if now is not None else time.time()
        cutoff = now - self._window
        self._history = [entry for entry in self._history if entry["timestamp"] > cutoff]

    def _prune_file(self) -> None:
        """Rewrite the on-disk history so it matches the in-memory pruned list."""
        if self.path is None:
            return
        with self._lock:
            content = "".join(json.dumps(entry, default=str) + "\n" for entry in self._history)
            _atomic_write_text(self.path, content)

    def record(self, reason: str = "transport_error") -> None:
        """Record that a restart attempt is happening, pruning old entries."""
        now = time.time()
        entry = {"timestamp": now, "reason": reason}
        with self._lock:
            self._prune(now)
            self._history.append(entry)
            self._prune_file()

    def count(self, reason: str | None = None) -> int:
        """Return the number of restart attempts in the current window."""
        with self._lock:
            self._prune()
            if reason is None:
                return len(self._history)
            return sum(1 for entry in self._history if entry["reason"] == reason)

    def check(self, max_restarts: int, reason: str = "transport_error") -> None:
        """Raise AcpTransportError if we have restarted too many times recently."""
        if max_restarts <= 0:
            return
        with self._lock:
            self._prune()
            n = sum(1 for entry in self._history if entry["reason"] == reason)
            if n >= max_restarts:
                raise AcpTransportError(
                    "acp.restart",
                    msg=(
                        f"ACP transport has been restarted {n} times "
                        f"in the last {self._window}s; giving up"
                    ),
                )
