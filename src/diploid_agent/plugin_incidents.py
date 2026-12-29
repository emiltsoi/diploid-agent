"""Durable, append-only record of plugin failures and recovery actions."""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from diploid_agent._compat import atomic_replace, fcntl, fsync_dir

_DEFAULT_MAX_BYTES = 5 * 1024 * 1024


@dataclass
class PluginIncident:
    id: str
    ts: float
    plugin: str
    chat_id: str
    phase: str
    error: str
    action: str


class PluginIncidentStore:
    def __init__(self, path: Path, *, max_bytes: int = _DEFAULT_MAX_BYTES) -> None:
        self.path = path
        self._max_bytes = max_bytes
        self._lock_path = path.with_suffix(path.suffix + ".lock")
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _rotate_if_needed(self) -> None:
        """Rotate the incident log to ``.1`` when it reaches ``_max_bytes``.

        Caller must hold ``self._lock`` and the cross-process flock.
        """
        if self._max_bytes <= 0 or not self.path.exists():
            return
        try:
            size = self.path.stat().st_size
        except OSError:
            return
        if size >= self._max_bytes:
            rotated = self.path.with_name(self.path.name + ".1")
            atomic_replace(self.path, rotated)
            fsync_dir(self.path.parent)

    def _append_locked(self, incident: PluginIncident) -> None:
        """Append one incident row durably. Caller holds both locks."""
        self._rotate_if_needed()
        created = not self.path.exists()
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(incident), ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        if created:
            fsync_dir(self.path.parent)

    def _read_all(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        rows: list[dict[str, Any]] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                rows.append(row)
        return rows

    def record(
        self,
        *,
        plugin: str,
        chat_id: str = "",
        phase: str,
        error: str,
        action: str = "",
    ) -> PluginIncident:
        incident = PluginIncident(
            id=uuid.uuid4().hex[:12],
            ts=time.time(),
            plugin=plugin,
            chat_id=chat_id,
            phase=phase,
            error=error,
            action=action,
        )
        with self._lock, open(self._lock_path, "a+", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                self._append_locked(incident)
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        return incident

    def record_if_absent(
        self,
        incident_id: str,
        *,
        plugin: str,
        chat_id: str = "",
        phase: str,
        error: str,
        action: str = "",
    ) -> tuple[PluginIncident, bool]:
        """Record one logical incident id exactly once, cross-process.

        Returns ``(incident, created)``. Deterministic ids are used when an
        incident is the evidence of a lifecycle transition rather than an
        ordinary failure log; retries may duplicate transport delivery but not
        the logical incident.
        """
        with self._lock, open(self._lock_path, "a+", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                for row in self._read_all():
                    if row.get("id") == incident_id:
                        return PluginIncident(**row), False
                incident = PluginIncident(
                    id=incident_id,
                    ts=time.time(),
                    plugin=plugin,
                    chat_id=chat_id,
                    phase=phase,
                    error=error,
                    action=action,
                )
                self._append_locked(incident)
                return incident, True
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def recent(self, limit: int = 100) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        return self._read_all()[-limit:]

    def for_plugin(self, name: str, limit: int = 100) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        matches = [row for row in self._read_all() if row.get("plugin") == name]
        return matches[-limit:]
