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

from diploid_agent._compat import fcntl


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
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock_path = path.with_suffix(path.suffix + ".lock")
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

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
        created = not self.path.exists()
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(incident), ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        if created:
            dir_fd = os.open(self.path.parent, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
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
                if self.path.exists():
                    for line in self.path.read_text(encoding="utf-8").splitlines():
                        try:
                            row = json.loads(line)
                        except json.JSONDecodeError:
                            continue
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
                created_file = not self.path.exists()
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(asdict(incident), ensure_ascii=False) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
                if created_file:
                    dir_fd = os.open(self.path.parent, os.O_RDONLY)
                    try:
                        os.fsync(dir_fd)
                    finally:
                        os.close(dir_fd)
                return incident, True
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def recent(self, limit: int = 100) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").strip().splitlines()
        return [json.loads(line) for line in lines[-limit:]]

    def for_plugin(self, name: str, limit: int = 100) -> list[dict[str, Any]]:
        return [i for i in self.recent(limit) if i["plugin"] == name]
