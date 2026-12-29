"""Curated memory pockets: the per-chat promoted file and persona memory.

``PromotedMemory`` owns the user-curated ``chat_PROMOTED.md`` pocket (always
loaded compact so the compactor cannot drop it) and reads the persona's
``MEMORY.md`` for prompt injection. The persona file is read-only here — only
the agent or the operator edits it.
"""

from __future__ import annotations

import os
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from diploid_agent._compat import atomic_replace, fsync_dir, safe_dir_name
from diploid_agent.memory_backends import MemoryBackend, _trim_to_section
from diploid_agent.sanitize import sanitize_surrogates


def _atomic_write_text(path: Path, content: str) -> None:
    """Atomically write UTF-8 text via temp file + fsync + replace + dir fsync."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        atomic_replace(tmp_path, path)
        tmp_path = None
        fsync_dir(path.parent)
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


class PromotedMemory:
    """User-curated promoted pocket plus persona memory reads."""

    def __init__(
        self,
        config: Any,  # MemoryConfig
        persona: Any,  # PersonaConfig
        sessions_root: Path,
        chat_id: str,
        backend_fn: Callable[[], MemoryBackend],
    ) -> None:
        self._config = config
        self._persona = persona
        self._sessions_root = sessions_root
        self._chat_id = chat_id
        # Late-bound: callers may swap the backend after construction.
        self._backend_fn = backend_fn
        self._lock = threading.Lock()

    @staticmethod
    def normalize_line(line: str) -> str:
        """Normalize a promoted line for duplicate comparison."""
        text = line.strip()
        while text.startswith("-"):
            text = text[1:].lstrip()
        return " ".join(text.split())

    @property
    def promoted_path(self) -> Path:
        """Path to the user-curated promoted memory file for this chat."""
        safe = safe_dir_name(self._chat_id)
        return self._sessions_root / safe / "chat_PROMOTED.md"

    @property
    def persona_path(self) -> Path:
        """Path to the persona's memory file."""
        return self._persona.profile_root / self._persona.memory_filename

    def persona_memory(self, max_chars: int | None = None) -> dict[str, Any]:
        """Load and optionally cap the persona's MEMORY.md for the prompt."""
        path = self.persona_path
        text = ""
        total = 0
        loaded = 0
        limit = max_chars or 0
        truncated = False

        if path.exists():
            raw = path.read_text(encoding="utf-8", errors="replace")
            total = len(raw)
            if max_chars and total > max_chars:
                text = _trim_to_section(raw, max_chars)
                loaded = len(text)
                truncated = True
            else:
                text = raw
                loaded = total

        return {
            "text": text,
            "path": path if total > 0 else None,
            "truncated": truncated,
            "limit": limit,
            "loaded": loaded,
            "total": total,
        }

    def promoted_memory(self, max_chars: int | None = None) -> dict[str, Any]:
        """Load the promoted memory pocket, always capped tightly."""
        cap = max_chars or 1000
        path = self.promoted_path
        text = ""
        total = 0
        loaded = 0
        truncated = False

        if path.exists():
            raw = path.read_text(encoding="utf-8", errors="replace")
            total = len(raw)
            if total > cap:
                text = _trim_to_section(raw, cap)
                loaded = len(text)
                truncated = True
            else:
                text = raw
                loaded = total

        return {
            "text": text,
            "path": path if total > 0 else None,
            "truncated": truncated,
            "limit": cap,
            "loaded": loaded,
            "total": total,
        }

    def _tidy_lines(self, lines: list[str]) -> list[str]:
        """Deduplicate and cap promoted lines."""
        max_lines = getattr(self._config, "max_promoted_lines", 0)
        seen: set[str] = set()
        deduped: list[str] = []
        for line in lines:
            key = self.normalize_line(line)
            if key and key not in seen:
                seen.add(key)
                deduped.append(line)
        if max_lines and len(deduped) > max_lines:
            deduped = deduped[-max_lines:]
        return deduped

    def tidy(self) -> None:
        """Cap the promoted pocket and drop duplicate entries."""
        path = self.promoted_path
        with self._lock:
            if not path.exists():
                return
            raw = path.read_text(encoding="utf-8", errors="replace")
            lines = [line for line in raw.splitlines() if line.strip()]
            deduped = self._tidy_lines(lines)
            if deduped != lines:
                payload = sanitize_surrogates("\n".join(deduped) + "\n") if deduped else ""
                _atomic_write_text(path, payload)

    def append(self, content: str) -> None:
        """Append a user-promoted fact to the curated pocket file."""
        clean = " ".join(sanitize_surrogates(content.strip()).splitlines())
        key = self.normalize_line(clean)
        if not key:
            return
        path = self.promoted_path
        with self._lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            lines: list[str] = []
            if path.exists():
                lines = [
                    line
                    for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
                    if line.strip()
                ]
            existing = {self.normalize_line(line) for line in lines}
            if key in existing:
                return
            lines.append(f"- {clean}")
            deduped = self._tidy_lines(lines)
            _atomic_write_text(path, sanitize_surrogates("\n".join(deduped) + "\n"))

    def should_auto_promote(self, content: str, tags: list[str]) -> bool:
        """Return True when a retained fact looks durable enough for the promoted pocket."""
        if not getattr(self._config, "auto_promote_enabled", True):
            return False
        if "promoted" in tags or "no-promote" in tags:
            return False

        lower_tags = {t.lower() for t in tags}
        auto_tags = set(getattr(self._config, "auto_promote_tags", []))
        if lower_tags & {t.lower() for t in auto_tags}:
            return True

        lower = content.lower()
        triggers = getattr(self._config, "auto_promote_triggers", [])
        for trigger in triggers:
            if trigger.lower() in lower:
                return True

        return False
