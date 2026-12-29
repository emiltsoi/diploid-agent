"""Curated memory pockets: the per-chat promoted file and persona memory.

``PromotedMemory`` owns the user-curated ``chat_PROMOTED.md`` pocket (always
loaded compact so the compactor cannot drop it) and reads the persona's
``MEMORY.md`` for prompt injection. The persona file is read-only here — only
the agent or the operator edits it.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from diploid_agent._compat import safe_dir_name
from diploid_agent.memory_backends import MemoryBackend, _trim_to_section
from diploid_agent.sanitize import sanitize_surrogates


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

    def tidy(self) -> None:
        """Cap the promoted pocket and drop duplicate entries."""
        max_lines = getattr(self._config, "max_promoted_lines", 0)
        path = self.promoted_path
        if not path.exists():
            return

        raw = path.read_text(encoding="utf-8", errors="replace")
        lines = [line for line in raw.splitlines() if line.strip()]
        seen: set[str] = set()
        deduped: list[str] = []
        for line in lines:
            key = self.normalize_line(line)
            if key and key not in seen:
                seen.add(key)
                deduped.append(line)
        if max_lines and len(deduped) > max_lines:
            deduped = deduped[-max_lines:]
        if deduped != lines:
            path.write_text(sanitize_surrogates("\n".join(deduped) + "\n"), encoding="utf-8")

    def append(self, content: str) -> None:
        """Append a user-promoted fact to the curated pocket file."""
        clean = sanitize_surrogates(content.strip())
        path = self.promoted_path
        path.parent.mkdir(parents=True, exist_ok=True)
        key = self.normalize_line(clean)
        if path.exists():
            existing = {
                self.normalize_line(line)
                for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
            }
            if key in existing:
                return
        with path.open("a", encoding="utf-8") as f:
            f.write(f"- {clean}\n")
        self.tidy()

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
