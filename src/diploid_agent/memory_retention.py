"""Turn-retain buffer for the conversational harness.

``TurnRetainBuffer`` batches per-turn user/assistant pairs into retained
documents so the backend's fact extraction sees cross-turn context. The
buffer is persisted to disk so a restart does not lose unflushed turns.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from diploid_agent._compat import atomic_replace
from diploid_agent.memory_models import MemoryItem
from diploid_agent.sanitize import sanitize_json_value, sanitize_surrogates

logger = logging.getLogger(__name__)

_BUNDLE_SEP = "\n\n---\n\n"
_DEFAULT_MAX_BUNDLE_CHARS = 80_000


class TurnRetainBuffer:
    """Buffer turn pairs and flush them to the retain backend in bundles.

    A session boundary always flushes first so a bundle never spans two ACP
    sessions. On flush failure the buffer (and its backing file) is kept so
    the next append or a restart retries instead of dropping turns.
    """

    def __init__(
        self,
        path: Path,
        retain: Callable[[list[MemoryItem]], None],
        *,
        bundle_turns: int,
        chat_id: str,
        persona_name: str,
        max_bundle_chars: int = _DEFAULT_MAX_BUNDLE_CHARS,
    ) -> None:
        self._path = path
        self._retain = retain
        self._bundle_turns = bundle_turns
        self._chat_id = chat_id
        self._persona_name = persona_name
        self._max_bundle_chars = max_bundle_chars
        self.entries: list[dict[str, Any]] = []

    def load(self) -> None:
        """Reload turn pairs buffered before a restart so they are not lost."""
        path = self._path
        if not path.exists():
            return
        try:
            for line_no, line in enumerate(
                path.read_text(encoding="utf-8", errors="replace").splitlines(),
                start=1,
            ):
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    logger.warning(
                        "Skipping malformed JSON line %d in retain buffer %s", line_no, path
                    )
                    continue
                if not isinstance(entry, dict):
                    logger.warning("Skipping non-object line %d in retain buffer %s", line_no, path)
                    continue
                content = entry.get("content")
                session = entry.get("session")
                turn = entry.get("turn")
                has_bad_speaker = any(
                    k in entry and not isinstance(entry[k], str) for k in ("user", "assistant")
                )
                if (
                    not isinstance(content, str)
                    or not content
                    or not isinstance(session, int)
                    or isinstance(session, bool)
                    or not isinstance(turn, int)
                    or isinstance(turn, bool)
                    or has_bad_speaker
                ):
                    logger.warning(
                        "Skipping malformed entry at line %d in retain buffer %s",
                        line_no,
                        path,
                    )
                    continue
                self.entries.append(entry)
        except OSError:
            logger.warning("Could not read retain buffer %s", path)

    def write(self) -> None:
        """Persist the pending buffer atomically; remove the file when it is empty."""
        path = self._path
        tmp_path: Path | None = None
        try:
            if self.entries:
                path.parent.mkdir(parents=True, exist_ok=True)
                payload = "".join(json.dumps(sanitize_json_value(e)) + "\n" for e in self.entries)
                fd, tmp_name = tempfile.mkstemp(
                    dir=path.parent,
                    prefix=f".{path.name}.",
                    suffix=".tmp",
                )
                tmp_path = Path(tmp_name)
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(payload)
                    f.flush()
                    os.fsync(f.fileno())
                atomic_replace(tmp_path, path)
                tmp_path = None
            elif path.exists():
                path.unlink()
        except OSError:
            logger.warning("Could not persist retain buffer %s", path)
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass

    def append(
        self,
        content: str,
        *,
        turn_number: int,
        session_number: int,
        model: str,
        context: str | None = None,
    ) -> None:
        """Buffer a turn pair and flush when the bundle count or char cap is reached."""
        content = sanitize_surrogates(content)
        if self.entries and self.entries[0]["session"] != session_number:
            self.flush()
        elif self.entries:
            sep_len = len(_BUNDLE_SEP)
            projected = (
                sum(len(e["content"]) for e in self.entries)
                + sep_len * len(self.entries)
                + len(content)
            )
            if projected > self._max_bundle_chars:
                self.flush()
        self.entries.append(
            {
                "content": content,
                "turn": turn_number,
                "session": session_number,
                "model": model,
                "context": context,
                "timestamp": datetime.now(UTC).isoformat(),
            }
        )
        if len(self.entries) >= max(1, self._bundle_turns):
            self.flush()
        else:
            self.write()

    def flush(self) -> None:
        """Retain buffered turn pairs, one document per same-session char-capped run.

        Normally the buffer holds a single session's pairs; mixed runs can only
        appear after a flush failure at a session boundary, and are split back
        into per-session documents here. Runs exceeding ``max_bundle_chars`` are
        also split so a bundle never exceeds backend size limits.
        """
        sep_len = len(_BUNDLE_SEP)
        while self.entries:
            session = self.entries[0]["session"]
            end = 0
            total_chars = 0
            while end < len(self.entries) and self.entries[end]["session"] == session:
                entry_len = len(self.entries[end]["content"])
                next_chars = total_chars + (sep_len if end > 0 else 0) + entry_len
                if end > 0 and next_chars > self._max_bundle_chars:
                    break
                total_chars = next_chars
                end += 1
            entries = self.entries[:end]
            turns = [e["turn"] for e in entries]
            bundled = len(entries) > 1
            if bundled:
                document_id = f"turns-{self._chat_id}-{session:06d}-{turns[0]:06d}-{turns[-1]:06d}"
                role = "pair_bundle"
            else:
                document_id = f"turn-{self._chat_id}-{session:06d}-{turns[0]:06d}"
                role = "pair"
            context = next((e.get("context") for e in entries if e.get("context")), None)
            item = MemoryItem(
                content=_BUNDLE_SEP.join(e["content"] for e in entries),
                context=context,
                timestamp=entries[-1].get("timestamp") or datetime.now(UTC).isoformat(),
                document_id=document_id,
                session_number=session,
                metadata={
                    "role": role,
                    "chat_id": self._chat_id,
                    "persona": self._persona_name,
                    "model": entries[-1].get("model"),
                    "turn": turns[-1],
                    "turns": turns,
                    "session": session,
                },
                tags=[
                    "turn",
                    f"chat:{self._chat_id}",
                    f"session:{session}",
                    f"persona:{self._persona_name}",
                ],
            )
            try:
                self._retain([item])
            except Exception as exc:  # noqa: BLE001
                # Keep the buffer and its backing file so the next record_turn
                # or a restart retries instead of dropping the turns.
                logger.warning(
                    "Retain flush failed; keeping %d buffered turns: %s",
                    len(self.entries),
                    exc,
                )
                self.write()
                return
            del self.entries[:end]
        self.write()
