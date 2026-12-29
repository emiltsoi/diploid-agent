"""Pluggable memory backends."""

from __future__ import annotations

import abc
import hashlib
import json
import logging
import os
import re
import tempfile
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from diploid_agent._compat import atomic_replace, safe_dir_name
from diploid_agent.memory_models import MemoryItem
from diploid_agent.sanitize import sanitize_json_value, sanitize_surrogates

logger = logging.getLogger(__name__)


def _atomic_write_text(path: Path, content: str) -> None:
    """Atomically write UTF-8 text to ``path`` with surrogate sanitization."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = sanitize_surrogates(content)
    tmp_path: Path | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(clean)
            f.flush()
            os.fsync(f.fileno())
        atomic_replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


class MemoryBackend(abc.ABC):
    """Pluggable memory store."""

    @abc.abstractmethod
    def health(self) -> bool:
        """Return True if the backend is currently reachable."""

    @abc.abstractmethod
    def retain(self, items: list[MemoryItem]) -> None:
        """Persist one or more items. Must not block the conversation."""

    @abc.abstractmethod
    def recall(
        self,
        query: str,
        *,
        tags: list[str] | None = None,
        kind: str | None = None,
        max_tokens: int = 1500,
    ) -> str:
        """Return relevant context as a string, capped loosely.

        ``tags`` is a scoping hint; ``kind`` is the typed route — a canonical
        class from ``MEMORY_KINDS`` that restricts recall to that class."""

    @abc.abstractmethod
    def stats(self) -> dict[str, Any]:
        """Return backend statistics."""

    def append_system_note(self, text: str) -> None:
        """Append a system/mesh note to the transcript with no assistant reply.

        Backends that do not support direct transcript notes may leave this as a
        no-op; FileMemoryBackend and HindsightMemoryBackend override it.
        """

    def close(self) -> None:
        """Release any resources held by the backend."""

    def _mark_unhealthy(self) -> None:
        with self._health_lock:
            self._health_ok = False
            self._health_checked_at = time.monotonic()

    def file_store(self) -> FileMemoryBackend | None:
        """The file-backed store behind this backend, if any."""
        return None


def _trim_to_section(text: str, limit: int) -> str:
    """Return the first `limit` characters, rounded down to a section break."""
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    candidate = text[:limit]
    last_blank = candidate.rfind("\n\n")
    if last_blank > 0:
        return text[:last_blank]
    last_newline = candidate.rfind("\n")
    if last_newline > 0:
        return text[:last_newline]
    return candidate


def _trim_to_last_section(text: str, limit: int) -> str:
    """Return the last `limit` characters, rounded to a leading section break."""
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    for m in reversed(list(re.finditer(r"\n## ", text))):
        if len(text) - m.start() <= limit:
            return text[m.start() :].lstrip("\n")
    return text[-limit:].lstrip("\n")


class FileMemoryBackend(MemoryBackend):
    """Local-file memory: transcript JSONL + MEMORY.md summaries.

    Recall is a simple keyword search over the transcript, the memory file, and
    its `chat_MEMORY_archive.md` sibling if one exists. This is the fallback and
    the default. It is not semantic, but it never blocks and never requires a
    network.
    """

    def __init__(
        self,
        sessions_root: Path,
        chat_id: str,
        max_chat_memory_chars: int = 8192,
        *,
        read_only: bool = False,
    ):
        self.sessions_root = Path(sessions_root).expanduser()
        self.chat_id = chat_id
        self.max_chat_memory_chars = max_chat_memory_chars
        self.read_only = read_only
        self._transcript_lock = threading.Lock()
        self._transcript_cache: tuple[int, float, int, list[dict[str, Any]]] | None = None
        if not self.read_only:
            self._maybe_migrate_legacy_files()

    def _ensure_writeable(self) -> None:
        if self.read_only:
            raise RuntimeError("file memory backend is read-only")

    def _maybe_migrate_legacy_files(self) -> None:
        """Rename legacy transcript/memory files to the durable chat-ledger names."""
        self._ensure_writeable()
        self._session_dir.mkdir(parents=True, exist_ok=True)
        legacy_transcript = self._session_dir / "transcript.jsonl"
        if legacy_transcript.exists() and not self._transcript_path.exists():
            legacy_transcript.rename(self._transcript_path)
        legacy_memory = self._session_dir / "MEMORY.md"
        if legacy_memory.exists() and not self.memory_path.exists():
            legacy_memory.rename(self.memory_path)

    @property
    def _session_dir(self) -> Path:
        safe = safe_dir_name(self.chat_id)
        return self.sessions_root / safe

    @property
    def _transcript_path(self) -> Path:
        return self._session_dir / "chat_transcript.jsonl"

    @property
    def memory_path(self) -> Path:
        return self._session_dir / "chat_MEMORY.md"

    @property
    def _memory_path(self) -> Path:
        """Alias for ``memory_path`` kept for existing callers."""
        return self.memory_path

    @property
    def _archive_path(self) -> Path:
        return self.memory_path.with_name(
            f"{self.memory_path.stem}_archive{self.memory_path.suffix}"
        )

    def health(self) -> bool:
        return True

    def _mark_unhealthy(self) -> None:
        with self._health_lock:
            self._health_ok = False
            self._health_checked_at = time.monotonic()

    def file_store(self) -> FileMemoryBackend | None:
        return self

    def load_transcript(self) -> list[dict[str, Any]]:
        """Return parsed transcript entries.

        The transcript is append-only, so repeat calls only parse the tail that
        grew since the last call instead of re-parsing the whole file. A file
        that shrank or was rewritten in place (size/identity no longer matches
        the cached tail offset) falls back to a full re-read.
        """
        path = self._transcript_path
        try:
            st = path.stat()
        except OSError:
            return []
        with self._transcript_lock:
            cache = self._transcript_cache
            same_file = cache is not None and cache[2] == st.st_ino
            if same_file and cache[0] == st.st_size and cache[1] == st.st_mtime:
                return list(cache[3])
            if same_file and st.st_size > cache[0]:
                entries = list(cache[3])
                offset = cache[0]
            else:
                entries = []
                offset = 0
            with open(path, "rb") as f:
                f.seek(offset)
                raw = f.read()
            last_nl = raw.rfind(b"\n")
            if last_nl >= 0:
                complete_raw = raw[: last_nl + 1]
                trailing_raw = raw[last_nl + 1 :]
                new_offset = offset + last_nl + 1
            else:
                complete_raw = b""
                trailing_raw = raw
                new_offset = offset
            for line in complete_raw.decode("utf-8", errors="replace").splitlines():
                if line.strip():
                    try:
                        entries.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
            self._transcript_cache = (new_offset, st.st_mtime, st.st_ino, list(entries))
            if trailing_raw.strip():
                try:
                    entries.append(json.loads(trailing_raw.decode("utf-8", errors="replace")))
                except json.JSONDecodeError:
                    pass
            return entries

    def append_transcript(
        self,
        user_message: str,
        assistant_reply: str,
        *,
        external: bool = False,
    ) -> None:
        self._ensure_writeable()
        self._session_dir.mkdir(parents=True, exist_ok=True)
        marker = {"external": True} if external else {}
        with open(self._transcript_path, "a", encoding="utf-8") as f:
            f.write(
                json.dumps({"role": "user", "content": sanitize_surrogates(user_message), **marker})
                + "\n"
            )
            f.write(
                json.dumps(
                    {
                        "role": "assistant",
                        "content": sanitize_surrogates(assistant_reply),
                        **marker,
                    }
                )
                + "\n"
            )

    def append_system_note(self, text: str) -> None:
        """Append a single system/mesh note to the transcript."""
        self._ensure_writeable()
        self._session_dir.mkdir(parents=True, exist_ok=True)
        with open(self._transcript_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"role": "system", "content": sanitize_surrogates(text)}) + "\n")

    def retain(self, items: list[MemoryItem]) -> None:
        """Append memory/summary items to MEMORY.md; turns go to transcript."""
        self._ensure_writeable()
        self._session_dir.mkdir(parents=True, exist_ok=True)
        if not items:
            return
        blocks: list[str] = []
        for item in items:
            if "turn" in item.tags:
                continue
            ts = sanitize_surrogates(item.timestamp)
            tag_str = sanitize_surrogates(", ".join(item.tags))
            content = sanitize_surrogates(item.content)
            blocks.append(f"## {ts} ({tag_str})\n\n{content}\n")
        if blocks:
            with open(self.memory_path, "a", encoding="utf-8") as f:
                f.write("\n".join(blocks) + "\n")

    def load_memory_text(self) -> str:
        path = self.memory_path
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8", errors="replace")

    def _load_memory_text(self) -> str:
        """Alias for ``load_memory_text`` kept for existing callers."""
        return self.load_memory_text()

    def _load_archive_text(self) -> str:
        path = self._archive_path
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8", errors="replace")

    def _keyword_score(self, query: str, text: str) -> float:
        words = [w.lower() for w in re.findall(r"\w+", query) if len(w) > 2]
        if not words:
            return 0.0
        text_lower = text.lower()
        return sum(1 for w in words if w in text_lower) / len(words)

    @staticmethod
    def _block_tags(block: str) -> set[str]:
        """Tags parsed from a ``## <ts> (tag, tag)`` memory block header."""
        if not block.strip():
            return set()
        head = block.lstrip("# ").splitlines()[0]
        m = re.search(r"\(([^()]*)\)\s*$", head)
        if not m:
            return set()
        return {t.strip() for t in m.group(1).split(",") if t.strip()}

    def recall(
        self,
        query: str,
        *,
        tags: list[str] | None = None,
        kind: str | None = None,
        max_tokens: int = 1500,
    ) -> str:
        # max_tokens is a no-op for the file backend; we use the char cap
        # set on construction. `tags` stays a scoping hint (ignored here);
        # `kind` hard-filters retained blocks by their header tags and skips
        # the untagged transcript entirely.
        query = query or "relevant context"

        candidates: list[tuple[str, float]] = []

        if kind is None:
            for entry in self.load_transcript():
                role = entry.get("role", "unknown").capitalize()
                text = f"{role}: {entry.get('content', '')}"
                score = self._keyword_score(query, text)
                if score > 0:
                    candidates.append((text, score))

        memory_text = self.load_memory_text()
        if memory_text:
            for block in memory_text.split("\n## "):
                if block.strip():
                    if kind is not None and kind not in self._block_tags(block):
                        continue
                    score = self._keyword_score(query, block)
                    if score > 0:
                        candidates.append(("Memory:\n" + block, score))

        archive_text = self._load_archive_text()
        if archive_text:
            for block in archive_text.split("\n## "):
                if block.strip():
                    if kind is not None and kind not in self._block_tags(block):
                        continue
                    score = self._keyword_score(query, block) * 0.9
                    if score > 0:
                        candidates.append(("Memory (archive):\n" + block, score))

        candidates.sort(key=lambda x: x[1], reverse=True)
        selected: list[str] = []
        total = 0
        for text, _ in candidates:
            if total + len(text) > self.max_chat_memory_chars:
                break
            selected.append(text)
            total += len(text) + 2

        if not selected:
            return ""

        return "\n\n".join(["Memory from previous turns:"] + selected)

    def stats(self) -> dict[str, Any]:
        transcript = self.load_transcript()
        memory_size = self.memory_path.stat().st_size if self.memory_path.exists() else 0
        archive_size = self._archive_path.stat().st_size if self._archive_path.exists() else 0
        return {
            "backend": "file",
            "transcript_turns": len(transcript) // 2,
            "memory_bytes": memory_size,
            "archive_bytes": archive_size,
        }


class ScopedFileMemoryBackend(FileMemoryBackend):
    """Read-only file memory bound to one exact pre-existing memory root.

    The scoped backend never derives its location through ``sessions_root``,
    ``chat_id``, or ``safe_dir_name``. It binds the resolved root directly so a
    scoped memory server cannot choose another namespace through its API.
    """

    def __init__(self, memory_root: Path, max_chat_memory_chars: int = 8192):
        root = Path(memory_root).expanduser()
        if not root.exists() or not root.is_dir():
            raise ValueError("scoped memory root must be an existing directory")
        self.memory_root = root.resolve()
        super().__init__(
            sessions_root=self.memory_root.parent,
            chat_id=self.memory_root.name,
            max_chat_memory_chars=max_chat_memory_chars,
            read_only=True,
        )
        self._validate_all_scoped_paths()

    def _validate_scoped_path(self, path: Path) -> Path:
        if path.is_symlink():
            raise ValueError(f"scoped memory refuses symlink: {path.name}")
        resolved = path.resolve()
        if not resolved.is_relative_to(self.memory_root):
            raise ValueError(f"scoped memory path escapes root: {path.name}")
        return resolved

    def _validate_all_scoped_paths(self) -> None:
        for path in (self._transcript_path, self.memory_path, self._archive_path):
            self._validate_scoped_path(path)

    def load_transcript(self) -> list[dict[str, Any]]:
        self._validate_scoped_path(self._transcript_path)
        return super().load_transcript()

    def load_memory_text(self) -> str:
        self._validate_scoped_path(self.memory_path)
        return super().load_memory_text()

    def _load_archive_text(self) -> str:
        self._validate_scoped_path(self._archive_path)
        return super()._load_archive_text()

    @property
    def _session_dir(self) -> Path:
        return self.memory_root

    def _ensure_writeable(self) -> None:
        raise RuntimeError("scoped file memory backend is read-only")

    def stats(self) -> dict[str, Any]:
        self._validate_all_scoped_paths()
        stats = super().stats()
        stats["backend"] = "scoped-file"
        stats["read_only"] = True
        return stats

    def scoped_evidence(self) -> dict[str, Any]:
        """Return privacy-minimized shape evidence for this exact memory scope."""
        self._validate_all_scoped_paths()
        stats = self.stats()
        transcript_entries = len(self.load_transcript())
        return {
            "schema": "scoped-file-memory-evidence/v1",
            "backend": "scoped-file",
            "read_only": True,
            "scope_realpath_sha256": hashlib.sha256(
                str(self.memory_root).encode("utf-8")
            ).hexdigest(),
            "transcript_present": self._transcript_path.exists(),
            "memory_present": self.memory_path.exists(),
            "archive_present": self._archive_path.exists(),
            "transcript_entries": transcript_entries,
            "transcript_turns": stats.get("transcript_turns", 0),
            "memory_bytes": stats.get("memory_bytes", 0),
            "archive_bytes": stats.get("archive_bytes", 0),
            "recall_budget_chars": self.max_chat_memory_chars,
            "recall_budget_note": "character-capped; max_tokens is interface-compatible only, not token-precise",
        }


def scoped_file_memory_evidence(memory_root: Path) -> dict[str, Any]:
    """Return privacy-minimized evidence for one exact scoped file memory root."""
    return ScopedFileMemoryBackend(memory_root).scoped_evidence()


class HindsightMemoryBackend(MemoryBackend):
    """Hindsight server backend with local spool and file fallback."""

    def __init__(
        self,
        base_url: str,
        bank: str,
        chat_id: str,
        sessions_root: Path,
        *,
        api_key: str | None = None,
        timeout: float = 30.0,
        max_recall_tokens: int = 1500,
        recall_min_scores: dict[str, float] | None = None,
        prefer_observations: bool = True,
        async_writes: bool = True,
        fallback_to_file: bool = True,
        spool_path: Path | None = None,
        max_chat_memory_chars: int = 8192,
        observation_scope: str = "",
        metrics: Any | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.bank = bank
        self.chat_id = chat_id
        self.api_key = api_key
        self.timeout = timeout
        self.max_recall_tokens = max_recall_tokens
        self.recall_min_scores = recall_min_scores or {}
        self.prefer_observations = prefer_observations
        self.async_writes = async_writes
        self.fallback_to_file = fallback_to_file
        self.max_chat_memory_chars = max_chat_memory_chars
        self.metrics = metrics
        if observation_scope == "chat":
            self._observation_scopes: Any = [[f"chat:{chat_id}"]]
        elif observation_scope == "shared":
            self._observation_scopes = "shared"
        else:
            self._observation_scopes = None

        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=timeout,
            headers=self._auth_headers(),
        )

        safe = safe_dir_name(self.chat_id)
        session_dir = Path(sessions_root).expanduser() / safe
        session_dir.mkdir(parents=True, exist_ok=True)
        self._spool_path = spool_path or session_dir / "hindsight-pending-retain.jsonl"
        self._dead_letter_path = self._spool_path.with_name("hindsight-dead-letter.jsonl")
        self._spool_lock = threading.Lock()
        # Serializes whole flush passes so only one pass runs at a time while
        # _spool_lock stays held only for the short file read/rewrite.
        self._flush_lock = threading.Lock()
        self._dead_letter_lock = threading.Lock()
        self._health_lock = threading.Lock()
        self._health_checked_at = 0.0
        self._health_ok = False
        # The chat transcript is harness-owned durable state independent of the
        # recall fallback. Keep a file-backed transcript mirror even when the
        # operator disables file-memory recall fallback; ``file_store()`` still
        # exposes the fallback only, preserving that configuration contract.
        self._transcript_store = FileMemoryBackend(sessions_root, chat_id, max_chat_memory_chars)
        self._fallback = self._transcript_store if fallback_to_file else None

    def _auth_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["authorization"] = self.api_key
        return headers

    def _bank_url(self, *parts: str) -> str:
        return f"{self.base_url}/v1/default/{'/'.join(parts)}".rstrip("/")

    _HEALTH_CACHE_SECONDS = 15.0

    def health(self) -> bool:
        """Return reachability, cached briefly so recall does not pay 2 HTTP/req.

        Uses the pooled client (which carries auth headers); a stale answer is
        at most ``_HEALTH_CACHE_SECONDS`` old in either direction.
        """
        with self._health_lock:
            if (
                self._health_checked_at
                and time.monotonic() - self._health_checked_at < self._HEALTH_CACHE_SECONDS
            ):
                return self._health_ok
            self._health_checked_at = time.monotonic()
            try:
                resp = self._client.get("/health", timeout=5.0)
                self._health_ok = resp.status_code == 200
            except Exception as exc:  # noqa: BLE001
                logger.debug("Hindsight health check failed: %s", exc)
                self._health_ok = False
            return self._health_ok

    def _mark_unhealthy(self) -> None:
        with self._health_lock:
            self._health_ok = False
            self._health_checked_at = time.monotonic()

    def file_store(self) -> FileMemoryBackend | None:
        return self._fallback

    def load_transcript(self) -> list[dict[str, Any]]:
        """Load the local transcript mirror used for restart reconciliation."""
        return self._transcript_store.load_transcript()

    def append_transcript(
        self,
        user_message: str,
        assistant_reply: str,
        *,
        external: bool = False,
    ) -> None:
        """Append a turn to the local mirror and queue it for Hindsight recall.

        Normal diploid turns are retained through ``MemoryManager.record_turn``;
        this direct transcript interface is needed when restart reconciliation
        adopts a turn driven outside diploid. The local JSONL mirror is the
        transcript of record, while the retained pair keeps the adopted turn
        visible to healthy Hindsight recall as well as file fallback recall.
        """
        self._transcript_store.append_transcript(user_message, assistant_reply, external=external)
        tags = ["turn", f"chat:{self.chat_id}"]
        if external:
            tags.append("external")
        item = MemoryItem(
            content=f"User: {user_message}\n\nAssistant: {assistant_reply}",
            context="external_turn" if external else "transcript",
            metadata={
                "role": "external_pair" if external else "transcript_pair",
                "chat_id": self.chat_id,
                "external": external,
            },
            tags=tags,
        )
        self.retain([item])

    def _flush_spool(self) -> None:
        if not self._spool_path.exists():
            return
        if not self.health():
            return
        if not self._flush_lock.acquire(blocking=False):
            # Another flush pass is in flight. The spool is durable and the
            # next retain/append retries, so callers must not queue behind a
            # slow Hindsight.
            return
        try:
            with self._spool_lock:
                lines = self._spool_path.read_text(encoding="utf-8", errors="replace").splitlines(
                    keepends=True
                )
            if not lines:
                return

            # Process in batches of 20. The network round-trips run outside
            # _spool_lock so a slow server cannot stall _spool() appends.
            flushed: set[int] = set()
            for i in range(0, len(lines), 20):
                batch_lines = lines[i : i + 20]
                batch_entries: list[tuple[int, dict[str, Any]]] = []
                for offset, line in enumerate(batch_lines):
                    idx = i + offset
                    try:
                        parsed = json.loads(line)
                    except json.JSONDecodeError:
                        flushed.add(idx)
                        self._dead_letter({"raw": line.rstrip("\n")}, reason="malformed_json")
                        logger.warning("Quarantining malformed spooled Hindsight line %d", idx)
                        continue
                    if not isinstance(parsed, dict):
                        flushed.add(idx)
                        self._dead_letter({"raw": line.rstrip("\n")}, reason="non_object_json")
                        logger.warning("Quarantining non-object spooled Hindsight line %d", idx)
                        continue
                    batch_entries.append((idx, parsed))
                if not batch_entries:
                    continue

                # Validate each spooled payload and dead-letter anything that has
                # become permanently unprocessable (e.g. empty content after edits).
                valid_entries: list[tuple[int, dict[str, Any]]] = []
                for idx, payload in batch_entries:
                    ok, reason = self._validate_hindsight_item(payload)
                    if ok:
                        valid_entries.append((idx, payload))
                    else:
                        flushed.add(idx)
                        self._dead_letter(payload, reason=f"validation: {reason}")
                        logger.warning(
                            "Rejecting spooled Hindsight item %s: %s",
                            payload.get("document_id"),
                            reason,
                        )

                if not valid_entries:
                    continue

                valid_payloads = [payload for _, payload in valid_entries]
                try:
                    self._post_payloads(valid_payloads)
                    # _post_payloads returns without raising on 4xx or success.
                    # Either way the batch should not be retried.
                    flushed.update(idx for idx, _ in valid_entries)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Hindsight flush batch failed: %s", exc)
                    break

            if flushed:
                # _flush_lock serializes passes and _spool() only appends, so
                # the snapshot indices still address the same lines; anything
                # appended mid-flush sits past them and is preserved.
                with self._spool_lock:
                    if self._spool_path.exists():
                        current = self._spool_path.read_text(
                            encoding="utf-8", errors="replace"
                        ).splitlines(keepends=True)
                        remaining = [line for i, line in enumerate(current) if i not in flushed]
                        _atomic_write_text(self._spool_path, "".join(remaining))
        finally:
            self._flush_lock.release()

    def _spool(self, items: list[MemoryItem]) -> None:
        with self._spool_lock, open(self._spool_path, "a", encoding="utf-8") as f:
            f.writelines(
                json.dumps(sanitize_json_value(item.to_hindsight())) + "\n" for item in items
            )

    def _dead_letter(self, item: dict[str, Any], *, reason: str) -> None:
        """Write an unprocessable item to a dead-letter spool for inspection."""
        entry = {
            "timestamp": datetime.now(UTC).isoformat(),
            "reason": sanitize_surrogates(reason),
            "item": sanitize_json_value(item),
        }
        with self._dead_letter_lock, open(self._dead_letter_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, default=str) + "\n")

    @staticmethod
    def _validate_hindsight_item(item: dict[str, Any]) -> tuple[bool, str]:
        """Return (valid, reason_or_empty) for a Hindsight payload item."""
        content = item.get("content")
        if not content or not str(content).strip():
            return False, "empty content"
        if len(str(content)) > 100_000:
            return False, "content too large"
        return True, ""

    def _partition_items(
        self, items: list[MemoryItem]
    ) -> tuple[list[MemoryItem], list[MemoryItem]]:
        """Partition items into valid and rejected for Hindsight."""
        valid: list[MemoryItem] = []
        rejected: list[MemoryItem] = []
        for item in items:
            payload = item.to_hindsight()
            ok, reason = self._validate_hindsight_item(payload)
            if ok:
                valid.append(item)
            else:
                rejected.append(item)
                logger.warning(
                    "Rejecting Hindsight item %s: %s",
                    payload.get("document_id"),
                    reason,
                )
                self._dead_letter(payload, reason=f"validation: {reason}")
        return valid, rejected

    def _post_payloads(self, payloads: list[dict[str, Any]]) -> None:
        """POST Hindsight payloads, handling 4xx, 5xx, and network errors."""
        if not payloads:
            return

        if self._observation_scopes is not None:
            for payload in payloads:
                payload.setdefault("observation_scopes", self._observation_scopes)

        body = {"items": payloads, "async": self.async_writes}
        try:
            resp = self._client.post(
                self._bank_url("banks", self.bank, "memories"),
                json=body,
                timeout=self.timeout,
            )
            if 400 <= resp.status_code < 500 and resp.status_code != 429:
                # Payload rejected by the server. Move the batch to the dead-letter
                # spool so it is not retried forever.
                logger.error(
                    "Hindsight rejected retain batch: %s - %s", resp.status_code, resp.text
                )
                if self.metrics is not None:
                    self.metrics.inc(
                        "hindsight_retain_failures_total", reason=f"{resp.status_code}"
                    )
                for payload in payloads:
                    self._dead_letter(payload, reason=f"{resp.status_code}")
                return
            if resp.status_code < 300 and resp.json().get("success"):
                if self.metrics is not None:
                    self.metrics.inc("hindsight_retain_total")
                return
            # 5xx, 429, or a 2xx with success=False are all transient.
            self._mark_unhealthy()
            logger.warning("Hindsight retain returned %s, will retry", resp.status_code)
            raise RuntimeError(f"Hindsight retain returned {resp.status_code}")
        except httpx.HTTPStatusError as exc:
            if 500 <= exc.response.status_code < 600:
                # Transient server error; leave in spool for retry.
                self._mark_unhealthy()
                logger.warning("Hindsight retain failed (5xx): %s", exc)
                if self.metrics is not None:
                    self.metrics.inc("hindsight_retain_failures_total", reason="5xx")
                raise
            if exc.response.status_code == 429:
                self._mark_unhealthy()
                logger.warning("Hindsight rate limit: %s", exc)
                if self.metrics is not None:
                    self.metrics.inc("hindsight_retain_failures_total", reason="429")
                raise
            # Treat other 4xx as a permanent payload error.
            logger.error("Hindsight rejected retain batch: %s", exc)
            if self.metrics is not None:
                self.metrics.inc(
                    "hindsight_retain_failures_total",
                    reason=f"{exc.response.status_code}",
                )
            for payload in payloads:
                self._dead_letter(payload, reason=f"{exc.response.status_code}")
        except httpx.RequestError:
            self._mark_unhealthy()
            logger.warning("Hindsight retain request failed (network)")
            if self.metrics is not None:
                self.metrics.inc("hindsight_retain_failures_total", reason="network")
            raise

    def retain(self, items: list[MemoryItem]) -> None:
        if not items:
            return

        # Validate and dead-letter any malformed items before spooling the valid ones.
        valid, rejected = self._partition_items(items)
        if rejected and self.metrics is not None:
            self.metrics.inc("hindsight_retain_rejected_total")

        # Always spool first so the data is durable locally, then try to flush.
        if valid:
            self._spool(valid)
        try:
            self._flush_spool()
        except Exception as exc:  # noqa: BLE001
            # Spool will be retried on the next call.
            logger.debug("Hindsight flush spool failed (will retry): %s", exc)

    def recall(
        self,
        query: str,
        *,
        tags: list[str] | None = None,
        kind: str | None = None,
        max_tokens: int = 1500,
    ) -> str:
        if not self.health():
            if self._fallback:
                return self._fallback.recall(query, tags=tags, kind=kind, max_tokens=max_tokens)
            return ""

        body: dict[str, Any] = {
            "query": query,
            "max_tokens": max_tokens,
            "prefer_observations": self.prefer_observations,
            "types": ["world", "experience", "observation"],
        }
        merged_tags = list(tags or [])
        if kind:
            merged_tags.append(kind)
        if merged_tags:
            body["tags"] = merged_tags
            # `kind` is restrictive — every listed tag must match so the
            # recall returns only that class. Servers without "all" support
            # 4xx here and fall through to the file fallback, which honors
            # kind natively.
            body["tags_match"] = "all" if kind else "any"
        if self.recall_min_scores:
            body["min_scores"] = self.recall_min_scores

        try:
            resp = self._client.post(
                self._bank_url("banks", self.bank, "memories", "recall"),
                json=body,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            results = data.get("results", [])
            snippets = [r.get("text", "") for r in results if r.get("text")]
            text = "\n\n".join(snippets)
            if text:
                return f"Memory from previous turns:\n\n{text}"
            return ""
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code >= 500 or exc.response.status_code == 429:
                self._mark_unhealthy()
            logger.warning("Hindsight recall failed: %s", exc)
            if self._fallback:
                return self._fallback.recall(query, tags=tags, kind=kind, max_tokens=max_tokens)
            return ""
        except httpx.RequestError as exc:
            self._mark_unhealthy()
            logger.warning("Hindsight recall failed: %s", exc)
            if self._fallback:
                return self._fallback.recall(query, tags=tags, kind=kind, max_tokens=max_tokens)
            return ""
        except Exception as exc:  # noqa: BLE001
            logger.warning("Hindsight recall failed: %s", exc)
            if self._fallback:
                return self._fallback.recall(query, tags=tags, kind=kind, max_tokens=max_tokens)
            return ""

    def stats(self) -> dict[str, Any]:
        try:
            resp = self._client.get(
                self._bank_url("banks", self.bank, "stats"),
                timeout=self.timeout,
            )
            if resp.status_code < 300:
                return {"backend": "hindsight", **resp.json()}
        except Exception as exc:  # noqa: BLE001
            logger.warning("Hindsight stats failed: %s", exc)
        return {"backend": "hindsight", "reachable": False}

    def append_system_note(self, text: str) -> None:
        """Append a note to the local transcript and queue it for hindsight."""
        self._transcript_store.append_system_note(text)
        item = MemoryItem(
            content=text,
            context="system",
            tags=["system_note", f"chat:{self.chat_id}"],
        )
        valid, _rejected = self._partition_items([item])
        if valid:
            self._spool(valid)
            try:
                self._flush_spool()
            except Exception as exc:  # noqa: BLE001
                # Spool is durable; the next retain/flush retries delivery.
                logger.debug("Hindsight system-note flush failed (will retry): %s", exc)

    def close(self) -> None:
        with self._flush_lock:
            self._client.close()
