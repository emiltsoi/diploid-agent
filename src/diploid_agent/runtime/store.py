"""ChatSessionStore: persistence for the chat registry and session archive."""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from diploid_agent._compat import atomic_replace, fsync_dir, safe_dir_name
from diploid_agent.models import ChatState, SessionRecord

if TYPE_CHECKING:
    import threading
    from collections.abc import Callable

    from diploid_agent.config import Config
    from diploid_agent.context import ContextBuilder
    from diploid_agent.plugins import PluginManager


logger = logging.getLogger(__name__)

# This set is intentionally keyed by file name, not full path. Durable files are
# expected to live at the root of each session directory, and that convention is
# enforced by copy_session_dir. This is a known limitation/acceptance.
_CHAT_DURABLE_FILES = {
    "chat_transcript.jsonl",
    "chat_events.jsonl",
    "chat_MEMORY.md",
    "chat_PROMOTED.md",
    "chat_self_state.md",
    "chat_open_items.jsonl",
    "chat_body_state.json",
    "hindsight-pending-retain.jsonl",
    "manual-folds",
}


def load_message_registry(path: Path) -> dict[int, dict[str, Any]]:
    """Parse a ``telegram_messages.jsonl`` registry, ignoring malformed lines."""
    if not path.exists():
        return {}
    entries: dict[int, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        message_id = entry.get("message_id")
        if message_id is not None:
            entries[message_id] = entry
    return entries


class ChatSessionStore:
    """Persistence for the chat registry, session archive, and chat state."""

    def __init__(
        self,
        *,
        sessions_root: Path,
        store_path: Path,
        lock: threading.RLock,
        config: Config,
        plugins_fn: Callable[[], PluginManager],
        context_builder_fn: Callable[[], ContextBuilder],
        manual_fold_control_plane_parents: dict[str, tuple[object, SessionRecord]] | None = None,
    ) -> None:
        self.sessions_root = sessions_root
        self.store_path = store_path
        self._lock = lock
        self.config = config
        # Late-bound: PluginManager and ContextBuilder are constructed after
        # this store, so they are resolved through callables.
        self._plugins_fn = plugins_fn
        self._context_builder_fn = context_builder_fn
        self._store: dict[str, ChatState] = {}
        self._manual_fold_control_plane_parents = (
            manual_fold_control_plane_parents
            if manual_fold_control_plane_parents is not None
            else {}
        )

    @property
    def _plugins(self) -> Any:
        return self._plugins_fn()

    @property
    def context_builder(self) -> Any:
        return self._context_builder_fn()

    @property
    def states(self) -> dict[str, ChatState]:
        """Shared chat-state registry handed to sibling runtime components.

        The dict is mutable state guarded by ``self._lock``; readers iterate
        it directly and mutators hold the lock.
        """
        return self._store

    # ---------------------------------------------------------------- load/save

    def load_store(self) -> None:
        if not self.store_path.exists():
            return
        for line in self.store_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                record = SessionRecord.from_dict(json.loads(line))
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
            state = self._store.setdefault(record.chat_id, ChatState())
            state.sessions[record.session_number] = record
            state.next_session_number = max(state.next_session_number, record.session_number + 1)

    def append_record(self, record: SessionRecord) -> None:
        with self._lock:
            self.store_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.store_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record.to_dict(), default=str) + "\n")

    def compact_store(self) -> None:
        """Rewrite the store without pruning churn; called after pruning."""
        with self._lock:
            self.store_path.parent.mkdir(parents=True, exist_ok=True)
            lines = []
            for state in self._store.values():
                for record in state.sessions.values():
                    lines.append(json.dumps(record.to_dict(), default=str) + "\n")
            fd, tmp_name = tempfile.mkstemp(
                prefix=f".{self.store_path.name}.",
                suffix=".tmp",
                dir=self.store_path.parent,
            )
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write("".join(lines))
                    f.flush()
                    os.fsync(f.fileno())
                atomic_replace(tmp_path, self.store_path)
                fsync_dir(self.store_path.parent)
            finally:
                tmp_path.unlink(missing_ok=True)

    # ---------------------------------------------------------------- session dirs

    def chat_dir(self, chat_id: str) -> Path:
        safe = safe_dir_name(chat_id)
        root = self.sessions_root.resolve()
        candidate = (root / safe).resolve()
        if not candidate.is_relative_to(root) or candidate == root:
            raise ValueError(f"chat_id resolves outside sessions_root: {chat_id!r}")
        return self.sessions_root / safe

    def telegram_message_registry_path(self, chat_id: str) -> Path:
        return self.chat_dir(chat_id) / "telegram_messages.jsonl"

    def load_telegram_message_registry(self, chat_id: str) -> dict[int, dict[str, Any]]:
        return load_message_registry(self.telegram_message_registry_path(chat_id))

    def archive_dir(self, chat_id: str, session_number: int) -> Path:
        return self.chat_dir(chat_id) / ".archive" / str(session_number)

    def durable_file_names(self) -> set[str]:
        names = set(_CHAT_DURABLE_FILES)
        names.update(self._plugins.durable_files())
        return names

    def copy_session_dir(self, source: Path, target: Path) -> None:
        if source == target:
            return
        durable = self.durable_file_names()
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            for item in target.iterdir():
                if item.name in durable or item.name == ".archive":
                    continue
                if item.is_dir():
                    shutil.rmtree(item)
                else:
                    item.unlink()
        else:
            target.mkdir(parents=True, exist_ok=True)
        for item in source.iterdir():
            if item.name in durable or item.name == ".archive":
                continue
            if item.suffix == ".lock":
                # Mutex files are runtime state, not session data. Skipping
                # also matters on Windows: a held lock can't be copied.
                continue
            dest = target / item.name
            if item.is_dir():
                if dest.exists():
                    shutil.rmtree(dest)
                shutil.copytree(item, dest, dirs_exist_ok=True)
            else:
                shutil.copy2(item, dest)

    def archive_active_session(self, chat_id: str, record: SessionRecord) -> None:
        """Copy the active directory into the archive for `record`."""
        active_dir = self.chat_dir(chat_id)
        archive = self.archive_dir(chat_id, record.session_number)
        if active_dir.exists() and any(active_dir.iterdir()):
            self.copy_session_dir(active_dir, archive)

    def clear_active_session(self, chat_id: str) -> None:
        active_dir = self.chat_dir(chat_id)
        if not active_dir.exists():
            active_dir.mkdir(parents=True, exist_ok=True)
            return
        durable = self.durable_file_names()
        for item in active_dir.iterdir():
            if item.name in durable or item.name in (".archive", ".snapshots"):
                continue
            if item.suffix == ".lock":
                # Leave mutex files: unlinking a held lock breaks exclusion
                # for the next opener (POSIX) and simply fails (Windows).
                continue
            if item.is_dir():
                shutil.rmtree(item)
            else:
                item.unlink()

    # ---------------------------------------------------------------- active state

    def chat_state(self, chat_id: str) -> ChatState:
        with self._lock:
            return self._store.setdefault(chat_id, ChatState())

    def active_record(self, chat_id: str) -> SessionRecord | None:
        with self._lock:
            state = self._store.get(chat_id)
            if state is None or not state.sessions:
                return None
            active = [record for record in state.sessions.values() if not record.manual_folded]
            if not active:
                return None
            return max(active, key=lambda r: r.updated_at)

    def set_manual_fold_control_plane_parent(self, chat_id: str, record: SessionRecord) -> object:
        """Scope a folded source record and return this scope's ownership token."""
        token = object()
        with self._lock:
            self._manual_fold_control_plane_parents[chat_id] = (token, record)
        return token

    def clear_manual_fold_control_plane_parent(self, chat_id: str, token: object) -> None:
        """Clear a scoped control-plane parent only when the token still owns it."""
        with self._lock:
            existing = self._manual_fold_control_plane_parents.get(chat_id)
            if existing is not None and existing[0] is token:
                self._manual_fold_control_plane_parents.pop(chat_id, None)

    def manual_fold_control_plane_parent(self, chat_id: str) -> SessionRecord | None:
        with self._lock:
            scoped = self._manual_fold_control_plane_parents.get(chat_id)
            return scoped[1] if scoped is not None else None

    def control_plane_record(self, chat_id: str) -> SessionRecord | None:
        """Return the record that should supply per-chat control-plane state.

        Ordinary active records win. A folded source record applies only while
        a validated manual-fold boundary turn explicitly scopes it; it never
        becomes resumable or active for ordinary session selection.
        """
        active = self.active_record(chat_id)
        if active is not None:
            return active
        return self.manual_fold_control_plane_parent(chat_id)

    def next_session_number(self, chat_id: str) -> int:
        with self._lock:
            state = self.chat_state(chat_id)
            number = state.next_session_number
            state.next_session_number = number + 1
            return number

    def generate_label(self, chat_id: str, user_message: str) -> str:
        """Auto-generate a short label from the first user message."""
        return self.context_builder.generate_label(chat_id, user_message)

    # ---------------------------------------------------------------- pruning

    def _protected_manual_fold_session_numbers(self, chat_id: str) -> tuple[set[int], bool]:
        """Return ``(protected_session_numbers, protect_all_manual_folded)`` for a chat.

        A valid ``pending.json`` protects its source session number; an
        unreadable/corrupt ``pending.json`` protects all ``manual_folded``
        records so operator recovery is never broken by premature pruning.
        """
        from diploid_agent.manual_fold import (
            ManualFoldError,
            pending_path,
            read_pending_restoration,
        )

        marker = pending_path(self.chat_dir(chat_id))
        if not marker.exists():
            return set(), False
        try:
            pending = read_pending_restoration(self.chat_dir(chat_id))
        except (ManualFoldError, OSError, ValueError):
            return set(), True
        if pending is None:
            return set(), False
        return {pending.source_session_number}, False

    def prune_chat(self, chat_id: str) -> None:
        """Delete archived sessions older than the prune window."""
        if not self.config.harness.session_prune_enabled:
            return
        protected_manual_folds, protect_all_manual_folded = (
            self._protected_manual_fold_session_numbers(chat_id)
        )
        cutoff = time.time() - (self.config.harness.session_prune_days * 86400)
        with self._lock:
            state = self.chat_state(chat_id)
            active = self.active_record(chat_id)
            to_remove: list[int] = []
            for number, record in state.sessions.items():
                if active and number == active.session_number:
                    continue
                if record.manual_folded and (
                    protect_all_manual_folded or number in protected_manual_folds
                ):
                    continue
                if record.updated_at >= cutoff:
                    continue
                to_remove.append(number)
            for number in to_remove:
                del state.sessions[number]
        for number in to_remove:
            archive = self.archive_dir(chat_id, number)
            if archive.exists():
                shutil.rmtree(archive)

    def prune_and_compact(self, chat_id: str) -> None:
        if self.config.harness.session_prune_enabled:
            self.prune_chat(chat_id)
            self.compact_store()

    def prune_all(self) -> None:
        if not self.config.harness.session_prune_enabled:
            return
        with self._lock:
            chat_ids = list(self._store.keys())
        for chat_id in chat_ids:
            self.prune_chat(chat_id)
        self.compact_store()
