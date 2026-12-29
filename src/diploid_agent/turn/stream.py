"""Per-turn ACP stream callbacks.

``TurnStream`` holds the ``on_chunk``/``on_update`` callbacks handed to the
engine for a single turn. It updates the ``ActiveTurn`` buffer (message text,
thought text, tool-call side effects), notifies the turn's condition, and
emits ``on_partial`` plugin hooks. Previously these closures were copied
between ``TurnProcess.process`` and ``TurnDispatch.continue_turn``.
"""

from __future__ import annotations

import time
from typing import Any

from diploid_agent.models import PartialTurn

MAX_SIDE_EFFECTS = 32
MAX_INPUT_VALUE_CHARS = 80


def _compact_input_value(
    value: Any, *, max_chars: int = MAX_INPUT_VALUE_CHARS, depth: int = 0
) -> Any:
    """Recursively truncate/stringify rawInput values for compact breadcrumbs."""
    if value is None or isinstance(value, (int, float, bool)):
        return value
    if isinstance(value, str):
        return value[:max_chars]
    if depth >= 3:
        return str(value)[:max_chars]
    if isinstance(value, dict):
        return {
            str(k)[:40]: _compact_input_value(v, max_chars=max_chars, depth=depth + 1)
            for k, v in list(value.items())[:6]
        }
    if isinstance(value, (list, tuple)):
        return [
            _compact_input_value(v, max_chars=max_chars, depth=depth + 1) for v in list(value)[:6]
        ]
    return str(value)[:max_chars]


class TurnStream:
    """Stream callbacks for one in-flight turn on one chat."""

    def __init__(self, runtime: Any, chat_id: str) -> None:
        self._runtime = runtime
        self._chat_id = chat_id
        # toolCallId → composed title learned from an earlier update's
        # rawInput; tool_call_update chunks don't repeat rawInput (or
        # kind), so the title would flap back to the terminal id without
        # the memory.
        self._tool_commands: dict[str, str] = {}

    def _maybe_emit_partial(self) -> None:
        with self._runtime._lock:
            a = self._runtime._active_turns.get(self._chat_id)
            if a is None:
                return
            record = self._runtime.active_record(self._chat_id)
            partial = PartialTurn.from_active(a, record)
        self._runtime._plugins.on_partial(self._chat_id, partial)

    def on_chunk(self, text: str) -> None:
        with self._runtime._lock:
            a = self._runtime._active_turns.get(self._chat_id)
            if a:
                a.append_full_text(text)
                a.recompute_message_text()
        if a:
            with a._condition:
                a._condition.notify_all()
        self._maybe_emit_partial()

    def on_update(self, update: dict[str, Any]) -> None:
        session_update = update.get("sessionUpdate")
        if session_update in ("tool_call", "tool_call_update"):
            with self._runtime._lock:
                a = self._runtime._active_turns.get(self._chat_id)
                if a:
                    raw_content = update.get("content") or {}
                    if isinstance(raw_content, list):
                        content = {}
                        for item in raw_content:
                            if isinstance(item, dict):
                                content = item
                                break
                    elif isinstance(raw_content, dict):
                        content = raw_content
                    else:
                        content = {}
                    # ACP carries title/kind/status/toolCallId at the top
                    # level of the update; content is the content-block
                    # array. Check top level first, content as fallback.
                    title = (
                        update.get("title")
                        or update.get("kind")
                        or update.get("toolCallId")
                        or content.get("title")
                        or "tool"
                    )
                    status = update.get("status") or content.get("status") or "running"
                    # Exec titles are terminal ids ("exec:0#hash"); prefer the
                    # real command line from rawInput when the tool provides it.
                    raw_input = update.get("rawInput")
                    call_id = update.get("toolCallId")
                    command = None
                    if isinstance(raw_input, dict):
                        for key in ("command", "CommandLine", "commandLine", "cmd"):
                            cmd = raw_input.get(key)
                            if isinstance(cmd, str) and cmd.strip():
                                command = cmd.strip()
                                break
                    remembered = (
                        self._tool_commands.get(call_id) if isinstance(call_id, str) else None
                    )
                    if command:
                        title = f"{update.get('kind') or 'exec'}: {command}"
                    elif remembered:
                        title = remembered
                    # Updates carry no title/kind — remember the resolved
                    # title so later chunks don't fall back to the call id.
                    if isinstance(call_id, str) and call_id and title != call_id:
                        self._tool_commands[call_id] = title
                    now = time.time()
                    composed = f"{title} ({status})"[:160]
                    # Notify only when the displayed string actually changes:
                    # progress chunks with the same title+status compose the
                    # same line and would only spam long-poll wakes.
                    changed = composed != a.last_side_effect
                    if changed:
                        a.last_side_effect = composed
                        a.last_side_effect_at = now
                    # Record rawInput keys so breadcrumbs reveal which fields
                    # the agent actually emits when our guesses miss.
                    entry: dict[str, Any] = {
                        "title": title[:160],
                        "status": str(status)[:40],
                        "at": now,
                    }
                    if isinstance(call_id, str) and call_id:
                        entry["call_id"] = call_id[:80]
                    if isinstance(raw_input, dict) and raw_input:
                        entry["input"] = _compact_input_value(raw_input)
                    # Coalesce updates for the same toolCallId into one entry
                    # (replacing with a new dict so shallow snapshots stay safe).
                    coalesced = False
                    if isinstance(call_id, str) and call_id:
                        short_call_id = call_id[:80]
                        for idx in range(len(a.side_effects) - 1, -1, -1):
                            existing = a.side_effects[idx]
                            if (
                                isinstance(existing, dict)
                                and existing.get("call_id") == short_call_id
                            ):
                                if "input" not in entry and "input" in existing:
                                    entry["input"] = existing["input"]
                                a.side_effects.pop(idx)
                                a.side_effects.append(entry)
                                coalesced = True
                                break
                    if not coalesced:
                        a.side_effects.append(entry)
                    if len(a.side_effects) > MAX_SIDE_EFFECTS:
                        del a.side_effects[:-MAX_SIDE_EFFECTS]
            if a and changed:
                with a._condition:
                    a._condition.notify_all()
            self._maybe_emit_partial()
            return
        if session_update not in ("agent_thought", "agent_thought_chunk"):
            return
        content = update.get("content")
        if isinstance(content, list):
            text = "".join(
                t
                for b in content
                if isinstance(b, dict)
                and b.get("type") == "text"
                and isinstance((t := b.get("text")), str)
            )
        elif isinstance(content, dict) and content.get("type") == "text":
            raw_text = content.get("text")
            text = raw_text if isinstance(raw_text, str) else ""
        else:
            text = ""
        if not text:
            return
        with self._runtime._lock:
            a = self._runtime._active_turns.get(self._chat_id)
            if a:
                a.append_thought_text(text)
                a.recompute_message_text()
        if a:
            with a._condition:
                a._condition.notify_all()
        self._maybe_emit_partial()
