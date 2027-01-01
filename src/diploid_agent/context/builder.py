"""Prompt context assembly for the conversational harness.

This module extracts the prompt-building logic from `ConversationHarness` into
a dedicated `ContextBuilder`.  It keeps the same ordering, formatting, and
memory-flag rules as the original harness methods.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar, NamedTuple

from diploid_agent.acp_client.lifecycle import AcpLifecycleLog
from diploid_agent.config import Config
from diploid_agent.context.anchors import PromptAnchors
from diploid_agent.context.handoff import handoff_stub_path, write_handoff_stub
from diploid_agent.context.pressure import ContextPressure
from diploid_agent.context.reply_quote import ReplyQuoteFormatter
from diploid_agent.context.token_estimator import TokenEstimator
from diploid_agent.context.wake_context import WakeContext
from diploid_agent.context_window import ContextWindowResolution
from diploid_agent.dispatch import Dispatch
from diploid_agent.memory import MemoryManager, RecallResult
from diploid_agent.models import PartialTurn, SessionRecord, WakeEvent
from diploid_agent.persona_composer import (
    PersonaPrompt,
    _trim_to_section,
    compose_persona,
    identity_anchor,
)
from diploid_agent.plugins import PluginManager
from diploid_agent.plugins.contexts import (
    PromptBuildContext,
    PromptContext,
    RehydrationReason,
)
from diploid_agent.skills import SkillManager
from diploid_agent.text import trim_to_boundary

logger = logging.getLogger(__name__)


class SlotTier(NamedTuple):
    """Shed-order and injection policy for a prompt slot.

    ``tier`` is the wake-budget shed tier: 0 means the slot is never shed by
    the tiered trimmer, while 1..4 are dropped in ascending order.
    ``force_inject`` marks a slot that is re-rendered despite
    ``first_prompt_only`` and the follow-up block cache. ``required`` marks
    a slot that must always render, even under a denylist or the last-resort
    budget sweep.
    """

    tier: int
    force_inject: bool = False
    required: bool = False


class ContextBuilder:
    """Assemble first-turn and follow-up prompts from persona, memory, and slots."""

    # Single source of truth for prompt-slot policy. The tier is the shed
    # order for the wake-budget trimmer (T0 never sheds; T1..T4 drop in
    # order). force_inject recreates the former SOUL_SLOTS membership:
    # forced slots are re-rendered despite first_prompt_only and the
    # follow-up block cache. required slots must always render.
    SLOT_TIERS: ClassVar[dict[str, SlotTier]] = {
        # Required slots — always rendered, even under a denylist.
        "identity": SlotTier(0, required=True),
        "system_notice": SlotTier(0, required=True),
        "user": SlotTier(0, required=True),
        "continuation": SlotTier(0, required=True),
        # Soul slots — cheap, identity-defining plugin slots force-injected
        # whenever the ACP session is under context pressure. Promoted memory
        # is included because it is the user-curated "me" pocket that must
        # survive compact/fresh mode.
        "self_narrative": SlotTier(0, force_inject=True),
        "self_state": SlotTier(0, force_inject=True),
        "body": SlotTier(0, force_inject=True),
        "authorship": SlotTier(0, force_inject=True),
        "wake": SlotTier(0, force_inject=True),
        "bridge": SlotTier(0, force_inject=True),
        "mesh": SlotTier(0, force_inject=True),
        "promoted": SlotTier(0, force_inject=True),
        # Never shed but not force-injected: the working-memory scratchpad is
        # small and holds the agent's live plan state.
        "working_memory": SlotTier(0),
        # T1 — dropped first.
        "metrics": SlotTier(1),
        # T2 — bulk memory content.
        "memory": SlotTier(2),
        "chat_memory": SlotTier(2),
        "persistent_memory": SlotTier(2),
        # T3.
        "recall": SlotTier(3),
        "checkpoint": SlotTier(3),
        # T4 — dropped last before the last-resort sweep.
        "skills": SlotTier(4),
        "cron": SlotTier(4),
    }

    # Plugin slots that are cheap and identity-defining; they are forced into
    # the prompt whenever the ACP session is under context pressure.
    # Derived from SLOT_TIERS.
    SOUL_SLOTS: frozenset[str] = frozenset(
        slot for slot, spec in SLOT_TIERS.items() if spec.force_inject
    )

    # Slots that must always be rendered, even when an allowlist/denylist is active.
    PROMPT_REQUIRED_SLOTS: frozenset[str] = frozenset(
        slot for slot, spec in SLOT_TIERS.items() if spec.required
    )

    # Slots that must survive the tiered wake-budget trimmer.
    PROTECTED_SLOTS: frozenset[str] = frozenset(
        slot for slot, spec in SLOT_TIERS.items() if spec.tier == 0
    )

    # Rehydration reasons that create a fresh ACP child and should use the
    # compact prompt layout to avoid dumping the full conversation context.
    COMPACT_REASONS: frozenset[RehydrationReason] = frozenset(
        {
            RehydrationReason.FRESH,
            RehydrationReason.RESTART,
            RehydrationReason.TIMEOUT,
            RehydrationReason.TRANSPORT_ERROR,
        }
    )

    # Order used to render prompt slots into the final string.
    PROMPT_SLOT_ORDER: ClassVar[list[str]] = [
        "identity",
        "self_narrative",
        "system_notice",
        "memory",
        "promoted",
        "recall",
        "chat_memory",
        "persistent_memory",
        "bridge",
        "checkpoint",
        "wake",
        "working_memory",
        "body",
        "self_state",
        "authorship",
        "mesh",
        "metrics",
        "cron",
        "skills",
        "continuation",
        "user",
    ]

    # Trim steps for first-turn compact prompts that exceed wake_context_token_budget.
    # Each step clears the listed slots and re-renders. Earlier steps drop lower-value
    # context before higher-value context. Only non-protected slots are listed —
    # PROTECTED_SLOTS survive every step; if they alone exceed the budget the
    # last-resort sweep in _trim_slots_to_budget drops all non-required slots.
    # Derived from SLOT_TIERS: step N clears the slots with tier N.
    WAKE_TRIM_STEPS: ClassVar[list[frozenset[str]]] = [
        frozenset(slot for slot, spec in SLOT_TIERS.items() if spec.tier == 1),
        frozenset(slot for slot, spec in SLOT_TIERS.items() if spec.tier == 2),
        frozenset(slot for slot, spec in SLOT_TIERS.items() if spec.tier == 3),
        frozenset(slot for slot, spec in SLOT_TIERS.items() if spec.tier == 4),
    ]

    def __init__(
        self,
        config: Config,
        plugin_manager: PluginManager,
        memory_factory: Callable[[str], MemoryManager],
        skill_manager: SkillManager | None = None,
        active_skill_names: Callable[[str], set[str]] | None = None,
        context_window_fn: Callable[[str], int | None] | None = None,
        context_window_resolver: Callable[[SessionRecord], ContextWindowResolution] | None = None,
        lifecycle_log: AcpLifecycleLog | None = None,
        chat_store: Any | None = None,
    ) -> None:
        self.config = config
        self.plugin_manager = plugin_manager
        self.memory_factory = memory_factory
        self.skill_manager = skill_manager
        self.active_skill_names = active_skill_names
        self.lifecycle_log = lifecycle_log
        self._chat_store = chat_store
        self._token_estimator = TokenEstimator(
            config,
            context_window_fn,
            context_window_resolver=context_window_resolver,
        )
        self._reply_quote = ReplyQuoteFormatter(config, plugin_manager, chat_store)
        # Shared per-chat metrics store.  The harness sets this to its own dict.
        self.metrics: dict[str, dict[str, Any]] = {}
        # Per-chat cache of the last injected plugin blocks and file mtimes. This
        # lets follow-ups skip unchanged plugin slots, persona memory, and chat
        # memory without re-reading them every turn.
        self._last_blocks: dict[str, dict[tuple[str, str], str | None]] = {}
        self._last_file_mtimes: dict[str, dict[str, float]] = {}
        self._last_prompt_time: dict[str, float] = {}
        # Last turn number at which we injected a full soul, used for the turn
        # budget fallback when the model's context window is unknown.  The dict
        # is shared with ContextPressure, which reads it from _soul_mode.
        self._last_full_soul_turn: dict[str, int] = {}
        # Extracted collaborators: wake narration, context pressure, anchors.
        self._wake_context = WakeContext(config, lambda: self.lifecycle_log)
        self._pressure = ContextPressure(config, self._token_estimator, self._last_full_soul_turn)
        self._anchors = PromptAnchors(config)

    # ---------------------------------------------------------------- helpers

    def _reset_cache(self, chat_id: str) -> None:
        """Reset the follow-up change-detection cache for a chat."""
        self._last_blocks[chat_id] = {}
        self._last_file_mtimes[chat_id] = {}
        self._last_prompt_time[chat_id] = 0.0
        self._last_full_soul_turn[chat_id] = 0

    def _file_changed(self, chat_id: str, path: Path | None) -> bool:
        """Return True if `path` has been modified since the last prompt."""
        if path is None or not path.exists():
            return False
        last = self._last_file_mtimes.get(chat_id, {}).get(str(path))
        return last is None or path.stat().st_mtime > last

    def _record_file(self, chat_id: str, path: Path | None) -> None:
        """Record the current mtime of `path` for future change checks."""
        if path is None or not path.exists():
            return
        if chat_id not in self._last_file_mtimes:
            self._last_file_mtimes[chat_id] = {}
        self._last_file_mtimes[chat_id][str(path)] = path.stat().st_mtime

    def _chars_per_token(self, model: str | None, record: SessionRecord | None = None) -> float:
        return self._token_estimator.chars_per_token(model, record)

    @staticmethod
    def _strip_recall_heading(text: str) -> str:
        """Remove the backend's default recall prefix so headings stay clean."""
        prefix = "Memory from previous turns:\n\n"
        if text.startswith(prefix):
            return text[len(prefix) :]
        return text

    def _wake_narrative(
        self,
        chat_id: str,
        event: dict[str, Any] | None,
        record: SessionRecord | None = None,
    ) -> str:
        """Render a continuity note from a lifecycle event and the prior record."""
        return self._wake_context._wake_narrative(chat_id, event, record)

    def _format_system_notice(self, parts: list[str], compact: bool) -> str | None:
        """Render a system notice, one-line in compact mode or a section otherwise."""
        if not parts:
            return None
        if compact:
            return " ".join(parts)
        return "## System notice\n\n" + "\n\n".join(parts)

    def _context_pressure(self, record: SessionRecord | None) -> dict[str, Any]:
        return self._pressure._context_pressure(record)

    def _estimate_next_prompt_tokens(
        self,
        chat_id: str,
        record: SessionRecord,
        formatted_message: str,
    ) -> dict[str, int]:
        return self._pressure._estimate_next_prompt_tokens(chat_id, record, formatted_message)

    def _wants_memory_recall(self, message: str) -> bool:
        """Return True if a fresh-mode message is asking about remembered facts."""
        lower = (message or "").lower()
        return any(
            trigger.lower() in lower for trigger in self.config.harness.memory.fresh_recall_triggers
        )

    def _bounded_auto_recall(
        self,
        mgr: MemoryManager,
        formatted: str,
        effective_model: str,
        *,
        max_chars: int,
        max_results: int,
    ) -> RecallResult:
        """Run a bounded long-term-only recall and strip the backend heading.

        Shared by the fresh-mode auto recall and the small-mode recall floor.
        ``max_results`` caps the backend retrieval budget at
        ``max_results * 150`` tokens.
        """
        auto_recall = mgr.recall_context(
            formatted or "current threads and open state",
            model=effective_model,
            max_chars=max_chars,
            max_tokens=max_results * 150,
            include_short_term=False,
        )
        return RecallResult(
            text=self._strip_recall_heading(auto_recall.text),
            truncated=auto_recall.truncated,
            memory_path=auto_recall.memory_path,
            limit=auto_recall.limit,
            loaded=len(auto_recall.text),
            total=auto_recall.total,
        )

    def _load_recall_and_short_term(
        self,
        mgr: MemoryManager,
        formatted: str,
        effective_model: str,
        is_compact: bool,
        soul_mode: str,
        include_short_term: bool = True,
    ) -> tuple[RecallResult, str]:
        """Load recall and short-term context for first or follow-up prompts.

        The modes are:

        - explicit memory query in compact/fresh mode: capped full recall;
        - fresh compact mode: tiny auto recall plus a short-term tail;
        - full soul or ``recall_on_follow_up``: full long-term recall —
        in ``small`` soul mode, capped by ``recall_small_mode_chars`` when set;
        - ``small`` soul mode with recall disabled: a bounded recall floor
        when ``recall_floor_chars`` > 0;
        - everything else: no recall.

        ``include_short_term`` is forwarded to the full-recall branch so a
        resumed ACP session (which kept its transcript) is not re-primed with
        a short-term tail it already has.
        """
        is_fresh_memory_query = is_compact and self._wants_memory_recall(formatted)
        if is_fresh_memory_query:
            return (
                mgr.recall_context(
                    formatted,
                    model=effective_model,
                    max_chars=self.config.harness.memory.fresh_recall_max_chars,
                    max_tokens=self.config.harness.memory.fresh_recall_max_results * 150,
                ),
                "",
            )
        if soul_mode == "fresh":
            recall = self._bounded_auto_recall(
                mgr,
                formatted,
                effective_model,
                max_chars=self.config.harness.memory.fresh_auto_recall_max_chars,
                max_results=self.config.harness.memory.fresh_auto_recall_max_results,
            )
            short_term = mgr.compaction_context(model=effective_model)
            if short_term and is_compact:
                short_term = _trim_to_section(
                    short_term,
                    self.config.harness.memory.new_session_tail_max_chars,
                )
            return recall, short_term
        if soul_mode == "full" or self.config.harness.memory.recall_on_follow_up:
            return (
                mgr.recall_context(
                    formatted,
                    model=effective_model,
                    max_chars=(
                        self.config.harness.memory.recall_small_mode_chars
                        if soul_mode == "small"
                        else None
                    ),
                    include_short_term=include_short_term,
                ),
                "",
            )
        if soul_mode == "small" and self.config.harness.memory.recall_floor_chars > 0:
            # Under pressure the live session already holds the transcript, so
            # the floor re-injects only a bounded long-term recall slice —
            # mirroring the fresh auto-recall path but with no short-term tail.
            return (
                self._bounded_auto_recall(
                    mgr,
                    formatted,
                    effective_model,
                    max_chars=self.config.harness.memory.recall_floor_chars,
                    max_results=self.config.harness.memory.fresh_auto_recall_max_results,
                ),
                "",
            )
        return (
            RecallResult(
                text="",
                truncated=False,
                memory_path=None,
                limit=0,
                loaded=0,
                total=0,
            ),
            "",
        )

    def _soul_mode(
        self,
        chat_id: str,
        record: SessionRecord | None,
        rehydrated: bool,
        formatted_message: str = "",
    ) -> tuple[str, bool]:
        """Decide whether to inject a small soul, full soul, or nothing new.

        Returns a tuple of (soul_mode, force_new_session) where soul_mode is
        one of "normal", "small", "full", or "fresh".  force_new_session is
        True when the context window is so full that we should start a fresh
        ACP subprocess.
        """
        return self._pressure._soul_mode(chat_id, record, rehydrated, formatted_message)

    def interrupted_turn_anchor(
        self,
        partial: PartialTurn | None,
        reason: RehydrationReason | None = None,
    ) -> str | None:
        """Return a compact anchor describing a turn that was interrupted mid-stream.

        The new ACP session can use this to pick up where the previous session left
        off without re-doing work that was already in progress.
        """
        # The None check lives here as well so the unbound call
        # ``ContextBuilder.interrupted_turn_anchor(None, None)`` still works.
        if partial is None:
            return None
        return self._anchors.interrupted_turn_anchor(partial, reason)

    def generate_label(self, chat_id: str, user_message: str) -> str:
        """Auto-generate a short label from the first user message."""
        short = user_message.strip().replace("\n", " ")
        if len(short) > 40:
            short = short[:37] + "..."
        return short

    def metrics_context_for_prompt(self, chat_id: str, compact: bool = False) -> str | None:
        """Return a metrics notice for injection into the LLM prompt."""
        if not self.config.harness.metrics.expose_in_prompt:
            return None
        per_chat = self.metrics.get(chat_id)
        if not per_chat or not per_chat.get("cumulative"):
            return None
        cum = per_chat["cumulative"]

        if compact:
            return (
                f"[Cumulative usage: {cum['turns']} turns, "
                f"{cum['total_tokens']} tokens, "
                f"{cum['latency_seconds']:.2f}s latency]"
            )

        return (
            f"## Cumulative usage\n\n"
            f"This conversation has used {cum['turns']} turn(s), "
            f"{cum['total_tokens']} total token(s) "
            f"({cum['input_tokens']} input / {cum['output_tokens']} output), "
            f"and {cum['latency_seconds']:.2f} second(s) of model latency. "
            f"Keep the context budget in mind."
        )

    def _context_budget_line(self, record: SessionRecord | None, soul_mode: str) -> str:
        """Return a one-line context budget/pressure indicator.

        Reports the *current session's* occupancy (fresh server truth when
        available, otherwise last turn's input tokens), not lifetime cumulative
        usage — the latter only grows and is not a measure of how full the
        context window is.
        """
        pressure = self._pressure._context_pressure(record)
        context_window = pressure.get("context_window") or 0
        window_source = pressure.get("window_source") or "unknown"
        occupancy_source = pressure.get("occupancy_source") or "unknown"
        if not context_window:
            return f"[Context mode: {soul_mode}; window unknown; window source: {window_source}]"
        used = int(pressure.get("occupancy_tokens", 0) or 0)
        ratio = pressure.get("occupancy_ratio", pressure.get("input_ratio", 0.0))
        return (
            f"[Context budget: {used}/{context_window} tokens "
            f"({ratio * 100:.1f}%); window source: {window_source}; "
            f"occupancy source: {occupancy_source}; mode: {soul_mode}]"
        )

    @staticmethod
    def _render_slots(slots: dict[str, list[str]]) -> str:
        """Join slot contents into the final prompt in the canonical order."""
        parts: list[str] = []
        for slot in ContextBuilder.PROMPT_SLOT_ORDER:
            parts.extend(slots.get(slot, []))
        return "\n\n".join(parts)

    def _apply_prompt_blocks(
        self,
        slots: dict[str, list[str]],
        compact: bool,
        force_slots: set[str] | None = None,
    ) -> dict[str, list[str]]:
        """Apply per-persona allowlist/denylist/caps to prompt slots."""
        pb = self.config.harness.prompt_blocks
        budget = self.config.harness.prompt_budget
        if not pb.allow and not pb.deny and not pb.caps and not budget:
            return slots

        force = force_slots or set()
        allowed: set[str] = set(pb.allow) if pb.allow else set(slots.keys())
        denied = set(pb.deny) - self.PROMPT_REQUIRED_SLOTS
        allowed |= force | self.PROMPT_REQUIRED_SLOTS
        allowed -= denied

        for slot in list(slots.keys()):
            if slot not in allowed:
                slots.pop(slot, None)
                continue
            cap = pb.caps.get(slot)
            if cap is not None and slots[slot]:
                joined = "\n\n".join(slots[slot])
                if len(joined) > cap:
                    trimmed = _trim_to_section(joined, cap)
                    if trimmed:
                        slots[slot] = [trimmed]
                    else:
                        slots.pop(slot, None)
                        continue
            budget_cap = budget.get(slot)
            if budget_cap is not None and slots.get(slot):
                joined = "\n\n".join(slots[slot])
                if len(joined) > budget_cap:
                    slots[slot] = [trim_to_boundary(joined, budget_cap)]
        return slots

    def _estimate_prompt_tokens(self, prompt: str, record: SessionRecord | None) -> int:
        """Return a rough token estimate for a prompt string."""
        return self._token_estimator.estimate_prompt_tokens(prompt, record)

    def _chat_memory_summary(self, chat_status: dict[str, Any]) -> str | None:
        """Return a one-line summary of the on-disk chat memory file."""
        total = chat_status.get("total", 0) or 0
        if not total:
            return None
        path = chat_status.get("path")
        name = path.name if path else "chat memory"
        return (
            f"{total} bytes in {name}. Say `/memory` or a memory phrase to recall the full history."
        )

    def _combined_chat_memory_block(
        self,
        recall: RecallResult,
        short_term: str,
        chat_mem: str | None,
    ) -> tuple[str | None, str | None]:
        """Build a merged `## Chat memory` block split across two prompt slots.

        The first non-empty part carries the top-level `## Chat memory` header.
        The continuation uses sub-headings (`### Recalled`, `### Recent turns`,
        `### On disk`) so trim steps can drop the on-disk slice earlier without
        losing recalled/recent content.
        """
        recall_parts: list[str] = []
        if recall.text:
            recall_parts.append(f"### Recalled\n\n{recall.text}")
        if short_term:
            recall_parts.append(f"### Recent turns\n\n{short_term}")

        chat_mem_part: str | None = None
        if chat_mem:
            chat_mem_part = f"### On disk\n\n{chat_mem}"

        if not recall_parts and not chat_mem_part:
            return None, None

        if not recall_parts:
            # On-disk only; it must carry the top-level header.
            return None, f"## Chat memory\n\n{chat_mem_part}"

        return "## Chat memory\n\n" + "\n\n".join(recall_parts), chat_mem_part

    def _trim_slots_to_budget(
        self,
        slots: dict[str, list[str]],
        record: SessionRecord | None,
        budget: int,
    ) -> tuple[dict[str, list[str]], str]:
        """Drop lower-value slots until the prompt fits the wake budget.

        Returns the (possibly mutated) slots and the re-rendered prompt.
        """
        prompt = self._render_slots(slots)
        if self._estimate_prompt_tokens(prompt, record) <= budget:
            return slots, prompt

        for step in self.WAKE_TRIM_STEPS:
            for slot in step:
                if slot in self.PROTECTED_SLOTS:
                    continue
                if slot in slots:
                    slots[slot] = []
            prompt = self._render_slots(slots)
            if self._estimate_prompt_tokens(prompt, record) <= budget:
                return slots, prompt

        # Last resort: protected/soul slots alone exceed the budget. Drop every
        # non-required slot rather than ship an over-budget wake — PROMPT_REQUIRED
        # slots (identity, system_notice, user, continuation) always survive.
        dropped = [name for name in slots if name not in self.PROMPT_REQUIRED_SLOTS]
        for name in dropped:
            slots[name] = []
        logger.warning(
            "Wake prompt still over budget after tiered trim; dropped non-required slots: %s",
            ",".join(sorted(dropped)),
        )
        prompt = self._render_slots(slots)
        return slots, prompt

    def _skill_context(
        self,
        chat_id: str,
        skill_names: set[str] | None = None,
        compact: bool = False,
        message: str | None = None,
    ) -> str | None:
        """Build a skill index for the prompt.

        In compact/fresh mode only the active/relevant skills are shown as a
        tag list. If a user message matches a skill's triggers, the full skill
        content is also injected so the model can follow it without relying on
        an external skill loader.
        """
        if self.skill_manager is None:
            return None

        if skill_names is None and self.active_skill_names is not None:
            skill_names = self.active_skill_names(chat_id)

        active = skill_names or set()
        with self.skill_manager.scan_scope():
            index = self.skill_manager.skill_index_text(
                chat_id,
                active=active,
                compact=compact,
                relevant_only=compact,
                message=message,
                desc_chars=self.config.harness.skills_index_desc_chars,
                index_max_chars=self.config.harness.skills_index_max_chars,
            )

            if not (message and index and active):
                return index

            matched = self.skill_manager.match_skills(message, chat_id, enabled=active)
            if not matched:
                return index

            content = self.skill_manager.active_skills_text(matched, chat_id)
            if not content:
                return index

            return f"{index}\n\n{content}"

    def build_system_notice(
        self,
        persona: PersonaPrompt,
        recall: RecallResult,
        chat_status: dict[str, Any],
    ) -> str | None:
        """Build a notice when memory is truncated for a first turn prompt."""
        lines: list[str] = []

        if persona.memory_truncated:
            lines.append(
                f"Persona memory ({persona.memory_path}) was trimmed to "
                f"{persona.loaded} of {persona.total} characters "
                f"(limit: {persona.limit})."
            )

        if recall.truncated:
            # The prompt's combined chat-memory block (recall + short-term
            # transcript) was trimmed to fit. Report recall's own numbers; do
            # not mix in the on-disk file size from chat_status and do not
            # falsely claim the MEMORY.md file itself was trimmed, because the
            # prompt block may be dominated by the short-term transcript.
            lines.append(
                "Chat memory (short-term transcript + recalled content) "
                f"was trimmed to {recall.loaded} of {recall.total} characters "
                f"(limit: {recall.limit})."
            )
        elif chat_status.get("exceeded"):
            # The on-disk memory file is over the cap, even if the recall query
            # did not match anything for this particular prompt.
            total = chat_status.get("total", 0)
            limit = chat_status.get("limit", 0)
            loaded = min(total, limit)
            lines.append(
                f"Chat memory ({chat_status.get('path')}) was trimmed to "
                f"{loaded} of {total} characters "
                f"(limit: {limit})."
            )
            chat_path = chat_status.get("path")
            if chat_path:
                archive = Path(str(chat_path)).with_name(
                    f"{Path(str(chat_path)).stem}_archive{Path(str(chat_path)).suffix}"
                )
                if archive.exists():
                    lines.append(
                        f"Older chat memory sections were moved to {archive.name}; "
                        "read that file for the archived history."
                    )

        if not lines:
            return None

        return (
            "The following memory files or context are larger than the context budget "
            "and were partially loaded. Older content is still saved on disk but is not "
            "shown in this prompt.\n\n" + "\n".join(f"- {line}" for line in lines) + "\n\n"
            "You may use your file tools to read the full files and, if you choose, "
            "rewrite them. Preserve user-promoted facts unless the user explicitly "
            "says otherwise. If you edit a memory file, tell the user what changed."
        )

    def trim_reply_quote_to(self, quote: str, limit: int) -> str:
        """Trim a reply-to quote to a given budget, with a truncation marker."""
        return self._reply_quote.trim_reply_quote_to(quote, limit)

    def trim_reply_quote(self, quote: str) -> str:
        """Trim a reply-to quote to the configured budget, with a truncation marker."""
        return self._reply_quote.trim_reply_quote(quote)

    def _telegram_message_registry_path(self, chat_id: str) -> Path:
        return self._reply_quote._telegram_message_registry_path(chat_id)

    def _load_telegram_message_registry(self, chat_id: str) -> dict[int, dict[str, Any]]:
        return self._reply_quote._load_telegram_message_registry(chat_id)

    def format_user_message(
        self,
        user_message: str,
        reply_to: str | None = None,
        reply_to_is_bot: bool | None = None,
        reply_to_message_id: int | None = None,
        chat_id: str | None = None,
    ) -> str:
        """Wrap the user message with a labeled reply-to reference if present.

        When `chat_id` is provided, the `before_format_user_message` hook is
        invoked and plugins can modify the raw or formatted message.
        """
        return self._reply_quote.format_user_message(
            user_message,
            reply_to=reply_to,
            reply_to_is_bot=reply_to_is_bot,
            reply_to_message_id=reply_to_message_id,
            chat_id=chat_id,
        )

    def is_continuation_message(self, user_message: str) -> bool:
        """Return True if the user message is a continuation trigger."""
        return self._anchors.is_continuation_message(user_message)

    def continuation_anchor(self, record: SessionRecord | None, user_message: str) -> str | None:
        """Return a prompt anchor when resuming an interrupted turn."""
        return self._anchors.continuation_anchor(record, user_message)

    def build_dispatch_continuation(self, dispatch: Dispatch) -> str:
        """Build a clean, structured continuation anchor for a background dispatch."""
        return self._anchors.build_dispatch_continuation(dispatch)

    # ---------------------------------------------------------------- prompt builders

    def _assemble_prompt(
        self,
        chat_id: str,
        record: SessionRecord | None,
        effective_model: str,
        formatted: str,
        persona: PersonaPrompt,
        recall: RecallResult,
        short_term: str,
        chat_status: dict[str, Any],
        promoted: dict[str, Any],
        chat_mem: str | None,
        build_ctx: PromptBuildContext,
        system_parts: list[str],
        skill_names: set[str] | None,
        force_slots: set[str] | None,
        is_compact: bool,
        soul_mode: str,
        is_first: bool,
        record_persona: bool = True,
        record_chat: bool = True,
        chat_memory_path: Path | None = None,
        last_prompt_time: float | None = None,
        force_new_session: bool = False,
        notice: str = "",
        metrics_compact: bool = False,
        wake_budget: int | None = None,
        manual_fold_restoration: str | None = None,
    ) -> PromptContext:
        """Build a ``PromptContext`` from the loaded prompt components.

        This is the shared tail of ``build_first`` and ``build_follow_up``:
        it assembles the slot dictionary, applies context-pressure formatting,
        records file mtimes, runs plugin slot fills, and renders the prompt.
        """
        if chat_id not in self._last_blocks:
            self._reset_cache(chat_id)

        slots: dict[str, list[str]] = {
            "identity": [persona.text],
            "self_narrative": [],
            "system_notice": [],
            "memory": [],
            "promoted": [],
            "recall": [],
            "chat_memory": [],
            "persistent_memory": [],
            "wake": [],
            "working_memory": [],
            "body": [],
            "self_state": [],
            "authorship": [],
            "mesh": [],
            "metrics": [],
            "skills": [],
            "continuation": [],
            "user": [formatted],
        }

        if is_compact:
            system_parts.append(self._context_budget_line(record, soul_mode))
        base_notice_present = bool(system_parts)
        if base_notice_present:
            slots["system_notice"].append(self._format_system_notice(system_parts, is_compact))
        if persona.memory_text:
            slots["memory"].append(
                f"## Current memory ({persona.memory_path.name})\n\n{persona.memory_text}"
            )
        if promoted["text"]:
            slots["promoted"].append(f"## Promoted memory\n\n{promoted['text']}")

        recall_block, chat_block = self._combined_chat_memory_block(recall, short_term, chat_mem)
        if recall_block:
            slots["recall"].append(recall_block)
        if chat_block:
            slots["chat_memory"].append(chat_block)

        # Record mtimes for the files we just loaded so follow-ups can tell if
        # persona or chat memory has changed.
        if record_persona:
            self._record_file(chat_id, persona.memory_path)
        if record_chat and chat_memory_path is not None:
            self._record_file(chat_id, chat_memory_path)

        self.plugin_manager.fill_prompt_slots(
            chat_id,
            slots,
            is_first=is_first,
            rehydrated=build_ctx.rehydrated,
            last_blocks=self._last_blocks[chat_id],
            last_prompt_time=last_prompt_time,
            force_slots=force_slots,
            compact=is_compact,
        )
        plugin_notices = (
            list(slots["system_notice"][1:])
            if base_notice_present
            else list(slots["system_notice"])
        )

        metrics_context = self.metrics_context_for_prompt(chat_id, compact=metrics_compact)
        if metrics_context:
            slots["metrics"].append(metrics_context)

        if manual_fold_restoration:
            slots["continuation"].append(manual_fold_restoration)
        if build_ctx.continuation_anchor:
            slots["continuation"].append(build_ctx.continuation_anchor)
        if build_ctx.interrupted_turn:
            slots["continuation"].append(build_ctx.interrupted_turn)

        skill_context = self._skill_context(chat_id, skill_names, compact=True, message=formatted)
        if skill_context:
            slots["skills"].append(skill_context)

        force_slots = force_slots or set()
        self._apply_prompt_blocks(slots, is_compact, force_slots=force_slots)

        # Remember when this prompt was built so plugins can use mtime-based
        # change detection on the next follow-up.
        self._last_prompt_time[chat_id] = time.time()

        prompt = self._render_slots(slots)

        if wake_budget is not None and is_compact:
            estimated = self._estimate_prompt_tokens(prompt, record)
            wake_budget_line = self._wake_context._wake_context_budget_line(
                record, soul_mode, estimated
            )
            if wake_budget_line:
                # Add the wake budget/pressure line and re-render while keeping
                # any plugin-contributed system_notice entries intact.
                system_parts.append(wake_budget_line)
                base_notice = self._format_system_notice(system_parts, is_compact)
                slots["system_notice"] = ([base_notice] if base_notice else []) + plugin_notices
                prompt = self._render_slots(slots)

            # If the prompt still exceeds the wake budget, drop lower-tier slots.
            if self._estimate_prompt_tokens(prompt, record) > wake_budget:
                slots, prompt = self._trim_slots_to_budget(slots, record, wake_budget)
                estimated = self._estimate_prompt_tokens(prompt, record)
                wake_budget_line = self._wake_context._wake_context_budget_line(
                    record, soul_mode, estimated
                )
                if wake_budget_line and system_parts:
                    if system_parts[-1].startswith("[Wake context budget:"):
                        system_parts[-1] = wake_budget_line
                    else:
                        system_parts.append(wake_budget_line)
                    base_notice = self._format_system_notice(system_parts, is_compact)
                    slots["system_notice"] = ([base_notice] if base_notice else []) + plugin_notices
                    prompt = self._render_slots(slots)

        flags = {
            "persona_memory_exceeded": persona.memory_truncated,
            # The record's chat_memory_exceeded flag should track only the
            # on-disk chat memory file size, not the prompt's recall/context
            # truncation. Prompt truncation is reported in the system notice
            # and is not a persistent file-exceeded state.
            "chat_memory_exceeded": chat_status.get("exceeded", False),
        }

        pctx = PromptContext(
            prompt,
            notice,
            flags,
            slots,
            model=effective_model,
            force_new_session=force_new_session,
            compact=is_compact,
        )
        return self.plugin_manager.after_prompt_built(chat_id, pctx)

    def build_first(
        self,
        chat_id: str,
        user_message: str,
        record: SessionRecord | None,
        *,
        model: str | None = None,
        reply_to: str | None = None,
        reply_to_is_bot: bool | None = None,
        reply_to_message_id: int | None = None,
        continuation_anchor: str | None = None,
        interrupted_turn: str | None = None,
        skill_names: set[str] | None = None,
        mcp_names: list[str] | None = None,
        wake_event: WakeEvent | None = None,
        other_instance_running: bool = False,
        rehydrated: bool = False,
        rehydration_reason: RehydrationReason | None = None,
        manual_fold_restoration: str | None = None,
    ) -> PromptContext:
        """Build a first-turn prompt and any memory truncation notice.

        Stale-session rehydration (and other session-boundary turns) call this
        to rebuild the full prompt from persona + memory + the optional
        continuation anchor. This is not an incremental re-injection; it is a
        known cost of rehydration.
        """
        # A new ACP session starts here; reset the follow-up change cache.
        self._reset_cache(chat_id)

        resolved_reason = (
            rehydration_reason
            if rehydration_reason is not None
            else (RehydrationReason.STALE if rehydrated else RehydrationReason.NONE)
        )
        self.plugin_manager.on_waking(
            chat_id,
            record,
            time.time(),
            wake_event=wake_event,
            other_instance_running=other_instance_running,
            rehydration_reason=resolved_reason.value,
        )
        is_compact = resolved_reason in self.COMPACT_REASONS
        build_ctx = PromptBuildContext(
            chat_id=chat_id,
            record=record,
            model=model or self.config.engine.model,
            is_first=True,
            continuation_anchor=continuation_anchor,
            interrupted_turn=interrupted_turn,
            rehydrated=rehydrated,
            rehydration_reason=resolved_reason,
            compact=is_compact,
        )
        build_ctx = self.plugin_manager.before_build_prompt(chat_id, build_ctx)
        effective_model = build_ctx.model or self.config.engine.model

        formatted = self.format_user_message(
            user_message,
            reply_to,
            reply_to_is_bot,
            reply_to_message_id,
            chat_id,
        )
        tiered_compact = is_compact and self.config.harness.wake_context_token_budget > 0
        if is_compact:
            persona = PersonaPrompt(text=identity_anchor(self.config.persona))
        else:
            persona = compose_persona(self.config.persona)
        mgr = self.memory_factory(chat_id)
        is_fresh_memory_query = is_compact and self._wants_memory_recall(formatted)
        soul_mode = "fresh" if is_compact else "full"
        recall, short_term = self._load_recall_and_short_term(
            mgr, formatted, effective_model, is_compact, soul_mode
        )
        chat_status = mgr.chat_memory_status()
        promoted = mgr.promoted_memory(
            max_chars=self.config.harness.memory.max_compact_promoted_chars if is_compact else None
        )
        persona_mem_max = self.config.harness.memory.max_persona_memory_chars
        if is_compact:
            persona_mem_max = min(
                persona_mem_max,
                self.config.harness.memory.max_compact_persona_memory_chars,
            )
        pm = mgr.persona_memory(persona_mem_max)
        persona.memory_text = pm["text"]
        persona.memory_truncated = pm["truncated"]
        persona.memory_path = pm["path"]
        persona.limit = pm["limit"]
        persona.loaded = pm["loaded"]
        persona.total = pm["total"]
        notice = self.build_system_notice(persona, recall, chat_status)

        if is_compact and not is_fresh_memory_query:
            chat_mem = self._chat_memory_summary(chat_status)
        else:
            chat_mem = mgr.chat_memory_block(
                max_chars=(
                    self.config.harness.memory.max_compact_chat_memory_chars if is_compact else None
                )
            )

        rehydration_notice = self._anchors._rehydration_notice(build_ctx.rehydration_reason)
        wake_narrative = ""
        if rehydrated or (record is not None and self.lifecycle_log is not None):
            wake_narrative = self._wake_context._wake_narrative(
                chat_id, self._wake_context._last_wake_event(chat_id), record=record
            )

        system_parts = [p for p in [rehydration_notice, wake_narrative, notice] if p]
        force_slots = self.SOUL_SLOTS if is_compact else set()

        pctx = self._assemble_prompt(
            chat_id=chat_id,
            record=record,
            effective_model=effective_model,
            formatted=formatted,
            persona=persona,
            recall=recall,
            short_term=short_term,
            chat_status=chat_status,
            promoted=promoted,
            chat_mem=chat_mem,
            build_ctx=build_ctx,
            system_parts=system_parts,
            skill_names=skill_names,
            force_slots=force_slots,
            is_compact=is_compact,
            soul_mode=soul_mode,
            is_first=True,
            record_persona=True,
            record_chat=True,
            chat_memory_path=mgr.chat_memory_path,
            notice=notice,
            metrics_compact=is_compact,
            wake_budget=(self.config.harness.wake_context_token_budget if tiered_compact else None),
            manual_fold_restoration=manual_fold_restoration,
        )
        return self.plugin_manager.after_first_prompt_built(chat_id, pctx)

    def build_follow_up(
        self,
        chat_id: str,
        user_message: str,
        record: SessionRecord | None,
        *,
        reply_to: str | None = None,
        reply_to_is_bot: bool | None = None,
        reply_to_message_id: int | None = None,
        continuation_anchor: str | None = None,
        interrupted_turn: str | None = None,
        skill_names: set[str] | None = None,
        rehydrated: bool = False,
        rehydration_reason: RehydrationReason | None = None,
        wake_event: WakeEvent | None = None,
        other_instance_running: bool = False,
    ) -> PromptContext:
        """Build a follow-up prompt, re-injecting the soul when context pressure rises.

        The ACP session holds the full persona and prior conversation, so follow-
        ups normally only need a linked identity anchor and the user message. When
        the context window is under pressure, the cheap identity slots (self_state,
        body, wake, mesh, self_narrative) are forced into the prompt. When the
        window is very full, the full soul (persona memory, chat memory, recall)
        is re-injected and a fresh ACP session is requested for the next turn.

        When ``rehydration_reason`` is ``RESUMED`` the ACP child kept its
        transcript, so full recall asks for the long-term slice only
        (``include_short_term=False``) rather than duplicating the tail.
        """
        formatted = self.format_user_message(
            user_message,
            reply_to,
            reply_to_is_bot,
            reply_to_message_id,
            chat_id,
        )
        soul_mode, force_new_session = self._pressure._soul_mode(
            chat_id, record, rehydrated, formatted
        )
        # Pre-pressure handoff: when the window estimate says "rebuild", grant
        # the agent one bounded turn on the *current* session first, so it can
        # author its own resume note while it still holds full context. The
        # per-session flag makes it one-shot — the next turn's pressure check
        # proceeds with the fresh session unconditionally.
        handoff_turn = False
        if (
            force_new_session
            and record is not None
            and self.config.harness.pressure_handoff_enabled
            and not record.pressure_handoff_done
        ):
            pressure = self._context_pressure(record)
            context_window = pressure.get("context_window") or 0
            occupancy_ratio = pressure.get("occupancy_ratio", pressure.get("input_ratio", 0.0))
            estimated_ratio = 0.0
            if context_window:
                estimate = self._estimate_next_prompt_tokens(chat_id, record, formatted)
                estimated_ratio = estimate["total"] / context_window
            if estimated_ratio < 0.95 and occupancy_ratio < 0.95:
                record.pressure_handoff_done = True
                force_new_session = False
                soul_mode = "small"
                handoff_turn = True
        if force_new_session and soul_mode == "fresh":
            # Reset follow-up change-detection cache so persona MEMORY.md and
            # plugin blocks are freshly loaded into the new session prompt.
            self._reset_cache(chat_id)
        # Handoff floor: the handoff turn only *asks* the outgoing self to
        # write `## next-self`, and some folds never grant one at all. Write
        # the harness stub now — before the fold — so a turn that dies
        # mid-write still leaves intent + pins for whoever wakes next. The
        # stub never overwrites a model-authored section; see context/handoff.py.
        if (
            (handoff_turn or force_new_session)
            and record is not None
            and self.config.harness.pressure_handoff_stub_enabled
        ):
            write_handoff_stub(
                handoff_stub_path(Path(self.config.harness.sessions_root), chat_id),
                session_number=record.session_number,
                turn_number=record.next_turn_number(),
                arriving=user_message,
            )
        resolved_reason = (
            rehydration_reason
            if rehydration_reason is not None
            else (RehydrationReason.STALE if rehydrated else RehydrationReason.NONE)
        )
        if soul_mode == "fresh":
            resolved_reason = RehydrationReason.FRESH
        if wake_event is not None or rehydrated:
            self.plugin_manager.on_waking(
                chat_id,
                record,
                time.time(),
                wake_event=wake_event,
                other_instance_running=other_instance_running,
                rehydration_reason=resolved_reason.value,
            )
        is_compact = soul_mode == "fresh"
        build_ctx = PromptBuildContext(
            chat_id=chat_id,
            record=record,
            model=record.model if record else None,
            is_first=False,
            continuation_anchor=continuation_anchor,
            interrupted_turn=interrupted_turn,
            rehydrated=rehydrated,
            rehydration_reason=resolved_reason,
            compact=is_compact,
        )
        build_ctx = self.plugin_manager.before_build_prompt(chat_id, build_ctx)
        effective_model = build_ctx.model or self.config.engine.model

        anchor = identity_anchor(self.config.persona)
        mgr = self.memory_factory(chat_id)
        # Normal live follow-ups and resumed ACP sessions already hold the
        # transcript, so skip the short-term tail to avoid duplicating context
        # and re-triggering summarize_and_retain on every turn.
        recall, short_term = self._load_recall_and_short_term(
            mgr,
            formatted,
            effective_model,
            is_compact,
            soul_mode,
            include_short_term=(
                resolved_reason not in (RehydrationReason.NONE, RehydrationReason.RESUMED)
            ),
        )
        chat_status = mgr.chat_memory_status()

        # Promoted memory is a user-curated pocket that survives fresh compact mode.
        promoted = mgr.promoted_memory(
            max_chars=self.config.harness.memory.max_compact_promoted_chars if is_compact else None
        )

        # Load persona memory on full soul (rehydration) and when the file has
        # changed since the last prompt.  Fresh compact mode only loads changed
        # persona memory and caps it tightly.
        persona_memory_path = mgr.persona_memory_path
        record_persona = soul_mode == "full" or (
            soul_mode == "fresh" and self._file_changed(chat_id, persona_memory_path)
        )
        if record_persona:
            max_chars = self.config.harness.memory.max_persona_memory_chars
            if is_compact:
                max_chars = min(
                    max_chars,
                    self.config.harness.memory.max_compact_persona_memory_chars,
                )
            pm = mgr.persona_memory(max_chars)
        else:
            pm = {
                "text": "",
                "truncated": False,
                "path": persona_memory_path,
                "limit": 0,
                "loaded": 0,
                "total": 0,
            }

        persona = PersonaPrompt(
            text=anchor,
            memory_text=pm["text"],
            memory_truncated=pm["truncated"],
            memory_path=pm["path"],
            limit=pm["limit"],
            loaded=pm["loaded"],
            total=pm["total"],
        )
        notice = self.build_system_notice(persona, recall, chat_status)

        # Load on-disk chat memory on full/fresh soul and when the file has
        # changed.
        chat_memory_path = mgr.chat_memory_path
        record_chat = soul_mode in ("full", "fresh") or self._file_changed(
            chat_id, chat_memory_path
        )
        if record_chat:
            chat_mem = mgr.chat_memory_block(
                max_chars=(
                    self.config.harness.memory.max_compact_chat_memory_chars if is_compact else None
                )
            )
        else:
            chat_mem = None

        rehydration_notice = (
            ""
            if (force_new_session and soul_mode == "fresh")
            else self._anchors._rehydration_notice(build_ctx.rehydration_reason)
        )

        soul_notice = ""
        if handoff_turn:
            soul_notice = (
                "Context window is nearly full — this is your handoff turn. "
                "The next turn will start a fresh session with compacted "
                "memory, so while you still hold full context, write what the "
                "next you needs: update your self_state/next-self handoff and "
                "felt state, and promote any facts worth keeping. Still reply "
                "to the user, but the handoff is the priority."
            )
        elif force_new_session:
            if soul_mode == "fresh":
                wake_narrative = self._wake_context._wake_narrative(
                    chat_id, self._wake_context._last_wake_event(chat_id), record=record
                )
                soul_notice = (
                    "Fresh ACP session for context pressure. "
                    "Persona memory is compacted and long-term recall is skipped "
                    "unless the user asks about memory. If you need long-term facts, "
                    "call `memory_recall(query, tags)`."
                )
                if wake_narrative:
                    soul_notice += f" {wake_narrative}"
            else:
                soul_notice = (
                    "Context window is nearly full. This prompt includes the full soul "
                    "and a fresh ACP session will be started."
                )
        elif soul_mode == "small":
            soul_notice = (
                "Context pressure is high. Re-injecting the cheap soul slots "
                "(self_state, body, wake, mesh, self_narrative) to keep continuity."
            )
        elif soul_mode == "full":
            soul_notice = (
                "Re-injecting the full soul: persona memory, chat memory, recall, "
                "and identity slots."
            )

        system_parts = [p for p in [rehydration_notice, soul_notice, notice] if p]
        force_slots = self.SOUL_SLOTS if soul_mode in ("small", "full", "fresh") else None
        tiered_compact = is_compact and self.config.harness.wake_context_token_budget > 0

        pctx = self._assemble_prompt(
            chat_id=chat_id,
            record=record,
            effective_model=effective_model,
            formatted=formatted,
            persona=persona,
            recall=recall,
            short_term=short_term,
            chat_status=chat_status,
            promoted=promoted,
            chat_mem=chat_mem,
            build_ctx=build_ctx,
            system_parts=system_parts,
            skill_names=skill_names,
            force_slots=force_slots,
            is_compact=is_compact,
            soul_mode=soul_mode,
            is_first=False,
            record_persona=record_persona,
            record_chat=record_chat,
            chat_memory_path=chat_memory_path,
            last_prompt_time=self._last_prompt_time.get(chat_id),
            force_new_session=force_new_session,
            notice=notice,
            metrics_compact=True,
            wake_budget=(self.config.harness.wake_context_token_budget if tiered_compact else None),
        )
        if soul_mode == "full" and record is not None:
            self._last_full_soul_turn[chat_id] = record.turn_number
        return pctx
