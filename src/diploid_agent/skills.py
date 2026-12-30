"""Skill discovery and syncing for Devin ACP sessions."""

from __future__ import annotations

import logging
import re
import shutil
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from diploid_agent._compat import safe_dir_name

logger = logging.getLogger(__name__)

_SAFE_SKILL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def _is_safe_skill_name(name: object) -> bool:
    return (
        isinstance(name, str)
        and bool(_SAFE_SKILL_NAME_RE.fullmatch(name))
        and ".." not in name
        and "\x00" not in name
    )


def _validate_skill_name(name: object) -> str:
    if not _is_safe_skill_name(name):
        raise ValueError(f"Invalid skill name: {name!r}")
    assert isinstance(name, str)
    return name


def _safe_child_path(base: Path, name: str) -> Path:
    _validate_skill_name(name)
    base_resolved = base.resolve()
    target = (base / name).resolve()
    if not target.is_relative_to(base_resolved) or target == base_resolved:
        raise ValueError(f"Skill path escapes root: {name!r}")
    return target


def _compact_skill_description(description: str | None, desc_chars: int) -> str:
    """First line of a skill description, hard-capped for the compact index."""
    desc_lines = (description or "").strip().splitlines()
    line = desc_lines[0].strip() if desc_lines else ""
    if not line:
        return "no description"
    if desc_chars > 0 and len(line) > desc_chars:
        return line[:desc_chars].rstrip() + "…"
    return line


_SKILLS_INDEX_HEADER = "## Available skills"
_SKILLS_INDEX_FOOTER = "Say `/skills` for full descriptions."


def _skills_index_overflow_tail(hidden: int) -> str:
    return f"… +{hidden} more — call `skills_index` (MCP) for the full catalog"


def _bounded_compact_index(entries: list[str], index_max_chars: int | None) -> str:
    """Render the compact described index within ``index_max_chars``.

    Entries are emitted whole only — never a partially-rendered entry. When
    the full list fits, the block keeps the ``/skills`` pointer footer; when
    it does not, a ``… +N more`` tail with the true hidden count points at
    the ``skills_index`` MCP tool instead. ``index_max_chars`` counts the
    whole rendered block, header and tail included; ``None``/``0`` means
    uncapped. A cap too small for even the tail degrades to header + tail.
    """
    full = f"{_SKILLS_INDEX_HEADER}\n\n" + "\n".join(entries) + f"\n{_SKILLS_INDEX_FOOTER}"
    if not index_max_chars or index_max_chars <= 0 or len(full) <= index_max_chars:
        return full
    for shown in range(len(entries) - 1, -1, -1):
        tail = _skills_index_overflow_tail(len(entries) - shown)
        block = f"{_SKILLS_INDEX_HEADER}\n\n"
        if shown:
            block += "\n".join(entries[:shown]) + "\n"
        block += tail
        if len(block) <= index_max_chars:
            return block
    return f"{_SKILLS_INDEX_HEADER}\n\n{_skills_index_overflow_tail(len(entries))}"


@dataclass
class Skill:
    """A loaded skill."""

    name: str
    source: str  # e.g. "persona/example/review" or "chat/review"
    path: Path
    description: str | None = None
    argument_hint: str | None = None
    model: str | None = None
    subagent: bool = False
    agent: str | None = None
    allowed_tools: list[str] = field(default_factory=list)
    permissions: dict[str, Any] = field(default_factory=dict)
    triggers: list[str] = field(default_factory=lambda: ["user", "model"])
    content: str = ""
    front_matter: str = ""

    def to_request(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "allowed_tools": self.allowed_tools,
            "permissions": self.permissions,
            "triggers": self.triggers,
            "content": self.content,
        }

    def to_file(self) -> str:
        """Reassemble the full SKILL.md text, including front matter."""
        return f"---\n{self.front_matter}\n---\n\n{self.content}"


class SkillManager:
    """Discover and sync skills into a chat workspace."""

    def __init__(
        self,
        personas_root: Path,
        shared_root: Path,
        chat_cwd_root: Path | None = None,
        active_persona: str | None = None,
        persona_profile_root: Path | str | None = None,
    ):
        self.personas_root = Path(personas_root)
        self.shared_root = Path(shared_root)
        self.chat_cwd_root = Path(chat_cwd_root) if chat_cwd_root else None
        self.active_persona = active_persona
        self.persona_profile_root = (
            Path(persona_profile_root).expanduser() if persona_profile_root else None
        )
        self._scan_tls = threading.local()

    def _chat_skill_root(self, chat_id: str) -> Path | None:
        if self.chat_cwd_root is None:
            return None
        safe_chat = safe_dir_name(chat_id)
        base_resolved = self.chat_cwd_root.resolve()
        chat_dir = (self.chat_cwd_root / safe_chat).resolve()
        if not chat_dir.is_relative_to(base_resolved) or chat_dir == base_resolved:
            raise ValueError(f"Chat skill root escapes chat_cwd_root: {chat_id!r}")
        return chat_dir / ".devin" / "skills"

    def _skill_dirs(self, chat_id: str | None) -> list[Path]:
        dirs: list[Path] = []
        if chat_id and self.chat_cwd_root:
            chat_root = self._chat_skill_root(chat_id)
            if chat_root and chat_root.exists():
                dirs.append(chat_root)
        if (self.shared_root / "skills").exists():
            dirs.append(self.shared_root / "skills")
        if self.persona_profile_root is not None:
            persona_skills = self.persona_profile_root / "skills"
            if persona_skills.exists():
                dirs.append(persona_skills)
        elif self.active_persona:
            if _is_safe_skill_name(self.active_persona) and self.personas_root.exists():
                persona_dir = self.personas_root / self.active_persona
                persona_skills = persona_dir / "skills"
                if (
                    persona_dir.resolve().is_relative_to(self.personas_root.resolve())
                    and persona_skills.exists()
                ):
                    dirs.append(persona_skills)
        elif self.personas_root.exists():
            for persona_dir in sorted(self.personas_root.iterdir()):
                if persona_dir.is_dir() and (persona_dir / "skills").exists():
                    dirs.append(persona_dir / "skills")
        return dirs

    def _load_skill(self, path: Path, source: str, chat_id: str | None = None) -> Skill | None:
        if not path.is_dir():
            return None
        skill_md = path / "SKILL.md"
        if not skill_md.exists():
            return None
        text = skill_md.read_text(encoding="utf-8").replace("\r\n", "\n")
        if not text.startswith("---\n"):
            return None
        parts = re.split(r"\n---(?:\n|$)", text.removeprefix("---"), maxsplit=1)
        if len(parts) != 2:
            return None
        try:
            front = yaml.safe_load(parts[0]) or {}
        except (yaml.YAMLError, TypeError, ValueError) as exc:
            logger.warning("Invalid YAML front matter in %s", skill_md, exc_info=exc)
            return None
        if not isinstance(front, dict):
            return None
        raw_name = front.get("name", path.name)
        if not _is_safe_skill_name(raw_name):
            logger.warning("Invalid skill name %r in %s", raw_name, skill_md)
            return None
        raw_triggers = front.get("triggers", ["user", "model"])
        if raw_triggers is None:
            triggers = ["user", "model"]
        elif isinstance(raw_triggers, str):
            triggers = [raw_triggers] if raw_triggers.strip() else []
        elif isinstance(raw_triggers, list) and all(isinstance(t, str) for t in raw_triggers):
            triggers = list(raw_triggers)
        else:
            logger.warning("Invalid triggers field %r in %s", raw_triggers, skill_md)
            return None
        raw_allowed = front.get("allowed-tools", [])
        if raw_allowed is None:
            allowed_tools: list[str] = []
        elif isinstance(raw_allowed, str):
            allowed_tools = [raw_allowed] if raw_allowed.strip() else []
        elif isinstance(raw_allowed, list) and all(isinstance(t, str) for t in raw_allowed):
            allowed_tools = list(raw_allowed)
        else:
            logger.warning("Invalid allowed-tools field %r in %s", raw_allowed, skill_md)
            return None
        raw_permissions = front.get("permissions", {})
        if raw_permissions is None:
            permissions: dict[str, Any] = {}
        elif isinstance(raw_permissions, dict):
            permissions = raw_permissions
        else:
            logger.warning("Invalid permissions field %r in %s", raw_permissions, skill_md)
            return None
        content = self._expand_content(parts[1].strip(), chat_id)
        return Skill(
            name=raw_name,
            source=source,
            path=skill_md,
            description=front.get("description"),
            argument_hint=front.get("argument-hint"),
            model=front.get("model"),
            subagent=bool(front.get("subagent", False)),
            agent=front.get("agent"),
            allowed_tools=allowed_tools,
            permissions=permissions,
            triggers=triggers,
            content=content,
            front_matter=parts[0].strip(),
        )

    def _template_vars(self, chat_id: str | None) -> dict[str, str | None]:
        """Return template variables for skill content expansion."""
        vars: dict[str, str | None] = {}
        if self.active_persona:
            vars["persona"] = self.active_persona
        if self.persona_profile_root:
            vars["profile_root"] = str(self.persona_profile_root)
        elif self.active_persona:
            vars["profile_root"] = str(self.personas_root / self.active_persona)
        if chat_id:
            vars["chat_id"] = chat_id
        if self.chat_cwd_root:
            vars["sessions_root"] = str(self.chat_cwd_root)
        return vars

    def _expand_content(self, content: str, chat_id: str | None) -> str:
        """Replace known {placeholders} in skill content outside fenced code blocks."""
        template_vars = self._template_vars(chat_id)
        if not template_vars:
            return content

        def _repl(match: re.Match) -> str:
            key = match.group(1)
            value = template_vars.get(key)
            if value is None:
                return match.group(0)
            return str(value)

        in_fence = False
        out: list[str] = []
        for line in content.splitlines(keepends=True):
            stripped = line.lstrip()
            if stripped.startswith("```"):
                in_fence = not in_fence
                out.append(line)
                continue
            if in_fence:
                out.append(line)
            else:
                out.append(re.sub(r"\{(\w+)\}", _repl, line))
        return "".join(out)

    @contextmanager
    def scan_scope(self) -> Iterator[None]:
        """Memoize ``list_skills`` results for the duration of one prompt build.

        A build calls ``skill_index_text``/``match_skills``/``active_skills_text``
        back to back; inside the scope repeated calls for the same ``chat_id``
        share a single directory scan and YAML parse. The memo is thread-local
        so concurrent builds never share one.
        """
        prev = getattr(self._scan_tls, "memo", None)
        self._scan_tls.memo = {}
        try:
            yield
        finally:
            self._scan_tls.memo = prev

    def list_skills(self, chat_id: str | None = None) -> list[Skill]:
        """Return all available skills, chat-scoped first."""
        memo: dict[str | None, list[Skill]] | None = getattr(self._scan_tls, "memo", None)
        if memo is not None and chat_id in memo:
            return list(memo[chat_id])
        seen: set[str] = set()
        skills: list[Skill] = []
        for root in self._skill_dirs(chat_id):
            source = "shared"
            if chat_id and self.chat_cwd_root and self._chat_skill_root(chat_id) == root:
                source = f"chat/{chat_id}"
            elif root == self.shared_root / "skills":
                source = "shared"
            elif (
                self.persona_profile_root is not None
                and root == self.persona_profile_root / "skills"
            ):
                source = f"persona/{self.active_persona or self.persona_profile_root.name}"
            elif self.personas_root in root.parents:
                source = f"persona/{root.parent.name}"
            for path in root.iterdir():
                if not path.is_dir():
                    continue
                skill = self._load_skill(path, source, chat_id)
                if skill and skill.name not in seen:
                    seen.add(skill.name)
                    skills.append(skill)
        if memo is not None:
            memo[chat_id] = skills
        return skills

    def skill(self, name: str, chat_id: str | None = None) -> Skill | None:
        for skill in self.list_skills(chat_id):
            if skill.name == name:
                return skill
        return None

    def _source_skill(self, name: str, chat_id: str | None = None) -> Skill | None:
        """Return the skill from shared/persona roots, ignoring the chat copy."""
        if not _is_safe_skill_name(name):
            logger.warning("Ignoring unsafe skill name in _source_skill: %r", name)
            return None
        chat_root = self._chat_skill_root(chat_id) if chat_id else None
        for root in self._skill_dirs(chat_id):
            if chat_root is not None and root == chat_root:
                continue
            try:
                candidate = _safe_child_path(root, name)
            except ValueError:
                logger.warning("Skipping unsafe source skill path %r under %s", name, root)
                continue
            skill = self._load_skill(candidate, "source", chat_id)
            if skill:
                return skill
        return None

    def refresh_to_chat(self, chat_id: str, cwd: Path, enabled: set[str] | None = None) -> None:
        """Rewrite synced skill copies in chat cwd/.devin/skills when the
        shared/persona source changed.

        Unlike ``sync_to_chat`` this does not wipe the directory: it only
        overwrites skills that exist in a source root, so chat-created skills
        are left alone. This keeps the prompt's skill text (which prefers the
        chat copy) from going stale across resumes.
        """
        if enabled is None:
            enabled = {s.name for s in self.list_skills(chat_id)}
        target = cwd / ".devin" / "skills"
        for name in enabled:
            if not _is_safe_skill_name(name):
                logger.warning("Skipping unsafe skill name in refresh_to_chat: %r", name)
                continue
            skill = self._source_skill(name, chat_id)
            if not skill:
                continue
            text = skill.to_file()
            raw_dir = target / name
            if raw_dir.is_symlink():
                logger.warning("Skipping symlinked skill dir in refresh_to_chat: %s", raw_dir)
                continue
            try:
                skill_dir = _safe_child_path(target, name)
            except ValueError:
                logger.warning("Skipping escaping skill path in refresh_to_chat: %r", name)
                continue
            path = skill_dir / "SKILL.md"
            try:
                if path.exists() and path.read_text(encoding="utf-8") == text:
                    continue
            except OSError:
                continue
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
            except OSError:
                continue

    def sync_to_chat(self, chat_id: str, cwd: Path, enabled: set[str] | None = None) -> None:
        """Copy enabled skills into chat cwd/.devin/skills so devin acp discovers them.

        Chat-only skills (present in ``target`` with no source counterpart) are
        preserved across syncs so ``/new``, model switches, and skill toggles
        never destroy chat-created skills.
        """
        if enabled is None:
            enabled = {s.name for s in self.list_skills(chat_id)}
        target = cwd / ".devin" / "skills"
        target_resolved = target.resolve()

        # Identify chat-only skills to preserve before modifying target.
        preserved_chat_only: set[str] = set()
        if target.exists():
            for entry in target.iterdir():
                if (
                    entry.is_dir()
                    and not entry.is_symlink()
                    and _is_safe_skill_name(entry.name)
                    and entry.resolve().is_relative_to(target_resolved)
                    and self._source_skill(entry.name, chat_id) is None
                ):
                    preserved_chat_only.add(entry.name)

        # Resolve skills to sync before modifying target.
        to_write: dict[str, tuple[Skill, bool]] = {}
        for name in enabled:
            if not _is_safe_skill_name(name):
                logger.warning("Skipping unsafe skill name in sync_to_chat: %r", name)
                continue
            # Prefer the shared/persona source so edits propagate; fall back to
            # the chat copy for chat-only skills with no source counterpart.
            source_skill = self._source_skill(name, chat_id)
            if source_skill is not None:
                to_write[name] = (source_skill, True)
            else:
                chat_skill = self.skill(name, chat_id)
                if chat_skill is not None:
                    to_write[name] = (chat_skill, False)

        target.mkdir(parents=True, exist_ok=True)
        for entry in list(target.iterdir()):
            if entry.name in preserved_chat_only:
                continue
            if entry.is_symlink() or entry.is_file():
                entry.unlink(missing_ok=True)
                continue
            if entry.name not in to_write and entry.resolve().is_relative_to(target_resolved):
                shutil.rmtree(entry)

        for name, (skill, is_source) in to_write.items():
            raw_dir = target / name
            if raw_dir.is_symlink():
                raw_dir.unlink(missing_ok=True)
            try:
                skill_target = _safe_child_path(target, name)
            except ValueError:
                logger.warning("Skipping escaping skill path in sync_to_chat: %r", name)
                continue
            skill_md = skill_target / "SKILL.md"
            if not is_source and name in preserved_chat_only and skill_md.exists():
                continue
            skill_target.mkdir(parents=True, exist_ok=True)
            skill_md.write_text(skill.to_file(), encoding="utf-8")

    def create_chat_skill(self, chat_id: str, name: str, content: str) -> Path:
        if self.chat_cwd_root is None:
            raise RuntimeError("chat_cwd_root not set")
        chat_root = self._chat_skill_root(chat_id)
        assert chat_root is not None
        target = _safe_child_path(chat_root, name)
        target.mkdir(parents=True, exist_ok=True)
        target.joinpath("SKILL.md").write_text(content, encoding="utf-8")
        return target

    def match_skills(
        self,
        user_message: str,
        chat_id: str | None = None,
        *,
        enabled: set[str] | None = None,
    ) -> set[str]:
        """Return skill names whose trigger phrases appear in the user message.

        If `enabled` is provided, only consider those names; otherwise consider
        all available skills.
        """
        text = user_message.lower()
        candidates = self.list_skills(chat_id)
        if enabled is not None:
            enabled_lower = {n.lower() for n in enabled}
            candidates = [s for s in candidates if s.name.lower() in enabled_lower]

        matched: set[str] = set()
        for skill in candidates:
            if re.search(rf"(?:^|\s)/{re.escape(skill.name.lower())}(?=\s|$)", text):
                matched.add(skill.name)
                continue
            for trigger in skill.triggers:
                if trigger in ("user", "model"):
                    continue
                if trigger.lower() in text:
                    matched.add(skill.name)
                    break
        return matched

    def skill_index_text(
        self,
        chat_id: str | None = None,
        active: set[str] | None = None,
        compact: bool = False,
        relevant_only: bool = False,
        message: str | None = None,
        desc_chars: int | None = None,
        index_max_chars: int | None = None,
    ) -> str | None:
        """Build a prompt-friendly index of available skills.

        In compact mode only active/relevant skills are listed. With
        ``desc_chars`` unset/``0`` they render as a names-only one-liner with
        a pointer to `/skills`; with ``desc_chars > 0`` each entry renders as
        ``/{name} — {description}`` truncated to ``desc_chars``, and the whole
        block (header included) is capped at ``index_max_chars`` with a
        ``… +N more`` tail naming the true hidden count when entries overflow.
        """
        skills = self.list_skills(chat_id)
        if not skills:
            return None

        active = active or set()
        if relevant_only:
            skills = [s for s in skills if s.name in active]

        if not skills:
            return None

        if compact:
            names = [s.name for s in skills]
            if message:
                matched = self.match_skills(message, chat_id, enabled=set(names))
                if matched:
                    names = [n for n in names if n in matched]
                elif relevant_only:
                    names = [n for n in names if n in active]
            if not desc_chars or desc_chars <= 0:
                return (
                    f"{_SKILLS_INDEX_HEADER}\n\n"
                    f"{', '.join(f'/{n}' for n in names)}. "
                    f"{_SKILLS_INDEX_FOOTER}"
                )
            by_name = {s.name: s for s in skills}
            entries = [
                f"/{n} — {_compact_skill_description(by_name[n].description, desc_chars)}"
                for n in names
            ]
            return _bounded_compact_index(entries, index_max_chars)

        lines: list[str] = ["## Available skills", ""]
        for skill in skills:
            slash = f"/{skill.name}"
            marker = " (active)" if skill.name in active else ""
            lines.append(f"- **{skill.name}**{marker}: {skill.description or 'no description'}")
            if skill.argument_hint:
                lines.append(f"  - argument: `{skill.argument_hint}`")
            if skill.triggers and not all(t in ("user", "model") for t in skill.triggers):
                lines.append(f"  - triggers: {', '.join(skill.triggers)}")
            if skill.name in active:
                lines.append(f"  - invoke: say `{slash}` or a trigger phrase")

        return "\n".join(lines)

    def skill_catalog_text(
        self,
        chat_id: str | None = None,
        enabled: set[str] | None = None,
    ) -> str | None:
        """Full untruncated skills catalog — the ``skills_index`` MCP tool surface.

        Every discovered skill renders as ``- /name (enabled|disabled) — full
        description`` plus non-default triggers; nothing is truncated, so this
        is the read-more surface for whatever the compact index elides. When
        ``enabled`` is ``None`` the enabled-state marker is omitted rather
        than guessed.
        """
        skills = self.list_skills(chat_id)
        if not skills:
            return None
        lines = ["## Skill catalog"]
        for skill in skills:
            state = (
                ""
                if enabled is None
                else f" ({'enabled' if skill.name in enabled else 'disabled'})"
            )
            lines.append(f"- /{skill.name}{state} — {skill.description or 'no description'}")
            if skill.triggers and not all(t in ("user", "model") for t in skill.triggers):
                lines.append(f"  - triggers: {', '.join(skill.triggers)}")
        return "\n".join(lines)

    def active_skills_text(self, active: set[str], chat_id: str | None = None) -> str | None:
        """Return the full SKILL.md content of the currently active skills."""
        if not active:
            return None

        by_name = {s.name: s for s in self.list_skills(chat_id)}
        parts: list[str] = []
        for name in sorted(active):
            skill = by_name.get(name)
            if not skill:
                continue
            header = [f"## Skill: {skill.name}"]
            if skill.description:
                header.append(f"**Description:** {skill.description}")
            if skill.allowed_tools:
                header.append(f"**Allowed tools:** {', '.join(skill.allowed_tools)}")
            if skill.argument_hint:
                header.append(f"**Argument hint:** `{skill.argument_hint}`")
            parts.append("\n".join(header) + "\n\n" + skill.content)

        if not parts:
            return None
        return "\n\n".join(parts)
