"""Tests for the skill loader and manager."""

from pathlib import Path

from diploid_agent.skills import SkillManager


def _write_skill(root: Path, name: str, content: str) -> Path:
    skill_dir = root / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    skill_dir.joinpath("SKILL.md").write_text(content, encoding="utf-8")
    return skill_dir


def test_skill_manager_loads_skill(tmp_path: Path) -> None:
    skill_dir = tmp_path / ".devin" / "skills" / "review"
    skill_dir.mkdir(parents=True)
    skill_dir.joinpath("SKILL.md").write_text(
        "---\n"
        "name: review\n"
        "description: Review staged changes\n"
        "allowed-tools:\n  - read\n  - grep\n---\n"
        "\n"
        "Run git diff --staged and review for issues.\n",
        encoding="utf-8",
    )

    manager = SkillManager(
        personas_root=tmp_path,
        shared_root=tmp_path,
        chat_cwd_root=tmp_path,
    )
    skills = manager.list_skills()
    assert len(skills) == 1
    assert skills[0].name == "review"
    assert "git diff --staged" in skills[0].content


def test_skill_manager_loads_from_shared_and_persona(tmp_path: Path) -> None:
    shared = tmp_path / "personas" / "shared"
    persona = tmp_path / "personas" / "test-pilot"
    shared.mkdir(parents=True)
    persona.mkdir(parents=True)

    _write_skill(
        shared / "skills",
        "health-check",
        "---\nname: health-check\n---\n\nRun the test suite.\n",
    )
    _write_skill(
        persona / "skills",
        "review",
        "---\nname: review\n---\n\nReview staged changes.\n",
    )

    manager = SkillManager(
        personas_root=tmp_path / "personas",
        shared_root=shared,
        chat_cwd_root=tmp_path,
    )
    names = {s.name for s in manager.list_skills()}
    assert names == {"health-check", "review"}


def test_skill_manager_syncs_to_chat(tmp_path: Path) -> None:
    shared = tmp_path / "personas" / "shared"
    shared.mkdir(parents=True)
    _write_skill(
        shared / "skills",
        "review",
        "---\nname: review\n---\n\nReview staged changes.\n",
    )

    manager = SkillManager(
        personas_root=tmp_path / "personas",
        shared_root=shared,
        chat_cwd_root=tmp_path / "sessions",
    )
    cwd = tmp_path / "sessions" / "chat-1"
    cwd.mkdir(parents=True)
    manager.sync_to_chat("chat-1", cwd)
    assert (cwd / ".devin" / "skills" / "review" / "SKILL.md").exists()


def test_skill_manager_creates_chat_skill(tmp_path: Path) -> None:
    manager = SkillManager(
        personas_root=tmp_path,
        shared_root=tmp_path,
        chat_cwd_root=tmp_path / "sessions",
    )
    manager.create_chat_skill("chat-2", "memo", "---\nname: memo\n---\n\nRemember this.\n")
    path = tmp_path / "sessions" / "chat-2" / ".devin" / "skills" / "memo" / "SKILL.md"
    assert path.exists()


def test_skill_manager_loads_curriculum_skill() -> None:
    repo_root = Path(__file__).parent.parent
    shared = repo_root / "personas" / "shared"
    manager = SkillManager(
        personas_root=repo_root / "personas",
        shared_root=shared,
        chat_cwd_root=None,
    )
    curriculum = manager.skill("curriculum")
    assert curriculum is not None
    assert curriculum.name == "curriculum"
    assert "curriculum_add_word" in curriculum.allowed_tools


def test_memory_skill_is_available_in_shared_root(tmp_path: Path) -> None:
    from diploid_agent.config import Config, SkillsConfig
    from diploid_agent.skills import SkillManager

    config = Config(
        persona={"name": "test-pilot", "profile_root": "/tmp"},
        harness={
            "sessions_root": str(tmp_path),
            "skills": SkillsConfig(
                shared_root=Path("personas/shared"),
                default_enabled=["memory"],
            ),
        },
    )
    manager = SkillManager(
        personas_root=Path("personas"),
        shared_root=Path("personas/shared"),
        chat_cwd_root=tmp_path,
    )
    assert "memory" in config.harness.skills.default_enabled
    skills = manager.list_skills()
    assert any(s.name == "memory" for s in skills)


def test_skill_manager_matches_triggers(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    shared.mkdir(parents=True)
    _write_skill(
        shared / "skills",
        "review",
        "---\nname: review\ntriggers:\n  - review staged\n---\n\nReview staged changes.\n",
    )
    _write_skill(
        shared / "skills",
        "model-review",
        "---\nname: model-review\ntriggers:\n  - model review\n---\n\nRun model review.\n",
    )
    _write_skill(
        shared / "skills",
        "memory",
        "---\nname: memory\ntriggers:\n  - user\n---\n\nRecall facts.\n",
    )

    manager = SkillManager(
        personas_root=tmp_path,
        shared_root=shared,
        chat_cwd_root=None,
    )
    assert manager.match_skills("please model review this repo") == {"model-review"}
    assert manager.match_skills("review staged changes") == {"review"}
    assert manager.match_skills("remember this fact") == set()  # "user" is ignored


def test_skill_manager_builds_index_and_active_text(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    shared.mkdir(parents=True)
    _write_skill(
        shared / "skills",
        "review",
        "---\nname: review\ndescription: Review staged changes\ntriggers:\n  - review staged\nallowed-tools:\n  - exec\n---\n\nRun git diff --staged.\n",
    )

    manager = SkillManager(
        personas_root=tmp_path,
        shared_root=shared,
        chat_cwd_root=None,
    )
    index = manager.skill_index_text(None, active={"review"})
    assert index is not None
    assert "review" in index
    assert "Review staged changes" in index
    assert "(active)" in index

    active = manager.active_skills_text({"review"}, None)
    assert active is not None
    assert "Run git diff --staged." in active
    assert "exec" in active


def test_skill_manager_compact_index_lists_tags(tmp_path: Path) -> None:
    """Compact skill index is a one-line tag list without full descriptions."""
    shared = tmp_path / "shared"
    shared.mkdir(parents=True)
    _write_skill(
        shared / "skills",
        "review",
        "---\nname: review\ndescription: Review staged changes\n---\n\nRun git diff --staged.\n",
    )
    _write_skill(
        shared / "skills",
        "body",
        "---\nname: body\ndescription: Body state\n---\n\nBody.\n",
    )

    manager = SkillManager(
        personas_root=tmp_path,
        shared_root=shared,
        chat_cwd_root=None,
    )
    compact = manager.skill_index_text(None, active={"review"}, compact=True, relevant_only=True)
    assert compact is not None
    assert "/review" in compact
    assert "Review staged changes" not in compact
    assert "/body" not in compact
    assert "Say `/skills`" in compact


def test_skill_manager_matches_slash_command(tmp_path: Path) -> None:
    """A slash command like /review should activate the matching skill."""
    shared = tmp_path / "shared"
    shared.mkdir(parents=True)
    _write_skill(
        shared / "skills",
        "review",
        "---\nname: review\ntriggers:\n  - review staged\n---\n\nReview staged changes.\n",
    )

    manager = SkillManager(
        personas_root=tmp_path,
        shared_root=shared,
        chat_cwd_root=None,
    )
    assert manager.match_skills("/review") == {"review"}
    assert manager.match_skills("please review staged changes") == {"review"}
    assert manager.match_skills("please review") == set()


def test_skill_manager_sync_only_active_skills(tmp_path: Path) -> None:
    """sync_to_chat copies only the requested active skills, not every skill."""
    shared = tmp_path / "personas" / "shared"
    shared.mkdir(parents=True)
    _write_skill(
        shared / "skills",
        "review",
        "---\nname: review\n---\n\nReview staged changes.\n",
    )
    _write_skill(
        shared / "skills",
        "model-review",
        "---\nname: model-review\n---\n\nRun model review.\n",
    )

    manager = SkillManager(
        personas_root=tmp_path / "personas",
        shared_root=shared,
        chat_cwd_root=tmp_path / "sessions",
    )
    cwd = tmp_path / "sessions" / "chat-1"
    cwd.mkdir(parents=True)
    manager.sync_to_chat("chat-1", cwd, enabled={"review"})

    assert (cwd / ".devin" / "skills" / "review" / "SKILL.md").exists()
    assert not (cwd / ".devin" / "skills" / "model-review" / "SKILL.md").exists()


def test_skill_manager_match_skills_respects_enabled_set(tmp_path: Path) -> None:
    """match_skills only considers skills in the provided enabled set."""
    shared = tmp_path / "shared"
    shared.mkdir(parents=True)
    _write_skill(
        shared / "skills",
        "review",
        "---\nname: review\ntriggers:\n  - review staged\n---\n\nReview staged changes.\n",
    )
    _write_skill(
        shared / "skills",
        "model-review",
        "---\nname: model-review\ntriggers:\n  - model review\n---\n\nRun model review.\n",
    )

    manager = SkillManager(
        personas_root=tmp_path,
        shared_root=shared,
        chat_cwd_root=None,
    )
    assert manager.match_skills("please model review this repo", enabled={"review"}) == set()
    assert manager.match_skills("please model review this repo") == {"model-review"}


def test_skill_manager_expands_templates(tmp_path: Path) -> None:
    """Skill content placeholders are expanded from active persona and chat context."""
    shared = tmp_path / "personas" / "shared"
    shared.mkdir(parents=True)
    _write_skill(
        shared / "skills",
        "continuity",
        "---\nname: continuity\n---\n\n"
        "Read {profile_root}/MEMORY.md and {sessions_root}/{chat_id}/chat_MEMORY.md.\n",
    )
    sessions = tmp_path / "sessions"
    sessions.mkdir(parents=True)

    manager = SkillManager(
        personas_root=tmp_path / "personas",
        shared_root=shared,
        chat_cwd_root=sessions,
        active_persona="agent",
        persona_profile_root="~/.devin/personas/agent",
    )

    skill = manager.skill("continuity", "chat-1")
    assert skill is not None
    assert "agent/MEMORY.md" in skill.content
    assert "chat-1/chat_MEMORY.md" in skill.content
    assert "{profile_root}" not in skill.content
    assert "{chat_id}" not in skill.content

    cwd = tmp_path / "sessions" / "chat-1"
    cwd.mkdir(parents=True)
    manager.sync_to_chat("chat-1", cwd, enabled={"continuity"})

    synced = (cwd / ".devin" / "skills" / "continuity" / "SKILL.md").read_text()
    assert "agent/MEMORY.md" in synced
    assert "chat-1/chat_MEMORY.md" in synced


def test_refresh_to_chat_updates_stale_synced_copy(tmp_path: Path) -> None:
    """A stale chat-scoped copy is refreshed from the shared source."""
    shared = tmp_path / "personas" / "shared"
    shared.mkdir(parents=True)
    skill_md = _write_skill(
        shared / "skills",
        "continuity",
        "---\nname: continuity\n---\n\nVersion one.\n",
    )
    sessions = tmp_path / "sessions"
    manager = SkillManager(
        personas_root=tmp_path / "personas",
        shared_root=shared,
        chat_cwd_root=sessions,
    )
    cwd = sessions / "chat-1"
    cwd.mkdir(parents=True)
    manager.sync_to_chat("chat-1", cwd, enabled={"continuity"})

    # Source changes after the chat copy was synced.
    skill_md.joinpath("SKILL.md").write_text(
        "---\nname: continuity\n---\n\nVersion two.\n", encoding="utf-8"
    )

    manager.refresh_to_chat("chat-1", cwd, {"continuity"})
    synced = (cwd / ".devin" / "skills" / "continuity" / "SKILL.md").read_text()
    assert "Version two." in synced


def test_refresh_to_chat_leaves_chat_only_skills(tmp_path: Path) -> None:
    """Chat-created skills without a source counterpart are not touched."""
    shared = tmp_path / "personas" / "shared"
    shared.mkdir(parents=True)
    _write_skill(
        shared / "skills",
        "continuity",
        "---\nname: continuity\n---\n\nShared.\n",
    )
    sessions = tmp_path / "sessions"
    manager = SkillManager(
        personas_root=tmp_path / "personas",
        shared_root=shared,
        chat_cwd_root=sessions,
    )
    manager.create_chat_skill("chat-1", "memo", "---\nname: memo\n---\n\nChat only.\n")
    cwd = sessions / "chat-1"

    manager.refresh_to_chat("chat-1", cwd, {"continuity", "memo"})

    memo = (cwd / ".devin" / "skills" / "memo" / "SKILL.md").read_text()
    assert "Chat only." in memo


def test_sync_to_chat_prefers_source_over_stale_chat_copy(tmp_path: Path) -> None:
    """sync_to_chat copies the shared source, not a stale synced copy."""
    shared = tmp_path / "personas" / "shared"
    shared.mkdir(parents=True)
    _write_skill(
        shared / "skills",
        "continuity",
        "---\nname: continuity\n---\n\nFresh source.\n",
    )
    sessions = tmp_path / "sessions"
    manager = SkillManager(
        personas_root=tmp_path / "personas",
        shared_root=shared,
        chat_cwd_root=sessions,
    )
    cwd = sessions / "chat-1"
    stale = cwd / ".devin" / "skills" / "continuity"
    stale.mkdir(parents=True)
    stale.joinpath("SKILL.md").write_text(
        "---\nname: continuity\n---\n\nStale copy.\n", encoding="utf-8"
    )

    manager.sync_to_chat("chat-1", cwd, enabled={"continuity"})
    synced = (cwd / ".devin" / "skills" / "continuity" / "SKILL.md").read_text()
    assert "Fresh source." in synced


def test_active_skills_text_scans_once(tmp_path: Path, monkeypatch) -> None:
    """active_skills_text uses one list_skills scan, not one per skill."""
    shared = tmp_path / "shared"
    shared.mkdir(parents=True)
    _write_skill(
        shared / "skills",
        "review",
        "---\nname: review\n---\n\nReview staged changes.\n",
    )
    _write_skill(
        shared / "skills",
        "body",
        "---\nname: body\n---\n\nBody state.\n",
    )
    manager = SkillManager(
        personas_root=tmp_path,
        shared_root=shared,
        chat_cwd_root=None,
    )

    scans: list[str | None] = []
    real_list = manager.list_skills
    monkeypatch.setattr(
        manager,
        "list_skills",
        lambda chat_id=None: scans.append(chat_id) or real_list(chat_id),
    )
    text = manager.active_skills_text({"review", "body"}, None)
    assert text is not None
    assert "Review staged changes." in text
    assert "Body state." in text
    assert len(scans) == 1


def test_scan_scope_memoizes_list_skills(tmp_path: Path, monkeypatch) -> None:
    """Inside scan_scope, repeated list_skills calls share one disk scan."""
    shared = tmp_path / "shared"
    shared.mkdir(parents=True)
    _write_skill(
        shared / "skills",
        "review",
        "---\nname: review\n---\n\nReview staged changes.\n",
    )
    _write_skill(
        shared / "skills",
        "body",
        "---\nname: body\n---\n\nBody state.\n",
    )
    manager = SkillManager(
        personas_root=tmp_path / "personas",
        shared_root=shared,
        chat_cwd_root=None,
    )

    loads: list[Path] = []
    real_load = manager._load_skill

    def counting(path, source, chat_id=None):
        loads.append(path)
        return real_load(path, source, chat_id)

    monkeypatch.setattr(manager, "_load_skill", counting)

    manager.list_skills()
    assert len(loads) == 2

    loads.clear()
    with manager.scan_scope():
        manager.list_skills()
        manager.list_skills()
        manager.skill("review")
        manager.match_skills("review staged")
    assert len(loads) == 2  # one scan served every call in the scope

    loads.clear()
    manager.list_skills()
    assert len(loads) == 2  # the memo is dropped outside the scope


def test_skill_name_validation_rejects_traversal(tmp_path: Path) -> None:
    import pytest

    shared = tmp_path / "personas" / "shared"
    shared.mkdir(parents=True)
    sessions = tmp_path / "sessions"
    manager = SkillManager(
        personas_root=tmp_path / "personas",
        shared_root=shared,
        chat_cwd_root=sessions,
    )

    for bad_name in ("../escape", "a/b", "a\\b", ".hidden", "a..b", "bad\x00name", ""):
        with pytest.raises(ValueError, match="Invalid skill name"):
            manager.create_chat_skill("chat-1", bad_name, "---\nname: ok\n---\n\nHi.\n")
        assert manager._source_skill(bad_name, "chat-1") is None

    cwd = sessions / "chat-1"
    cwd.mkdir(parents=True)
    manager.sync_to_chat("chat-1", cwd, enabled={"../escape", "a/b", ".hidden"})
    manager.refresh_to_chat("chat-1", cwd, {"../escape", "a/b", ".hidden"})
    assert not (tmp_path / "escape").exists()
    assert not (cwd / ".devin" / "escape").exists()

    # Frontmatter name traversal is ignored during loading.
    _write_skill(
        shared / "skills",
        "safe-dir",
        "---\nname: ../evil\n---\n\nShould not load.\n",
    )
    assert manager.list_skills() == []


def test_chat_skill_root_sanitizes_chat_id(tmp_path: Path) -> None:
    sessions = tmp_path / "sessions"
    manager = SkillManager(
        personas_root=tmp_path / "personas",
        shared_root=tmp_path / "personas" / "shared",
        chat_cwd_root=sessions,
    )
    chat_root = manager._chat_skill_root("../evil")
    assert chat_root is not None
    assert chat_root.resolve().is_relative_to(sessions.resolve())
    assert ".." not in chat_root.parts


def test_sync_to_chat_preserves_chat_only_skills(tmp_path: Path) -> None:
    shared = tmp_path / "personas" / "shared"
    shared.mkdir(parents=True)
    _write_skill(
        shared / "skills",
        "review",
        "---\nname: review\n---\n\nShared review.\n",
    )
    sessions = tmp_path / "sessions"
    manager = SkillManager(
        personas_root=tmp_path / "personas",
        shared_root=shared,
        chat_cwd_root=sessions,
    )
    chat_dir = manager.create_chat_skill("chat-1", "memo", "---\nname: memo\n---\n\nKeep me.\n")
    (chat_dir / "extra.txt").write_text("companion", encoding="utf-8")
    cwd = sessions / "chat-1"

    # Sync with only 'review' enabled — chat-only 'memo' must survive.
    manager.sync_to_chat("chat-1", cwd, enabled={"review"})
    assert (cwd / ".devin" / "skills" / "review" / "SKILL.md").exists()
    assert (
        (cwd / ".devin" / "skills" / "memo" / "SKILL.md")
        .read_text(encoding="utf-8")
        .endswith("Keep me.\n")
    )
    assert (cwd / ".devin" / "skills" / "memo" / "extra.txt").read_text(
        encoding="utf-8"
    ) == "companion"


def test_skill_discovery_scoped_to_active_persona(tmp_path: Path) -> None:
    personas = tmp_path / "personas"
    shared = personas / "shared"
    alpha = personas / "alpha"
    beta = personas / "beta"
    shared.mkdir(parents=True)
    _write_skill(shared / "skills", "common", "---\nname: common\n---\n\nCommon.\n")
    _write_skill(alpha / "skills", "alpha-only", "---\nname: alpha-only\n---\n\nAlpha.\n")
    _write_skill(beta / "skills", "beta-only", "---\nname: beta-only\n---\n\nBeta.\n")

    mgr_name = SkillManager(
        personas_root=personas,
        shared_root=shared,
        active_persona="alpha",
    )
    assert {s.name for s in mgr_name.list_skills()} == {"common", "alpha-only"}

    mgr_root = SkillManager(
        personas_root=personas,
        shared_root=shared,
        active_persona="alpha",
        persona_profile_root=alpha,
    )
    assert {s.name for s in mgr_root.list_skills()} == {"common", "alpha-only"}


def test_frontmatter_crlf_and_triggers_string_and_boundary_matching(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    shared.mkdir(parents=True)
    _write_skill(
        shared / "skills",
        "review",
        "---\r\nname: review\r\ntriggers: run review now\r\n---\r\n\r\n"
        "Outside: {chat_id}\r\n```python\nd = {'id': '{chat_id}'}\n```\r\nAfter: {chat_id}\r\n",
    )
    manager = SkillManager(
        personas_root=tmp_path,
        shared_root=shared,
        chat_cwd_root=tmp_path / "sessions",
    )
    skill = manager.skill("review", "chat-9")
    assert skill is not None
    assert skill.triggers == ["run review now"]
    assert "Outside: chat-9" in skill.content
    assert "After: chat-9" in skill.content
    assert "{'id': '{chat_id}'}" in skill.content

    # Slash matching requires start/whitespace boundaries.
    assert manager.match_skills("/review", "chat-9") == {"review"}
    assert manager.match_skills("please /review this", "chat-9") == {"review"}
    assert manager.match_skills("https://example.com/review", "chat-9") == set()
    assert manager.match_skills("/path/to/review", "chat-9") == set()
    assert manager.match_skills("run review now", "chat-9") == {"review"}
    assert manager.match_skills("r", "chat-9") == set()


def _shared_manager(tmp_path: Path) -> tuple[SkillManager, Path]:
    shared = tmp_path / "shared"
    shared.mkdir(parents=True, exist_ok=True)
    return (
        SkillManager(personas_root=tmp_path, shared_root=shared, chat_cwd_root=None),
        shared,
    )


def test_compact_index_renders_described_entries(tmp_path: Path) -> None:
    """desc_chars>0 renders `/name — desc` lines with `…` on truncation."""
    manager, shared = _shared_manager(tmp_path)
    long_desc = "R" * 80
    _write_skill(
        shared / "skills",
        "review",
        f"---\nname: review\ndescription: {long_desc}\n---\n\nBody.\n",
    )
    _write_skill(
        shared / "skills",
        "body",
        "---\nname: body\ndescription: Body state\n---\n\nBody.\n",
    )

    compact = manager.skill_index_text(
        None,
        active={"review", "body"},
        compact=True,
        relevant_only=True,
        desc_chars=60,
        index_max_chars=1400,
    )
    assert compact is not None
    assert compact.startswith("## Available skills\n\n")
    assert f"/review — {'R' * 60}…" in compact
    assert "R" * 80 not in compact
    assert "/body — Body state" in compact
    assert compact.rstrip().endswith("Say `/skills` for full descriptions.")


def test_compact_index_overflow_tail_true_hidden_count(tmp_path: Path) -> None:
    """index_max_chars overflow emits whole entries plus a `+N more` tail."""
    manager, shared = _shared_manager(tmp_path)
    desc = "d" * 55
    for i in range(10):
        _write_skill(
            shared / "skills",
            f"skill-{i:02d}",
            f"---\nname: skill-{i:02d}\ndescription: {desc}\n---\n\nBody.\n",
        )

    shown = 3
    entry_len = len(f"/skill-00 — {desc}")
    tail = "… +7 more — call `skills_index` (MCP) for the full catalog"
    cap = len("## Available skills\n\n") + shown * (entry_len + 1) - 1 + 1 + len(tail)

    compact = manager.skill_index_text(
        None,
        active={f"skill-{i:02d}" for i in range(10)},
        compact=True,
        relevant_only=True,
        desc_chars=60,
        index_max_chars=cap,
    )
    assert compact is not None
    assert len(compact) <= cap
    lines = compact.splitlines()
    entry_lines = [line for line in lines if line.startswith("/")]
    assert len(entry_lines) == shown
    # Entries are emitted whole only — every shown line is a complete entry.
    for line in entry_lines:
        assert line.endswith(desc)
    assert lines[-1] == tail
    assert "Say `/skills`" not in compact


def test_compact_index_desc_chars_zero_is_names_only(tmp_path: Path) -> None:
    """desc_chars=0 restores the byte-identical names-only one-liner."""
    manager, shared = _shared_manager(tmp_path)
    _write_skill(
        shared / "skills",
        "review",
        "---\nname: review\ndescription: Review staged changes\n---\n\nBody.\n",
    )
    _write_skill(
        shared / "skills",
        "body",
        "---\nname: body\ndescription: Body state\n---\n\nBody.\n",
    )
    active = {"review", "body"}
    baseline = manager.skill_index_text(None, active=active, compact=True, relevant_only=True)
    zeroed = manager.skill_index_text(
        None,
        active=active,
        compact=True,
        relevant_only=True,
        desc_chars=0,
        index_max_chars=1400,
    )
    assert baseline is not None
    # Byte-identical to the names-only path — the literal shape of the old
    # one-liner (`/a, /b. Say '/skills' …`) is preserved.
    assert zeroed == baseline
    assert zeroed.startswith("## Available skills\n\n/")
    assert ". Say `/skills` for full descriptions." in zeroed
    assert "—" not in zeroed


def test_compact_index_missing_description(tmp_path: Path) -> None:
    """A skill without description renders `no description` in compact mode."""
    manager, shared = _shared_manager(tmp_path)
    _write_skill(
        shared / "skills",
        "nodesc",
        "---\nname: nodesc\n---\n\nBody.\n",
    )
    compact = manager.skill_index_text(
        None,
        active={"nodesc"},
        compact=True,
        relevant_only=True,
        desc_chars=60,
        index_max_chars=1400,
    )
    assert compact is not None
    assert "/nodesc — no description" in compact


def test_skill_catalog_text_full_untruncated(tmp_path: Path) -> None:
    """The shared catalog renderer returns every skill with full description
    and enabled state — the `skills_index` MCP tool body."""
    manager, shared = _shared_manager(tmp_path)
    long_desc = "R" * 200
    _write_skill(
        shared / "skills",
        "review",
        f"---\nname: review\ndescription: {long_desc}\ntriggers:\n  - review staged\n---\n\nBody.\n",
    )
    _write_skill(
        shared / "skills",
        "body",
        "---\nname: body\n---\n\nBody.\n",
    )

    catalog = manager.skill_catalog_text(None, enabled={"review"})
    assert catalog is not None
    assert catalog.startswith("## Skill catalog")
    assert f"- /review (enabled) — {long_desc}" in catalog
    assert "triggers: review staged" in catalog
    assert "- /body (disabled) — no description" in catalog

    # enabled=None omits the state marker rather than guessing.
    unmarked = manager.skill_catalog_text(None)
    assert unmarked is not None
    assert "- /review — " in unmarked

    empty_root = tmp_path / "empty"
    empty_root.mkdir()
    empty = SkillManager(personas_root=empty_root, shared_root=empty_root, chat_cwd_root=None)
    assert empty.skill_catalog_text(None) is None
