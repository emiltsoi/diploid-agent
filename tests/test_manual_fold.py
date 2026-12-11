"""Focused tests for harness-managed manual fold artifacts and exactly-once restore."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from diploid_agent.config import (
    Config,
    DiploidConfig,
    HarnessConfig,
    ManualFoldConfig,
    McpConfig,
    McpServerConfig,
    PersonaConfig,
    PlanConfig,
    PluginConfig,
    Secrets,
    SkillsConfig,
)
from diploid_agent.engine.fake import FakeAgentEngine
from diploid_agent.manual_fold import (
    RESTORATION_SENTINEL,
    ManualFoldError,
    manual_fold_status,
    pending_path,
    validate_manifest,
    write_manual_fold,
)
from diploid_agent.models import ActiveTurn, SessionRecord
from diploid_agent.runtime import AgentRuntime


def _make_config(tmp_path: Path) -> Config:
    fixture_root = Path(__file__).parent / "fixtures" / "test-pilot"
    return Config(
        diploid=DiploidConfig(bin="/bin/echo", model="swe-1-7", context_window=100_000),
        persona=PersonaConfig(
            name="test-pilot",
            profile_root=fixture_root,
            fleet_root=tmp_path / "fleet",
        ),
        harness=HarnessConfig(
            sessions_root=tmp_path / "sessions",
            session_store_path=tmp_path / "sessions.jsonl",
            plan=PlanConfig(root=tmp_path / "plans"),
            memory={"backend": "file"},  # type: ignore[arg-type]
        ),
        secrets=Secrets(WINDSURF_API_KEY="test-key"),
    )


def _runtime(tmp_path: Path, config: Config | None = None) -> tuple[AgentRuntime, FakeAgentEngine]:
    config = config or _make_config(tmp_path)
    runtime = AgentRuntime(config)
    runtime.start()
    fake = FakeAgentEngine(config=config.engine)
    runtime.engine = fake
    runtime.task_engine.engine = fake
    return runtime, fake


def _write_fold_inputs(chat_dir: Path) -> None:
    chat_dir.mkdir(parents=True, exist_ok=True)
    (chat_dir / "chat_self_state.md").write_text("# self state\n\nstable synthetic state\n")
    (chat_dir / "chat_MEMORY.md").write_text("# chat memory\n\nsynthetic chat memory\n")
    (chat_dir / "chat_PROMOTED.md").write_text("synthetic promoted memory\n")
    (chat_dir / "chat_open_items.jsonl").write_text(
        '{"status":"open","summary":"synthetic open item"}\n'
    )


def _prompt_entries(fake: FakeAgentEngine) -> list[str]:
    return [entry[1].prompt for entry in fake.call_log if entry[0] == "prompt"]


def test_manual_fold_archives_and_injects_restoration_exactly_once(tmp_path: Path) -> None:
    runtime, fake = _runtime(tmp_path)
    try:
        first = runtime.process("chat-fold", "hello")
        assert first.reply == "ok"
        old_record = runtime.active_record("chat-fold")
        assert old_record is not None
        chat_dir = runtime.chat_dir("chat-fold")
        _write_fold_inputs(chat_dir)

        fold = runtime.manual_fold("chat-fold")
        assert "Manual fold complete" in fold.reply
        assert "Substrate /compact was not invoked" in (fold.notice or "")
        assert not any(entry[0] == "compact_session" for entry in fake.call_log)
        assert runtime.active_record("chat-fold") is None
        assert pending_path(chat_dir).exists()
        assert (chat_dir / ".archive" / str(old_record.session_number)).exists()
        status = manual_fold_status(chat_dir)
        assert status["pending"] is not None
        artifact_count = len(list((chat_dir / "manual-folds").glob("*/manifest.json")))
        assert artifact_count == 1

        second_fold = runtime.manual_fold("chat-fold")
        assert "Manual fold complete" not in second_fold.reply
        assert len(list((chat_dir / "manual-folds").glob("*/manifest.json"))) == artifact_count

        fake.replies = ["post-fold reply"]
        post = runtime.process("chat-fold", "synthetic post-fold prompt")
        assert post.reply == "post-fold reply"
        prompts = _prompt_entries(fake)
        assert len(prompts) == 2
        assert RESTORATION_SENTINEL not in prompts[0]
        assert prompts[1].count(RESTORATION_SENTINEL) == 1
        assert "stable synthetic state" in prompts[1]
        assert "synthetic open item" in prompts[1]
        assert not pending_path(chat_dir).exists()

        fake.replies = ["follow-up reply"]
        follow = runtime.process("chat-fold", "ordinary follow-up")
        assert follow.reply == "follow-up reply"
        prompts = _prompt_entries(fake)
        assert len(prompts) == 3
        assert RESTORATION_SENTINEL not in prompts[2]

        state = runtime.chat_state("chat-fold")
        assert state.sessions[old_record.session_number].manual_folded
        assert runtime.active_record("chat-fold") is not None
        assert runtime.active_record("chat-fold").session_number != old_record.session_number
    finally:
        runtime.shutdown()


def test_manual_fold_cancel_clears_pending_without_reopening_session(tmp_path: Path) -> None:
    runtime, _fake = _runtime(tmp_path)
    try:
        runtime.process("chat-cancel", "hello")
        record = runtime.active_record("chat-cancel")
        assert record is not None
        chat_dir = runtime.chat_dir("chat-cancel")
        _write_fold_inputs(chat_dir)
        assert "Manual fold complete" in runtime.manual_fold("chat-cancel").reply

        cancel = runtime.manual_fold("chat-cancel", action="cancel")
        assert "cleared" in cancel.reply
        assert not pending_path(chat_dir).exists()
        assert runtime.active_record("chat-cancel") is None
        assert runtime.chat_state("chat-cancel").sessions[record.session_number].manual_folded
        again = runtime.manual_fold("chat-cancel", action="cancel")
        assert "No pending" in again.reply
    finally:
        runtime.shutdown()


def test_manual_fold_busy_refusal_does_not_mutate(tmp_path: Path) -> None:
    runtime, _fake = _runtime(tmp_path)
    try:
        runtime.process("chat-busy", "hello")
        chat_dir = runtime.chat_dir("chat-busy")
        _write_fold_inputs(chat_dir)
        runtime._active_turns["chat-busy"] = ActiveTurn("chat-busy", "sid", "work", 0.0)
        result = runtime.manual_fold("chat-busy")
        assert "in progress" in result.reply
        assert not (chat_dir / "manual-folds").exists()
        assert runtime.active_record("chat-busy") is not None
    finally:
        runtime._active_turns.pop("chat-busy", None)
        runtime.shutdown()


def test_tampered_pending_bundle_fails_closed_without_consumption(tmp_path: Path) -> None:
    runtime, fake = _runtime(tmp_path)
    try:
        runtime.process("chat-tamper", "hello")
        chat_dir = runtime.chat_dir("chat-tamper")
        _write_fold_inputs(chat_dir)
        assert "Manual fold complete" in runtime.manual_fold("chat-tamper").reply
        restoration = next((chat_dir / "manual-folds").glob("*/restoration.md"))
        restoration.write_text("tampered", encoding="utf-8")
        before = len(_prompt_entries(fake))

        result = runtime.process("chat-tamper", "next prompt")
        assert "unsafe" in result.reply
        assert pending_path(chat_dir).exists()
        assert len(_prompt_entries(fake)) == before
    finally:
        runtime.shutdown()


def test_manual_fold_artifact_schema_and_unknown_window_degradation(tmp_path: Path) -> None:
    chat_dir = tmp_path / "sessions" / "chat-unit"
    _write_fold_inputs(chat_dir)
    record = SessionRecord(
        chat_id="chat-unit",
        session_number=7,
        session_id="sid-7",
        model="swe-1-7",
        persona="test-pilot",
        cwd=str(chat_dir),
        created_at=1.0,
        updated_at=2.0,
        turn_number=3,
    )
    artifact = write_manual_fold(
        chat_id="chat-unit",
        chat_dir=chat_dir,
        record=record,
        self_state_path=chat_dir / "chat_self_state.md",
        chat_memory_path=chat_dir / "chat_MEMORY.md",
        promoted_memory_path=chat_dir / "chat_PROMOTED.md",
        open_items_path=chat_dir / "chat_open_items.jsonl",
        persona_memory_path=tmp_path / "persona_MEMORY.md",
        config=ManualFoldConfig(nominal_window_tokens=100_000),
        context_window=None,
        chars_per_token=4.0,
        now=1_700_000_000.0,
    )
    validate_manifest(artifact.manifest)
    assert artifact.manifest["schema"] == "manual-fold-seam/v1"
    assert artifact.manifest["budget"]["window_known"] is False
    assert artifact.manifest["budget"]["fit"] == "degraded_unknown_window"
    assert artifact.manifest["degradation"]["state"] == "pointered"
    assert artifact.manifest["next_safe_action"] == "recall-first"
    source_states = {entry["id"]: entry["inclusion"] for entry in artifact.manifest["sources"]}
    assert source_states["open_items"] == "inline-full"
    assert source_states["self_state"] == "pointer"
    assert "stable synthetic state" not in artifact.restoration_text
    assert "synthetic open item" in artifact.restoration_text

    tampered = json.loads(json.dumps(artifact.manifest))
    tampered["unexpected"] = True
    with pytest.raises(ManualFoldError):
        validate_manifest(tampered)


def test_manual_fold_records_overflow_degradation_inside_hard_cap(tmp_path: Path) -> None:
    chat_dir = tmp_path / "sessions" / "chat-overflow"
    _write_fold_inputs(chat_dir)
    (chat_dir / "chat_open_items.jsonl").write_text(("open item " * 2000).strip() + "\n")
    record = SessionRecord(
        chat_id="chat-overflow",
        session_number=2,
        session_id="sid-overflow",
        model="swe-1-7",
        persona="test-pilot",
        cwd=str(chat_dir),
        created_at=1.0,
        updated_at=2.0,
    )
    artifact = write_manual_fold(
        chat_id="chat-overflow",
        chat_dir=chat_dir,
        record=record,
        self_state_path=chat_dir / "chat_self_state.md",
        chat_memory_path=chat_dir / "chat_MEMORY.md",
        promoted_memory_path=chat_dir / "chat_PROMOTED.md",
        open_items_path=chat_dir / "chat_open_items.jsonl",
        persona_memory_path=tmp_path / "persona_MEMORY.md",
        config=ManualFoldConfig(nominal_window_tokens=100_000),
        context_window=100_000,
        chars_per_token=4.0,
        now=1_700_000_000.0,
    )
    assert artifact.manifest["degradation"]["overflow"] is True
    assert artifact.manifest["budget"]["fit"] == "hard_max"
    assert (
        artifact.manifest["budget"]["estimated_tokens"]
        <= artifact.manifest["budget"]["hard_max_tokens"]
    )


def test_manual_fold_exact_critical_hard_cap_fails_closed(tmp_path: Path) -> None:
    chat_dir = tmp_path / "sessions" / "chat-small"
    chat_dir.mkdir(parents=True)
    huge = "x" * 5000
    (chat_dir / "chat_open_items.jsonl").write_text(huge + "\n")
    record = SessionRecord(
        chat_id="chat-small",
        session_number=1,
        session_id="sid-small",
        model="swe-1-7",
        persona="test-pilot",
        cwd=str(chat_dir),
        created_at=1.0,
        updated_at=2.0,
    )
    with pytest.raises(ManualFoldError, match="minimum manifest"):
        write_manual_fold(
            chat_id="chat-small",
            chat_dir=chat_dir,
            record=record,
            self_state_path=chat_dir / "missing_self.md",
            chat_memory_path=chat_dir / "missing_memory.md",
            promoted_memory_path=chat_dir / "missing_promoted.md",
            open_items_path=chat_dir / "chat_open_items.jsonl",
            persona_memory_path=chat_dir / "missing_persona.md",
            config=ManualFoldConfig(nominal_window_tokens=100, output_reserve_tokens=0),
            context_window=100,
            chars_per_token=4.0,
            now=1_700_000_000.0,
        )
    assert not (chat_dir / "manual-folds").exists()


def test_fold_http_route_forwards_action(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from diploid_agent.models import ChatResult
    from diploid_agent.transport.http import create_app

    runtime, _fake = _runtime(tmp_path)
    calls: list[tuple[str, str]] = []

    def fake_manual_fold(chat_id: str, action: str = "fold") -> ChatResult:
        calls.append((chat_id, action))
        return ChatResult(reply=f"manual fold {action}")

    runtime.manual_fold = fake_manual_fold  # type: ignore[method-assign]
    with TestClient(create_app(runtime.config, runtime)) as client:
        response = client.post("/fold", json={"chat_id": "chat-http", "action": "status"})
    assert response.status_code == 200
    assert response.json()["reply"] == "manual fold status"
    assert calls == [("chat-http", "status")]


def test_telegram_fold_command_forwards_action() -> None:
    from diploid_agent.transport.telegram.commands import TelegramCommandMixin
    from diploid_agent.transport.telegram.models import ChatInput

    class Handler:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        def call(self, **kwargs):
            self.calls.append(kwargs)
            return {"reply": "fold status", "notice": None}

    class Host(TelegramCommandMixin):
        def __init__(self) -> None:
            self.command_handler = Handler()
            self.results: list[dict] = []
            self.texts: list[str] = []

        def _send_result(self, chat_id, result, reply_to_message_id=None):
            self.results.append(result)

        def _send_text(self, chat_id, text, reply_to_message_id=None):
            self.texts.append(text)

    host = Host()
    handled = host._handle_command(
        ChatInput(chat_id=42, message_id=1, text="/fold status"), "/fold", "status"
    )
    assert handled
    assert host.command_handler.calls[0]["method"] == "manual_fold"
    assert host.command_handler.calls[0]["action"] == "status"
    assert host.command_handler.calls[0]["http_path"] == "/fold"
    assert host.results[0]["reply"] == "fold status"

    host._handle_command(ChatInput(chat_id=42, message_id=2, text="/fold nope"), "/fold", "nope")
    assert host.texts[-1] == "Usage: /fold [status|cancel]"


def test_manual_fold_pending_restoration_survives_harness_restart(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    runtime = AgentRuntime(config)
    runtime.start()
    fake = FakeAgentEngine(config=config.engine)
    runtime.engine = fake
    runtime.task_engine.engine = fake
    try:
        runtime.process("chat-restart", "hello")
        chat_dir = runtime.chat_dir("chat-restart")
        _write_fold_inputs(chat_dir)
        assert "Manual fold complete" in runtime.manual_fold("chat-restart").reply
    finally:
        runtime.shutdown()

    restarted = AgentRuntime(config)
    restarted.start()
    fake2 = FakeAgentEngine(config=config.engine)
    restarted.engine = fake2
    restarted.task_engine.engine = fake2
    try:
        assert pending_path(chat_dir).exists()
        assert restarted.active_record("chat-restart") is None
        result = restarted.process("chat-restart", "post-restart prompt")
        assert result.reply == "ok"
        prompts = _prompt_entries(fake2)
        assert len(prompts) == 1
        assert prompts[0].count(RESTORATION_SENTINEL) == 1
        assert not pending_path(chat_dir).exists()
    finally:
        restarted.shutdown()


def _prompt_request_objects(fake: FakeAgentEngine):
    return [entry[1] for entry in fake.call_log if entry[0] == "prompt"]


def test_manual_fold_preserves_mcp_control_plane_across_boundary_and_new(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    config.harness.mcp = McpConfig(
        servers=[
            McpServerConfig(name="github", command="npx", args=["-y"], env=[]),
            McpServerConfig(name="local", command="/bin/echo", args=["local"], env=[]),
        ],
        default_enabled=["github"],
    )
    runtime, fake = _runtime(tmp_path, config)
    chat_id = "chat-fold-mcp"
    try:
        runtime.process(chat_id, "hello")
        parent = runtime.active_record(chat_id)
        assert parent is not None
        assert parent.enabled_mcp_servers == ["github"]
        runtime.mcp_enable(chat_id, "local")
        runtime.mcp_disable(chat_id, "github")
        assert parent.enabled_mcp_servers == ["local"]
        assert parent.disabled_mcp_servers == ["github"]
        chat_dir = runtime.chat_dir(chat_id)
        _write_fold_inputs(chat_dir)
        assert "Manual fold complete" in runtime.manual_fold(chat_id).reply

        # Defaults are additive across the boundary: a server added after the
        # fold joins the inherited effective set, while explicit disables win.
        config.harness.mcp.servers.append(
            McpServerConfig(name="fresh", command="/bin/echo", args=["fresh"], env=[])
        )
        config.harness.mcp.default_enabled.append("fresh")

        result = runtime.process(chat_id, "post-fold prompt")
        assert result.reply == "ok"
        post_request = _prompt_request_objects(fake)[-1]
        assert {server["name"] for server in post_request.mcp_servers or []} == {
            "fresh",
            "local",
        }
        new_record = runtime.active_record(chat_id)
        assert new_record is not None
        assert new_record.enabled_mcp_servers == ["fresh", "local"]
        assert new_record.disabled_mcp_servers == ["github"]
        assert not runtime._mcp_skills._mcp_record_drifted(chat_id, new_record)
        assert runtime._chat_store.manual_fold_control_plane_parent(chat_id) is None

        # The copied subtractive state is isolated from the archived parent.
        new_record.disabled_mcp_servers.append("mutation-probe")
        assert parent.disabled_mcp_servers == ["github"]
        new_record.disabled_mcp_servers.remove("mutation-probe")

        # The inheritance is not one-boundary-only: /new carries the same
        # per-chat MCP posture forward instead of re-adding the disable.
        runtime.new_session(chat_id)
        second_record = runtime.active_record(chat_id)
        assert second_record is not None
        assert second_record.session_number != new_record.session_number
        assert second_record.disabled_mcp_servers == ["github"]
        assert second_record.enabled_mcp_servers == ["fresh", "local"]
        assert not runtime._mcp_skills._mcp_record_drifted(chat_id, second_record)
    finally:
        runtime.shutdown()


@pytest.mark.parametrize("mode", ["missing", "not-folded", "session-id", "chat-id"])
def test_manual_fold_control_plane_parent_failure_fails_closed(tmp_path: Path, mode: str) -> None:
    runtime, fake = _runtime(tmp_path)
    chat_id = f"chat-fold-parent-{mode}"
    try:
        runtime.process(chat_id, "hello")
        parent = runtime.active_record(chat_id)
        assert parent is not None
        chat_dir = runtime.chat_dir(chat_id)
        _write_fold_inputs(chat_dir)
        assert "Manual fold complete" in runtime.manual_fold(chat_id).reply
        state = runtime.chat_state(chat_id)
        folded = state.sessions[parent.session_number]
        if mode == "missing":
            del state.sessions[parent.session_number]
        elif mode == "not-folded":
            folded.manual_folded = False
        elif mode == "session-id":
            folded.session_id = "not-the-manifest-session"
        elif mode == "chat-id":
            folded.chat_id = "another-chat"
        before = len(_prompt_request_objects(fake))
        session_numbers_before = set(state.sessions)

        result = runtime.process(chat_id, "must not run")
        if mode == "not-folded":
            # Unmarking the fold flag makes the archived record active again,
            # so the older pending-plus-live inconsistency refusal fires first.
            assert "state is inconsistent" in result.reply
        else:
            assert "control-plane state is unsafe" in result.reply
            assert "not consumed" in (result.notice or "")
        assert pending_path(chat_dir).exists()
        assert len(_prompt_request_objects(fake)) == before
        assert set(state.sessions) == session_numbers_before
    finally:
        runtime.shutdown()


def test_manual_fold_preserves_skill_and_plugin_control_plane(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    shared = tmp_path / "personas" / "shared"
    for name, text in {
        "review": "Review things.",
        "manual": "Manual things.",
    }.items():
        skill_dir = shared / "skills" / name
        skill_dir.mkdir(parents=True)
        skill_dir.joinpath("SKILL.md").write_text(
            f"---\nname: {name}\n---\n\n{text}\n",
            encoding="utf-8",
        )
    config.harness.skills = SkillsConfig(shared_root=shared, default_enabled=["review"])
    config.harness.plugins = [
        PluginConfig(
            name="authorship",
            enabled=True,
            module="diploid_agent.plugins.authorship",
        )
    ]
    runtime, fake = _runtime(tmp_path, config)
    chat_id = "chat-fold-control-plane"
    try:
        runtime.process(chat_id, "hello")
        parent = runtime.active_record(chat_id)
        assert parent is not None
        first_prompt = _prompt_request_objects(fake)[-1].prompt
        assert "## Authorship toggles" in first_prompt
        runtime.skill_enable(chat_id, "manual")
        runtime.skill_disable(chat_id, "review")
        runtime.plugin_toggle("authorship", enabled=False, chat_id=chat_id)
        assert parent.enabled_skills == ["manual"]
        assert parent.disabled_skills == ["review"]
        assert parent.plugin_overrides == {"authorship": False}

        chat_dir = runtime.chat_dir(chat_id)
        _write_fold_inputs(chat_dir)
        assert "Manual fold complete" in runtime.manual_fold(chat_id).reply
        result = runtime.process(chat_id, "post-fold prompt")
        assert result.reply == "ok"

        post_prompt = _prompt_request_objects(fake)[-1].prompt
        assert "## Authorship toggles" not in post_prompt
        new_record = runtime.active_record(chat_id)
        assert new_record is not None
        assert new_record.enabled_skills == ["manual"]
        assert new_record.disabled_skills == ["review"]
        assert new_record.plugin_overrides == {"authorship": False}
        assert (chat_dir / ".devin" / "skills" / "manual" / "SKILL.md").exists()
        assert not (chat_dir / ".devin" / "skills" / "review" / "SKILL.md").exists()

        # Copied control-plane containers are isolated from the folded parent.
        new_record.disabled_skills.append("mutation-probe")
        new_record.plugin_overrides["mutation-probe"] = True
        assert parent.disabled_skills == ["review"]
        assert parent.plugin_overrides == {"authorship": False}
        new_record.disabled_skills.remove("mutation-probe")
        del new_record.plugin_overrides["mutation-probe"]

        # The second ordinary boundary also preserves the inherited posture.
        runtime.new_session(chat_id)
        second_record = runtime.active_record(chat_id)
        assert second_record is not None
        assert second_record.enabled_skills == ["manual"]
        assert second_record.disabled_skills == ["review"]
        assert second_record.plugin_overrides == {"authorship": False}
    finally:
        runtime.shutdown()


def test_manual_fold_control_plane_scope_cleared_on_turn_error(tmp_path: Path, monkeypatch) -> None:
    runtime, fake = _runtime(tmp_path)
    chat_id = "chat-fold-error-cleanup"
    try:
        runtime.process(chat_id, "hello")
        chat_dir = runtime.chat_dir(chat_id)
        _write_fold_inputs(chat_dir)
        assert "Manual fold complete" in runtime.manual_fold(chat_id).reply

        prompt_calls = []

        def failing_prompt(*args, **kwargs):
            prompt_calls.append((args, kwargs))
            raise RuntimeError("post-fold engine exploded")

        monkeypatch.setattr(fake, "prompt", failing_prompt)
        result = runtime.process(chat_id, "post-fold prompt")

        assert prompt_calls
        assert "Unexpected error: post-fold engine exploded" in result.reply
        assert runtime._chat_store.manual_fold_control_plane_parent(chat_id) is None
        assert runtime.active_record(chat_id) is None
        assert not pending_path(chat_dir).exists()
    finally:
        runtime.shutdown()
