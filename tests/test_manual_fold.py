"""Focused tests for harness-managed manual fold artifacts and exactly-once restore."""

from __future__ import annotations

import json
import sys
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
        diploid=DiploidConfig(bin=sys.executable, model="swe-1-7", context_window=100_000),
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
        delivery = manual_fold_status(chat_dir)["delivery"]
        assert delivery["state"] == "completed"
        assert delivery["rearm_count"] == 0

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
        assert manual_fold_status(chat_dir)["delivery"]["state"] == "cancelled"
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
    assert artifact.manifest["budget"]["window_source"] == "nominal_default"
    assert artifact.manifest["budget"]["applicable_window_tokens"] == 100_000
    assert artifact.manifest["budget"]["fit"] == "degraded_unknown_window"
    assert artifact.manifest["degradation"]["state"] == "pointered"
    assert artifact.manifest["next_safe_action"] == "recall-first"
    source_states = {entry["id"]: entry["inclusion"] for entry in artifact.manifest["sources"]}
    assert source_states["open_items"] == "inline-full"
    assert source_states["self_state"] == "pointer"
    assert "stable synthetic state" not in artifact.restoration_text
    assert "synthetic open item" in artifact.restoration_text

    # v1 artifacts written before window_source existed are still valid;
    # otherwise a pre-upgrade pending restoration would wedge the chat.
    legacy = json.loads(json.dumps(artifact.manifest))
    legacy["budget"].pop("window_source")
    validate_manifest(legacy)

    missing_required = json.loads(json.dumps(legacy))
    missing_required["budget"].pop("target_ratio")
    with pytest.raises(ManualFoldError, match="missing fields target_ratio"):
        validate_manifest(missing_required)

    unknown_budget_field = json.loads(json.dumps(legacy))
    unknown_budget_field["budget"]["unexpected"] = True
    with pytest.raises(ManualFoldError, match="unknown fields unexpected"):
        validate_manifest(unknown_budget_field)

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
        recover = client.post("/fold", json={"chat_id": "chat-http", "action": "recover"})
    assert response.status_code == 200
    assert response.json()["reply"] == "manual fold status"
    assert recover.status_code == 200
    assert calls == [("chat-http", "status"), ("chat-http", "recover")]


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
    assert host.texts[-1] == "Usage: /fold [status|cancel|recover]"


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
        original_prompt = fake.prompt

        def failing_prompt(*args, **kwargs):
            prompt_calls.append((args, kwargs))
            raise RuntimeError("post-fold engine exploded")

        monkeypatch.setattr(fake, "prompt", failing_prompt)
        result = runtime.process(chat_id, "post-fold prompt")

        assert prompt_calls
        assert "Unexpected error: post-fold engine exploded" in result.reply
        assert runtime._chat_store.manual_fold_control_plane_parent(chat_id) is None
        assert runtime.active_record(chat_id) is None
        assert pending_path(chat_dir).exists()
        status = manual_fold_status(chat_dir)
        assert status["pending"]["lifecycle_state"] == "uncertain"
        assert "engine prompt invocation started" in status["pending"]["failure"]

        calls_after_failure = len(prompt_calls)
        blocked = runtime.process(chat_id, "must not continue automatically")
        assert "delivery is uncertain" in blocked.reply
        assert len(prompt_calls) == calls_after_failure

        cancel = runtime.manual_fold(chat_id, action="cancel")
        assert "Refusing to cancel" in cancel.reply
        recovered = runtime.manual_fold(chat_id, action="recover")
        assert "re-armed" in recovered.reply
        status = manual_fold_status(chat_dir)
        assert status["pending"]["lifecycle_state"] == "pending"
        assert status["pending"]["rearm_count"] == 1

        monkeypatch.setattr(fake, "prompt", original_prompt)
        result = runtime.process(chat_id, "recovered post-fold prompt")
        assert result.reply == "ok"
        assert not pending_path(chat_dir).exists()
        delivery = manual_fold_status(chat_dir)["delivery"]
        assert delivery["state"] == "completed"
        assert delivery["rearm_count"] == 1
        prompts = _prompt_entries(fake)
        assert prompts[-1].count(RESTORATION_SENTINEL) == 1
    finally:
        runtime.shutdown()


def test_manual_fold_plugin_short_circuit_leaves_pending_armed(tmp_path: Path, monkeypatch) -> None:
    from diploid_agent.models import ChatResult

    runtime, fake = _runtime(tmp_path)
    chat_id = "chat-fold-plugin-short-circuit"
    try:
        runtime.process(chat_id, "hello")
        chat_dir = runtime.chat_dir(chat_id)
        _write_fold_inputs(chat_dir)
        assert "Manual fold complete" in runtime.manual_fold(chat_id).reply
        prompt_calls_before = len(_prompt_entries(fake))

        def short_circuit(_chat_id, _ctx):
            return ChatResult(reply="plugin handled without engine", notice="short-circuit")

        monkeypatch.setattr(runtime._plugins, "before_engine_call", short_circuit)
        result = runtime.process(chat_id, "post-fold prompt")
        assert result.reply == "plugin handled without engine"
        assert "remains pending" in (result.notice or "")
        assert len(_prompt_entries(fake)) == prompt_calls_before
        assert runtime.active_record(chat_id) is None
        status = manual_fold_status(chat_dir)
        assert status["pending"]["lifecycle_state"] == "pending"
        assert pending_path(chat_dir).exists()
    finally:
        runtime.shutdown()


def test_manual_fold_v1_pending_marker_remains_valid_and_delivers(tmp_path: Path) -> None:
    runtime, fake = _runtime(tmp_path)
    chat_id = "chat-fold-v1-pending"
    try:
        runtime.process(chat_id, "hello")
        chat_dir = runtime.chat_dir(chat_id)
        _write_fold_inputs(chat_dir)
        assert "Manual fold complete" in runtime.manual_fold(chat_id).reply
        marker = pending_path(chat_dir)
        data = json.loads(marker.read_text(encoding="utf-8"))
        assert data["schema"] == "manual-fold-pending/v2"
        for key in ("lifecycle_state", "state_updated_at", "failure", "rearm_count"):
            data.pop(key)
        data["schema"] = "manual-fold-pending/v1"
        marker.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n", encoding="utf-8")

        result = runtime.process(chat_id, "post-fold prompt")
        assert result.reply == "ok"
        assert _prompt_entries(fake)[-1].count(RESTORATION_SENTINEL) == 1
        assert not marker.exists()
    finally:
        runtime.shutdown()


def test_manual_fold_marker_transition_failure_refuses_before_dispatch(
    tmp_path: Path, monkeypatch
) -> None:
    import diploid_agent.turn.pipeline as pipeline_module

    runtime, fake = _runtime(tmp_path)
    chat_id = "chat-fold-transition-failure"
    try:
        runtime.process(chat_id, "hello")
        chat_dir = runtime.chat_dir(chat_id)
        _write_fold_inputs(chat_dir)
        assert "Manual fold complete" in runtime.manual_fold(chat_id).reply
        prompt_calls_before = len(_prompt_entries(fake))

        def failing_transition(*args, **kwargs):
            raise ManualFoldError("simulated marker write failure")

        monkeypatch.setattr(pipeline_module, "transition_pending_restoration", failing_transition)
        result = runtime.process(chat_id, "post-fold prompt")
        assert "could not be armed safely" in result.reply
        assert "not dispatched" in (result.notice or "")
        assert len(_prompt_entries(fake)) == prompt_calls_before
        assert runtime.active_record(chat_id) is None
        status = manual_fold_status(chat_dir)
        assert status["pending"]["lifecycle_state"] == "pending"
    finally:
        runtime.shutdown()


def test_manual_fold_archive_failure_disarms_pending_and_keeps_live_record(
    tmp_path: Path, monkeypatch
) -> None:
    runtime, _fake = _runtime(tmp_path)
    chat_id = "chat-fold-archive-failure"
    try:
        runtime.process(chat_id, "hello")
        record = runtime.active_record(chat_id)
        assert record is not None
        chat_dir = runtime.chat_dir(chat_id)
        _write_fold_inputs(chat_dir)

        def failing_archive(*args, **kwargs):
            raise RuntimeError("simulated archive failure")

        monkeypatch.setattr(runtime, "archive_active_session", failing_archive)
        result = runtime.manual_fold(chat_id)
        assert "failed while archiving" in result.reply
        assert not pending_path(chat_dir).exists()
        assert runtime.active_record(chat_id) is not None
        assert not runtime.chat_state(chat_id).sessions[record.session_number].manual_folded
    finally:
        runtime.shutdown()


def test_manual_fold_uncertain_state_survives_harness_restart(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    runtime = AgentRuntime(config)
    runtime.start()
    fake = FakeAgentEngine(config=config.engine)
    runtime.engine = fake
    runtime.task_engine.engine = fake
    chat_id = "chat-fold-uncertain-restart"
    try:
        runtime.process(chat_id, "hello")
        chat_dir = runtime.chat_dir(chat_id)
        _write_fold_inputs(chat_dir)
        assert "Manual fold complete" in runtime.manual_fold(chat_id).reply

        def failing_prompt(*args, **kwargs):
            raise RuntimeError("post-fold engine exploded")

        fake.prompt = failing_prompt
        result = runtime.process(chat_id, "post-fold prompt")
        assert "Unexpected error" in result.reply
        assert manual_fold_status(chat_dir)["pending"]["lifecycle_state"] == "uncertain"
    finally:
        runtime.shutdown()

    restarted = AgentRuntime(config)
    restarted.start()
    fake2 = FakeAgentEngine(config=config.engine)
    restarted.engine = fake2
    restarted.task_engine.engine = fake2
    try:
        assert manual_fold_status(chat_dir)["pending"]["lifecycle_state"] == "uncertain"
        blocked = restarted.process(chat_id, "must not continue automatically")
        assert "delivery is uncertain" in blocked.reply
        assert not _prompt_entries(fake2)
        recovered = restarted.manual_fold(chat_id, action="recover")
        assert "re-armed" in recovered.reply
        result = restarted.process(chat_id, "recovered post-fold prompt")
        assert result.reply == "ok"
        assert _prompt_entries(fake2)[-1].count(RESTORATION_SENTINEL) == 1
        assert not pending_path(chat_dir).exists()
    finally:
        restarted.shutdown()


def test_manual_fold_transport_failure_suppresses_unhydrated_rehydrate(
    tmp_path: Path, monkeypatch
) -> None:
    runtime, fake = _runtime(tmp_path)
    chat_id = "chat-fold-no-rehydrate"
    try:
        runtime.process(chat_id, "hello")
        chat_dir = runtime.chat_dir(chat_id)
        _write_fold_inputs(chat_dir)
        assert "Manual fold complete" in runtime.manual_fold(chat_id).reply
        timeout_calls = []

        def timing_out_prompt(*args, **kwargs):
            timeout_calls.append((args, kwargs))
            raise TimeoutError("post-fold engine timed out")

        monkeypatch.setattr(fake, "prompt", timing_out_prompt)
        result = runtime.process(chat_id, "post-fold prompt")
        assert "Could not complete the first post-fold prompt" in result.reply
        assert "Automatic rehydration was suppressed" in (result.notice or "")
        assert len(timeout_calls) == 1
        assert runtime.active_record(chat_id) is None
        assert manual_fold_status(chat_dir)["pending"]["lifecycle_state"] == "uncertain"
    finally:
        runtime.shutdown()


def test_manual_fold_empty_reply_does_not_orphan_delivered_session(tmp_path: Path) -> None:
    runtime, fake = _runtime(tmp_path)
    chat_id = "chat-fold-empty-reply"
    try:
        runtime.process(chat_id, "hello")
        chat_dir = runtime.chat_dir(chat_id)
        _write_fold_inputs(chat_dir)
        assert "Manual fold complete" in runtime.manual_fold(chat_id).reply
        prompts_before = len(_prompt_entries(fake))
        fake.replies = [""]

        result = runtime.process(chat_id, "post-fold prompt")
        assert result.reply == ""
        assert len(_prompt_entries(fake)) == prompts_before + 1
        assert not pending_path(chat_dir).exists()
        assert manual_fold_status(chat_dir)["delivery"]["state"] == "completed"
        assert runtime.active_record(chat_id) is not None
        assert "automatic rehydration was suppressed" in (result.notice or "")
    finally:
        runtime.shutdown()


def test_manual_fold_completion_bookkeeping_failure_is_dedicated_and_fail_closed(
    tmp_path: Path, monkeypatch
) -> None:
    import diploid_agent.turn.pipeline as pipeline_module

    runtime, fake = _runtime(tmp_path)
    chat_id = "chat-fold-consume-failure"
    try:
        runtime.process(chat_id, "hello")
        chat_dir = runtime.chat_dir(chat_id)
        _write_fold_inputs(chat_dir)
        assert "Manual fold complete" in runtime.manual_fold(chat_id).reply
        prompts_before = len(_prompt_entries(fake))

        def failing_consume(*args, **kwargs):
            raise ManualFoldError("simulated completion receipt failure")

        monkeypatch.setattr(pipeline_module, "consume_pending_restoration", failing_consume)
        result = runtime.process(chat_id, "post-fold prompt")
        assert "delivery evidence could not be completed safely" in result.reply
        assert "completion bookkeeping failed" in (result.notice or "")
        assert len(_prompt_entries(fake)) == prompts_before + 1
        # The post-fold SessionRecord is durably persisted before consumption so
        # a bookkeeping failure cannot lose the live session, while pending stays
        # uncertain for explicit operator inspection/recovery.
        assert runtime.active_record(chat_id) is not None
        assert manual_fold_status(chat_dir)["pending"]["lifecycle_state"] == "uncertain"
    finally:
        runtime.shutdown()


# ------------------------------------------------------------------ Wave 5B tests


def test_manual_fold_records_current_turn_number_not_next(tmp_path: Path) -> None:
    chat_dir = tmp_path / "sessions" / "chat-turn-num"
    _write_fold_inputs(chat_dir)
    record = SessionRecord(
        chat_id="chat-turn-num",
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
        chat_id="chat-turn-num",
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
    assert artifact.fold_id.startswith("s7-t3-")
    assert artifact.manifest["session"]["turn_number"] == 3
    assert "- source_turn_number: 3" in artifact.restoration_text


def test_manual_fold_artifact_path_and_source_hardening(tmp_path: Path) -> None:
    from diploid_agent.manual_fold import _artifact_path, _load_source, read_pending_restoration

    chat_dir = tmp_path / "sessions" / "chat-sec"
    chat_dir.mkdir(parents=True)
    outside = tmp_path / "secret.txt"
    outside.write_text("top-secret", encoding="utf-8")

    # Reject absolute paths, traversal, backslash separators, and paths outside manual-folds/.
    for bad in (
        str(outside.resolve()),
        "../secret.txt",
        "manual-folds/../../secret.txt",
        "manual-folds\\fold\\manifest.json",
        "chat_MEMORY.md",
        "manual-folds",
        "",
    ):
        with pytest.raises(ManualFoldError):
            _artifact_path(chat_dir, bad, "test path")

    # Reject non-regular files (directories).
    non_regular = chat_dir / "dir_source"
    non_regular.mkdir()
    with pytest.raises(ManualFoldError, match="regular file"):
        _load_source(non_regular, "self_state", "compressible")

    # Reject symlinks when the OS permits creating them.
    folds_root = chat_dir / "manual-folds"
    folds_root.mkdir()
    source_link = chat_dir / "chat_self_state.md"
    pending_link = pending_path(chat_dir)
    try:
        source_link.symlink_to(outside)
        pending_link.symlink_to(outside)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable in this environment: {exc}")

    with pytest.raises(ManualFoldError, match="symlink"):
        _load_source(source_link, "self_state", "compressible")
    with pytest.raises(ManualFoldError, match="symlink"):
        read_pending_restoration(chat_dir)


def test_manual_fold_recover_refuses_completed_receipt_and_clears_stale_pending(
    tmp_path: Path,
) -> None:
    from diploid_agent.manual_fold import (
        DELIVERY_NAME,
        DELIVERY_SCHEMA,
        recover_pending_restoration,
        transition_pending_restoration,
        write_pending_marker,
    )

    chat_dir = tmp_path / "sessions" / "chat-double-inject"
    _write_fold_inputs(chat_dir)
    record = SessionRecord(
        chat_id="chat-double-inject",
        session_number=1,
        session_id="sid-1",
        model="swe-1-7",
        persona="test-pilot",
        cwd=str(chat_dir),
        created_at=1.0,
        updated_at=2.0,
        turn_number=1,
    )
    artifact = write_manual_fold(
        chat_id="chat-double-inject",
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
    write_pending_marker(chat_dir, artifact)
    transition_pending_restoration(chat_dir, artifact.fold_id, "uncertain", failure="crash")
    receipt = {
        "schema": DELIVERY_SCHEMA,
        "chat_id": "chat-double-inject",
        "fold_id": artifact.fold_id,
        "created_at": "2026-01-01T00:00:00+00:00",
        "state": "completed",
        "failure": "",
        "rearm_count": 0,
        "manifest_sha256": artifact.manifest_sha256,
        "restoration_sha256": artifact.restoration_sha256,
    }
    (artifact.artifact_dir / DELIVERY_NAME).write_text(json.dumps(receipt), encoding="utf-8")

    with pytest.raises(ManualFoldError, match="already completed"):
        recover_pending_restoration(chat_dir)
    assert not pending_path(chat_dir).exists()


def test_manual_fold_status_deterministic_order_and_non_dict_receipt(tmp_path: Path) -> None:
    import os

    from diploid_agent.manual_fold import DELIVERY_NAME

    chat_dir = tmp_path / "sessions" / "chat-status-order"
    _write_fold_inputs(chat_dir)
    record = SessionRecord(
        chat_id="chat-status-order",
        session_number=1,
        session_id="sid-1",
        model="swe-1-7",
        persona="test-pilot",
        cwd=str(chat_dir),
        created_at=1.0,
        updated_at=2.0,
        turn_number=1,
    )
    older = write_manual_fold(
        chat_id="chat-status-order",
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
    record.turn_number = 2
    newer = write_manual_fold(
        chat_id="chat-status-order",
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
        now=1_700_000_100.0,
    )
    # Invert mtimes: status must still select `newer` by (created_at, fold_id).
    os.utime(older.manifest_path, (2_000_000_000, 2_000_000_000))
    os.utime(newer.manifest_path, (1_000_000_000, 1_000_000_000))
    (newer.artifact_dir / DELIVERY_NAME).write_text("[]", encoding="utf-8")

    status = manual_fold_status(chat_dir)
    assert status["last_fold"]["fold_id"] == newer.fold_id
    assert any("not a JSON object" in err for err in status["errors"])


def test_session_ops_refuse_on_pending_fold_and_restart_drain(tmp_path: Path) -> None:
    runtime, _fake = _runtime(tmp_path)
    chat_id = "chat-guards"
    try:
        runtime.process(chat_id, "hello")
        chat_dir = runtime.chat_dir(chat_id)
        _write_fold_inputs(chat_dir)
        assert "Manual fold complete" in runtime.manual_fold(chat_id).reply
        assert pending_path(chat_dir).exists()

        for res in (
            runtime.new_session(chat_id),
            runtime.switch_model(chat_id, "swe-1-7"),
            runtime.resume_session(chat_id, 1),
            runtime.branch_session(chat_id, 1),
        ):
            assert "manual-fold restoration is pending" in res.reply
            assert "/fold cancel" in (res.notice or "")

        runtime.manual_fold(chat_id, action="cancel")
        runtime._restart_draining.set()
        for res in (
            runtime.new_session(chat_id),
            runtime.resume_session(chat_id, 1),
            runtime.branch_session(chat_id, 1),
        ):
            assert "draining for a restart" in res.reply
    finally:
        runtime._restart_draining.clear()
        runtime.shutdown()


def test_manual_fold_append_and_pending_failure_ordering(tmp_path: Path, monkeypatch) -> None:
    import diploid_agent.turn.session as session_module

    runtime, _fake = _runtime(tmp_path)
    chat_id = "chat-fold-order"
    try:
        runtime.process(chat_id, "hello")
        record = runtime.active_record(chat_id)
        assert record is not None
        chat_dir = runtime.chat_dir(chat_id)
        _write_fold_inputs(chat_dir)

        original_append = runtime.append_record

        def failing_append(rec):
            if rec.manual_folded:
                raise RuntimeError("simulated store write failure")
            return original_append(rec)

        monkeypatch.setattr(runtime, "append_record", failing_append)
        res = runtime.manual_fold(chat_id)
        assert "failed while archiving" in res.reply
        assert not pending_path(chat_dir).exists()
        assert record.manual_folded is False

        # Restore append_record, make write_pending_marker fail after fold committed.
        monkeypatch.setattr(runtime, "append_record", original_append)

        def failing_marker(*args, **kwargs):
            raise OSError("disk full")

        monkeypatch.setattr(session_module, "write_pending_marker", failing_marker)
        res2 = runtime.manual_fold(chat_id)
        assert "pending restoration could not be armed" in res2.reply
        assert record.manual_folded is True
        assert not pending_path(chat_dir).exists()
    finally:
        runtime.shutdown()


def test_switch_model_in_place_effort_failure_and_clear_stale_effort(
    tmp_path: Path, monkeypatch
) -> None:
    runtime, fake = _runtime(tmp_path)
    chat_id = "chat-in-place-effort"
    try:
        runtime.process(chat_id, "hello")
        record = runtime.active_record(chat_id)
        assert record is not None
        record.applied_effort = "high"

        def ok_set_model(session_id: str, model: str) -> str:
            return model

        def failing_effort(*args, **kwargs):
            raise RuntimeError("effort unsupported")

        monkeypatch.setattr(fake, "set_session_model", ok_set_model)
        monkeypatch.setattr(fake, "set_session_config_option", failing_effort)
        res = runtime.switch_model(chat_id, "claude-opus-4-6", in_place=True, effort="max")
        assert "could not pin effort" in res.reply
        assert record.model == "claude-opus-4-6"

        # Now succeed with applied_effort=None and verify stale effort is cleared.
        monkeypatch.setattr(fake, "set_session_config_option", lambda *a, **k: None)
        res2 = runtime.switch_model(chat_id, "claude-opus-4-6", in_place=True, effort="medium")
        assert "same session" in res2.reply
        assert record.applied_effort is None
    finally:
        runtime.shutdown()


def test_start_fresh_session_veto_preserves_active_and_stamps_hook_overrides(
    tmp_path: Path, monkeypatch
) -> None:
    from diploid_agent.models import ChatResult

    runtime, _fake = _runtime(tmp_path)
    chat_id = "chat-start-veto"
    try:
        runtime.process(chat_id, "hello")
        active_before = runtime.active_record(chat_id)
        assert active_before is not None
        sentinel = runtime.chat_dir(chat_id) / "working.txt"
        sentinel.write_text("keep-me", encoding="utf-8")

        # Vetoed before_session_start must not archive or clear working files.
        monkeypatch.setattr(
            runtime._plugins,
            "before_session_start",
            lambda _cid, _ctx: ChatResult(reply="vetoed"),
        )
        res = runtime.new_session(chat_id)
        assert res.reply == "vetoed"
        assert runtime.active_record(chat_id) is active_before
        assert sentinel.exists()

        # Hook-modified empty mcp_servers and skill_names must be stamped.
        def override_start(_cid, ctx):
            ctx.mcp_servers = []
            ctx.skill_names = set()
            return ctx

        monkeypatch.setattr(runtime._plugins, "before_session_start", override_start)
        res2 = runtime.new_session(chat_id)
        assert "New session started." in res2.reply
        new_rec = runtime.active_record(chat_id)
        assert new_rec is not None
        assert new_rec.enabled_mcp_servers == []
        assert new_rec.enabled_skills == []
    finally:
        runtime.shutdown()


def test_resume_and_branch_missing_archive_preserve_active(tmp_path: Path) -> None:
    import shutil

    runtime, _fake = _runtime(tmp_path)
    chat_id = "chat-missing-archive"
    try:
        runtime.process(chat_id, "hello")
        runtime.new_session(chat_id)
        active = runtime.active_record(chat_id)
        assert active is not None
        sentinel = runtime.chat_dir(chat_id) / "live.txt"
        sentinel.write_text("alive", encoding="utf-8")
        shutil.rmtree(runtime.archive_dir(chat_id, 1))

        res_resume = runtime.resume_session(chat_id, 1)
        assert "missing" in res_resume.reply
        assert runtime.active_record(chat_id) is active
        assert sentinel.exists()

        res_branch = runtime.branch_session(chat_id, 1)
        assert "missing" in res_branch.reply
        assert runtime.active_record(chat_id) is active
        assert sentinel.exists()
    finally:
        runtime.shutdown()


def test_branch_session_is_isolated_and_copies_disabled_skills(tmp_path: Path, monkeypatch) -> None:
    runtime, fake = _runtime(tmp_path)
    chat_id = "chat-branch-iso"
    try:
        runtime.process(chat_id, "hello")
        parent = runtime.active_record(chat_id)
        assert parent is not None
        parent.disabled_skills = ["blocked-skill"]
        parent.disabled_mcp_servers = ["blocked-mcp"]
        runtime.new_session(chat_id)

        resume_calls: list[str] = []
        monkeypatch.setattr(fake, "resume_session", lambda sid, **k: resume_calls.append(sid))
        captured_records: list[SessionRecord | None] = []
        orig_build_first = runtime.context_builder.build_first

        def spy_build_first(cid, msg, rec, *args, **kwargs):
            captured_records.append(rec)
            return orig_build_first(cid, msg, rec, *args, **kwargs)

        monkeypatch.setattr(runtime.context_builder, "build_first", spy_build_first)

        res = runtime.branch_session(chat_id, 1)
        branched = runtime.active_record(chat_id)
        assert branched is not None
        assert not resume_calls
        assert branched.session_id != parent.session_id
        assert res.session_id == branched.session_id
        assert captured_records and captured_records[-1] is parent
        assert branched.disabled_skills == ["blocked-skill"]
        assert branched.disabled_mcp_servers == ["blocked-mcp"]
    finally:
        runtime.shutdown()


def test_resume_session_timeout_guard_and_request_timeout(tmp_path: Path, monkeypatch) -> None:
    from diploid_agent.engine import TurnResult

    runtime, fake = _runtime(tmp_path)
    runtime.config.engine.acp_resume_enabled = True
    chat_id = "chat-resume-timeout"
    try:
        runtime.process(chat_id, "hello")
        parent = runtime.active_record(chat_id)
        assert parent is not None
        runtime.new_session(chat_id)

        # Case 1: timeout-flagged source must not call engine.resume_session.
        parent.last_stop_reason = "timeout"
        resume_calls: list[str] = []
        monkeypatch.setattr(
            fake, "resume_session", lambda sid, **k: resume_calls.append(sid) or sid
        )
        monkeypatch.setattr(fake, "drain_session_replay", lambda _sid: [], raising=False)
        captured_records: list[SessionRecord | None] = []
        orig_build_first = runtime.context_builder.build_first

        def spy_build_first(cid, msg, rec, *args, **kwargs):
            captured_records.append(rec)
            return orig_build_first(cid, msg, rec, *args, **kwargs)

        monkeypatch.setattr(runtime.context_builder, "build_first", spy_build_first)
        runtime.resume_session(chat_id, 1)
        assert not resume_calls
        assert captured_records and captured_records[-1] is parent
        assert parent.last_stop_reason == "completed"

        # Case 2: successful resume forwards timeout and updates model/effort/stop_reason.
        runtime.new_session(chat_id)
        seen_requests: list = []

        def fake_prompt(req, *, session_id=None, **kwargs):
            seen_requests.append(req)
            return TurnResult(
                reply="resumed",
                model="actual-model",
                applied_effort="low",
                stop_reason="end_turn",
            )

        monkeypatch.setattr(fake, "prompt", fake_prompt)
        runtime.resume_session(chat_id, 1)
        assert resume_calls
        assert seen_requests
        assert seen_requests[-1].timeout == runtime.config.engine.timeout
        assert parent.model == "actual-model"
        assert parent.applied_effort == "low"
        assert parent.last_stop_reason == "end_turn"
    finally:
        runtime.shutdown()
