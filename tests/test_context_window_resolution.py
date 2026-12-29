"""Focused offline tests for unified context-window truth resolution."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

from diploid_agent.acp_client import AcpContextUsage
from diploid_agent.config import Config, DiploidConfig, HarnessConfig, PersonaConfig
from diploid_agent.context.pressure import ContextPressure
from diploid_agent.context.token_estimator import TokenEstimator
from diploid_agent.context_window import (
    CONTEXT_WINDOW_SOURCE_MODEL,
    CONTEXT_WINDOW_SOURCE_OVERRIDE,
    CONTEXT_WINDOW_SOURCE_SERVER,
    CONTEXT_WINDOW_SOURCE_UNKNOWN,
    resolve_context_window,
)
from diploid_agent.engine.acp import AcpEngine
from diploid_agent.engine.fake import FakeAgentEngine
from diploid_agent.models import SessionRecord
from diploid_agent.runtime import AgentRuntime


def _usage_payload(
    session_id: str = "s-1",
    *,
    size: int = 200_000,
    used: int = 50_000,
    freshness: str = "fresh",
    staleness_reason: str | None = None,
    generation: int = 1,
) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "size": size,
        "used": used,
        "observed_at_wall": 1_700_000_000.0,
        "observed_at_monotonic": 100.0,
        "transport_generation": generation,
        "freshness": freshness,
        "staleness_reason": staleness_reason,
        "source": CONTEXT_WINDOW_SOURCE_SERVER,
    }


def _record(
    *,
    session_id: str = "s-1",
    input_tokens: int = 1_000,
    server_context_usage: dict[str, Any] | None = None,
) -> SessionRecord:
    return SessionRecord(
        chat_id="chat-test",
        session_number=1,
        session_id=session_id,
        model="swe-1-7",
        persona="test-pilot",
        cwd="/tmp",
        created_at=1.0,
        updated_at=2.0,
        turn_number=1,
        cumulative_metrics={"total_tokens": 1_100},
        last_turn_metrics={"input_tokens": input_tokens},
        server_context_usage=server_context_usage,
    )


def test_resolver_precedence_records_override_server_divergence() -> None:
    resolution = resolve_context_window(
        model="swe-1-7",
        session_id="s-1",
        explicit_override=180_000,
        catalog_lookup=lambda model: 100_000,
        live_usage=_usage_payload(size=200_000, used=50_000),
    )

    assert resolution.tokens == 180_000
    assert resolution.source == CONTEXT_WINDOW_SOURCE_OVERRIDE
    assert resolution.server_usage_fresh is True
    assert resolution.server_used == 50_000
    assert resolution.divergence == {
        "kind": "override_server_size_mismatch",
        "override_tokens": 180_000,
        "server_tokens": 200_000,
        "delta_tokens": -20_000,
    }


def test_resolver_fresh_exact_session_server_truth_beats_catalog() -> None:
    resolution = resolve_context_window(
        model="swe-1-7",
        session_id="s-1",
        explicit_override=None,
        catalog_lookup=lambda model: 100_000,
        live_usage=_usage_payload(size=200_000, used=50_000),
    )

    assert resolution.tokens == 200_000
    assert resolution.source == CONTEXT_WINDOW_SOURCE_SERVER
    assert resolution.server_usage_state == "fresh"
    assert resolution.server_usage_fresh is True


def test_resolver_server_size_is_preferred_when_catalog_is_absent() -> None:
    resolution = resolve_context_window(
        model="not-in-catalog",
        session_id="s-1",
        explicit_override=None,
        catalog_lookup=lambda model: None,
        live_usage=_usage_payload(size=200_000, used=50_000),
    )

    assert resolution.tokens == 200_000
    assert resolution.source == CONTEXT_WINDOW_SOURCE_SERVER
    assert resolution.tokens != 1_048_576


def test_resolver_stale_and_persisted_pre_generation_truth_do_not_beat_catalog() -> None:
    stale = _usage_payload(
        freshness="stale",
        staleness_reason="transport_generation_changed",
        generation=1,
    )
    stale_resolution = resolve_context_window(
        model="swe-1-7",
        session_id="s-1",
        explicit_override=None,
        catalog_lookup=lambda model: 100_000,
        live_usage=stale,
    )
    assert stale_resolution.tokens == 100_000
    assert stale_resolution.source == CONTEXT_WINDOW_SOURCE_MODEL
    assert stale_resolution.server_usage_state == "stale"
    assert stale_resolution.server_usage_fresh is False
    assert stale_resolution.server_used is None

    # Even if a persisted record says "fresh", persistence alone is historical
    # evidence after a restart. Only a fresh read from the live accessor may
    # drive pressure or window selection.
    persisted_resolution = resolve_context_window(
        model="swe-1-7",
        session_id="s-1",
        explicit_override=None,
        catalog_lookup=lambda model: 100_000,
        persisted_usage=_usage_payload(freshness="fresh"),
    )
    assert persisted_resolution.tokens == 100_000
    assert persisted_resolution.source == CONTEXT_WINDOW_SOURCE_MODEL
    assert persisted_resolution.server_usage_state == "historical"
    assert persisted_resolution.server_usage_fresh is False
    assert persisted_resolution.server_used is None


def test_resolver_rejects_cross_session_evidence_and_reports_unknown() -> None:
    foreign = resolve_context_window(
        model="swe-1-7",
        session_id="s-1",
        explicit_override=None,
        catalog_lookup=lambda model: 100_000,
        live_usage=_usage_payload(session_id="s-2"),
        persisted_usage=_usage_payload(session_id="s-3"),
    )
    assert foreign.tokens == 100_000
    assert foreign.source == CONTEXT_WINDOW_SOURCE_MODEL
    assert foreign.server_usage_state == "absent"
    assert foreign.server_usage is None

    unknown = resolve_context_window(
        model="unknown-model",
        session_id="s-1",
        explicit_override=None,
        catalog_lookup=lambda model: None,
    )
    assert unknown.tokens is None
    assert unknown.source == CONTEXT_WINDOW_SOURCE_UNKNOWN


def test_acp_engine_resolution_uses_live_usage_without_catalog_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = AcpEngine(DiploidConfig(bin="/bin/echo", model="swe-1-7"), api_key="test-key")
    try:
        monkeypatch.setattr(engine, "_catalog_model_context_window", lambda model: 100_000)
        snapshot = AcpContextUsage(
            session_id="s-1",
            size=200_000,
            used=50_000,
            observed_at_wall=time.time(),
            observed_at_monotonic=time.monotonic(),
            transport_generation=1,
        )
        monkeypatch.setattr(
            engine,
            "latest_context_usage",
            lambda session_id: snapshot if session_id == "s-1" else None,
        )

        exact = engine.context_window_resolution("swe-1-7", session_id="s-1")
        assert exact.tokens == 200_000
        assert exact.source == CONTEXT_WINDOW_SOURCE_SERVER

        foreign = engine.context_window_resolution("swe-1-7", session_id="s-2")
        assert foreign.tokens == 100_000
        assert foreign.source == CONTEXT_WINDOW_SOURCE_MODEL
    finally:
        engine.close()


def _standalone_config(tmp_path: Path) -> Config:
    return Config(
        diploid=DiploidConfig(bin="/bin/echo", model="swe-1-7"),
        persona=PersonaConfig(
            name="test-pilot",
            profile_root=Path(__file__).parent / "fixtures" / "test-pilot",
        ),
        harness=HarnessConfig(
            sessions_root=tmp_path / "sessions",
            session_store_path=tmp_path / "sessions.jsonl",
            memory={"backend": "file"},  # type: ignore[arg-type]
        ),
    )


def test_pressure_uses_fresh_server_used_instead_of_prompt_input(tmp_path: Path) -> None:
    record = _record(input_tokens=1_000)
    resolution = resolve_context_window(
        model=record.model,
        session_id=record.session_id,
        explicit_override=None,
        catalog_lookup=lambda model: 100_000,
        live_usage=_usage_payload(size=200_000, used=50_000),
    )
    estimator = TokenEstimator(
        _standalone_config(tmp_path),
        lambda model: 100_000,
        context_window_resolver=lambda current_record: resolution,
    )

    pressure = estimator.context_pressure(record)

    assert pressure["context_window"] == 200_000
    assert pressure["window_source"] == CONTEXT_WINDOW_SOURCE_SERVER
    assert pressure["prompt_input_tokens"] == 1_000
    assert pressure["server_used_tokens"] == 50_000
    assert pressure["occupancy_tokens"] == 50_000
    assert pressure["occupancy_source"] == CONTEXT_WINDOW_SOURCE_SERVER
    assert pressure["input_ratio"] == 0.005
    assert pressure["occupancy_ratio"] == 0.25


def test_pressure_falls_back_to_prompt_input_when_server_truth_is_not_fresh(
    tmp_path: Path,
) -> None:
    persisted = _usage_payload(freshness="fresh")
    record = _record(input_tokens=1_000, server_context_usage=persisted)
    # Simulate a post-restart read: the persisted payload is visible as
    # historical evidence, but no live same-generation accessor validates it.
    resolution = resolve_context_window(
        model=record.model,
        session_id=record.session_id,
        explicit_override=None,
        catalog_lookup=lambda model: 100_000,
        persisted_usage=record.server_context_usage,
    )
    estimator = TokenEstimator(
        _standalone_config(tmp_path),
        lambda model: 100_000,
        context_window_resolver=lambda current_record: resolution,
    )

    pressure = estimator.context_pressure(record)

    assert resolution.server_usage_state == "historical"
    assert pressure["context_window"] == 100_000
    assert pressure["window_source"] == CONTEXT_WINDOW_SOURCE_MODEL
    assert pressure["server_used_tokens"] is None
    assert pressure["occupancy_tokens"] == 1_000
    assert pressure["occupancy_source"] == "prompt_response_input_tokens"
    assert pressure["input_ratio"] == 0.01
    assert pressure["occupancy_ratio"] == 0.01


def test_soul_pressure_decision_uses_server_occupancy_not_prompt_input(
    tmp_path: Path,
) -> None:
    config = _standalone_config(tmp_path)
    record = _record(input_tokens=1_000)
    fresh_high_server = resolve_context_window(
        model=record.model,
        session_id=record.session_id,
        explicit_override=None,
        catalog_lookup=lambda model: 100_000,
        live_usage=_usage_payload(size=200_000, used=190_000),
    )
    estimator = TokenEstimator(
        config,
        lambda model: 100_000,
        context_window_resolver=lambda current_record: fresh_high_server,
    )
    pressure = ContextPressure(config, estimator, {})

    mode, force_new = pressure._soul_mode("chat-pressure", record, False, "hello")

    assert (mode, force_new) == ("fresh", True)

    historical_resolution = resolve_context_window(
        model=record.model,
        session_id=record.session_id,
        explicit_override=None,
        catalog_lookup=lambda model: 100_000,
        persisted_usage=_usage_payload(size=200_000, used=190_000),
    )
    estimator = TokenEstimator(
        config,
        lambda model: 100_000,
        context_window_resolver=lambda current_record: historical_resolution,
    )
    pressure = ContextPressure(config, estimator, {})

    mode, force_new = pressure._soul_mode("chat-pressure", record, False, "hello")

    assert (mode, force_new) == ("normal", False)


class _UsageFakeEngine(FakeAgentEngine):
    """Fake engine that observes server usage before each prompt completes."""

    def __init__(
        self,
        *,
        config: Any,
        catalog_window: int | None,
        server_size: int,
        server_used: int,
    ) -> None:
        super().__init__(config=config)
        self.catalog_window = catalog_window
        self.server_size = server_size
        self.server_used = server_used
        self.usage_by_session: dict[str, AcpContextUsage] = {}

    def prompt(self, request, *, session_id=None, on_chunk=None, on_update=None):  # type: ignore[no-untyped-def]
        result = super().prompt(
            request,
            session_id=session_id,
            on_chunk=on_chunk,
            on_update=on_update,
        )
        result.usage = {"inputTokens": 1_000, "outputTokens": 100, "totalTokens": 1_100}
        if result.session_id:
            self.usage_by_session[result.session_id] = AcpContextUsage(
                session_id=result.session_id,
                size=self.server_size,
                used=self.server_used,
                observed_at_wall=time.time(),
                observed_at_monotonic=time.monotonic(),
                transport_generation=1,
            )
        return result

    def latest_context_usage(self, session_id: str) -> AcpContextUsage | None:
        return self.usage_by_session.get(session_id)

    def context_window_resolution(
        self,
        model: str,
        *,
        session_id: str | None = None,
        persisted_usage: Any = None,
    ):
        return resolve_context_window(
            model=model,
            session_id=session_id,
            explicit_override=self.config.context_window if self.config else None,
            catalog_lookup=lambda name: self.catalog_window,
            live_usage=self.latest_context_usage(session_id) if session_id else None,
            persisted_usage=persisted_usage,
        )

    def model_context_window(self, model: str) -> int | None:
        return self.catalog_window


def _runtime(tmp_path: Path) -> tuple[AgentRuntime, _UsageFakeEngine]:
    config = Config(
        diploid=DiploidConfig(bin="/bin/echo", model="swe-1-7"),
        persona=PersonaConfig(
            name="test-pilot",
            profile_root=Path(__file__).parent / "fixtures" / "test-pilot",
            fleet_root=tmp_path / "fleet",
        ),
        harness=HarnessConfig(
            sessions_root=tmp_path / "sessions",
            session_store_path=tmp_path / "sessions.jsonl",
            memory={"backend": "file"},  # type: ignore[arg-type]
            pressure_handoff_enabled=False,
        ),
    )
    runtime = AgentRuntime(config)
    runtime.start()
    fake = _UsageFakeEngine(
        config=config.engine,
        catalog_window=100_000,
        server_size=200_000,
        server_used=50_000,
    )
    runtime.engine = fake
    runtime.task_engine.engine = fake
    return runtime, fake


def test_runtime_records_both_truths_and_restart_evidence_never_drives_pressure(
    tmp_path: Path,
) -> None:
    runtime, fake = _runtime(tmp_path)
    try:
        result = runtime.process("chat-server", "hello")
        assert result.reply == "ok"
        record = runtime.active_record("chat-server")
        assert record is not None

        assert record.server_context_usage is not None
        assert record.server_context_usage["used"] == 50_000
        assert record.server_context_usage["size"] == 200_000
        assert record.last_turn_metrics is not None
        assert record.last_turn_metrics["input_tokens"] == 1_000
        assert record.last_turn_metrics["server_context_used_tokens"] == 50_000
        assert record.last_turn_metrics["server_context_window_tokens"] == 200_000
        assert record.last_turn_metrics["server_context_usage"]["source"] == (
            CONTEXT_WINDOW_SOURCE_SERVER
        )

        pressure = runtime.context_builder._token_estimator.context_pressure(record)
        assert pressure["context_window"] == 200_000
        assert pressure["window_source"] == CONTEXT_WINDOW_SOURCE_SERVER
        assert pressure["occupancy_tokens"] == 50_000
        assert pressure["prompt_input_tokens"] == 1_000
        assert pressure["input_ratio"] == 0.005
        assert pressure["occupancy_ratio"] == 0.25

        report = runtime._runtime_metrics.context_usage(record)
        assert report["context_window"] == 200_000
        assert report["window_source"] == CONTEXT_WINDOW_SOURCE_SERVER
        assert report["server_usage_fresh"] is True
        assert report["last_turn"]["input_percent"] == 0.5
        assert report["last_turn"]["prompt_input_percent"] == 0.5
        assert report["last_turn"]["occupancy_percent"] == 25.0
        assert report["last_turn"]["server_context_percent"] == 25.0
        assert report["last_turn"]["server_used_tokens"] == 50_000
        assert report["last_turn"]["prompt_input_tokens"] == 1_000

        budget_line = runtime.context_builder._context_budget_line(record, "normal")
        assert budget_line.startswith("[Context budget: 50000/200000 tokens")
        assert f"window source: {CONTEXT_WINDOW_SOURCE_SERVER}" in budget_line
        assert f"occupancy source: {CONTEXT_WINDOW_SOURCE_SERVER}" in budget_line

        # SessionRecord JSON round-trips are the restart-surviving evidence
        # shape. With no live accessor validation, that evidence is historical
        # and the pressure numerator falls back to prompt-response inputTokens.
        restored = SessionRecord.from_dict(json.loads(json.dumps(record.to_dict())))
        assert restored.server_context_usage == record.server_context_usage
        fake.usage_by_session.clear()
        restart_resolution = runtime._context_window_resolution(restored)
        assert restart_resolution.tokens == 100_000
        assert restart_resolution.source == CONTEXT_WINDOW_SOURCE_MODEL
        assert restart_resolution.server_usage_state == "historical"
        restart_pressure = runtime.context_builder._token_estimator.context_pressure(restored)
        assert restart_pressure["occupancy_tokens"] == 1_000
        assert restart_pressure["occupancy_source"] == "prompt_response_input_tokens"
        assert restart_pressure["input_ratio"] == 0.01
        assert restart_pressure["occupancy_ratio"] == 0.01
        restart_report = runtime._runtime_metrics.context_usage(restored)
        assert restart_report["server_usage_state"] == "historical"
        assert restart_report["server_usage_fresh"] is False
        # The historical measurement remains visible, but it no longer acts as
        # current occupancy or available-window truth.
        assert restart_report["last_turn"]["server_used_tokens"] == 50_000
        assert restart_report["last_turn"]["server_usage_fresh"] is False
        assert restart_report["last_turn"]["occupancy_tokens"] == 1_000
        assert restart_report["last_turn"]["occupancy_source"] == "prompt_response_input_tokens"
        assert "server_context_percent" not in restart_report["last_turn"]
    finally:
        runtime.shutdown()


def _write_fold_inputs(chat_dir: Path) -> None:
    chat_dir.mkdir(parents=True, exist_ok=True)
    (chat_dir / "chat_self_state.md").write_text("# self state\n\nstable synthetic state\n")
    (chat_dir / "chat_MEMORY.md").write_text("# chat memory\n\nsynthetic chat memory\n")
    (chat_dir / "chat_PROMOTED.md").write_text("synthetic promoted memory\n")
    (chat_dir / "chat_open_items.jsonl").write_text(
        '{"status":"open","summary":"synthetic open item"}\n'
    )


def test_manual_fold_uses_same_server_resolution_and_truthful_window_source(
    tmp_path: Path,
) -> None:
    runtime, _fake = _runtime(tmp_path)
    try:
        assert runtime.process("chat-fold-server", "hello").reply == "ok"
        chat_dir = runtime.chat_dir("chat-fold-server")
        _write_fold_inputs(chat_dir)

        result = runtime.manual_fold("chat-fold-server")

        assert "Manual fold complete" in result.reply
        manifests = list((chat_dir / "manual-folds").glob("*/manifest.json"))
        assert len(manifests) == 1
        manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
        assert manifest["budget"]["window_known"] is True
        assert manifest["budget"]["window_source"] == CONTEXT_WINDOW_SOURCE_SERVER
        assert manifest["budget"]["applicable_window_tokens"] == 200_000
    finally:
        runtime.shutdown()


def test_context_usage_payload_persisted_and_legacy_compat() -> None:
    from diploid_agent.context_window import context_usage_payload

    live = _usage_payload(size=200_000, used=40_000, generation=7)
    persisted = context_usage_payload(live, persisted=True)
    assert persisted is not None
    assert "observed_at_monotonic" not in persisted
    assert "transport_generation" not in persisted
    assert persisted["used"] == 40_000
    assert persisted["size"] == 200_000

    # Legacy persisted dicts lacking process-local fields remain readable.
    reloaded = context_usage_payload(persisted)
    assert reloaded is not None
    assert "observed_at_monotonic" not in reloaded
    assert "transport_generation" not in reloaded

    # Stripped persisted dict must NOT masquerade as fresh live usage.
    res = resolve_context_window(
        model="swe-1-7",
        session_id="s-1",
        explicit_override=None,
        catalog_lookup=lambda model: 100_000,
        live_usage=persisted,
        persisted_usage=persisted,
    )
    assert res.server_usage_fresh is False
    assert res.server_usage_state == "historical"
    assert res.source == CONTEXT_WINDOW_SOURCE_MODEL
    assert res.tokens == 100_000
