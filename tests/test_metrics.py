"""Tests for the Prometheus-style metrics collector and endpoints."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from diploid_agent.config import (
    Config,
    DiploidConfig,
    HarnessConfig,
    PersonaConfig,
    PluginConfig,
    Secrets,
)
from diploid_agent.metrics import MetricsCollector
from diploid_agent.transport.http import create_app


def _test_config(tmp_path: Path) -> Config:
    return Config(
        diploid=DiploidConfig(bin="/bin/echo", model="swe-1-7"),
        persona=PersonaConfig(
            name="test-pilot",
            profile_root=Path(__file__).parent / "fixtures" / "test-pilot",
            fleet_root=Path(__file__).parent / "fixtures" / "fleet",
        ),
        harness=HarnessConfig(
            sessions_root=tmp_path / "test-sessions",
            session_store_path=tmp_path / "test-sessions.jsonl",
            memory={"backend": "file"},  # type: ignore[arg-type]
            skills={"shared_root": str(tmp_path / "shared")},  # type: ignore[arg-type]
            plugins=[
                PluginConfig(
                    name="curriculum",
                    module="diploid_plugins.curriculum",
                    prompt_slot="self_state",
                    state_file="chat_curriculum.json",
                    max_prompt_chars=1024,
                ),
            ],  # type: ignore[arg-type]
        ),
        secrets=Secrets(WINDSURF_API_KEY="test-key"),
    )


class _FakeEngine:
    def health(self) -> bool:
        return True

    def list_models(self) -> list[str]:
        return ["swe-1-7"]


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    app = create_app(_test_config(tmp_path))
    app.state.harness.client = _FakeEngine()  # type: ignore[assignment]
    return TestClient(app)


def test_metrics_collector_counts_and_renders() -> None:
    metrics = MetricsCollector(prefix="harness")
    metrics.inc("turns_total")
    metrics.inc("turns_total", value=2)
    metrics.set("active_turns", value=1)
    text = metrics.render()
    assert "harness_turns_total 3.0" in text
    assert "harness_active_turns 1" in text
    assert "# TYPE harness_turns_total counter" in text
    assert "# TYPE harness_active_turns gauge" in text


def test_metrics_collector_labels() -> None:
    metrics = MetricsCollector(prefix="harness")
    metrics.inc("tokens_total", value=10, kind="input")
    metrics.inc("tokens_total", value=20, kind="output")
    text = metrics.render()
    assert 'harness_tokens_total{kind="input"} 10.0' in text
    assert 'harness_tokens_total{kind="output"} 20.0' in text


def test_prometheus_endpoint_returns_text(client: TestClient) -> None:
    response = client.get("/prometheus")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")


def _runtime_metrics(tmp_path: Path, store_path: Path | None = None):
    import threading

    from diploid_agent.runtime.metrics import RuntimeMetrics

    config = _test_config(tmp_path)
    if store_path is not None:
        config.harness.session_store_path = store_path
    return RuntimeMetrics(
        metrics=MetricsCollector(),
        store={},
        lock=threading.RLock(),
        config=config,
        engine_fn=lambda: None,
        instance_started_at=0.0,
        plugins_fn=lambda: None,
        context_builder_fn=lambda: None,
        notifier_fn=lambda: None,
    )


def test_turn_ledger_appends_one_row_per_turn(tmp_path: Path) -> None:
    """_record_turn_metrics writes one turns.jsonl row per completed turn."""
    import json

    metrics = _runtime_metrics(tmp_path)
    result = metrics._record_turn_metrics(
        "chat-1",
        42,
        "swe-2-high",
        {"inputTokens": 100, "outputTokens": 5, "totalTokens": 105, "cachedReadTokens": 90},
        1.5,
        prompt_chars=350,
        session_number=7,
        session_id="sess-7",
        flags=["new_session"],
    )
    ledger = tmp_path / "turns.jsonl"
    rows = [json.loads(line) for line in ledger.read_text().splitlines()]
    assert len(rows) == 1
    row = rows[0]
    assert row["chat_id"] == "chat-1"
    assert row["turn_number"] == 42
    assert row["session_number"] == 7
    assert row["session_id"] == "sess-7"
    assert row["model"] == "swe-2-high"
    assert row["input_tokens"] == 100
    assert row["output_tokens"] == 5
    assert row["cached_tokens"] == 90
    assert row["latency_seconds"] == 1.5
    assert row["flags"] == ["new_session"]
    assert "ts" in row
    # The return contract and running totals are unchanged.
    assert "session_number" not in result
    assert metrics._per_chat_metrics["chat-1"]["turns"] == 1


def test_turn_ledger_is_append_only_across_calls(tmp_path: Path) -> None:
    metrics = _runtime_metrics(tmp_path)
    for turn in (1, 2):
        metrics._record_turn_metrics("chat-1", turn, "swe-2-high", {"inputTokens": 10}, 0.1)
    lines = (tmp_path / "turns.jsonl").read_text().splitlines()
    assert len(lines) == 2


def test_turn_ledger_write_failure_does_not_fail_turn(tmp_path: Path) -> None:
    """A broken ledger path must not fail the turn that produced the metrics."""
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x")
    metrics = _runtime_metrics(tmp_path, store_path=blocker / "sessions.jsonl")
    result = metrics._record_turn_metrics("chat-1", 1, "swe-2-high", {"inputTokens": 10}, 0.1)
    assert result["input_tokens"] == 10
    assert metrics._per_chat_metrics["chat-1"]["turns"] == 1


def test_metrics_collector_sanitizes_and_validates() -> None:
    import math

    collector = MetricsCollector(prefix="harness")
    collector.inc("bad-metric.name", value=2, **{"label-key": "v"})
    collector.set("special", math.nan, kind="nan")
    collector.set("special", math.inf, kind="pos")
    collector.set("special", -math.inf, kind="neg")
    rendered = collector.render()
    assert 'harness_bad_metric_name{label_key="v"} 2.0' in rendered
    assert 'harness_special{kind="nan"} NaN' in rendered
    assert 'harness_special{kind="pos"} +Inf' in rendered
    assert 'harness_special{kind="neg"} -Inf' in rendered

    with pytest.raises(ValueError, match="non-negative"):
        collector.inc("bad-metric.name", value=-1)
    with pytest.raises(ValueError, match="finite"):
        collector.inc("bad-metric.name", value=math.nan)
    with pytest.raises(ValueError, match="already registered as a counter"):
        collector.set("bad-metric.name", value=1)
    with pytest.raises(ValueError, match="already registered as a gauge"):
        collector.inc("special", value=1)


def test_record_turn_metrics_handles_none_tokens_and_deep_copy(tmp_path: Path) -> None:
    metrics = _runtime_metrics(tmp_path)
    result = metrics._record_turn_metrics(
        "chat-1",
        1,
        "swe-2-high",
        {
            "inputTokens": None,
            "input_tokens": None,
            "outputTokens": None,
            "totalTokens": None,
            "cachedReadTokens": None,
        },
        0.2,
    )
    assert result["input_tokens"] == 0
    assert result["output_tokens"] == 0
    assert result["total_tokens"] == 0
    assert result["cached_tokens"] == 0

    snapshot = metrics.get_metrics("chat-1")
    snapshot["cumulative"]["turns"] = 999
    assert metrics.get_metrics("chat-1")["cumulative"]["turns"] == 1


def test_rehydrate_metrics_skips_empty_post_new_session(tmp_path: Path) -> None:
    from diploid_agent.models import ChatState, SessionRecord

    metrics = _runtime_metrics(tmp_path)
    old = SessionRecord(
        chat_id="chat-1",
        session_number=1,
        session_id="s1",
        model="m1",
        persona="p",
        cwd="/tmp",
        created_at=1.0,
        updated_at=10.0,
        cumulative_metrics={
            "turns": 5,
            "input_tokens": 500,
            "output_tokens": 50,
            "total_tokens": 550,
            "cached_tokens": 100,
            "latency_seconds": 2.5,
        },
    )
    fresh_empty = SessionRecord(
        chat_id="chat-1",
        session_number=2,
        session_id="s2",
        model="m1",
        persona="p",
        cwd="/tmp",
        created_at=20.0,
        updated_at=20.0,
        cumulative_metrics={},
    )
    metrics._store["chat-1"] = ChatState(
        sessions={1: old, 2: fresh_empty},
        next_session_number=3,
    )
    metrics._rehydrate_metrics()
    assert metrics.get_metrics("chat-1")["cumulative"]["turns"] == 5
    assert metrics.get_metrics()["global"]["input_tokens"] == 500


def test_turn_ledger_rotates_when_exceeding_max_bytes(tmp_path: Path) -> None:
    metrics = _runtime_metrics(tmp_path)
    metrics._turn_ledger_max_bytes = 200
    for turn in range(1, 8):
        metrics._record_turn_metrics("chat-1", turn, "swe-2-high", {"inputTokens": 10}, 0.1)
    assert (tmp_path / "turns.jsonl.1").exists()
    assert (tmp_path / "turns.jsonl").exists()
