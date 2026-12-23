"""Focused offline tests for ACP ``usage_update`` context-truth caching."""

from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest

from diploid_agent.acp_client import (
    ACP_CONTEXT_USAGE_SOURCE,
    AcpClient,
    AcpContextUsage,
)
from diploid_agent.config import EngineConfig
from diploid_agent.engine.acp import AcpEngine


class _LiveProcess:
    """Minimal live-process stand-in for the client's structural liveness check."""

    def __init__(self) -> None:
        self.returncode: int | None = None
        self.pid = 12345

    def kill(self) -> None:
        self.returncode = -9


@pytest.fixture
def client() -> Iterator[AcpClient]:
    client = AcpClient(agent_bin="/bin/true", api_key="test-key")
    yield client
    client.close()


def _make_transport_live(client: AcpClient, generation: int = 1) -> None:
    client._state.generation = generation
    client._initialized = True
    client._terminated = False
    client._proc = _LiveProcess()  # type: ignore[assignment]


def _usage_message(
    session_id: str,
    *,
    size: Any = 262_000,
    used: Any = 1_000,
    **update_extras: Any,
) -> dict[str, Any]:
    update = {
        "sessionUpdate": "usage_update",
        "size": size,
        "used": used,
        **update_extras,
    }
    return {
        "method": "session/update",
        "params": {"sessionId": session_id, "update": update},
    }


def _route_usage(
    client: AcpClient,
    session_id: str,
    *,
    size: Any = 262_000,
    used: Any = 1_000,
    **update_extras: Any,
) -> dict[str, Any]:
    msg = _usage_message(session_id, size=size, used=used, **update_extras)
    client._route_update(msg)
    return msg["params"]["update"]


def test_usage_update_captured_during_prompt_without_changing_prompt_routing(
    client: AcpClient,
) -> None:
    _make_transport_live(client)
    routed_updates: list[dict[str, Any]] = []
    prompt = SimpleNamespace(
        updates=[],
        on_update=routed_updates.append,
        on_chunk=None,
        chunks=[],
        capture_output=True,
    )
    client._active_prompts["s-1"] = prompt

    update = _route_usage(
        client,
        "s-1",
        size=262_000,
        used=10_472,
        _meta={"cognition.ai/inputTokens": 10_361, "secret": "must-not-retain"},
    )

    snapshot = client.latest_context_usage("s-1")
    assert snapshot is not None
    assert snapshot.session_id == "s-1"
    assert snapshot.size == 262_000
    assert snapshot.used == 10_472
    assert snapshot.transport_generation == 1
    assert snapshot.freshness == "fresh"
    assert snapshot.is_fresh
    assert snapshot.source == ACP_CONTEXT_USAGE_SOURCE
    assert snapshot.observed_at_wall > 0
    assert snapshot.observed_at_monotonic > 0

    # The original update still follows the existing in-flight prompt route.
    assert prompt.updates == [update]
    assert routed_updates == [update]


def test_usage_update_captured_on_passive_replay_path_and_replay_is_preserved(
    client: AcpClient,
) -> None:
    _make_transport_live(client)
    assert client._active_prompts == {}

    update = _route_usage(client, "s-passive", size=128_000, used=0)

    snapshot = client.latest_context_usage("s-passive")
    assert snapshot is not None
    assert snapshot.used == 0  # zero is a valid non-negative measurement
    assert snapshot.is_fresh
    # Capture does not consume the update: passive traffic remains available to
    # the existing replay reconciliation path.
    assert client.drain_session_replay("s-passive") == [update]


@pytest.mark.parametrize("bad_size", [0, -1, 1.5, "262000", True, None])
def test_malformed_usage_size_is_rejected_without_replacing_valid_truth(
    client: AcpClient, bad_size: Any
) -> None:
    _make_transport_live(client)
    _route_usage(client, "s-1", used=100)

    _route_usage(client, "s-1", size=bad_size, used=999)

    snapshot = client.latest_context_usage("s-1")
    assert snapshot is not None
    assert snapshot.size == 262_000
    assert snapshot.used == 100
    assert snapshot.is_fresh


@pytest.mark.parametrize("bad_used", [-1, 1.5, "100", False, True, None])
def test_malformed_usage_used_is_rejected_without_replacing_valid_truth(
    client: AcpClient, bad_used: Any
) -> None:
    _make_transport_live(client)
    _route_usage(client, "s-1", used=100)

    _route_usage(client, "s-1", used=bad_used)

    snapshot = client.latest_context_usage("s-1")
    assert snapshot is not None
    assert snapshot.size == 262_000
    assert snapshot.used == 100
    assert snapshot.is_fresh


def test_malformed_usage_update_still_follows_existing_prompt_route(client: AcpClient) -> None:
    _make_transport_live(client)
    _route_usage(client, "s-1", used=100)
    prompt = SimpleNamespace(
        updates=[], on_update=None, on_chunk=None, chunks=[], capture_output=True
    )
    client._active_prompts["s-1"] = prompt

    bad_update = _route_usage(client, "s-1", size=0, used=999)

    # Rejection is narrow: the malformed measurement is not truth, but the
    # wire update itself still follows the unchanged prompt-routing behavior.
    assert prompt.updates == [bad_update]
    snapshot = client.latest_context_usage("s-1")
    assert snapshot is not None
    assert snapshot.used == 100
    assert snapshot.is_fresh


def test_usage_truth_uses_exact_session_even_when_prompt_fallback_routes_elsewhere(
    client: AcpClient,
) -> None:
    _make_transport_live(client)
    prompt = SimpleNamespace(
        updates=[], on_update=None, on_chunk=None, chunks=[], capture_output=True
    )
    client._active_prompts["s-active"] = prompt

    _route_usage(client, "s-other", used=200)

    # The existing single-prompt fallback may route the raw update to s-active,
    # but context truth remains keyed only to the exact envelope session id.
    assert len(prompt.updates) == 1
    assert client.latest_context_usage("s-active") is None
    other = client.latest_context_usage("s-other")
    assert other is not None
    assert other.used == 200

    _route_usage(client, "s-active", used=300)
    active = client.latest_context_usage("s-active")
    assert active is not None
    assert active.used == 300
    unchanged_other = client.latest_context_usage("s-other")
    assert unchanged_other is not None
    assert unchanged_other.used == 200


def test_conflicting_nested_session_id_is_not_exact_session_truth(client: AcpClient) -> None:
    _make_transport_live(client)

    _route_usage(client, "s-1", sessionId="s-2")

    assert client.latest_context_usage("s-1") is None
    assert client.latest_context_usage("s-2") is None


def test_usage_update_last_write_wins_by_observation_order(client: AcpClient) -> None:
    _make_transport_live(client)
    _route_usage(client, "s-1", size=1000, used=100)
    first = client.latest_context_usage("s-1")
    assert first is not None

    _route_usage(client, "s-1", size=2000, used=250)
    second = client.latest_context_usage("s-1")

    assert second is not None
    assert second is not first
    assert second.size == 2000
    assert second.used == 250
    assert second.observed_at_monotonic >= first.observed_at_monotonic


def test_model_mutation_invalidates_usage_until_fresh_same_session_update(
    client: AcpClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_transport_live(client)
    _route_usage(client, "s-1", used=100)
    _route_usage(client, "s-2", used=900)
    assert client.latest_context_usage("s-1") is not None
    assert client.latest_context_usage("s-1").is_fresh  # type: ignore[union-attr]

    async def fake_call(method: str, params: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        assert method == "session/set_config_option"
        assert params["configId"] == "model"
        return {}

    monkeypatch.setattr(client, "_call", fake_call)
    asyncio.run(client._set_session_model("s-1", "glm-5.2"))

    stale = client.latest_context_usage("s-1")
    assert stale is not None
    assert stale.freshness == "stale"
    assert not stale.is_fresh
    assert stale.staleness_reason == "model_mutation"
    unaffected = client.latest_context_usage("s-2")
    assert unaffected is not None
    assert unaffected.used == 900
    assert unaffected.is_fresh

    # Only a later valid update for the same session restores freshness.
    _route_usage(client, "s-1", used=150)
    restored = client.latest_context_usage("s-1")
    assert restored is not None
    assert restored.used == 150
    assert restored.is_fresh
    assert restored.staleness_reason is None
    unaffected = client.latest_context_usage("s-2")
    assert unaffected is not None
    assert unaffected.used == 900
    assert unaffected.is_fresh


def test_thought_level_mutation_invalidates_usage(client: AcpClient, monkeypatch) -> None:
    _make_transport_live(client)
    _route_usage(client, "s-1", used=100)

    async def fake_call(method: str, params: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        assert method == "session/set_config_option"
        assert params["configId"] == "thought_level"
        return {}

    monkeypatch.setattr(client, "_call", fake_call)
    asyncio.run(
        client._sessions._set_session_config_option(
            "s-1", "thought_level", "high", fallback_to_requested=False
        )
    )

    snapshot = client.latest_context_usage("s-1")
    assert snapshot is not None
    assert snapshot.freshness == "stale"
    assert snapshot.staleness_reason == "thought_level_mutation"


def test_apply_session_config_model_mutation_invalidates_usage(
    client: AcpClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_transport_live(client)
    _route_usage(client, "s-1", used=100)

    async def fake_call(method: str, params: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        return {}

    monkeypatch.setattr(client, "_call", fake_call)
    asyncio.run(client._sessions._apply_session_config("s-1", "glm-5.2"))

    snapshot = client.latest_context_usage("s-1")
    assert snapshot is not None
    assert snapshot.freshness == "stale"
    assert snapshot.staleness_reason == "model_mutation"


def test_model_switch_derived_thought_mutation_invalidates_usage(
    client: AcpClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_transport_live(client)
    _route_usage(client, "s-1", used=100)
    client._session_models["s-1"] = "base-model"
    monkeypatch.setattr(
        client.substrate,
        "decompose_model_thought",
        lambda model, advertised_models=None, advertised_thoughts=None: ("base-model", "high"),
    )

    async def fake_call(method: str, params: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        assert method == "session/set_config_option"
        assert params["configId"] == "thought_level"
        return {}

    monkeypatch.setattr(client, "_call", fake_call)
    asyncio.run(client._set_session_model("s-1", "base-model-high"))

    snapshot = client.latest_context_usage("s-1")
    assert snapshot is not None
    assert snapshot.freshness == "stale"
    assert snapshot.staleness_reason == "thought_level_mutation"


def test_noop_model_switch_does_not_invalidate_because_no_mutation_is_initiated(
    client: AcpClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_transport_live(client)
    _route_usage(client, "s-1", used=100)
    client._session_models["s-1"] = "glm-5-2"

    async def fake_call(method: str, params: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        raise AssertionError("a no-op model switch must not initiate a config mutation")

    monkeypatch.setattr(client, "_call", fake_call)
    asyncio.run(client._set_session_model("s-1", "glm-5.2"))

    snapshot = client.latest_context_usage("s-1")
    assert snapshot is not None
    assert snapshot.is_fresh


def test_silent_prompt_completion_does_not_refresh_stale_usage(
    client: AcpClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_transport_live(client)
    _route_usage(client, "s-1", used=100)
    client._invalidate_context_usage("s-1", "model_mutation")
    assert client.latest_context_usage("s-1") is not None
    assert not client.latest_context_usage("s-1").is_fresh  # type: ignore[union-attr]

    loop = asyncio.new_event_loop()
    client._loop = loop

    async def fake_send(
        msg: dict[str, Any],
        timeout: float | None = None,
        on_wire_written: Any = None,
    ) -> None:
        prompt_id = msg["id"]

        async def complete_silently() -> None:
            await asyncio.sleep(0)
            future = client._pending.get(prompt_id)
            if future is not None and not future.done():
                future.set_result(
                    {
                        "jsonrpc": "2.0",
                        "id": prompt_id,
                        "result": {"stopReason": "end_turn"},
                    }
                )

        asyncio.get_running_loop().create_task(complete_silently())

    monkeypatch.setattr(client._transport, "_send", fake_send)
    result = loop.run_until_complete(client._prompt("s-1", "hi"))

    assert result.stop_reason == "end_turn"
    assert result.usage is None
    snapshot = client.latest_context_usage("s-1")
    assert snapshot is not None
    assert snapshot.freshness == "stale"
    assert snapshot.staleness_reason == "model_mutation"
    assert snapshot.used == 100


def test_generation_boundary_degrades_usage_and_post_generation_update_restores_it(
    client: AcpClient,
) -> None:
    _make_transport_live(client, generation=1)
    _route_usage(client, "s-1", used=100)
    assert client.latest_context_usage("s-1") is not None
    assert client.latest_context_usage("s-1").is_fresh  # type: ignore[union-attr]

    client._state.generation = 2
    client._mark_context_usage_generation_boundary()

    historical = client.latest_context_usage("s-1")
    assert historical is not None
    assert historical.transport_generation == 1
    assert historical.freshness == "stale"
    assert historical.staleness_reason == "transport_generation_changed"

    _route_usage(client, "s-1", used=200)
    restored = client.latest_context_usage("s-1")
    assert restored is not None
    assert restored.transport_generation == 2
    assert restored.used == 200
    assert restored.is_fresh


def test_usage_snapshot_degrades_when_transport_is_not_live(client: AcpClient) -> None:
    _make_transport_live(client)
    _route_usage(client, "s-1", used=100)
    assert client.latest_context_usage("s-1") is not None
    assert client.latest_context_usage("s-1").is_fresh  # type: ignore[union-attr]

    client._initialized = False

    snapshot = client.latest_context_usage("s-1")
    assert snapshot is not None
    assert snapshot.freshness == "stale"
    assert snapshot.staleness_reason == "transport_not_live"


def test_context_usage_accessor_is_privacy_safe_and_immutable(client: AcpClient) -> None:
    _make_transport_live(client)
    secret = "secret-content-that-must-not-leak"
    _route_usage(
        client,
        "s-1",
        _meta={"cognition.ai/inputTokens": 99, "secret": secret},
        content={"type": "text", "text": secret},
        rawInput={"secret": secret},
    )

    snapshot = client.latest_context_usage("s-1")
    assert snapshot is not None
    assert isinstance(snapshot, AcpContextUsage)
    as_dict = dataclasses.asdict(snapshot)
    assert set(as_dict) == {
        "session_id",
        "size",
        "used",
        "observed_at_wall",
        "observed_at_monotonic",
        "transport_generation",
        "freshness",
        "staleness_reason",
        "source",
    }
    assert "_meta" not in as_dict
    assert secret not in repr(snapshot)
    assert "inputTokens" not in repr(snapshot)
    with pytest.raises(dataclasses.FrozenInstanceError):
        snapshot.used = 1  # type: ignore[misc]


def test_engine_latest_context_usage_passes_through(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = AcpEngine(EngineConfig(bin="/bin/echo", model="swe-1-7"), api_key="test-key")
    try:
        sentinel = object()
        monkeypatch.setattr(engine._client, "latest_context_usage", lambda session_id: sentinel)
        assert engine.latest_context_usage("s-1") is sentinel
    finally:
        engine.close()
