"""T5 integration tests for the operator-permission HTTP route and runtime wiring."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from diploid_agent.config import (
    Config,
    EngineConfig,
    HarnessConfig,
    PersonaConfig,
    PlanConfig,
    Secrets,
    SubstrateConfig,
    TimerConfig,
)
from diploid_agent.engine import TurnResult
from diploid_agent.engine.fake import FakeAgentEngine
from diploid_agent.plan.models import Task, TaskType
from diploid_agent.runtime.agent_runtime import AgentRuntime
from diploid_agent.runtime.operator_permissions import (
    PERMISSION_DECISION_SCHEMA,
    OperatorPermissionCandidate,
    OperatorPermissionCoordinator,
    OperatorPermissionRequestSnapshot,
    OperatorPermissionTerminalState,
)
from diploid_agent.transport.http import create_app
from diploid_agent.transport.http.routes import permissions as permission_routes

OPERATOR_CHAT_ID = 111222333
OPERATOR_USER_ID = 444555666
HARNESS_KEY = "harness-secret"
TELEGRAM_TEST_TOKEN = "telegram-runtime-test-token"


@dataclass(frozen=True, slots=True)
class SentPrompt:
    snapshot: OperatorPermissionRequestSnapshot
    message_id: int


class RecordingChannel:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._prompts: list[SentPrompt] = []
        self._terminals: list[
            tuple[OperatorPermissionRequestSnapshot, OperatorPermissionTerminalState]
        ] = []
        self._next_message_id = 1000

    def send_prompt(self, request: OperatorPermissionRequestSnapshot) -> int:
        with self._lock:
            message_id = self._next_message_id
            self._next_message_id += 1
            self._prompts.append(SentPrompt(snapshot=request, message_id=message_id))
            return message_id

    def apply_terminal(
        self,
        request: OperatorPermissionRequestSnapshot,
        state: OperatorPermissionTerminalState,
    ) -> str:
        with self._lock:
            self._terminals.append((request, state))
        return "applied"

    def prompt_count(self) -> int:
        with self._lock:
            return len(self._prompts)

    def prompt_at(self, index: int) -> SentPrompt:
        with self._lock:
            return self._prompts[index]


def make_config(
    tmp_path: Path,
    *,
    enabled: bool = True,
    dynamic_read_file: bool = True,
    harness_api_key: str | None = HARNESS_KEY,
    provider: str = "diploid",
    request_ttl_seconds: float = 30.0,
    telegram_token: str | None = None,
) -> Config:
    substrate = SubstrateConfig(
        kind="agy",
        seat_root=tmp_path / "seat",
        state_layout="isolated-seat",
    )
    secrets_kwargs: dict[str, str | None] = {"WINDSURF_API_KEY": "test-key"}
    if harness_api_key is not None:
        secrets_kwargs["HARNESS_API_KEY"] = harness_api_key
    return Config(
        diploid=EngineConfig(
            provider=provider,
            bin="/bin/echo",
            model="test-agy-model",
            permission_mode="normal",
            substrate=substrate,
        ),
        persona=PersonaConfig(
            name="test-pilot",
            profile_root=Path(__file__).parent / "fixtures" / "test-pilot",
        ),
        harness=HarnessConfig(
            sessions_root=tmp_path / "sessions",
            session_store_path=tmp_path / "sessions.jsonl",
            plan=PlanConfig(root=tmp_path / "plans"),
            memory={"backend": "file"},  # type: ignore[arg-type]
            timer=TimerConfig(enabled=False),
            telegram={"token": telegram_token},  # type: ignore[arg-type]
            operator_permissions={  # type: ignore[arg-type]
                "enabled": enabled,
                "dynamic_read_file": dynamic_read_file,
                "request_ttl_seconds": request_ttl_seconds,
                "repeat_suppression_seconds": 30.0,
                "operator_chat_id": OPERATOR_CHAT_ID,
                "operator_user_id": OPERATOR_USER_ID,
                "protected_paths": [str(tmp_path / "protected")],
                "audit_path": str(tmp_path / "permission-events.jsonl"),
            },
        ),
        secrets=Secrets(**secrets_kwargs),
    )


@pytest.fixture
def runtime_factory():
    runtimes: list[AgentRuntime] = []

    def factory(
        config: Config,
        *,
        channel: RecordingChannel | None = None,
    ) -> tuple[AgentRuntime, RecordingChannel]:
        actual_channel = channel or RecordingChannel()
        runtime = AgentRuntime(
            config,
            operator_permission_channel_factory=lambda _config: actual_channel,
        )
        runtimes.append(runtime)
        return runtime, actual_channel

    yield factory
    for runtime in reversed(runtimes):
        runtime.shutdown(drain_timeout=0.01)


def make_candidate(tmp_path: Path, *, generation: int = 7) -> OperatorPermissionCandidate:
    return OperatorPermissionCandidate(
        persona="test-pilot",
        substrate="agy",
        action_class="read_file",
        requested_path=str(tmp_path / "private" / "requested.txt"),
        canonical_path=str(tmp_path / "private" / "canonical.txt"),
        origin_chat_id=OPERATOR_CHAT_ID,
        lane_class="foreground_chat",
        session_id="session-private-1",
        transport_generation=generation,
    )


async def wait_until(predicate, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition was not met before timeout")


async def submit_prompt(
    runtime: AgentRuntime,
    channel: RecordingChannel,
    candidate: OperatorPermissionCandidate,
) -> tuple[asyncio.Future[Any], SentPrompt]:
    coordinator = runtime.operator_permission_coordinator
    assert coordinator is not None
    before = channel.prompt_count()
    future = coordinator.submit_candidate(asyncio.get_running_loop(), candidate)
    await wait_until(lambda: channel.prompt_count() == before + 1)
    return future, channel.prompt_at(before)


def decision_body(prompt: SentPrompt, **overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "schema": PERMISSION_DECISION_SCHEMA,
        "action": "allow_once",
        "scope": "once",
        "request_id": prompt.snapshot.request_id,
        "operator_chat_id": OPERATOR_CHAT_ID,
        "operator_user_id": OPERATOR_USER_ID,
        "telegram_message_id": prompt.message_id,
        "callback_query_id": "callback-1",
    }
    body.update(overrides)
    return body


def unknown_decision_body() -> dict[str, Any]:
    return {
        "schema": PERMISSION_DECISION_SCHEMA,
        "action": "allow_once",
        "scope": "once",
        "request_id": "unknown123",
        "operator_chat_id": OPERATOR_CHAT_ID,
        "operator_user_id": OPERATOR_USER_ID,
        "telegram_message_id": 1000,
        "callback_query_id": "callback-1",
    }


def client_for(config: Config, runtime: AgentRuntime) -> TestClient:
    return TestClient(create_app(config, runtime))


def test_permission_route_requires_route_local_key_even_when_generic_auth_is_open(
    tmp_path: Path, runtime_factory
) -> None:
    config = make_config(tmp_path, enabled=False, harness_api_key=None)
    runtime, _channel = runtime_factory(config)
    client = client_for(config, runtime)

    assert client.get("/health").status_code == 200
    response = client.post(
        "/permissions/decisions",
        json=unknown_decision_body(),
        headers={"X-API-Key": "anything"},
    )

    assert response.status_code == 403
    assert response.json() == {"detail": "Invalid or missing X-API-Key"}


async def test_permission_route_missing_and_wrong_key_never_grant(
    tmp_path: Path, runtime_factory
) -> None:
    config = make_config(tmp_path)
    runtime, channel = runtime_factory(config)
    client = client_for(config, runtime)
    candidate = make_candidate(tmp_path)
    future, prompt = await submit_prompt(runtime, channel, candidate)
    body = decision_body(prompt)

    for headers in ({}, {"X-API-Key": "wrong"}):
        response = client.post("/permissions/decisions", json=body, headers=headers)
        assert response.status_code == 403
        assert response.json() == {"detail": "Invalid or missing X-API-Key"}

    assert not future.done()


async def test_permission_route_strict_bodies_never_grant_or_echo_extra_payload(
    tmp_path: Path, runtime_factory
) -> None:
    config = make_config(tmp_path)
    runtime, channel = runtime_factory(config)
    client = client_for(config, runtime)
    candidate = make_candidate(tmp_path)
    future, prompt = await submit_prompt(runtime, channel, candidate)
    valid = decision_body(prompt)
    headers = {"X-API-Key": HARNESS_KEY}

    invalid_bodies = [
        {**valid, "requested_path": str(tmp_path / "private" / "requested.txt")},
        {**valid, "raw_payload": "raw-model-payload"},
        {**valid, "schema": "operator-permission-decision/v2"},
        {**valid, "action": "allow_always"},
        {**valid, "scope": "always"},
        {**valid, "request_id": "bad id"},
        {**valid, "request_id": "short"},
        {**valid, "operator_chat_id": str(OPERATOR_CHAT_ID)},
        {**valid, "operator_chat_id": 0},
        {**valid, "operator_chat_id": True},
        {**valid, "operator_user_id": str(OPERATOR_USER_ID)},
        {**valid, "operator_user_id": 0},
        {**valid, "telegram_message_id": str(prompt.message_id)},
        {**valid, "telegram_message_id": 0},
        {**valid, "telegram_message_id": True},
        {**valid, "callback_query_id": "bad\ncallback"},
    ]
    missing_request_id = dict(valid)
    missing_request_id.pop("request_id")
    invalid_bodies.append(missing_request_id)

    for body in invalid_bodies:
        response = client.post("/permissions/decisions", json=body, headers=headers)
        assert response.status_code == 422
        assert response.json() == {"detail": "Invalid operator permission decision"}
        assert "requested.txt" not in response.text
        assert "raw-model-payload" not in response.text

    duplicate_raw = json.dumps(valid, separators=(",", ":")).replace(
        '"action":"allow_once"',
        '"action":"deny","action":"allow_once"',
        1,
    )
    duplicate = client.post(
        "/permissions/decisions",
        content=duplicate_raw,
        headers={**headers, "Content-Type": "application/json"},
    )
    assert duplicate.status_code == 422
    assert not future.done()

    accepted = client.post("/permissions/decisions", json=valid, headers=headers)
    assert accepted.status_code == 200
    assert accepted.json()["status"] == "accepted"
    resolution = await asyncio.wait_for(future, timeout=2.0)
    assert resolution.authority_state == "approved_once"


def test_permission_route_json_recursion_error_is_malformed_without_echo(
    tmp_path: Path, runtime_factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = make_config(tmp_path, enabled=False)
    runtime, _channel = runtime_factory(config)
    client = client_for(config, runtime)
    marker = "recursive-operator-permission-probe"
    raw = json.dumps({"request_id": marker})

    class RaisingJson:
        @staticmethod
        def loads(*args: Any, **kwargs: Any) -> Any:
            raise RecursionError("synthetic parser recursion failure")

    monkeypatch.setattr(permission_routes, "json", RaisingJson)
    response = client.post(
        "/permissions/decisions",
        content=raw,
        headers={"X-API-Key": HARNESS_KEY, "Content-Type": "application/json"},
    )

    assert response.status_code == 422
    assert response.json() == {"detail": "Invalid operator permission decision"}
    assert marker not in response.text


async def test_http_decision_end_to_end_accepted_and_replay_without_leakage(
    tmp_path: Path, runtime_factory
) -> None:
    config = make_config(tmp_path)
    runtime, channel = runtime_factory(config)
    client = client_for(config, runtime)
    candidate = make_candidate(tmp_path)
    future, prompt = await submit_prompt(runtime, channel, candidate)
    headers = {"X-API-Key": HARNESS_KEY}

    response = client.post(
        "/permissions/decisions",
        json=decision_body(prompt),
        headers=headers,
    )

    assert response.status_code == 200
    assert response.json() == {
        "status": "accepted",
        "request_id": prompt.snapshot.request_id,
        "authority_state": "approved_once",
        "decision": "allow_once",
    }
    resolution = await asyncio.wait_for(future, timeout=2.0)
    assert resolution.authority_state == "approved_once"
    assert resolution.decision == "allow_once"

    replay = client.post(
        "/permissions/decisions",
        json=decision_body(prompt),
        headers=headers,
    )
    assert replay.status_code == 200
    assert replay.json() == {
        "status": "already_terminal",
        "request_id": prompt.snapshot.request_id,
        "authority_state": "approved_once",
        "decision": "allow_once",
    }

    for response_text in (response.text, replay.text):
        assert candidate.requested_path not in response_text
        assert candidate.canonical_path not in response_text
        assert candidate.session_id not in response_text
        assert "raw_payload" not in response_text


async def test_http_decision_expired_unknown_and_forbidden_statuses(
    tmp_path: Path, runtime_factory
) -> None:
    expired_config = make_config(tmp_path / "expired", request_ttl_seconds=0.05)
    expired_runtime, expired_channel = runtime_factory(expired_config)
    expired_client = client_for(expired_config, expired_runtime)
    expired_candidate = make_candidate(tmp_path / "expired")
    expired_future, expired_prompt = await submit_prompt(
        expired_runtime, expired_channel, expired_candidate
    )
    await asyncio.sleep(0.08)

    headers = {"X-API-Key": HARNESS_KEY}
    expired = expired_client.post(
        "/permissions/decisions",
        json=decision_body(expired_prompt),
        headers=headers,
    )
    assert expired.status_code == 200
    assert expired.json() == {
        "status": "expired",
        "request_id": expired_prompt.snapshot.request_id,
        "authority_state": "expired",
        "decision": None,
    }
    assert (await asyncio.wait_for(expired_future, timeout=2.0)).authority_state == "expired"

    unknown = expired_client.post(
        "/permissions/decisions",
        json=unknown_decision_body(),
        headers=headers,
    )
    assert unknown.status_code == 200
    assert unknown.json() == {
        "status": "unknown",
        "request_id": "unknown123",
        "authority_state": None,
        "decision": None,
    }

    forbidden_config = make_config(tmp_path / "forbidden")
    forbidden_runtime, forbidden_channel = runtime_factory(forbidden_config)
    forbidden_client = client_for(forbidden_config, forbidden_runtime)
    forbidden_candidate = make_candidate(tmp_path / "forbidden")
    forbidden_future, forbidden_prompt = await submit_prompt(
        forbidden_runtime, forbidden_channel, forbidden_candidate
    )

    mismatches = [
        {"operator_chat_id": OPERATOR_CHAT_ID + 1},
        {"operator_user_id": OPERATOR_USER_ID + 1},
        {"telegram_message_id": forbidden_prompt.message_id + 1},
    ]
    for mismatch in mismatches:
        forbidden = forbidden_client.post(
            "/permissions/decisions",
            json=decision_body(forbidden_prompt, **mismatch),
            headers=headers,
        )
        assert forbidden.status_code == 200
        assert forbidden.json() == {
            "status": "forbidden",
            "request_id": forbidden_prompt.snapshot.request_id,
            "authority_state": "pending",
            "decision": None,
        }
        assert not forbidden_future.done()

    accepted = forbidden_client.post(
        "/permissions/decisions",
        json=decision_body(forbidden_prompt),
        headers=headers,
    )
    assert accepted.status_code == 200
    assert accepted.json()["status"] == "accepted"


def test_enabled_default_without_telegram_token_fails_closed(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    before_threads = {thread.name for thread in threading.enumerate()}

    with pytest.raises(ValueError, match="Telegram approval adapter requires a non-empty token"):
        AgentRuntime(config)

    after_threads = {thread.name for thread in threading.enumerate()}
    assert "operator-permission-coordinator" not in after_threads - before_threads


def test_enabled_default_constructs_telegram_adapter_without_startup_network(
    tmp_path: Path, monkeypatch
) -> None:
    from diploid_agent.transport.telegram import approval_adapter as approval_adapter_module

    created_clients: list[Any] = []

    class ProbeClient:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.posts: list[tuple[str, dict[str, Any]]] = []
            self.closed = False
            created_clients.append(self)

        def post(self, url: str, **kwargs: Any) -> Any:
            self.posts.append((url, kwargs))
            raise AssertionError("startup must not probe Telegram")

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(approval_adapter_module.httpx, "Client", ProbeClient)
    config = make_config(tmp_path, telegram_token=TELEGRAM_TEST_TOKEN)
    runtime = AgentRuntime(config)
    try:
        channel = runtime._operator_permission_channel
        assert isinstance(channel, approval_adapter_module.TelegramApprovalAdapter)
        assert created_clients
        assert created_clients[0].posts == []
        assert runtime.operator_permission_coordinator is not None
    finally:
        runtime.shutdown(drain_timeout=0.01)


def test_injected_fake_channel_remains_possible_without_telegram_token(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    channel = RecordingChannel()
    runtime = AgentRuntime(config, operator_permission_channel_factory=lambda _config: channel)
    try:
        assert runtime._operator_permission_channel is channel
        assert runtime.operator_permission_coordinator is not None
    finally:
        runtime.shutdown(drain_timeout=0.01)


def test_adapter_client_closes_after_coordinator_shutdown(tmp_path: Path, monkeypatch) -> None:
    config = make_config(tmp_path, telegram_token=TELEGRAM_TEST_TOKEN)
    runtime = AgentRuntime(config)
    coordinator = runtime.operator_permission_coordinator
    channel = runtime._operator_permission_channel
    assert coordinator is not None
    assert channel is not None
    events: list[str] = []
    original_shutdown = coordinator.shutdown
    original_close = channel.close

    def observed_shutdown(timeout: float | None = None) -> None:
        events.append("coordinator_shutdown")
        return original_shutdown(timeout)

    def observed_close() -> None:
        events.append("adapter_close")
        return original_close()

    monkeypatch.setattr(coordinator, "shutdown", observed_shutdown)
    monkeypatch.setattr(channel, "close", observed_close)

    runtime.shutdown(drain_timeout=0.01)

    assert events.index("coordinator_shutdown") < events.index("adapter_close")


def test_permission_endpoint_unavailable_when_disabled_or_coordinator_missing(
    tmp_path: Path, runtime_factory
) -> None:
    disabled_config = make_config(tmp_path / "disabled", enabled=False)
    disabled_runtime, _disabled_channel = runtime_factory(disabled_config)
    disabled_client = client_for(disabled_config, disabled_runtime)

    disabled = disabled_client.post(
        "/permissions/decisions",
        json=unknown_decision_body(),
        headers={"X-API-Key": HARNESS_KEY},
    )
    assert disabled.status_code == 503
    assert disabled.json()["status"] == "unavailable"
    assert set(disabled.json()) <= {"status", "request_id", "authority_state", "decision"}

    enabled_config = make_config(tmp_path / "missing")
    enabled_runtime, _enabled_channel = runtime_factory(enabled_config)
    enabled_runtime.operator_permission_coordinator = None
    enabled_client = client_for(enabled_config, enabled_runtime)

    missing = enabled_client.post(
        "/permissions/decisions",
        json=unknown_decision_body(),
        headers={"X-API-Key": HARNESS_KEY},
    )
    assert missing.status_code == 503
    assert missing.json()["status"] == "unavailable"


def test_disabled_runtime_has_no_operator_permission_infrastructure(
    tmp_path: Path, runtime_factory
) -> None:
    before_threads = {thread.name for thread in threading.enumerate()}
    config = make_config(tmp_path, enabled=False)
    runtime, _channel = runtime_factory(config)
    after_threads = {thread.name for thread in threading.enumerate()}

    assert runtime.operator_permission_coordinator is None
    assert runtime.operator_permission_bridge is None
    assert runtime._operator_permission_channel is None
    assert "operator-permission-coordinator" not in after_threads - before_threads


def test_engine_construction_failure_stops_partially_started_coordinator(
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path)
    config.engine.permission_mode = "dangerous"
    before_threads = {thread.name for thread in threading.enumerate()}

    with pytest.raises(ValueError, match="unsupported agy permission_mode"):
        AgentRuntime(config, operator_permission_channel_factory=lambda _config: RecordingChannel())

    after_threads = {thread.name for thread in threading.enumerate()}
    assert "operator-permission-coordinator" not in after_threads - before_threads


def test_enabled_dynamic_false_constructs_coordinator_but_does_not_bind_bridge(
    tmp_path: Path, runtime_factory
) -> None:
    config = make_config(tmp_path, dynamic_read_file=False)
    runtime, _channel = runtime_factory(config)

    assert isinstance(runtime.operator_permission_coordinator, OperatorPermissionCoordinator)
    assert runtime.operator_permission_coordinator.pending_count() == 0
    assert runtime.operator_permission_bridge is not None
    assert runtime.engine._client._transport._operator_permission_bridge is None


def test_enabled_dynamic_true_binds_only_primary_engine(
    tmp_path: Path, runtime_factory, monkeypatch
) -> None:
    import diploid_agent.runtime.agent_runtime as agent_runtime_module

    real_build_engine = agent_runtime_module.build_engine
    build_calls: list[dict[str, Any]] = []

    def recording_build_engine(config, **kwargs):
        build_calls.append(dict(kwargs))
        return real_build_engine(config, **kwargs)

    monkeypatch.setattr(agent_runtime_module, "build_engine", recording_build_engine)
    config = make_config(tmp_path, dynamic_read_file=True)
    runtime, _channel = runtime_factory(config)

    assert isinstance(runtime.operator_permission_coordinator, OperatorPermissionCoordinator)
    bridge = runtime.operator_permission_bridge
    assert bridge is not None
    assert runtime.engine._client._transport._operator_permission_bridge is bridge
    assert build_calls[0].get("operator_permission_bridge") is bridge

    continuation_child = runtime._continuation_runner._child_engine_factory()
    try:
        assert continuation_child._client._transport._operator_permission_bridge is None
    finally:
        continuation_child.close()
    assert len(build_calls) == 2
    assert build_calls[1].get("operator_permission_bridge") is None


def test_task_engine_lane_does_not_receive_operator_permission_bridge(
    tmp_path: Path, runtime_factory, monkeypatch
) -> None:
    import diploid_agent.task.engine as task_engine_module

    config = make_config(tmp_path, dynamic_read_file=True)
    runtime, _channel = runtime_factory(config)
    captured_kwargs: list[dict[str, Any]] = []

    class DummyTaskEngine:
        def __init__(self) -> None:
            self.closed = False

        def prompt(self, _request) -> TurnResult:
            return TurnResult(reply="done", session_id="task-session")

        def close(self) -> None:
            self.closed = True

    def fake_build_engine(_config, **kwargs):
        captured_kwargs.append(dict(kwargs))
        return DummyTaskEngine()

    monkeypatch.setattr(task_engine_module, "build_engine", fake_build_engine)
    task = Task(name="acp-task", type=TaskType.ACP, prompt="do work")

    reply, _log, returncode, _extra = runtime.task_engine._run_acp(task)

    assert (reply, returncode) == ("done", 0)
    assert captured_kwargs
    assert "operator_permission_bridge" not in captured_kwargs[0]


def test_fake_engine_runtime_is_not_broken_or_bridge_bound(tmp_path: Path, runtime_factory) -> None:
    config = make_config(tmp_path, provider="fake", dynamic_read_file=True)
    runtime, _channel = runtime_factory(config)

    assert isinstance(runtime.engine, FakeAgentEngine)
    assert isinstance(runtime.operator_permission_coordinator, OperatorPermissionCoordinator)
    assert runtime.operator_permission_bridge is not None
    assert not hasattr(runtime.engine, "_client")


async def test_runtime_shutdown_enqueues_transport_invalidation_before_coordinator_shutdown(
    tmp_path: Path, runtime_factory, monkeypatch
) -> None:
    config = make_config(tmp_path, dynamic_read_file=True)
    runtime, channel = runtime_factory(config)
    coordinator = runtime.operator_permission_coordinator
    bridge = runtime.operator_permission_bridge
    assert coordinator is not None
    assert bridge is not None

    orphan_candidate = make_candidate(tmp_path, generation=8)
    future, prompt = await submit_prompt(runtime, channel, orphan_candidate)
    events: list[str] = []

    original_put_nowait = coordinator._commands.put_nowait

    def observed_put_nowait(command: Any) -> None:
        command_name = type(command).__name__
        if command_name in {
            "_CancelTransportCommand",
            "_FinalizeTransportCommand",
            "_ShutdownCommand",
        }:
            events.append(command_name)
        return original_put_nowait(command)

    original_shutdown = coordinator.shutdown
    original_process_finalize = coordinator._process_finalize_transport
    original_process_shutdown = coordinator._process_shutdown

    def observed_shutdown(timeout: float | None = None) -> None:
        events.append("coordinator_shutdown_called")
        return original_shutdown(timeout)

    def observed_process_finalize(command: Any) -> None:
        events.append("process_finalize")
        return original_process_finalize(command)

    def observed_process_shutdown() -> None:
        events.append("process_shutdown")
        return original_process_shutdown()

    coordinator._commands.put_nowait = observed_put_nowait  # type: ignore[method-assign]
    monkeypatch.setattr(coordinator, "shutdown", observed_shutdown)
    monkeypatch.setattr(coordinator, "_process_finalize_transport", observed_process_finalize)
    monkeypatch.setattr(coordinator, "_process_shutdown", observed_process_shutdown)

    class SpyCloseEngine:
        def close(self) -> None:
            events.append("engine_close")
            bridge.cancel_transport_generation(7)
            bridge.finalize_transport_generation(7)

        def health(self) -> bool:
            return True

        def list_models(self) -> list[str]:
            return ["test-agy-model"]

    runtime.engine = SpyCloseEngine()
    await asyncio.to_thread(runtime.shutdown, 0.01)

    assert events.index("engine_close") < events.index("_CancelTransportCommand")
    assert events.index("_CancelTransportCommand") < events.index("_FinalizeTransportCommand")
    assert events.index("_FinalizeTransportCommand") < events.index("coordinator_shutdown_called")
    assert events.index("coordinator_shutdown_called") < events.index("_ShutdownCommand")
    assert events.index("_FinalizeTransportCommand") < events.index("process_finalize")
    assert events.index("process_finalize") < events.index("process_shutdown")

    resolution = await asyncio.wait_for(future, timeout=2.0)
    assert resolution.authority_state == "cancelled_shutdown"
    terminal = coordinator._terminal[prompt.snapshot.request_id]
    assert terminal.authority_state == "cancelled_shutdown"


async def test_health_operator_permissions_are_additive_counts_only(
    tmp_path: Path, runtime_factory
) -> None:
    config = make_config(tmp_path)
    runtime, channel = runtime_factory(config)
    client = client_for(config, runtime)
    candidate = make_candidate(tmp_path)
    future, prompt = await submit_prompt(runtime, channel, candidate)

    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["components"]["acp"]["status"] in {"idle", "ok"}
    component = body["components"]["operator_permissions"]
    assert component["enabled"] is True
    assert component["healthy"] is True
    assert component["status"] == "ok"
    assert component["pending"] == 1
    assert component["retained_terminal"] == 0
    assert component["cancelled_generations"] == 0

    decision = client.post(
        "/permissions/decisions",
        json=decision_body(prompt),
        headers={"X-API-Key": HARNESS_KEY},
    )
    assert decision.status_code == 200
    await asyncio.wait_for(future, timeout=2.0)

    updated = client.get("/health")
    updated_component = updated.json()["components"]["operator_permissions"]
    assert updated_component["pending"] == 0
    assert updated_component["retained_terminal"] == 1

    serialized = json.dumps(updated.json(), sort_keys=True)
    assert prompt.snapshot.request_id not in serialized
    assert candidate.requested_path not in serialized
    assert candidate.canonical_path not in serialized
    assert candidate.session_id not in serialized
    assert str(OPERATOR_CHAT_ID) not in serialized


def test_health_cache_recomputes_status_after_operator_permission_substitution(
    tmp_path: Path, runtime_factory, monkeypatch
) -> None:
    config = make_config(tmp_path)
    runtime, _channel = runtime_factory(config)
    client = client_for(config, runtime)

    initial = client.get("/health")
    assert initial.status_code == 200
    initial_body = initial.json()
    assert initial_body["status"] == "ok"
    assert initial_body["components"]["operator_permissions"]["healthy"] is True

    coordinator = runtime.operator_permission_coordinator
    assert coordinator is not None
    monkeypatch.setattr(
        coordinator,
        "health_snapshot",
        lambda: {
            "accepting": False,
            "worker_alive": True,
            "pending": 0,
            "retained_terminal": 0,
            "cancelled_generations": 0,
        },
    )

    cached = client.get("/health")

    assert cached.status_code == 200
    cached_body = cached.json()
    component = cached_body["components"]["operator_permissions"]
    assert component["healthy"] is False
    assert component["status"] == "error"
    assert cached_body["status"] == "degraded"


def test_health_operator_permissions_disabled_is_additive_counts_only(
    tmp_path: Path, runtime_factory
) -> None:
    config = make_config(tmp_path, enabled=False)
    runtime, _channel = runtime_factory(config)
    client = client_for(config, runtime)

    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert "operator_permissions" in body["components"]
    component = body["components"]["operator_permissions"]
    assert component == {
        "enabled": False,
        "status": "disabled",
        "healthy": True,
        "pending": 0,
        "retained_terminal": 0,
        "cancelled_generations": 0,
    }
    assert "acp" in body["components"]


async def test_permission_route_oversized_body_is_rejected_before_json_acceptance(
    tmp_path: Path, runtime_factory
) -> None:
    config = make_config(tmp_path)
    runtime, channel = runtime_factory(config)
    client = client_for(config, runtime)
    candidate = make_candidate(tmp_path)
    future, prompt = await submit_prompt(runtime, channel, candidate)
    # Trailing JSON whitespace would otherwise parse as the valid decision. The
    # bounded pre-parse read must reject the body before that acceptance path.
    raw = json.dumps(decision_body(prompt), separators=(",", ":")) + " " * 17_000
    assert json.loads(raw) == decision_body(prompt)

    response = client.post(
        "/permissions/decisions",
        content=raw,
        headers={"X-API-Key": HARNESS_KEY, "Content-Type": "application/json"},
    )

    assert response.status_code == 422
    assert response.json() == {"detail": "Invalid operator permission decision"}
    assert not future.done()


async def test_permission_route_chunked_oversized_body_is_rejected_before_json_acceptance(
    tmp_path: Path, runtime_factory
) -> None:
    config = make_config(tmp_path)
    runtime, channel = runtime_factory(config)
    client = client_for(config, runtime)
    candidate = make_candidate(tmp_path)
    future, prompt = await submit_prompt(runtime, channel, candidate)
    valid_prefix = json.dumps(decision_body(prompt), separators=(",", ":"))
    chunks = (chunk for chunk in [valid_prefix.encode("utf-8"), b" " * 17_000])

    response = client.post(
        "/permissions/decisions",
        content=chunks,
        headers={"X-API-Key": HARNESS_KEY, "Content-Type": "application/json"},
    )

    assert response.status_code == 422
    assert response.json() == {"detail": "Invalid operator permission decision"}
    assert not future.done()


def test_runtime_shutdown_critical_permission_path_survives_pre_engine_failure(
    tmp_path: Path, runtime_factory
) -> None:
    config = make_config(tmp_path, dynamic_read_file=True)
    runtime, _channel = runtime_factory(config)
    coordinator = runtime.operator_permission_coordinator
    assert coordinator is not None
    events: list[str] = []

    original_coordinator_shutdown = coordinator.shutdown

    def observed_shutdown(timeout: float | None = None) -> None:
        events.append("coordinator_shutdown")
        return original_coordinator_shutdown(timeout)

    class SpyCloseEngine:
        def close(self) -> None:
            events.append("engine_close")

        def health(self) -> bool:
            return True

        def list_models(self) -> list[str]:
            return ["test-agy-model"]

    original_stop_all = runtime._plugins.stop_all

    def raising_stop_all() -> None:
        raise RuntimeError("synthetic plugin shutdown failure")

    coordinator.shutdown = observed_shutdown  # type: ignore[method-assign]
    runtime.engine = SpyCloseEngine()
    runtime._plugins.stop_all = raising_stop_all  # type: ignore[method-assign]
    try:
        with pytest.raises(RuntimeError, match="synthetic plugin shutdown failure"):
            runtime.shutdown(drain_timeout=0.01)
    finally:
        runtime._plugins.stop_all = original_stop_all  # type: ignore[method-assign]

    assert events[:2] == ["engine_close", "coordinator_shutdown"]
