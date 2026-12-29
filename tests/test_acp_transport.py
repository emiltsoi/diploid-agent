"""Focused unit tests for AcpTransport."""

from __future__ import annotations

import asyncio
import concurrent.futures
import time
from pathlib import Path
from typing import Any

import pytest

from diploid_agent.acp_client.errors import AcpTransportError
from diploid_agent.acp_client.lifecycle import AcpRestartHistory
from diploid_agent.acp_client.state import AcpClientState
from diploid_agent.acp_client.substrate import AgySubstrateProfile, default_substrate_profile
from diploid_agent.acp_client.transport import AcpTransport


class FakeMetrics:
    def __init__(self) -> None:
        self.counters: dict[str, int] = {}

    def inc(self, name: str, *, reason: str | None = None) -> None:
        self.counters[name] = self.counters.get(name, 0) + 1


class FakeSandbox:
    def __init__(self) -> None:
        self.prepared: list[Any] = []
        self.devin_home: Any = None

    def prepare(self, mcp_servers: Any) -> None:
        self.prepared.append(mcp_servers)

    def mark_child_pid(self, pid: int) -> None:
        pass


class FakeProcess:
    def __init__(self, returncode: int | None = None) -> None:
        self.returncode = returncode
        self.pid = 12345

    def kill(self) -> None:
        pass

    def terminate(self) -> None:
        pass


class FakeWatchdog:
    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass


class FakeClient:
    """Client stand-in whose ``_x`` attributes live on a real AcpClientState."""

    def __init__(self) -> None:
        object.__setattr__(self, "_state", AcpClientState())
        self.metrics = FakeMetrics()
        self.substrate = default_substrate_profile()
        self._sandbox = FakeSandbox()
        self._max_restarts = 3
        self._restart_backoff_window = 300.0
        self._restart_history_store = AcpRestartHistory(None, 300.0)
        self._api_key = "test"
        self._startup_timeout = 30.0
        self.agent_bin = "/fake/devin"
        self.start_args: list[str] = []
        self._watchdog = FakeWatchdog()

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            return getattr(self._state, name)
        raise AttributeError(name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name.startswith("_"):
            setattr(self._state, name, value)
        else:
            object.__setattr__(self, name, value)

    def _check_restart_backoff(self) -> None:
        self._restart_history_store.check(self._max_restarts)

    def _record_restart_attempt(self) -> None:
        self._restart_history_store.record()


def _make_transport() -> AcpTransport:
    client = FakeClient()
    return AcpTransport(client)


def test_healthy_when_not_initialized() -> None:
    transport = _make_transport()
    assert transport.healthy() is False


async def test_send_marks_wire_written_after_write_before_drain() -> None:
    events: list[str] = []

    class Stdin:
        def write(self, data: bytes) -> None:
            events.append("write")

        async def drain(self) -> None:
            events.append("drain")

    class Proc:
        def __init__(self) -> None:
            self.stdin = Stdin()
            self.returncode = None

    transport = _make_transport()
    transport._proc = Proc()

    await transport._send(
        {"jsonrpc": "2.0", "id": 1, "method": "session/prompt", "params": {}},
        timeout=1.0,
        on_wire_written=lambda: events.append("callback"),
    )

    assert events == ["write", "callback", "drain"]


def test_healthy_with_running_transport() -> None:
    transport = _make_transport()
    transport._initialized = True
    transport._transport_healthy = True
    transport._proc = FakeProcess(returncode=None)
    assert transport.healthy() is True


def test_healthy_when_process_exited() -> None:
    transport = _make_transport()
    transport._initialized = True
    transport._transport_healthy = True
    transport._proc = FakeProcess(returncode=1)
    assert transport.healthy() is False


def test_healthy_with_inflight_future_within_deadline() -> None:
    transport = _make_transport()
    transport._initialized = True
    transport._proc = FakeProcess(returncode=None)
    transport._inflight_future = concurrent.futures.Future()
    transport._inflight_deadline = time.monotonic() + 60.0
    assert transport.healthy() is True


def test_healthy_uses_transport_healthy_when_no_inflight() -> None:
    transport = _make_transport()
    transport._initialized = True
    transport._proc = FakeProcess(returncode=None)
    transport._transport_healthy = True
    assert transport.healthy() is True


def test_is_transport_healthy_false_when_not_initialized() -> None:
    transport = _make_transport()
    assert transport._is_transport_healthy() is False


def test_record_and_check_restart_backoff() -> None:
    client = FakeClient()
    client._max_restarts = 2
    client._restart_backoff_window = 10.0
    transport = AcpTransport(client)
    transport._record_restart_attempt()
    transport._record_restart_attempt()
    with pytest.raises(AcpTransportError):
        transport._check_restart_backoff()


def test_unblock_inflight_sets_exception_and_aborts_prompts() -> None:
    async def _run() -> None:
        transport = _make_transport()
        future = concurrent.futures.Future()
        transport._inflight_future = future
        transport._pending[1] = asyncio.Future()
        prompt: Any = type(
            "Prompt",
            (),
            {"cancelled": False, "timed_out": False, "cancel_done": asyncio.Future()},
        )()
        transport._client._active_prompts["s-1"] = prompt

        transport._unblock_inflight("test reason")

        assert future.done()
        assert future.exception() is not None
        assert transport._pending == {}
        assert prompt.cancelled is True
        assert prompt.timed_out is True
        assert prompt.cancel_done.done()

    asyncio.run(_run())


def test_unblock_inflight_clears_pending() -> None:
    async def _run() -> None:
        transport = _make_transport()
        transport._pending[1] = asyncio.Future()
        transport._unblock_inflight("test reason")
        assert transport._pending == {}

    asyncio.run(_run())


def test_kill_process_group_swallows_errors() -> None:
    transport = _make_transport()
    proc = FakeProcess()
    # Should not raise even though this is a fake process.
    transport._kill_process_group(proc)


def test_route_update_routes_to_active_prompt() -> None:
    transport = _make_transport()
    chunks: list[str] = []
    updates: list[dict[str, Any]] = []
    prompt: Any = type(
        "Prompt",
        (),
        {
            "session_id": "s-1",
            "chunks": chunks,
            "updates": updates,
            "on_chunk": lambda text: chunks.append(text),
            "on_update": lambda update: updates.append(update),
        },
    )()
    prompt.chunks = chunks
    prompt.updates = updates
    transport._client._active_prompts["s-1"] = prompt

    msg = {
        "method": "session/update",
        "params": {
            "sessionId": "s-1",
            "update": {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": "hello"},
            },
        },
    }
    transport._route_update(msg)
    assert "hello" in prompt.chunks
    assert len(prompt.updates) == 1


def test_route_update_falls_back_to_single_active_prompt() -> None:
    transport = _make_transport()
    prompt = type(
        "Prompt",
        (),
        {"session_id": "s-1", "chunks": [], "updates": [], "on_chunk": None, "on_update": None},
    )()
    prompt.chunks = []
    prompt.updates = []
    transport._client._active_prompts["s-1"] = prompt

    msg = {
        "method": "session/update",
        "params": {
            "sessionId": "s-2",
            "update": {"sessionUpdate": "agent_message", "content": {"type": "text", "text": "hi"}},
        },
    }
    transport._route_update(msg)
    assert "hi" in prompt.chunks


async def _noop() -> None:
    """No-op coroutine for monkey-patching transport background tasks."""
    return


def test_start_transport_calls_initialize(monkeypatch: Any) -> None:
    """Regression: _start_transport must call self.call('initialize', ...).

    Before the fix it referenced the non-existent AcpTransport._call,
    which was a left-over from when the startup code lived on AcpClient.
    """
    transport = _make_transport()
    transport._loop = asyncio.new_event_loop()

    called: dict[str, Any] = {}

    async def fake_call(method: str, params: Any, timeout: float | None = None) -> Any:
        called["method"] = method
        called["params"] = params
        called["timeout"] = timeout
        return {"agentInfo": {"title": "Test", "version": "0.0"}}

    monkeypatch.setattr(transport, "call", fake_call)
    monkeypatch.setattr(transport, "_reader", _noop)
    monkeypatch.setattr(transport, "_stderr_drain", _noop)

    async def fake_create_subprocess_exec(*args: Any, **kwargs: Any) -> Any:
        return FakeProcess(returncode=None)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)

    asyncio.run(transport._start_transport())

    assert called.get("method") == "initialize"
    assert called["params"]["protocolVersion"] == 1
    assert called["params"]["clientInfo"]["name"] == "diploid-agent"
    assert called["timeout"] == transport._client._startup_timeout


def test_start_transport_rejects_wrong_agy_agent_identity(monkeypatch: Any, tmp_path: Path) -> None:
    transport = _make_transport()
    transport._loop = asyncio.new_event_loop()
    transport._client.substrate = AgySubstrateProfile(
        seat_root=tmp_path / "seat", state_layout="isolated-seat", containment="none"
    )

    async def fake_call(method: str, params: Any, timeout: float | None = None) -> Any:
        return {"agentInfo": {"title": "Devin", "version": "3000.11.205"}}

    monkeypatch.setattr(transport, "call", fake_call)
    monkeypatch.setattr(transport, "_reader", _noop)
    monkeypatch.setattr(transport, "_stderr_drain", _noop)

    async def fake_create_subprocess_exec(*args: Any, **kwargs: Any) -> Any:
        return FakeProcess(returncode=None)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)

    with pytest.raises(AcpTransportError, match="unexpected agent identity"):
        asyncio.run(transport._start_transport())


def test_call_fails_fast_when_terminated() -> None:
    """A call on a terminated transport must not sit in _pending forever."""
    transport = _make_transport()
    transport._loop = asyncio.new_event_loop()
    transport._terminated = True
    with pytest.raises(AcpTransportError, match="terminated"):
        asyncio.run(transport.call("session/new", {}))
    assert transport._pending == {}


def test_call_fails_fast_when_process_dead() -> None:
    transport = _make_transport()
    transport._loop = asyncio.new_event_loop()
    transport._proc = FakeProcess(returncode=1)
    with pytest.raises(AcpTransportError, match="not running"):
        asyncio.run(transport.call("session/new", {}))
    assert transport._pending == {}


def test_call_fails_fast_when_reader_dead() -> None:
    """No reader means no response can ever arrive; fail instead of hanging."""
    transport = _make_transport()
    transport._loop = asyncio.new_event_loop()
    proc = FakeProcess(returncode=None)
    proc.stdin = object()  # type: ignore[attr-defined]
    transport._proc = proc

    class _DoneTask:
        def done(self) -> bool:
            return True

    transport._reader_task = _DoneTask()  # type: ignore[assignment]
    with pytest.raises(AcpTransportError, match="reader stopped"):
        asyncio.run(transport.call("session/new", {}))
    assert transport._pending == {}


def test_kill_process_group_latches_terminated(monkeypatch: Any) -> None:
    transport = _make_transport()
    monkeypatch.setattr(
        "diploid_agent.acp_client.transport.kill_process_tree",
        lambda *args: None,
    )
    transport._kill_process_group(FakeProcess())
    assert transport._terminated is True


def test_terminated_transport_reports_unhealthy() -> None:
    """_ensure_started must restart a terminated transport, not trust it."""
    transport = _make_transport()
    transport._initialized = True
    transport._transport_healthy = True
    transport._proc = FakeProcess(returncode=None)
    transport._terminated = True
    assert transport.healthy() is False
    assert transport._is_transport_healthy() is False


def test_agy_durable_home_spawn_env_and_argv_are_allowlisted(
    monkeypatch: Any, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        "diploid_agent.acp_client.substrate_home._supports_sandbox_exec", lambda: True
    )
    transport = _make_transport()
    transport._loop = asyncio.new_event_loop()
    home_root = tmp_path / "seat"
    transport._client.substrate = AgySubstrateProfile(
        seat_root=home_root, state_layout="isolated-seat"
    )
    transport._client.agent_bin = "/fake/agy"
    transport._client._api_key = None
    monkeypatch.setenv("WINDSURF_API_KEY", "ambient-secret")
    monkeypatch.setenv("ACP_API_KEY", "ambient-secret")
    monkeypatch.setenv("DIPLOID_CONTROL_TOKEN", "ambient-secret")
    spawned: dict[str, Any] = {}

    async def fake_call(method: str, params: Any, timeout: float | None = None) -> Any:
        return {"agentInfo": {"title": "Antigravity ACP Server", "version": "1.6.1"}}

    monkeypatch.setattr(transport, "call", fake_call)
    monkeypatch.setattr(transport, "_reader", _noop)
    monkeypatch.setattr(transport, "_stderr_drain", _noop)

    async def fake_create_subprocess_exec(*args: Any, **kwargs: Any) -> Any:
        spawned["args"] = list(args)
        spawned["kwargs"] = kwargs
        return FakeProcess(returncode=None)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)

    asyncio.run(transport._start_transport())

    env = spawned["kwargs"]["env"]
    assert set(env) == {"HOME", "PATH", "TMPDIR"}
    assert env["HOME"] == str(home_root.resolve() / "home")
    assert env["TMPDIR"] == str(home_root.resolve() / "tmp")
    assert "ambient-secret" not in env.values()
    assert spawned["args"][:3] == [
        "/usr/bin/sandbox-exec",
        "-f",
        str(home_root.resolve() / "profile.sb"),
    ]
    assert spawned["args"][3:] == [transport._client.agent_bin, *transport._client.start_args]


def test_agy_shared_operator_spawn_env_and_argv_are_allowlisted(
    monkeypatch: Any, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        "diploid_agent.acp_client.substrate_home._supports_sandbox_exec", lambda: True
    )
    transport = _make_transport()
    transport._loop = asyncio.new_event_loop()
    operator_home = tmp_path / "operator-home"
    operator_home.mkdir()
    monkeypatch.setattr(
        "diploid_agent.acp_client.substrate_home._operator_home",
        lambda: operator_home.resolve(),
    )
    monkeypatch.setenv("HOME", str(tmp_path / "poisoned-home"))
    seat_root = tmp_path / "seat"
    transport._client.substrate = AgySubstrateProfile(
        seat_root=seat_root, state_layout="shared-operator"
    )
    transport._client.agent_bin = "/fake/agy"
    transport._client._api_key = None
    monkeypatch.setenv("WINDSURF_API_KEY", "ambient-secret")
    monkeypatch.setenv("GEMINI_API_KEY", "ambient-secret")
    monkeypatch.setenv("DIPLOID_CONTROL_TOKEN", "ambient-secret")
    spawned: dict[str, Any] = {}

    async def fake_call(method: str, params: Any, timeout: float | None = None) -> Any:
        return {"agentInfo": {"title": "Antigravity ACP Server", "version": "1.6.1"}}

    monkeypatch.setattr(transport, "call", fake_call)
    monkeypatch.setattr(transport, "_reader", _noop)
    monkeypatch.setattr(transport, "_stderr_drain", _noop)

    async def fake_create_subprocess_exec(*args: Any, **kwargs: Any) -> Any:
        spawned["args"] = list(args)
        spawned["kwargs"] = kwargs
        return FakeProcess(returncode=None)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)

    asyncio.run(transport._start_transport())

    env = spawned["kwargs"]["env"]
    assert set(env) == {"HOME", "PATH", "TMPDIR"}
    assert env["HOME"] == str(operator_home.resolve())
    assert env["TMPDIR"] == str(seat_root.resolve() / "tmp")
    assert "ambient-secret" not in env.values()
    assert spawned["args"][:3] == [
        "/usr/bin/sandbox-exec",
        "-f",
        str(seat_root.resolve() / "profile.sb"),
    ]
    assert spawned["args"][3:] == [transport._client.agent_bin, *transport._client.start_args]

    profile = (seat_root.resolve() / "profile.sb").read_text()
    assert f'(subpath "{operator_home.resolve() / ".gemini"}")' in profile
    assert not (seat_root.resolve() / "home").exists()
