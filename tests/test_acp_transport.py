"""Focused unit tests for AcpTransport."""

from __future__ import annotations

import asyncio
import concurrent.futures
import sys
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
    monkeypatch.setattr(
        "diploid_agent.acp_client.substrate_home._sandbox_exec_exists", lambda: True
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
    monkeypatch.setattr(
        "diploid_agent.acp_client.substrate_home._sandbox_exec_exists", lambda: True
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


# ------------------------------------------------------------------ Wave 1B tests


async def _capture_handle_request(
    transport: AcpTransport, msg: dict[str, Any]
) -> list[dict[str, Any]]:
    sent: list[dict[str, Any]] = []
    transport._client._control_timeout = 30.0

    async def fake_send(payload: dict[str, Any], timeout: float | None = None, **kw: Any) -> None:
        sent.append(payload)

    transport._send = fake_send  # type: ignore[method-assign]
    await transport._handle_request(msg)
    return sent


def test_handle_request_permission_fails_closed_when_callback_raises() -> None:
    def boom(_msg: dict[str, Any]) -> Any:
        raise RuntimeError("callback exploded")

    transport = AcpTransport(FakeClient(), on_request=boom)
    sent = asyncio.run(
        _capture_handle_request(
            transport,
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "session/request_permission",
                "params": {"options": [{"optionId": "allow_once"}]},
            },
        )
    )
    assert sent == [{"jsonrpc": "2.0", "id": 7, "result": {"outcome": {"outcome": "cancelled"}}}]


def test_handle_request_permission_fails_closed_on_non_dict_callback_result() -> None:
    transport = AcpTransport(FakeClient(), on_request=lambda _msg: "not-a-dict")
    sent = asyncio.run(
        _capture_handle_request(
            transport,
            {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "session/request_permission",
                "params": {"options": [{"optionId": "allow_once"}]},
            },
        )
    )
    assert sent == [{"jsonrpc": "2.0", "id": 8, "result": {"outcome": {"outcome": "cancelled"}}}]


def test_handle_request_permission_delegates_to_substrate_decision() -> None:
    client = FakeClient()

    class _DecidingSubstrate:
        def permission_decision(self, params: dict[str, Any]) -> dict[str, Any]:
            return {"outcome": {"outcome": "selected", "optionId": params["pick"]}}

    client.substrate = _DecidingSubstrate()  # type: ignore[assignment]
    transport = AcpTransport(client, on_request=None)
    sent = asyncio.run(
        _capture_handle_request(
            transport,
            {
                "jsonrpc": "2.0",
                "id": 9,
                "method": "session/request_permission",
                "params": {"pick": "deny_all"},
            },
        )
    )
    assert sent == [
        {
            "jsonrpc": "2.0",
            "id": 9,
            "result": {"outcome": {"outcome": "selected", "optionId": "deny_all"}},
        }
    ]


@pytest.mark.parametrize("attr,value", [("kind", "agy"), ("name", "agy")])
def test_handle_request_permission_agy_fails_closed_without_callback(attr: str, value: str) -> None:
    client = FakeClient()
    client.substrate = type("_AgyStub", (), {attr: value})()  # type: ignore[assignment]
    transport = AcpTransport(client, on_request=None)
    sent = asyncio.run(
        _capture_handle_request(
            transport,
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "session/request_permission",
                "params": {"options": [{"optionId": "allow_once"}]},
            },
        )
    )
    assert sent == [{"jsonrpc": "2.0", "id": 10, "result": {"outcome": {"outcome": "cancelled"}}}]


@pytest.mark.parametrize(
    "options",
    [
        ["not-a-dict"],
        [{}],
        [{"optionId": 123}],
        [{"optionId": ""}],
        "not-a-list",
    ],
)
def test_handle_request_permission_malformed_options_fail_closed(options: Any) -> None:
    client = FakeClient()
    client.substrate = object()  # type: ignore[assignment]
    transport = AcpTransport(client, on_request=None)
    sent = asyncio.run(
        _capture_handle_request(
            transport,
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "session/request_permission",
                "params": {"options": options},
            },
        )
    )
    assert sent == [{"jsonrpc": "2.0", "id": 11, "result": {"outcome": {"outcome": "cancelled"}}}]


def test_handle_request_unknown_method_uses_top_level_jsonrpc_error() -> None:
    transport = _make_transport()
    sent = asyncio.run(
        _capture_handle_request(
            transport,
            {"jsonrpc": "2.0", "id": 42, "method": "agent/does_not_exist", "params": None},
        )
    )
    assert sent == [
        {
            "jsonrpc": "2.0",
            "id": 42,
            "error": {"code": -32601, "message": "Method not found: agent/does_not_exist"},
        }
    ]
    assert "result" not in sent[0]


def test_start_transport_tolerates_missing_agent_info(monkeypatch: Any) -> None:
    transport = _make_transport()
    transport._loop = asyncio.new_event_loop()

    async def fake_call(method: str, params: Any, timeout: float | None = None) -> Any:
        return {"protocolVersion": 1, "agentInfo": None}

    monkeypatch.setattr(transport, "call", fake_call)
    monkeypatch.setattr(transport, "_reader", _noop)
    monkeypatch.setattr(transport, "_stderr_drain", _noop)

    async def fake_create_subprocess_exec(*args: Any, **kwargs: Any) -> Any:
        return FakeProcess(returncode=None)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
    try:
        asyncio.run(transport._start_transport())
    finally:
        transport._loop.close()


def test_reader_skips_non_dict_and_treats_null_id_as_notification() -> None:
    class _Stdout:
        def __init__(self, lines: list[bytes]) -> None:
            self._lines = list(lines)

        async def readline(self) -> bytes:
            return self._lines.pop(0) if self._lines else b""

    class _Proc:
        def __init__(self, lines: list[bytes]) -> None:
            self.stdout = _Stdout(lines)
            self.returncode = None

    handled_requests: list[dict[str, Any]] = []
    routed_updates: list[dict[str, Any]] = []

    transport = _make_transport()
    transport._proc = _Proc(
        [
            b"[1, 2, 3]\n",
            b'"hello"\n',
            b'{"jsonrpc": "2.0", "id": null, "method": "session/update", "params": null}\n',
            b'{"jsonrpc": "2.0", "id": 1, "method": "session/request_permission", "params": null}\n',
        ]
    )

    async def fake_handle(msg: dict[str, Any]) -> None:
        handled_requests.append(msg)

    transport._handle_request = fake_handle  # type: ignore[method-assign]
    transport._route_update = routed_updates.append  # type: ignore[method-assign]

    asyncio.run(transport._reader())
    assert len(routed_updates) == 1
    assert len(handled_requests) == 1
    assert handled_requests[0]["id"] == 1


def test_real_short_lived_child_eof_invalidates_generation_once() -> None:
    class _Bridge:
        def __init__(self) -> None:
            self.cancelled: list[int] = []
            self.finalized: list[int] = []

        def cancel_transport_generation(self, generation: int) -> None:
            self.cancelled.append(generation)

        def finalize_transport_generation(self, generation: int) -> None:
            self.finalized.append(generation)

    async def run() -> list[int]:
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            "pass",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        await asyncio.wait_for(proc.wait(), timeout=2.0)
        assert proc.returncode == 0

        bridge = _Bridge()
        transport = AcpTransport(FakeClient(), operator_permission_bridge=bridge)
        transport.generation = 7
        transport._proc = proc
        transport._reader_task = asyncio.create_task(transport._reader())
        transport._reader_task.add_done_callback(transport._on_reader_done)
        transport._stderr_task = asyncio.create_task(transport._stderr_drain())
        transport._stderr_task.add_done_callback(transport._on_drain_done)

        await asyncio.wait_for(transport._reader_task, timeout=2.0)
        await asyncio.wait_for(transport._stderr_task, timeout=2.0)
        for _ in range(100):
            if bridge.cancelled:
                break
            await asyncio.sleep(0.01)
        return bridge.cancelled

    assert asyncio.run(run()) == [7]


def test_run_background_does_not_clobber_foreground_inflight_or_health() -> None:
    import threading

    client = FakeClient()
    client.timeout = 10.0
    watchdog_starts = 0

    class _CountingWatchdog:
        def start(self) -> None:
            nonlocal watchdog_starts
            watchdog_starts += 1

        def stop(self) -> None:
            pass

    client._watchdog = _CountingWatchdog()  # type: ignore[assignment]
    transport = AcpTransport(client)
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    transport._loop = loop
    transport._thread = thread
    transport._transport_healthy = False

    fg_entered = threading.Event()
    fg_release = threading.Event()

    async def fg_coro() -> str:
        fg_entered.set()
        while not fg_release.is_set():
            await asyncio.sleep(0.01)
        return "fg"

    async def bg_coro() -> str:
        return "bg"

    fg_result: list[str] = []
    fg_thread = threading.Thread(
        target=lambda: fg_result.append(transport.run(fg_coro(), timeout=5.0, background=False))
    )
    try:
        fg_thread.start()
        assert fg_entered.wait(timeout=2.0)
        # The coroutine can begin before the submitting thread has registered
        # foreground in-flight state. Wait for that registration explicitly so
        # this test verifies the race-free invariant rather than scheduler timing.
        import time

        registration_deadline = time.monotonic() + 2.0
        while transport._inflight_future is None and time.monotonic() < registration_deadline:
            time.sleep(0.01)
        fg_future = transport._inflight_future
        fg_deadline = transport._inflight_deadline
        assert fg_future is not None
        assert watchdog_starts == 1

        # Background call finishes while foreground is running and unhealthy.
        transport._transport_healthy = False
        assert transport.run(bg_coro(), timeout=5.0, background=True) == "bg"

        # Foreground tracking, watchdog count, and health stay untouched.
        assert transport._inflight_future is fg_future
        assert transport._inflight_deadline == fg_deadline
        assert transport._transport_healthy is False
        assert watchdog_starts == 1

        fg_release.set()
        fg_thread.join(timeout=2.0)
        assert fg_result == ["fg"]
        assert transport._inflight_future is None
    finally:
        fg_release.set()
        fg_thread.join(timeout=2.0)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=2.0)
        loop.close()


def test_run_preserves_unbounded_timeout_none() -> None:
    import math
    import threading

    client = FakeClient()
    client.timeout = None
    transport = AcpTransport(client)
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    transport._loop = loop
    transport._thread = thread
    observed_deadlines: list[float] = []

    async def coro() -> str:
        await asyncio.sleep(0.05)
        observed_deadlines.append(transport._inflight_deadline)
        return "ok"

    try:
        assert transport.run(coro(), timeout=None) == "ok"
        assert observed_deadlines and math.isinf(observed_deadlines[0])
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=2.0)
        loop.close()


@pytest.mark.parametrize(
    "exc_cls,expect_healthy",
    [
        (ValueError, True),
        (PermissionError, True),
        (BrokenPipeError, False),
        (EOFError, False),
    ],
)
def test_run_health_only_poisoned_by_transport_errors(
    exc_cls: type[Exception], expect_healthy: bool
) -> None:
    import threading

    client = FakeClient()
    client.timeout = 5.0
    transport = AcpTransport(client)
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    transport._loop = loop
    transport._thread = thread
    transport._transport_healthy = True

    async def failing() -> None:
        raise exc_cls("boom")

    try:
        with pytest.raises((exc_cls, AcpTransportError)):
            transport.run(failing(), timeout=5.0)
        assert transport._transport_healthy is expect_healthy
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=2.0)
        loop.close()


def test_unblock_inflight_skips_cancel_when_terminated_and_uses_threadsafe() -> None:
    import threading

    transport = _make_transport()
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    transport._loop = loop
    transport._terminated = True

    cancels: list[str] = []

    async def fake_cancel(session_id: str) -> None:
        cancels.append(session_id)

    transport._client._send_cancel_notification = fake_cancel  # type: ignore[attr-defined]
    fut_box: list[asyncio.Future[Any]] = []
    cancel_box: list[asyncio.Future[Any]] = []
    ready = threading.Event()

    def _create_futs() -> None:
        fut_box.append(loop.create_future())
        cancel_box.append(loop.create_future())
        ready.set()

    loop.call_soon_threadsafe(_create_futs)
    assert ready.wait(timeout=2.0)

    transport._pending[1] = fut_box[0]
    prompt: Any = type(
        "Prompt",
        (),
        {
            "session_id": "s-term",
            "cancelled": False,
            "timed_out": False,
            "cancel_done": cancel_box[0],
        },
    )()
    transport._client._active_prompts["s-term"] = prompt

    fg_fut: concurrent.futures.Future[Any] = concurrent.futures.Future()
    bg_fut: concurrent.futures.Future[Any] = concurrent.futures.Future()
    transport._inflight_future = fg_fut
    transport._inflight_calls[bg_fut] = (time.monotonic() + 10.0, True)

    try:
        transport._unblock_inflight("terminated")
        assert fg_fut.done() and isinstance(fg_fut.exception(), TimeoutError)
        assert bg_fut.done() and isinstance(bg_fut.exception(), TimeoutError)

        done_evt = threading.Event()
        loop.call_soon_threadsafe(done_evt.set)
        assert done_evt.wait(timeout=2.0)

        assert fut_box[0].done()
        assert cancel_box[0].done()
        assert cancels == []
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=2.0)
        loop.close()


def test_ensure_started_does_not_hold_state_lock_across_prepare_transport() -> None:
    import threading

    client = FakeClient()
    lock_held_during_prepare: list[bool] = []

    class _CheckingDelivery:
        restart_on_drift = True

        def normalize(self, sandbox: Any, servers: Any) -> list[dict[str, Any]]:
            return list(servers or [])

        def prepare_transport(self, sandbox: Any, servers: Any) -> None:
            # From another thread, try acquiring _state._lock non-blocking.
            acquired: list[bool] = []

            def _probe() -> None:
                got = client._state._lock.acquire(blocking=False)
                acquired.append(got)
                if got:
                    client._state._lock.release()

            t = threading.Thread(target=_probe)
            t.start()
            t.join(timeout=2.0)
            lock_held_during_prepare.append(not acquired[0])

    class _DummySubstrate:
        mcp_delivery = _CheckingDelivery()

    class _DummyControl:
        socket_path = Path("/tmp/none")

        def ensure_listening(self) -> None:
            pass

    client.substrate = _DummySubstrate()  # type: ignore[assignment]
    client._control = _DummyControl()  # type: ignore[attr-defined]
    transport = AcpTransport(client)

    async def boom_start() -> None:
        raise ValueError("non-transport failure")

    client._start_transport = boom_start  # type: ignore[attr-defined]
    client.close = lambda: None  # type: ignore[attr-defined]

    with pytest.raises(ValueError, match="non-transport failure"):
        transport.ensure_started()

    assert lock_held_during_prepare == [False]
    # Loop and thread must be cleaned up on non-AcpTransportError startup failure.
    assert transport._loop is None
    assert transport._thread is None


def test_callback_pump_fresh_queue_per_start() -> None:
    import threading

    from diploid_agent.acp_client.callbacks import AcpCallbackPump

    state = AcpClientState()
    pump = AcpCallbackPump(state)

    pump.start()
    first_queue = pump._cb_queue
    first_thread = pump._cb_thread
    assert first_thread is not None

    pump.start()
    second_queue = pump._cb_queue
    second_thread = pump._cb_thread
    assert second_queue is not first_queue
    assert second_thread is not None

    ran: list[str] = []
    done = threading.Event()
    pump._dispatch_cb(lambda v: (ran.append(v), done.set()), "gen2")
    assert done.wait(timeout=2.0)
    assert ran == ["gen2"]

    first_queue.put_nowait(None)
    second_queue.put_nowait(None)
    first_thread.join(timeout=2.0)
    second_thread.join(timeout=2.0)


def test_callback_pump_route_update_tolerates_null_params_and_update() -> None:
    from diploid_agent.acp_client.callbacks import AcpCallbackPump

    state = AcpClientState()
    pump = AcpCallbackPump(state)
    pump._route_update({"method": "session/update", "params": None})
    pump._route_update({"method": "session/update", "params": {"sessionId": "s-1", "update": None}})
    assert state._session_replay.get("s-1") == [{}]
