"""Tests for the agent-initiated restart gate in RuntimeRestart.

Agent doors (the ACP control socket, the ``harness_restart`` MCP tool)
converge on ``RuntimeRestart._on_service_restart``; the authorship
``restart_enabled`` toggle, a required reason, and
``harness.restart_allowed_units`` are enforced there. Operator doors
(``graceful_service_restart``) bypass the gate entirely.
"""

from __future__ import annotations

import subprocess
import threading
import time
from pathlib import Path

import diploid_agent.runtime.restart as restart_mod
from diploid_agent.config import (
    Config,
    DiploidConfig,
    HarnessConfig,
    MeshConfig,
    PersonaConfig,
    PluginConfig,
    Secrets,
)
from diploid_agent.models import WakeEvent
from diploid_agent.runtime.continuation_journal import ContinuationJournal
from diploid_agent.runtime.restart import RESTART_CONTINUE_REASON, RuntimeRestart
from diploid_agent.runtime.state import RuntimeState
from diploid_agent.runtime.wake_queue import WakeQueue


class _Incidents:
    def __init__(self) -> None:
        self.records: list[dict] = []

    def record(self, **kwargs) -> None:
        self.records.append(kwargs)


def _make_config(
    tmp_path: Path,
    *,
    restart_enabled: bool = True,
    restart_allowed_units: list[str] | None = None,
    fallback_chat_id: str = "chat-1",
) -> Config:
    persona_root = tmp_path / "persona"
    persona_root.mkdir(parents=True, exist_ok=True)
    for name in ("SOUL.md", "AGENTS.md", "MEMORY.md"):
        (persona_root / name).write_text(f"# {name}\n")
    harness = HarnessConfig(
        sessions_root=tmp_path / "sessions",
        session_store_path=tmp_path / "sessions.jsonl",
        plugins=[
            PluginConfig(
                name="authorship",
                enabled=True,
                module="diploid_agent.plugins.authorship",
                config={"restart_enabled": restart_enabled},
            )
        ],
        mesh=MeshConfig(fallback_chat_id=fallback_chat_id),
    )
    if restart_allowed_units is not None:
        harness.restart_allowed_units = restart_allowed_units
    return Config(
        diploid=DiploidConfig(bin="/bin/echo", model="swe-1-7"),
        persona=PersonaConfig(name="test-pilot", profile_root=persona_root),
        harness=harness,
        secrets=Secrets(WINDSURF_API_KEY="test-key"),
    )


def _make_restart(
    config: Config,
    incidents: _Incidents,
    notices: list[tuple[str, str]],
    wake_queue: WakeQueue | None = None,
    continuation_journal: ContinuationJournal | None = None,
) -> RuntimeRestart:
    restart = RuntimeRestart(
        config=config,
        state=RuntimeState(),
        lock=threading.RLock(),
        wake_queue=wake_queue,
        continuation_journal=continuation_journal,
        incidents=incidents,
        plugins=None,  # type: ignore[arg-type]  # drain store is empty; never called
        chat_store=None,  # type: ignore[arg-type]
        active_turns={},
        session_ops=set(),
        store={},
        instance_id="test",
        instance_started_at=time.time(),
        suppress_auto_continue_fn=lambda *a, **k: None,
        unit_exists_fn=lambda s: s.endswith(".service"),
        memory_manager=None,  # type: ignore[arg-type]
        notify_fn=lambda chat_id, text: notices.append((chat_id, text)),
    )
    # The real implementation shells out to the platform service manager;
    # keep tests hermetic.
    restart._schedule_service_restart = lambda *a, **k: None  # type: ignore[method-assign]
    restart._arm_restart_watchdog = lambda *a, **k: None  # type: ignore[method-assign]
    return restart


def test_toggle_disabled_rejects(tmp_path: Path) -> None:
    incidents = _Incidents()
    notices: list[tuple[str, str]] = []
    restart = _make_restart(_make_config(tmp_path, restart_enabled=False), incidents, notices)
    status = restart._on_service_restart("test-pilot.service", "maintenance")
    assert status.startswith("rejected")
    assert "restart_enabled" in status
    assert incidents.records[-1]["phase"] == "agent_restart_gate"
    assert not notices
    assert not restart._state.restart_draining.is_set()


def test_missing_reason_rejects(tmp_path: Path) -> None:
    incidents = _Incidents()
    restart = _make_restart(_make_config(tmp_path), incidents, [])
    status = restart._on_service_restart("test-pilot.service", "   ")
    assert status.startswith("rejected")
    assert "reason" in status
    assert incidents.records[-1]["action"] == "rejected"


def test_unit_outside_allowlist_rejects(tmp_path: Path) -> None:
    incidents = _Incidents()
    restart = _make_restart(_make_config(tmp_path), incidents, [])
    status = restart._on_service_restart("cups.service", "try something")
    assert status.startswith("rejected")
    assert "restart_allowed_units" in status


def test_own_unit_allowed_by_default(tmp_path: Path) -> None:
    incidents = _Incidents()
    notices: list[tuple[str, str]] = []
    restart = _make_restart(_make_config(tmp_path), incidents, notices)
    status = restart._on_service_restart(
        "test-pilot.service",
        "reload config",
        chat_id="chat-1",
        continuation={"no_continuation": True},
    )
    assert status == "scheduled"
    assert restart._state.restart_draining.is_set()
    # Operator notice went to the fallback chat with service + reason.
    assert notices and notices[0][0] == "chat-1"
    assert "test-pilot.service" in notices[0][1]
    assert "reload config" in notices[0][1]


def test_explicit_allowlist_permits_peer_unit(tmp_path: Path) -> None:
    restart = _make_restart(
        _make_config(
            tmp_path,
            restart_allowed_units=["test-pilot.service", "peer.service"],
        ),
        _Incidents(),
        [],
    )
    assert (
        restart._on_service_restart(
            "peer.service",
            "operator requested",
            chat_id="chat-1",
            continuation={"no_continuation": True},
        )
        == "scheduled"
    )


def test_cooldown_leaves_existing_continuation_wake_untouched(tmp_path: Path) -> None:
    restart = _make_restart(
        _make_config(tmp_path),
        _Incidents(),
        [],
        wake_queue=WakeQueue(tmp_path / "wake.jsonl"),
        continuation_journal=ContinuationJournal(tmp_path / "continuation.jsonl"),
    )
    continuation = {"intent": {"probes": ["service_active"]}}
    assert (
        restart._on_service_restart(
            "test-pilot.service",
            "first",
            chat_id="chat-1",
            continuation=continuation,
        )
        == "scheduled"
    )
    first_rows = [
        row
        for row in restart._wake_queue.pending()
        if row.reason == restart_mod.RESTART_CONTINUE_REASON
    ]
    assert len(first_rows) == 1

    assert (
        restart._on_service_restart(
            "test-pilot.service",
            "again",
            chat_id="chat-1",
            continuation=continuation,
        )
        == "cooldown"
    )
    second_rows = [
        row
        for row in restart._wake_queue.pending()
        if row.reason == restart_mod.RESTART_CONTINUE_REASON
    ]
    assert [row.id for row in second_rows] == [row.id for row in first_rows]
    assert second_rows[0].payload == first_rows[0].payload


def test_rejected_restart_leaves_no_live_continuation_wake(tmp_path: Path) -> None:
    restart = _make_restart(
        _make_config(tmp_path, restart_enabled=False),
        _Incidents(),
        [],
        wake_queue=WakeQueue(tmp_path / "wake.jsonl"),
        continuation_journal=ContinuationJournal(tmp_path / "continuation.jsonl"),
    )
    status = restart._on_service_restart(
        "test-pilot.service",
        "maintenance",
        chat_id="chat-1",
        continuation={"intent": {"probes": ["service_active"]}},
    )
    assert status.startswith("rejected")
    assert not [
        row
        for row in restart._wake_queue.pending()
        if row.reason == restart_mod.RESTART_CONTINUE_REASON
    ]


def test_missing_unit_rejected_after_gate(tmp_path: Path) -> None:
    restart = _make_restart(_make_config(tmp_path), _Incidents(), [])
    restart._unit_exists = lambda s: False  # type: ignore[method-assign]
    status = restart._on_service_restart("test-pilot.service", "maintenance")
    assert status == "rejected: no such unit"


def test_rejected_request_does_not_burn_cooldown(tmp_path: Path) -> None:
    """A 'no such unit' rejection must not consume the restart window."""
    restart = _make_restart(_make_config(tmp_path), _Incidents(), [])
    restart._unit_exists = lambda s: s != "test-pilot.service"  # type: ignore[method-assign]
    assert restart._on_service_restart("test-pilot.service", "typo") == "rejected: no such unit"
    restart._unit_exists = lambda s: True  # type: ignore[method-assign]
    assert (
        restart._on_service_restart(
            "test-pilot.service",
            "for real",
            chat_id="chat-1",
            continuation={"no_continuation": True},
        )
        == "scheduled"
    )


def _unstub(restart: RuntimeRestart) -> RuntimeRestart:
    """Rebind the real scheduler/watchdog the fixture stubs out."""
    restart._schedule_service_restart = (  # type: ignore[method-assign]
        RuntimeRestart._schedule_service_restart.__get__(restart)
    )
    restart._arm_restart_watchdog = (  # type: ignore[method-assign]
        RuntimeRestart._arm_restart_watchdog.__get__(restart)
    )
    return restart


def _wait_for(predicate, timeout: float = 5.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


def test_systemd_run_failure_clears_drain_and_notifies(tmp_path: Path, monkeypatch) -> None:
    """A failed systemd-run must reopen the gate and tell the requester."""
    incidents = _Incidents()
    notices: list[tuple[str, str]] = []
    restart = _unstub(_make_restart(_make_config(tmp_path), incidents, notices))
    restart._state.restart_draining.set()
    restart._state.last_service_restart_at = time.time()
    monkeypatch.setattr(restart_mod, "_service_backend", lambda: restart_mod._SystemdBackend())

    class _Proc:
        returncode = 1
        stderr = "Failed to start transient timer unit: Unit not found."
        stdout = ""

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _Proc())

    restart._schedule_service_restart(
        "test-pilot.service", delay=0.1, chat_id="chat-9", reason="test"
    )
    assert _wait_for(lambda: not restart._state.restart_draining.is_set())
    assert restart._state.last_service_restart_at == 0.0
    assert notices and notices[0][0] == "chat-9"  # requester chat, not fallback
    assert "test-pilot.service" in notices[0][1]
    assert "did not fire" in notices[0][1]
    assert incidents.records[0]["phase"] == "graceful_restart"
    assert incidents.records[0]["action"] == "drain_cleared"
    assert incidents.records[0]["chat_id"] == "chat-9"


def test_pending_restart_none_without_drain(tmp_path: Path) -> None:
    restart = _make_restart(_make_config(tmp_path), _Incidents(), [])
    assert restart.pending_restart() is None


def test_pending_restart_reports_metadata(tmp_path: Path) -> None:
    """Scheduling a drain records service/reason/chat for /health."""
    restart = _make_restart(_make_config(tmp_path), _Incidents(), [])
    scheduled, refusal = restart.schedule_draining_restart(
        "test-pilot.service", chat_id="chat-7", reason="maintenance", door="operator"
    )
    assert scheduled is True
    assert refusal is None
    info = restart.pending_restart()
    assert info is not None
    assert info["service"] == "test-pilot.service"
    assert info["reason"] == "maintenance"
    assert info["chat_id"] == "chat-7"
    assert info["draining_since"] > 0
    assert info["active_turns"] == 0
    assert info["session_ops_pending"] is False


def test_pending_restart_cleared_on_failure(tmp_path: Path) -> None:
    """_restart_failed clears both the drain flag and the metadata."""
    restart = _make_restart(_make_config(tmp_path), _Incidents(), [])
    restart._state.restart_draining.set()
    restart._state.pending_restart = {"service": "test-pilot.service"}
    restart._restart_failed("test-pilot.service", "chat-1", "boom")
    assert restart.pending_restart() is None
    assert restart._state.pending_restart is None


def test_pending_restart_bare_drain_is_legible(tmp_path: Path) -> None:
    """A drain without restart metadata (e.g. shutdown) still reports."""
    restart = _make_restart(_make_config(tmp_path), _Incidents(), [])
    restart._state.restart_draining.set()
    info = restart.pending_restart()
    assert info is not None
    assert info["draining"] is True
    assert "service" not in info


def test_systemd_run_success_keeps_drain(tmp_path: Path, monkeypatch) -> None:
    """A clean systemd-run leaves the drain armed for the real restart."""
    incidents = _Incidents()
    notices: list[tuple[str, str]] = []
    restart = _unstub(_make_restart(_make_config(tmp_path), incidents, notices))
    restart._state.restart_draining.set()
    restart._state.last_service_restart_at = time.time()
    monkeypatch.setattr(restart_mod, "_service_backend", lambda: restart_mod._SystemdBackend())

    class _Proc:
        returncode = 0
        stderr = ""
        stdout = "Running timer as unit: run-abc.timer"

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _Proc())

    restart._schedule_service_restart(
        "test-pilot.service", delay=0.1, chat_id="chat-9", reason="test"
    )
    time.sleep(0.3)
    assert restart._state.restart_draining.is_set()
    assert restart._state.last_service_restart_at > 0.0
    assert not notices
    assert not incidents.records


def test_watchdog_reaper_notifies_requester(tmp_path: Path) -> None:
    """When the timer never fires, the reaper reopens the gate and says so."""
    incidents = _Incidents()
    notices: list[tuple[str, str]] = []
    restart = _unstub(_make_restart(_make_config(tmp_path), incidents, notices))
    restart._state.started = True
    restart._state.restart_draining.set()
    restart._state.last_service_restart_at = time.time()

    restart._arm_restart_watchdog("test-pilot.service", due_in=0.05, chat_id="chat-9", margin=0.05)
    assert _wait_for(lambda: not restart._state.restart_draining.is_set())
    assert restart._state.last_service_restart_at == 0.0
    assert notices and notices[0][0] == "chat-9"
    assert "did not fire" in notices[0][1]
    assert incidents.records[0]["phase"] == "graceful_restart"
    assert incidents.records[0]["action"] == "drain_cleared"


# --- Platform service backends -----------------------------------------------


def test_service_backend_selected_by_platform(monkeypatch) -> None:
    monkeypatch.setattr(restart_mod.sys, "platform", "darwin")
    assert isinstance(restart_mod._service_backend(), restart_mod._LaunchdBackend)
    monkeypatch.setattr(restart_mod.sys, "platform", "win32")
    assert isinstance(restart_mod._service_backend(), restart_mod._WindowsBackend)
    monkeypatch.setattr(restart_mod.sys, "platform", "linux")
    assert isinstance(restart_mod._service_backend(), restart_mod._SystemdBackend)


def test_systemd_resolve_is_passthrough() -> None:
    backend = restart_mod._SystemdBackend()
    assert backend.resolve("agent.service", {}) == "agent.service"
    assert backend.resolve("agent.service", {"agent.service": "x.service"}) == "x.service"


def test_launchd_resolve_convention_and_map() -> None:
    backend = restart_mod._LaunchdBackend()
    assert backend.resolve("agent.service", {}) == "local.devin.agent.agent"
    assert backend.resolve("agent", {}) == "local.devin.agent.agent"
    assert backend.resolve("agent.service", {"agent.service": "com.example.a"}) == "com.example.a"


def test_windows_resolve_strips_service_suffix() -> None:
    backend = restart_mod._WindowsBackend()
    assert backend.resolve("agent.service", {}) == "agent"
    assert backend.resolve("agent", {}) == "agent"
    assert backend.resolve("agent.service", {"agent.service": "AgentSvc"}) == "AgentSvc"


def test_launchd_schedule_defers_kickstart(monkeypatch) -> None:
    captured: dict[str, list[str]] = {}

    class _Proc:
        returncode = 0
        stdout = ""
        stderr = ""

    def fake_run(argv, **kwargs):
        captured["argv"] = argv
        return _Proc()

    monkeypatch.setattr(subprocess, "run", fake_run)
    restart_mod._LaunchdBackend().schedule("local.devin.agent.test-pilot", 5.0)
    argv = captured["argv"]
    assert argv[:2] == ["/bin/sh", "-c"]
    assert "sleep 5.0" in argv[2]
    assert "launchctl kickstart -k" in argv[2]
    assert "local.devin.agent.test-pilot" in argv[2]
    assert argv[2].rstrip().endswith("&")


def test_windows_schedule_spawns_detached_restart(monkeypatch) -> None:
    captured: dict[str, list[str]] = {}

    class _Proc:
        returncode = 0
        stdout = ""
        stderr = ""

    def fake_run(argv, **kwargs):
        captured["argv"] = argv
        return _Proc()

    monkeypatch.setattr(subprocess, "run", fake_run)
    restart_mod._WindowsBackend().schedule("test-pilot", 5.0)
    argv = captured["argv"]
    assert argv[:3] == ["cmd", "/c", "start"]
    inner = argv[-1]
    assert "Start-Sleep" in inner
    assert "Restart-Service" in inner
    assert "test-pilot" in inner


class _FakeProc:
    def __init__(self, returncode: int, stdout: str = "", stderr: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def test_launchd_exists_checks(monkeypatch) -> None:
    backend = restart_mod._LaunchdBackend()
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _FakeProc(0))
    assert backend.exists("local.devin.agent.test-pilot") is True
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: _FakeProc(113, stderr='Could not find service "x" in domain'),
    )
    assert backend.exists("nope") is False
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError("launchctl"))
    )
    assert backend.exists("anything") is True  # cannot check -> allow


def test_windows_exists_checks(monkeypatch) -> None:
    backend = restart_mod._WindowsBackend()
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _FakeProc(0))
    assert backend.exists("test-pilot") is True
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: _FakeProc(1, stderr="[SC] EnumQueryServicesStatus:OpenService FAILED 1060"),
    )
    assert backend.exists("nope") is False
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError("sc.exe"))
    )
    assert backend.exists("anything") is True


def test_resolve_unit_target_honours_map(tmp_path: Path, monkeypatch) -> None:
    cfg = _make_config(tmp_path)
    cfg.harness.restart_unit_map = {"test-pilot.service": "gui/999/custom.label"}
    restart = _make_restart(cfg, _Incidents(), [])
    monkeypatch.setattr(restart_mod, "_service_backend", lambda: restart_mod._LaunchdBackend())
    assert restart._resolve_unit_target("test-pilot.service") == "gui/999/custom.label"


def test_service_unit_exists_probes_platform_target(tmp_path: Path, monkeypatch) -> None:
    """The exists check must probe the resolved target, not the logical name."""
    seen: list[list[str]] = []
    restart = _make_restart(_make_config(tmp_path), _Incidents(), [])
    monkeypatch.setattr(restart_mod, "_service_backend", lambda: restart_mod._LaunchdBackend())

    def fake_run(argv, **kwargs):
        seen.append(argv)
        return _FakeProc(0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert restart._service_unit_exists("test-pilot.service") is True
    assert seen and seen[0][:2] == ["launchctl", "print"]
    assert "local.devin.agent.test-pilot" in seen[0][2]


# --- Windows Scheduled Tasks backend (task: targets) -------------------------


def test_backend_for_routes_task_targets_on_windows(monkeypatch) -> None:
    monkeypatch.setattr(restart_mod.sys, "platform", "win32")
    assert isinstance(
        restart_mod._backend_for("task:Diploid-Iris"),
        restart_mod._WindowsTasksBackend,
    )
    assert isinstance(restart_mod._backend_for("iris"), restart_mod._WindowsBackend)
    monkeypatch.setattr(restart_mod.sys, "platform", "linux")
    assert isinstance(restart_mod._backend_for("task:x"), restart_mod._SystemdBackend)


def test_windows_tasks_parse_target() -> None:
    backend = restart_mod._WindowsTasksBackend()
    assert backend._parse("task:Diploid-Iris") == ("Diploid-Iris", None)
    assert backend._parse("task:Diploid-Iris|match=foo\\.bar") == (
        "Diploid-Iris",
        "foo\\.bar",
    )
    assert backend._parse("Diploid-Iris") == ("Diploid-Iris", None)


def test_windows_tasks_exists(monkeypatch) -> None:
    backend = restart_mod._WindowsTasksBackend()
    seen: list[list[str]] = []

    def fake_run(argv, **kwargs):
        seen.append(argv)
        return _FakeProc(0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert backend.exists("task:Diploid-Iris") is True
    assert seen[0][:3] == ["schtasks", "/query", "/tn"]
    assert "Diploid-Iris" in seen[0]
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: _FakeProc(1, stderr="ERROR: no such task")
    )
    assert backend.exists("task:Nope") is False
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError("schtasks")),
    )
    assert backend.exists("task:anything") is True  # cannot check -> allow


def test_windows_tasks_active_reads_task_status(monkeypatch) -> None:
    backend = restart_mod._WindowsTasksBackend()
    csv_running = '"TaskName","Next Run Time","Status"\r\n"\\Diploid-Iris","N/A","Running"\r\n'
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _FakeProc(0, stdout=csv_running))
    active, evidence = backend.active("task:Diploid-Iris")
    assert active is True
    assert evidence["task"] == "Diploid-Iris"
    assert evidence["status"] == "Running"

    csv_ready = csv_running.replace('"Running"', '"Ready"')
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _FakeProc(0, stdout=csv_ready))
    active, _ = backend.active("task:Diploid-Iris")
    assert active is False


def test_windows_tasks_active_requires_match_process(monkeypatch) -> None:
    """A waiting wrapper keeps the task 'Running' — match= probes the real process."""
    backend = restart_mod._WindowsTasksBackend()
    csv_running = '"Status"\r\n"Running"\r\n'
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _FakeProc(0, stdout=csv_running))
    monkeypatch.setattr(
        restart_mod,
        "_matching_process_pids",
        lambda pattern: [4321] if "http" in pattern else [],
    )
    active, evidence = backend.active("task:Diploid-Iris|match=transport\\.http")
    assert active is True
    assert evidence["match_pids"] == [4321]
    active, _ = backend.active("task:Diploid-Iris|match=nothing\\.here")
    assert active is False


def test_windows_tasks_schedule_kills_tree_then_runs(monkeypatch) -> None:
    captured: dict[str, list[str]] = {}

    def fake_run(argv, **kwargs):
        captured["argv"] = argv
        return _FakeProc(0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    restart_mod._WindowsTasksBackend().schedule("task:Diploid-Iris", 5.0)
    argv = captured["argv"]
    assert argv[:3] == ["cmd", "/c", "start"]
    inner = argv[-1]
    assert "Start-Sleep -Seconds 5" in inner
    assert "EnginePID" in inner
    assert "/T /F" in inner
    assert "schtasks.exe /run /tn 'Diploid-Iris'" in inner


def test_service_unit_exists_routes_task_target(tmp_path: Path, monkeypatch) -> None:
    """task: map values must reach the schtasks backend, not sc.exe."""
    cfg = _make_config(tmp_path)
    cfg.harness.restart_unit_map = {"test-pilot.service": "task:Diploid-Iris"}
    restart = _make_restart(cfg, _Incidents(), [])
    seen: list[list[str]] = []
    monkeypatch.setattr(restart_mod.sys, "platform", "win32")

    def fake_run(argv, **kwargs):
        seen.append(argv)
        return _FakeProc(0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert restart._service_unit_exists("test-pilot.service") is True
    assert seen and seen[0][0] == "schtasks"


def test_launchd_scheduler_failure_clears_drain_and_notifies(tmp_path: Path, monkeypatch) -> None:
    """The launchd backend must drive the same failure path as systemd."""
    incidents = _Incidents()
    notices: list[tuple[str, str]] = []
    restart = _unstub(_make_restart(_make_config(tmp_path), incidents, notices))
    restart._state.restart_draining.set()
    restart._state.last_service_restart_at = time.time()
    monkeypatch.setattr(restart_mod, "_service_backend", lambda: restart_mod._LaunchdBackend())
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _FakeProc(1, stderr="kickstart failed"))

    restart._schedule_service_restart(
        "test-pilot.service", delay=0.1, chat_id="chat-9", reason="test"
    )
    assert _wait_for(lambda: not restart._state.restart_draining.is_set())
    assert notices and notices[0][0] == "chat-9"
    assert "did not fire" in notices[0][1]


def test_foreign_unit_restart_releases_drain(tmp_path: Path, monkeypatch) -> None:
    """A peer-unit restart must release our drain and never arm our watchdog.

    Our process survives a cross-service restart, so a held drain plus the
    'timer never fired' reaper would report a false failure ~65s after a
    successful bounce.
    """
    restart = _unstub(_make_restart(_make_config(tmp_path), _Incidents(), []))
    watchdog_calls: list[tuple] = []
    restart._arm_restart_watchdog = lambda *a, **k: watchdog_calls.append(a)  # type: ignore[method-assign]
    monkeypatch.setattr(restart_mod, "_service_backend", lambda: restart_mod._SystemdBackend())
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _FakeProc(0))

    scheduled, _refusal = restart.schedule_draining_restart(
        "peer.service", chat_id="chat-1", reason="operator requested", door="operator"
    )
    assert scheduled is True
    assert _wait_for(lambda: not restart._state.restart_draining.is_set())
    assert restart._state.pending_restart is None
    assert not watchdog_calls


def test_self_unit_restart_keeps_drain_and_arms_watchdog(tmp_path: Path, monkeypatch) -> None:
    """A self-restart keeps the drain armed for the real bounce + reaper."""
    restart = _unstub(_make_restart(_make_config(tmp_path), _Incidents(), []))
    watchdog_calls: list[tuple] = []
    restart._arm_restart_watchdog = lambda *a, **k: watchdog_calls.append(a)  # type: ignore[method-assign]
    monkeypatch.setattr(restart_mod, "_service_backend", lambda: restart_mod._SystemdBackend())
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _FakeProc(0))

    scheduled, _refusal = restart.schedule_draining_restart(
        "test-pilot.service", chat_id="chat-1", reason="maintenance", door="operator"
    )
    assert scheduled is True
    assert _wait_for(lambda: bool(watchdog_calls))
    assert restart._state.restart_draining.is_set()
    assert restart._state.pending_restart is not None


# --- Restart-continuation convergence write (slice 3a) ------------------------


def _continuation_restart(
    tmp_path: Path,
) -> tuple[RuntimeRestart, WakeQueue, ContinuationJournal, _Incidents]:
    queue = WakeQueue(tmp_path / "wake.jsonl")
    journal = ContinuationJournal(tmp_path / "continuation.jsonl")
    incidents = _Incidents()
    restart = _make_restart(
        _make_config(tmp_path),
        incidents,
        [],
        wake_queue=queue,
        continuation_journal=journal,
    )
    return restart, queue, journal, incidents


def _continuation_rows(queue: WakeQueue):
    return [e for e in queue.pending() if e.reason == RESTART_CONTINUE_REASON]


def test_continuation_intent_written_dormant_before_drain(tmp_path: Path) -> None:
    restart, queue, _journal, _incidents = _continuation_restart(tmp_path)
    before = time.time()
    scheduled, refusal = restart.schedule_draining_restart(
        "test-pilot.service",
        chat_id="chat-1",
        reason="maintenance",
        door="operator",
        continuation={"intent": {"probes": ["health_endpoint"]}},
    )
    assert scheduled is True
    assert refusal is None
    assert restart._state.restart_draining.is_set()

    rows = _continuation_rows(queue)
    assert len(rows) == 1
    row = rows[0]
    assert row.ready is False
    assert row.chat_id == "chat-1"
    assert row.id.startswith("restart_continue-")
    payload = row.payload
    assert row.id == f"restart_continue-{payload['restart_nonce']}"
    assert payload["service"] == "test-pilot.service"
    assert payload["witness"] == "operator-witness"
    assert payload["intent"] == {
        "probes": ["health_endpoint"],
        "report": "restart-health-v1",
    }
    assert before + 7000 < payload["expiry"] <= time.time() + 7200
    assert payload["created_by"]["door"] == "operator"
    assert payload["created_by"]["service"] == "test-pilot.service"
    assert payload["created_by"]["convergence"] == "schedule_draining_restart"
    assert restart._state.pending_restart["continuation_wake_id"] == row.id


def test_unknown_probe_refuses_before_drain(tmp_path: Path) -> None:
    restart, queue, _journal, incidents = _continuation_restart(tmp_path)
    scheduled, refusal = restart.schedule_draining_restart(
        "test-pilot.service",
        chat_id="chat-1",
        reason="maintenance",
        door="agent",
        continuation={"intent": {"probes": ["shell_out"]}},
    )
    assert scheduled is False
    assert refusal is not None and "unknown continuation probe" in refusal
    assert not restart._state.restart_draining.is_set()
    assert restart._state.pending_restart is None
    assert _continuation_rows(queue) == []
    assert incidents.records[-1]["phase"] == "restart_continuation"


def test_agent_door_continuation_reaches_convergence_write(tmp_path: Path) -> None:
    restart, queue, _journal, _incidents = _continuation_restart(tmp_path)
    status = restart._on_service_restart(
        "test-pilot.service",
        "maintenance",
        chat_id="chat-1",
        continuation={"intent": {"probes": ["service_active"]}},
    )
    assert status == "scheduled"
    rows = _continuation_rows(queue)
    assert len(rows) == 1
    assert rows[0].chat_id == "chat-1"
    assert rows[0].payload["intent"]["probes"] == ["service_active"]
    assert rows[0].payload["witness"] == "agent-intent"


def test_agent_door_restart_without_intent_refuses_without_policy_default(tmp_path: Path) -> None:
    restart, queue, _journal, incidents = _continuation_restart(tmp_path)
    status = restart._on_service_restart(
        "test-pilot.service",
        "maintenance",
        chat_id="chat-1",
        continuation={},
    )
    assert status.startswith("rejected: structured continuation intent")
    assert not restart._state.restart_draining.is_set()
    assert _continuation_rows(queue) == []
    assert incidents.records[-1]["phase"] == "restart_continuation"


def test_agent_door_forged_operator_witness_refused_before_drain(tmp_path: Path) -> None:
    restart, queue, _journal, incidents = _continuation_restart(tmp_path)
    status = restart._on_service_restart(
        "test-pilot.service",
        "maintenance",
        chat_id="chat-1",
        continuation={
            "witness": "operator-witness",
            "intent": {"probes": ["service_active"]},
        },
    )
    assert status.startswith("rejected: caller-supplied continuation provenance")
    assert not restart._state.restart_draining.is_set()
    assert _continuation_rows(queue) == []
    assert incidents.records[-1]["action"] == "forgery_refused"


def test_continuation_write_failure_refuses_before_drain(tmp_path: Path, monkeypatch) -> None:
    restart, queue, _journal, _incidents = _continuation_restart(tmp_path)

    def boom(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(queue, "supersede_create_if_absent", boom)
    scheduled, refusal = restart.schedule_draining_restart(
        "test-pilot.service",
        chat_id="chat-1",
        reason="maintenance",
        door="operator",
        continuation={"intent": {"probes": ["health_endpoint"]}},
    )
    assert scheduled is False
    assert refusal is not None and "continuation wake write failed" in refusal
    assert not restart._state.restart_draining.is_set()
    assert restart._state.pending_restart is None


def test_agent_witness_forgery_refused_with_evidence(tmp_path: Path) -> None:
    restart, queue, _journal, incidents = _continuation_restart(tmp_path)
    scheduled, refusal = restart.schedule_draining_restart(
        "test-pilot.service",
        chat_id="chat-1",
        reason="maintenance",
        door="agent",
        continuation={
            "intent": {"probes": ["health_endpoint"]},
            "witness": "operator-witness",
        },
    )
    assert scheduled is False
    assert refusal is not None and "provenance is forbidden" in refusal
    assert _continuation_rows(queue) == []
    assert incidents.records[-1]["action"] == "forgery_refused"
    assert not restart._state.restart_draining.is_set()


def test_agent_structured_intent_gets_agent_witness(tmp_path: Path) -> None:
    restart, queue, _journal, _incidents = _continuation_restart(tmp_path)
    accepted, refusal, _wake_id = restart._write_continuation_intent(
        "test-pilot.service",
        "chat-1",
        "maintenance",
        {"intent": {"probes": ["service_active"]}},
        "agent",
    )
    assert accepted is True
    assert refusal is None
    row = _continuation_rows(queue)[0]
    assert row.payload["witness"] == "agent-intent"
    assert row.payload["created_by"]["door"] == "agent"


def test_caller_expiry_is_refused_as_provenance(tmp_path: Path) -> None:
    restart, queue, _journal, incidents = _continuation_restart(tmp_path)
    accepted, refusal, wake_id = restart._write_continuation_intent(
        "test-pilot.service",
        "chat-1",
        "maintenance",
        {"intent": {"probes": ["health_endpoint"]}, "expiry": time.time() + 10},
        "agent",
    )
    assert accepted is False
    assert refusal is not None and "provenance is forbidden" in refusal
    assert wake_id is None
    assert _continuation_rows(queue) == []
    assert incidents.records[-1]["action"] == "schema_refused"


def test_explicit_no_continuation_writes_incident_not_wake(tmp_path: Path) -> None:
    restart, queue, _journal, incidents = _continuation_restart(tmp_path)
    scheduled, refusal = restart.schedule_draining_restart(
        "test-pilot.service",
        chat_id="chat-1",
        reason="operator knows",
        door="operator",
        continuation={"no_continuation": True},
    )
    assert scheduled is True
    assert refusal is None
    assert _continuation_rows(queue) == []
    assert incidents.records[-1]["phase"] == "restart_continuation"
    assert incidents.records[-1]["action"] == "no_continuation"
    assert "operator-witness" in incidents.records[-1]["error"]


def test_agent_missing_intent_refuses_without_policy_default(tmp_path: Path) -> None:
    restart, queue, _journal, incidents = _continuation_restart(tmp_path)
    accepted, refusal, wake_id = restart._write_continuation_intent(
        "test-pilot.service",
        "chat-1",
        "maintenance",
        {},
        "agent",
    )
    assert accepted is False
    assert refusal is not None and "structured continuation intent" in refusal
    assert wake_id is None
    assert _continuation_rows(queue) == []
    assert incidents.records[-1]["phase"] == "restart_continuation"


def test_agent_missing_intent_uses_operator_configured_policy_default(tmp_path: Path) -> None:
    queue = WakeQueue(tmp_path / "wake.jsonl")
    journal = ContinuationJournal(tmp_path / "continuation.jsonl")
    cfg = _make_config(tmp_path)
    cfg.harness.restart_continuation_default_probes = ["service_active"]
    restart = _make_restart(cfg, _Incidents(), [], wake_queue=queue, continuation_journal=journal)
    accepted, refusal, _wake_id = restart._write_continuation_intent(
        "test-pilot.service",
        "chat-1",
        "maintenance",
        {},
        "agent",
    )
    assert accepted is True
    assert refusal is None
    row = _continuation_rows(queue)[0]
    assert row.payload["witness"] == "policy-default"
    assert row.payload["intent"]["probes"] == ["service_active"]


def test_continuation_supersession_replaces_same_service_chat_and_journals_obsolete(
    tmp_path: Path,
) -> None:
    restart, queue, journal, _incidents = _continuation_restart(tmp_path)
    first_accepted, _first_refusal, first_id = restart._write_continuation_intent(
        "test-pilot.service",
        "chat-1",
        "first",
        {"intent": {"probes": ["health_endpoint"]}},
        "operator",
    )
    assert first_accepted is True
    second_accepted, _second_refusal, second_id = restart._write_continuation_intent(
        "test-pilot.service",
        "chat-1",
        "second",
        {"intent": {"probes": ["service_active"]}},
        "operator",
    )
    assert second_accepted is True
    rows = _continuation_rows(queue)
    assert [row.id for row in rows] == [second_id]
    obsolete = journal.terminal_outcome(first_id)
    assert obsolete is not None
    assert obsolete["outcome"] == "obsolete"
    assert obsolete["evidence"]["superseded_by"] == second_id


def test_continuation_supersession_is_scoped_to_chat(tmp_path: Path) -> None:
    restart, queue, _journal, _incidents = _continuation_restart(tmp_path)
    restart._write_continuation_intent(
        "test-pilot.service",
        "chat-1",
        "first",
        {"intent": {"probes": ["health_endpoint"]}},
        "operator",
    )
    restart._write_continuation_intent(
        "test-pilot.service",
        "chat-2",
        "other chat",
        {"intent": {"probes": ["health_endpoint"]}},
        "operator",
    )
    assert len(_continuation_rows(queue)) == 2


def test_restart_failure_cancels_dormant_continuation_with_journal_evidence(tmp_path: Path) -> None:
    restart, queue, journal, _incidents = _continuation_restart(tmp_path)
    scheduled, refusal = restart.schedule_draining_restart(
        "test-pilot.service",
        chat_id="chat-1",
        reason="maintenance",
        door="operator",
        continuation={"intent": {"probes": ["health_endpoint"]}},
    )
    assert scheduled is True
    assert refusal is None
    row = _continuation_rows(queue)[0]

    restart._restart_failed("test-pilot.service", "chat-1", "scheduler exploded")

    assert queue.get(row.id) is None
    outcome = journal.terminal_outcome(row.id)
    assert outcome is not None
    assert outcome["outcome"] == "cancelled"
    assert outcome["restart_nonce"] == row.payload["restart_nonce"]
    assert outcome["evidence"]["cause"] == "scheduler exploded"
    assert outcome["evidence"]["witness"] == "operator-witness"


def test_drain_thread_start_failure_cancels_continuation(tmp_path: Path, monkeypatch) -> None:
    restart, queue, journal, _incidents = _continuation_restart(tmp_path)

    class BoomThread:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def start(self) -> None:
            raise RuntimeError("no threads left")

    monkeypatch.setattr(restart_mod.threading, "Thread", BoomThread)
    scheduled, refusal = restart.schedule_draining_restart(
        "test-pilot.service",
        chat_id="chat-1",
        reason="maintenance",
        door="operator",
        continuation={"intent": {"probes": ["health_endpoint"]}},
    )

    assert scheduled is False
    assert refusal == "restart drain failed to start"
    assert not restart._state.restart_draining.is_set()
    assert restart._state.pending_restart is None
    assert _continuation_rows(queue) == []
    outcomes = journal.rows()
    assert len(outcomes) == 1
    assert outcomes[0]["outcome"] == "cancelled"
    assert "drain thread failed to start" in outcomes[0]["evidence"]["cause"]


def test_nested_agent_witness_forgery_is_still_forgery_evidence(tmp_path: Path) -> None:
    restart, queue, _journal, incidents = _continuation_restart(tmp_path)
    accepted, refusal, wake_id = restart._write_continuation_intent(
        "test-pilot.service",
        "chat-1",
        "maintenance",
        {
            "intent": {
                "probes": ["health_endpoint"],
                "witness": "operator-witness",
            }
        },
        "agent",
    )
    assert accepted is False
    assert refusal is not None and "provenance is forbidden" in refusal
    assert wake_id is None
    assert _continuation_rows(queue) == []
    assert incidents.records[-1]["action"] == "forgery_refused"


def test_no_continuation_evidence_failure_refuses_before_drain(tmp_path: Path) -> None:
    class FailingIncidents:
        def record(self, **kwargs) -> None:
            raise OSError("incident disk unavailable")

    restart = _make_restart(
        _make_config(tmp_path),
        FailingIncidents(),  # type: ignore[arg-type]
        [],
        wake_queue=WakeQueue(tmp_path / "wake.jsonl"),
        continuation_journal=ContinuationJournal(tmp_path / "continuation.jsonl"),
    )
    scheduled, refusal = restart.schedule_draining_restart(
        "test-pilot.service",
        chat_id="chat-1",
        reason="operator knows",
        door="operator",
        continuation={"no_continuation": True},
    )
    assert scheduled is False
    assert refusal == "no-continuation evidence write failed"
    assert not restart._state.restart_draining.is_set()


# --- Boot reconciliation (slice 4) -------------------------------------------


def _boot_row(
    row_id: str,
    *,
    chat_id: str = "chat-1",
    service: str = "test-pilot.service",
    created_at: float = 10.0,
    expiry: float = 1000.0,
) -> WakeEvent:
    return WakeEvent(
        id=row_id,
        chat_id=chat_id,
        reason=RESTART_CONTINUE_REASON,
        priority=1,
        scheduled_at=created_at,
        created_at=created_at,
        ready=False,
        payload={
            "service": service,
            "restart_nonce": row_id.removeprefix("restart_continue-"),
            "expiry": expiry,
            "witness": "agent-intent",
        },
    )


def test_boot_reconciliation_arms_unexpired_dormant_rows_idempotently(tmp_path: Path) -> None:
    restart, queue, journal, _incidents = _continuation_restart(tmp_path)
    queue.enqueue_if_absent(_boot_row("restart_continue-live"))

    counts = restart.reconcile_continuation_boot(now=100.0)
    assert counts == {"armed": 1, "expired": 0, "obsolete": 0}
    row = queue.get("restart_continue-live")
    assert row is not None and row.ready is True and row.scheduled_at == 100.0
    assert journal.terminal_outcome("restart_continue-live") is None

    assert restart.reconcile_continuation_boot(now=110.0) == {
        "armed": 0,
        "expired": 0,
        "obsolete": 0,
    }
    assert len(_continuation_rows(queue)) == 1


def test_boot_reconciliation_expires_row_with_journal_evidence_once(tmp_path: Path) -> None:
    restart, queue, journal, _incidents = _continuation_restart(tmp_path)
    queue.enqueue_if_absent(_boot_row("restart_continue-expired", expiry=99.0))

    counts = restart.reconcile_continuation_boot(now=100.0)
    assert counts == {"armed": 0, "expired": 1, "obsolete": 0}
    assert queue.get("restart_continue-expired") is None
    terminal = journal.terminal_outcome("restart_continue-expired")
    assert terminal is not None
    assert terminal["outcome"] == "expired"
    assert terminal["restart_nonce"] == "expired"
    assert terminal["evidence"]["expiry"] == 99.0

    assert restart.reconcile_continuation_boot(now=110.0) == {
        "armed": 0,
        "expired": 0,
        "obsolete": 0,
    }


def test_boot_reconciliation_newest_wins_and_journals_obsolete(tmp_path: Path) -> None:
    restart, queue, journal, _incidents = _continuation_restart(tmp_path)
    queue.enqueue_if_absent(_boot_row("restart_continue-old", created_at=10.0))
    queue.enqueue_if_absent(_boot_row("restart_continue-new", created_at=20.0))
    queue.enqueue_if_absent(
        _boot_row("restart_continue-other", service="peer.service", created_at=1.0)
    )

    counts = restart.reconcile_continuation_boot(now=100.0)
    assert counts == {"armed": 2, "expired": 0, "obsolete": 1}
    assert queue.get("restart_continue-old") is None
    winner = queue.get("restart_continue-new")
    other = queue.get("restart_continue-other")
    assert winner is not None and winner.ready is True
    assert other is not None and other.ready is True
    obsolete = journal.terminal_outcome("restart_continue-old")
    assert obsolete is not None
    assert obsolete["outcome"] == "obsolete"
    assert obsolete["evidence"]["superseded_by"] == "restart_continue-new"


def test_boot_reconciliation_expired_evidence_failure_leaves_row_dormant(
    tmp_path: Path, monkeypatch
) -> None:
    restart, queue, journal, incidents = _continuation_restart(tmp_path)
    queue.enqueue_if_absent(_boot_row("restart_continue-expired", expiry=99.0))

    def fail_append(*args, **kwargs):
        raise OSError("journal disk unavailable")

    monkeypatch.setattr(journal, "append_terminal", fail_append)
    counts = restart.reconcile_continuation_boot(now=100.0)
    assert counts == {"armed": 0, "expired": 0, "obsolete": 0}
    row = queue.get("restart_continue-expired")
    assert row is not None and row.ready is False
    assert incidents.records[-1]["action"] == "evidence_failed"
    assert incidents.records[-1]["phase"] == "restart_continuation"


def test_systemd_service_active_probe_parses_active_state(monkeypatch) -> None:
    class _Proc:
        returncode = 0
        stdout = "active\n"
        stderr = ""

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _Proc())
    active, evidence = restart_mod._SystemdBackend().active("test.service")
    assert active is True
    assert evidence["state"] == "active"
    assert evidence["backend"] == "systemd"


def test_launchd_service_active_probe_parses_running_state(monkeypatch) -> None:
    class _Proc:
        returncode = 0
        stdout = "gui/501/local.devin.agent.test = {\n\tstate = running\n\tpid = 123\n}"
        stderr = ""

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _Proc())
    active, evidence = restart_mod._LaunchdBackend().active("gui/501/local.devin.agent.test")
    assert active is True
    assert evidence["state"] == "running"
    assert evidence["pid"] == 123


def test_agent_absent_continuation_normalizes_and_refuses_without_default(tmp_path: Path) -> None:
    restart, queue, _journal, incidents = _continuation_restart(tmp_path)

    status = restart._on_service_restart(
        "test-pilot.service",
        "legacy restart",
        chat_id="chat-1",
        continuation=None,
    )

    assert status.startswith("rejected: structured continuation intent")
    assert _continuation_rows(queue) == []
    assert incidents.records[-1]["phase"] == "restart_continuation"


def test_operator_absent_continuation_records_legacy_absent_normalized(tmp_path: Path) -> None:
    restart, queue, _journal, incidents = _continuation_restart(tmp_path)

    scheduled, refusal = restart.schedule_draining_restart(
        "test-pilot.service",
        chat_id="chat-1",
        reason="legacy operator restart",
        door="operator",
        continuation=None,
    )

    assert scheduled is True
    assert refusal is None
    assert _continuation_rows(queue) == []
    legacy = [row for row in incidents.records if row.get("action") == "legacy_absent_normalized"]
    assert legacy
    assert "legacy absent continuation normalized" in legacy[-1]["error"]
    assert "operator-witness" in legacy[-1]["error"]


def test_peer_explicit_continuation_refuses_as_4b_out_of_scope(tmp_path: Path) -> None:
    restart, queue, _journal, incidents = _continuation_restart(tmp_path)

    accepted, refusal, wake_id = restart._write_continuation_intent(
        "peer.service",
        "chat-1",
        "peer restart",
        {"intent": {"probes": ["service_active"]}},
        "operator",
    )

    assert accepted is False
    assert refusal is not None and "outside 4a scope" in refusal
    assert wake_id is None
    assert _continuation_rows(queue) == []
    assert incidents.records[-1]["action"] == "4b_out_of_scope"


def test_legacy_peer_restart_without_continuation_may_proceed_with_evidence(tmp_path: Path) -> None:
    restart, queue, _journal, incidents = _continuation_restart(tmp_path)

    scheduled, refusal = restart.schedule_draining_restart(
        "peer.service",
        chat_id="chat-1",
        reason="legacy peer restart",
        door="operator",
        continuation=None,
    )

    assert scheduled is True
    assert refusal is None
    assert _continuation_rows(queue) == []
    assert any(row.get("action") == "legacy_absent_normalized" for row in incidents.records)


def test_superseded_linkage_backfills_missing_obsolete_journal_on_boot(tmp_path: Path) -> None:
    restart, queue, journal, _incidents = _continuation_restart(tmp_path)
    first_accepted, _first_refusal, first_id = restart._write_continuation_intent(
        "test-pilot.service",
        "chat-1",
        "first",
        {"intent": {"probes": ["health_endpoint"]}},
        "operator",
    )
    assert first_accepted is True
    second_accepted, _second_refusal, second_id = restart._write_continuation_intent(
        "test-pilot.service",
        "chat-1",
        "second",
        {"intent": {"probes": ["service_active"]}},
        "operator",
    )
    assert second_accepted is True
    assert second_id is not None

    # Simulate the crash seam: atomic supersession survived, the post-write
    # obsolete journal row did not.
    journal_path = journal._path
    journal_path.write_text("", encoding="utf-8")
    assert journal.terminal_outcome(first_id) is None
    replacement = queue.get(second_id)
    assert replacement is not None
    assert replacement.payload["superseded"][0]["wake_id"] == first_id

    restart.reconcile_continuation_boot(now=100.0)

    obsolete = journal.terminal_outcome(first_id)
    assert obsolete is not None
    assert obsolete["outcome"] == "obsolete"
    assert obsolete["evidence"]["superseded_by"] == second_id
    assert obsolete["evidence"]["recovered_from_replacement_row"] is True


# --- Wave 3B: injection safety, fail-closed launchd, watchdog gen, peer drain, cooldown ---


def test_unsafe_unit_names_rejected_by_backends_and_gate(tmp_path: Path) -> None:
    import pytest

    unsafe = [
        "foo; id",
        "foo$(whoami)",
        "foo'bar",
        "foo`id`",
        "foo bar",
        "foo|bar",
        "foo&bar",
        "../evil.service",
        "foo\nbar",
        "foo\rbar",
        "",
    ]
    for bad in unsafe:
        assert restart_mod._is_safe_unit_name(bad) is False, f"should reject {bad!r}"
        for backend in (
            restart_mod._SystemdBackend(),
            restart_mod._LaunchdBackend(),
            restart_mod._WindowsBackend(),
        ):
            assert backend.exists(bad) is False
            ok, evidence = backend.active(bad)
            assert ok is False and "error" in evidence
            with pytest.raises(ValueError, match="invalid service/unit name"):
                backend.schedule(bad, 5.0)

    restart = _make_restart(_make_config(tmp_path), _Incidents(), [])
    scheduled, refusal = restart.schedule_draining_restart(
        "test-pilot.service; id", chat_id="chat-1", reason="evil", door="operator"
    )
    assert scheduled is False
    assert refusal is not None and "invalid service name" in refusal
    assert not restart._state.restart_draining.is_set()


def test_launchd_exists_fails_closed_on_unexpected_nonzero(monkeypatch) -> None:
    backend = restart_mod._LaunchdBackend()
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: _FakeProc(1, stderr="Unrecognized target specifier"),
    )
    assert backend.exists("local.devin.agent.test-pilot") is False
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: _FakeProc(64, stderr="usage: launchctl print"),
    )
    assert backend.exists("local.devin.agent.test-pilot") is False
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _FakeProc(0))
    assert backend.exists("local.devin.agent.test-pilot") is True


def test_launchd_schedule_formats_delay_and_quotes_target(monkeypatch) -> None:
    captured: dict[str, list[str]] = {}

    def fake_run(argv, **kwargs):
        captured["argv"] = argv
        return _FakeProc(0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    restart_mod._LaunchdBackend().schedule("local.devin.agent.test-pilot", -3.0)
    assert "sleep 0.000;" in captured["argv"][2]
    assert "launchctl kickstart -k gui/" in captured["argv"][2]


def test_windows_schedule_sanitizes_delay_and_rejects_injection(monkeypatch) -> None:
    import pytest

    captured: dict[str, list[str]] = {}

    def fake_run(argv, **kwargs):
        captured["argv"] = argv
        return _FakeProc(0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    restart_mod._WindowsBackend().schedule("test-pilot", 0.2)
    assert "Start-Sleep -Seconds 1;" in captured["argv"][-1]
    with pytest.raises(ValueError, match="invalid service/unit name"):
        restart_mod._WindowsBackend().schedule("svc'; Remove-Item -Recurse / #", 5.0)


def test_stale_watchdog_does_not_abort_newer_restart(tmp_path: Path) -> None:
    incidents = _Incidents()
    notices: list[tuple[str, str]] = []
    restart, queue, journal, _inc = _continuation_restart(tmp_path)
    restart._incidents = incidents
    restart._notify_fn = lambda cid, text: notices.append((cid, text))
    restart._arm_restart_watchdog = RuntimeRestart._arm_restart_watchdog.__get__(restart)  # type: ignore[method-assign]
    restart._state.started = True

    # Restart #1 arms a fast watchdog tied to generation 1.
    scheduled1, _ = restart.schedule_draining_restart(
        "test-pilot.service",
        chat_id="chat-1",
        reason="first",
        door="operator",
        continuation={"intent": {"probes": ["health_endpoint"]}},
    )
    assert scheduled1 is True
    gen1 = restart._state.pending_restart["generation"]

    # Restart #2 supersedes restart #1 with generation 2.
    scheduled2, _ = restart.schedule_draining_restart(
        "test-pilot.service",
        chat_id="chat-1",
        reason="second",
        door="operator",
        continuation={"intent": {"probes": ["service_active"]}},
    )
    assert scheduled2 is True
    wake2 = restart._state.pending_restart["continuation_wake_id"]
    gen2 = restart._state.pending_restart["generation"]
    assert gen2 > gen1

    # Now fire stale watchdog from generation 1.
    restart._arm_restart_watchdog(
        "test-pilot.service", due_in=0.02, chat_id="chat-1", margin=0.02, generation=gen1
    )
    time.sleep(0.15)

    # Restart #2 must remain completely intact!
    assert restart._state.restart_draining.is_set()
    assert restart._state.pending_restart is not None
    assert restart._state.pending_restart["generation"] == gen2
    assert queue.get(wake2) is not None
    assert journal.terminal_outcome(wake2) is None
    assert not notices


def test_peer_restart_does_not_set_drain_or_flush_plugins(tmp_path: Path, monkeypatch) -> None:
    restart = _unstub(_make_restart(_make_config(tmp_path), _Incidents(), []))
    flush_calls: list[int] = []
    restart._flush_plugins_for_restart = lambda: flush_calls.append(1)  # type: ignore[method-assign]
    monkeypatch.setattr(restart_mod, "_service_backend", lambda: restart_mod._SystemdBackend())
    scheduled_evt = threading.Event()

    def fake_run(*a, **k):
        scheduled_evt.set()
        return _FakeProc(0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    scheduled, refusal = restart.schedule_draining_restart(
        "peer.service", chat_id="chat-1", reason="peer bounce", door="operator"
    )
    assert scheduled is True
    assert refusal is None
    assert not restart._state.restart_draining.is_set()
    assert restart._state.pending_restart is None
    assert scheduled_evt.wait(timeout=3.0)
    assert flush_calls == []


def test_cooldown_reservation_is_atomic_and_rolls_back_on_error(tmp_path: Path) -> None:
    restart = _make_restart(_make_config(tmp_path), _Incidents(), [])
    barrier = threading.Barrier(2)
    results: list[str] = []
    results_lock = threading.Lock()

    orig_schedule = restart.schedule_draining_restart

    def slow_schedule(*args, **kwargs):
        time.sleep(0.1)
        return orig_schedule(*args, **kwargs)

    restart.schedule_draining_restart = slow_schedule  # type: ignore[method-assign]

    def worker() -> None:
        barrier.wait()
        out = restart._on_service_restart(
            "test-pilot.service",
            "race test",
            chat_id="chat-1",
            continuation={"no_continuation": True},
        )
        with results_lock:
            results.append(out)

    t1 = threading.Thread(target=worker)
    t2 = threading.Thread(target=worker)
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert sorted(results) == ["cooldown", "scheduled"]

    # Exception during schedule rolls back cooldown reservation.
    restart._state.last_service_restart_at = 0.0

    def exploding_schedule(*args, **kwargs):
        raise RuntimeError("boom")

    restart.schedule_draining_restart = exploding_schedule  # type: ignore[method-assign]
    import pytest

    with pytest.raises(RuntimeError, match="boom"):
        restart._on_service_restart(
            "test-pilot.service",
            "boom",
            chat_id="chat-1",
            continuation={"no_continuation": True},
        )
    assert restart._state.last_service_restart_at == 0.0
