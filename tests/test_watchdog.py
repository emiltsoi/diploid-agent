from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from unittest.mock import patch

import respx
from httpx import Response

from diploid_agent.runtime.restart import _LaunchdBackend, _SystemdBackend, _WindowsBackend

sys.path.insert(0, str(Path(__file__).parent.parent / "probes"))
import diploid_harness_watchdog as watchdog


def _run_watchdog(argv: list[str], *, max_sleeps: int, clock: list[float] | None = None) -> None:
    calls = 0
    original_sleep = time.sleep
    main_thread = threading.current_thread()

    def short_sleep(s: float) -> None:
        nonlocal calls
        if threading.current_thread() is not main_thread:
            original_sleep(s)
            return
        calls += 1
        if clock is not None:
            clock[0] += s
        if calls >= max_sleeps:
            raise SystemExit
        original_sleep(0)

    monotonic_patch = (
        patch("time.monotonic", side_effect=lambda: clock[0])
        if clock is not None
        else patch("time.monotonic", wraps=time.monotonic)
    )
    with patch("time.sleep", short_sleep), monotonic_patch:
        try:
            watchdog.main(argv)
        except SystemExit:
            pass


@respx.mock
def test_watchdog_rollback_before_restart() -> None:
    unhealthy_plugins = {
        "status": "degraded",
        "components": {"plugins": {"healthy": False, "status": "error"}},
    }
    respx.get("http://127.0.0.1:4003/health").mock(
        side_effect=[
            Response(200, json={"status": "ok"}),
            Response(503, json=unhealthy_plugins),
            Response(503, json=unhealthy_plugins),
            Response(503, json=unhealthy_plugins),
            Response(200, json={"status": "ok"}),
            Response(200, json={"status": "ok"}),
        ]
    )
    rollback = respx.post("http://127.0.0.1:4003/config/rollback").respond(
        200, json={"reply": "ok"}
    )
    incident = respx.post("http://127.0.0.1:4003/plugin-incidents").respond(
        200, json={"reply": "incident recorded"}
    )
    with patch("subprocess.run") as mock_run:
        _run_watchdog([], max_sleeps=5)
    assert rollback.called
    assert incident.called
    assert not mock_run.called


@respx.mock
def test_watchdog_skips_rollback_when_plugins_healthy() -> None:
    transient_dep_blip = {
        "status": "degraded",
        "components": {
            "hindsight": {"healthy": False, "status": "error"},
            "plugins": {"healthy": True, "status": "ok"},
        },
    }
    respx.get("http://127.0.0.1:4003/health").mock(
        side_effect=[
            Response(503, json=transient_dep_blip),
            Response(503, json=transient_dep_blip),
            Response(503, json=transient_dep_blip),
        ]
    )
    rollback = respx.post("http://127.0.0.1:4003/config/rollback").respond(
        200, json={"reply": "ok"}
    )
    respx.post("http://127.0.0.1:4003/plugin-incidents").respond(
        200, json={"reply": "incident recorded"}
    )
    with patch("subprocess.run") as mock_run:
        _run_watchdog([], max_sleeps=3)
    assert not rollback.called
    assert mock_run.call_count == 1
    assert mock_run.call_args.kwargs["timeout"] == 30


@respx.mock
def test_watchdog_call_rejects_non_2xx_and_skips_rollback_on_403() -> None:
    rollback = respx.post("http://127.0.0.1:4003/config/rollback").respond(
        403, json={"error": "forbidden"}
    )
    respx.get("http://127.0.0.1:4003/health").mock(
        side_effect=[Response(403, json={"error": "forbidden"})] * 3
    )
    respx.post("http://127.0.0.1:4003/plugin-incidents").respond(403, json={"error": "forbidden"})

    assert watchdog._call("POST", "http://127.0.0.1:4003/config/rollback", {}) is None
    assert rollback.call_count == 1

    with patch("subprocess.run") as mock_run:
        _run_watchdog([], max_sleeps=3)
    assert rollback.call_count == 1
    assert mock_run.call_count == 1


def test_watchdog_build_restart_command_by_platform() -> None:
    with patch.object(watchdog, "_service_backend", return_value=_SystemdBackend()):
        assert watchdog._build_restart_command("diploid-agent", use_user=True) == [
            "systemctl",
            "--user",
            "restart",
            "diploid-agent",
        ]
        assert watchdog._build_restart_command("diploid-agent", use_user=False) == [
            "systemctl",
            "restart",
            "diploid-agent",
        ]

    with patch.object(watchdog, "_service_backend", return_value=_LaunchdBackend()):
        cmd = watchdog._build_restart_command("diploid-agent", use_user=True)
        assert cmd[:3] == ["launchctl", "kickstart", "-k"]
        assert cmd[3].startswith("gui/")
        assert cmd[3].endswith("/local.devin.agent.diploid-agent")

    with patch.object(watchdog, "_service_backend", return_value=_WindowsBackend()):
        cmd = watchdog._build_restart_command("diploid-agent.service", use_user=True)
        assert cmd[0] == "powershell"
        assert "Restart-Service -Name 'diploid-agent' -Force" in cmd[-1]


@respx.mock
def test_watchdog_respects_no_user_flag() -> None:
    respx.get("http://127.0.0.1:4003/health").respond(500, json={"error": "down"})
    respx.post("http://127.0.0.1:4003/plugin-incidents").respond(200, json={"ok": True})
    with (
        patch.object(watchdog, "_service_backend", return_value=_SystemdBackend()),
        patch("subprocess.run") as mock_run,
    ):
        _run_watchdog(["--no-user", "--failure-threshold", "1"], max_sleeps=1)
    assert mock_run.call_args.args[0] == ["systemctl", "restart", "diploid-agent"]


@respx.mock
def test_watchdog_backoff_and_max_restarts_cap() -> None:
    respx.get("http://127.0.0.1:4003/health").respond(500, json={"error": "down"})
    respx.post("http://127.0.0.1:4003/plugin-incidents").respond(200, json={"ok": True})
    clock = [0.0]
    with patch("subprocess.run") as mock_run:
        _run_watchdog(
            [
                "--poll-interval",
                "5",
                "--failure-threshold",
                "1",
                "--max-restarts",
                "2",
                "--backoff-base",
                "10",
                "--backoff-max",
                "60",
            ],
            max_sleeps=10,
            clock=clock,
        )
    # t=0: restart #1 (cooldown 10s -> next_restart_at=10)
    # t=5: blocked by cooldown
    # t=10: restart #2 (cooldown 20s -> next_restart_at=30)
    # t=15..45: capped at max_restarts=2
    assert mock_run.call_count == 2
