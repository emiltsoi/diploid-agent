"""ACP-subprocess-initiated restart scheduling and drain coordination."""

from __future__ import annotations

import csv
import io
import json
import logging
import os
import re
import shlex
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from diploid_agent._compat import subprocess_hidden_kwargs
from diploid_agent.config import AuthorshipConfig
from diploid_agent.models import WakeEvent
from diploid_agent.plugins.contexts import ShutdownContext
from diploid_agent.runtime.continuation_journal import ContinuationJournal
from diploid_agent.runtime.continuation_probes import CONTINUATION_PROBE_NAMES
from diploid_agent.runtime.state import RuntimeState

if TYPE_CHECKING:
    from diploid_agent.config import Config
    from diploid_agent.memory import MemoryManager
    from diploid_agent.models import ActiveTurn, ChatState
    from diploid_agent.plugin_incidents import PluginIncidentStore
    from diploid_agent.plugins import PluginManager
    from diploid_agent.runtime.store import ChatSessionStore
    from diploid_agent.runtime.wake_queue import WakeQueue


logger = logging.getLogger(__name__)

RESTART_CONTINUE_REASON = "restart_continue"
CONTINUATION_WITNESSES = frozenset({"agent-intent", "operator-witness", "policy-default"})
CONTINUATION_REPORT_SHAPE = "restart-health-v1"
_CONTINUATION_INPUT_KEYS = frozenset({"intent", "no_continuation"})
_CONTINUATION_PROVENANCE_KEYS = frozenset({"witness", "created_by", "restart_nonce", "expiry"})
_CONTINUATION_DOORS = frozenset({"agent", "operator"})
_SAFE_UNIT_RE = re.compile(r"^[A-Za-z0-9_.@:/-]+$")


def _is_safe_unit_name(name: str) -> bool:
    """Return True if ``name`` is a safe service/unit/label identifier."""
    if not isinstance(name, str) or not name:
        return False
    if ".." in name or "\n" in name or "\r" in name:
        return False
    return bool(_SAFE_UNIT_RE.fullmatch(name))


def _validate_unit_name(name: str) -> str:
    """Validate a service/unit/label identifier or raise ``ValueError``."""
    if not _is_safe_unit_name(name):
        raise ValueError(f"invalid service/unit name: {name!r}")
    return name


class _SystemdBackend:
    """Linux: systemd user units via systemctl + a systemd-run transient timer."""

    name = "systemd"

    def resolve(self, service: str, unit_map: dict[str, str]) -> str:
        return unit_map.get(service, service)

    def exists(self, target: str) -> bool:
        if not _is_safe_unit_name(target):
            return False
        try:
            proc = subprocess.run(
                ["systemctl", "--user", "cat", target],
                capture_output=True,
                text=True,
                timeout=10.0,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return True
        if proc.returncode == 0:
            return True
        output = f"{proc.stdout}\n{proc.stderr}"
        return "No files found" not in output and "not found" not in output.lower()

    def active(self, target: str) -> tuple[bool, dict[str, Any]]:
        """Read-only active-state probe for continuation evidence."""
        if not _is_safe_unit_name(target):
            return False, {
                "backend": self.name,
                "target": target,
                "error": "invalid service/unit name",
            }
        try:
            proc = subprocess.run(
                ["systemctl", "--user", "is-active", target],
                capture_output=True,
                text=True,
                timeout=10.0,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return False, {"backend": self.name, "target": target, "error": str(exc)}
        state = proc.stdout.strip() or proc.stderr.strip()
        return proc.returncode == 0 and state == "active", {
            "backend": self.name,
            "target": target,
            "returncode": proc.returncode,
            "state": state,
        }

    def schedule(self, target: str, delay: float) -> subprocess.CompletedProcess:
        _validate_unit_name(target)
        safe_delay = max(0.0, float(delay))
        return subprocess.run(
            [
                "systemd-run",
                "--user",
                f"--on-active={safe_delay}s",
                "--timer-property=AccuracySec=1s",
                "/usr/bin/systemctl",
                "--user",
                "restart",
                target,
            ],
            start_new_session=True,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )


class _LaunchdBackend:
    """macOS: launchd gui-domain jobs.

    launchd has no transient one-shot timer, so the deferred restart is a
    detached ``sh -c 'sleep N; launchctl kickstart -k ...'`` — the subshell
    outlives the harness the same way systemd-run's timer does.
    """

    name = "launchd"

    def resolve(self, service: str, unit_map: dict[str, str]) -> str:
        if service in unit_map:
            return unit_map[service]
        stem = service.removesuffix(".service")
        return f"local.devin.agent.{stem}"

    def _target(self, label: str) -> str:
        _validate_unit_name(label)
        if "/" in label:
            return label  # already a domain target, e.g. gui/502/foo
        uid = os.getuid() if hasattr(os, "getuid") else 501
        return f"gui/{uid}/{label}"

    def exists(self, label: str) -> bool:
        if not _is_safe_unit_name(label):
            return False
        try:
            proc = subprocess.run(
                ["launchctl", "print", self._target(label)],
                capture_output=True,
                text=True,
                timeout=10.0,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return True
        return proc.returncode == 0

    def active(self, label: str) -> tuple[bool, dict[str, Any]]:
        """Read-only active-state probe for continuation evidence."""
        if not _is_safe_unit_name(label):
            return False, {
                "backend": self.name,
                "target": label,
                "error": "invalid service/unit name",
            }
        target = self._target(label)
        try:
            proc = subprocess.run(
                ["launchctl", "print", target],
                capture_output=True,
                text=True,
                timeout=10.0,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return False, {"backend": self.name, "target": target, "error": str(exc)}
        state_match = re.search(r"^\s*state\s*=\s*(\S+)", proc.stdout, re.MULTILINE)
        pid_match = re.search(r"^\s*pid\s*=\s*(\d+)", proc.stdout, re.MULTILINE)
        state = state_match.group(1) if state_match else ""
        pid = int(pid_match.group(1)) if pid_match else 0
        active = proc.returncode == 0 and (state == "running" or pid > 0)
        return active, {
            "backend": self.name,
            "target": target,
            "returncode": proc.returncode,
            "state": state or None,
            "pid": pid or None,
        }

    def schedule(self, label: str, delay: float) -> subprocess.CompletedProcess:
        target = self._target(label)
        _validate_unit_name(target)
        delay_str = f"{max(0.0, float(delay)):.3f}"
        quoted_target = shlex.quote(target)
        return subprocess.run(
            [
                "/bin/sh",
                "-c",
                (
                    f"( sleep {delay_str}; launchctl kickstart -k {quoted_target} )"
                    " </dev/null >/dev/null 2>&1 &"
                ),
            ],
            start_new_session=True,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )


class _WindowsBackend:
    """Windows: services via sc.exe + a detached Restart-Service.

    The deferred restart is a minimized PowerShell that sleeps, then restarts
    the service — the closest analog to systemd-run's transient timer. Service
    control needs the right privileges; failures surface like any backend's
    (drain cleared, requester notified).
    """

    name = "windows-service"

    def resolve(self, service: str, unit_map: dict[str, str]) -> str:
        if service in unit_map:
            return unit_map[service]
        return service.removesuffix(".service")

    def exists(self, service_name: str) -> bool:
        if not _is_safe_unit_name(service_name):
            return False
        try:
            proc = subprocess.run(
                ["sc.exe", "query", service_name],
                capture_output=True,
                text=True,
                timeout=10.0,
                check=False,
                **subprocess_hidden_kwargs(),
            )
        except (OSError, subprocess.SubprocessError):
            return True
        if proc.returncode == 0:
            return True
        output = f"{proc.stdout}\n{proc.stderr}".lower()
        return "does not exist" not in output and "failed" not in output and "1060" not in output

    def active(self, service_name: str) -> tuple[bool, dict[str, Any]]:
        """Read-only active-state probe for continuation evidence."""
        if not _is_safe_unit_name(service_name):
            return False, {
                "backend": self.name,
                "target": service_name,
                "error": "invalid service/unit name",
            }
        try:
            proc = subprocess.run(
                ["sc.exe", "query", service_name],
                capture_output=True,
                text=True,
                timeout=10.0,
                check=False,
                **subprocess_hidden_kwargs(),
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return False, {"backend": self.name, "target": service_name, "error": str(exc)}
        state_match = re.search(r"STATE\s*:\s*\d+\s+(\S+)", proc.stdout)
        state = state_match.group(1) if state_match else ""
        return proc.returncode == 0 and state.upper() == "RUNNING", {
            "backend": self.name,
            "target": service_name,
            "returncode": proc.returncode,
            "state": state or None,
        }

    def schedule(self, service_name: str, delay: float) -> subprocess.CompletedProcess:
        _validate_unit_name(service_name)
        safe_delay = max(1, int(float(delay)))
        inner = f"Start-Sleep -Seconds {safe_delay}; Restart-Service -Name '{service_name}' -Force"
        creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(
            subprocess, "DETACHED_PROCESS", 0
        )
        return subprocess.run(
            [
                "cmd",
                "/c",
                "start",
                "",
                "/min",
                "powershell",
                "-NoProfile",
                "-WindowStyle",
                "Hidden",
                "-Command",
                inner,
            ],
            creationflags=creationflags,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )


def _matching_process_pids(pattern: str) -> list[int]:
    """PIDs whose CommandLine matches ``pattern`` — Windows process probe.

    The regex is compiled and applied in Python, never embedded into the
    PowerShell command line, so operator-supplied patterns have no quoting
    or injection surface.
    """
    try:
        proc = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                (
                    "Get-CimInstance Win32_Process -Property ProcessId,CommandLine "
                    "| ConvertTo-Json -Compress"
                ),
            ],
            capture_output=True,
            text=True,
            timeout=30.0,
            check=False,
            **subprocess_hidden_kwargs(),
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0 or not proc.stdout.strip():
        return []
    try:
        data = json.loads(proc.stdout)
    except ValueError:
        return []
    if isinstance(data, dict):
        data = [data]
    try:
        rx = re.compile(pattern)
    except re.error:
        return []
    return [
        int(p["ProcessId"])
        for p in data
        if isinstance(p, dict)
        and p.get("ProcessId")
        and p.get("CommandLine")
        and rx.search(str(p["CommandLine"]))
    ]


class _WindowsTasksBackend:
    """Windows: Scheduled Tasks via schtasks + a detached deferred /run.

    Engaged for resolved targets of the form ``task:<TaskName>`` — map a
    logical unit to one through ``harness.restart_unit_map`` (e.g.
    ``iris.service: task:Diploid-Iris``). For deployments that run under
    Task Scheduler rather than the SCM.

    Task status alone is not proof of service health: a launcher wrapper
    keeps the task "Running" while it waits on the real service process,
    and ``schtasks /end`` kills only the wrapper, orphaning the child.
    ``schedule`` therefore kills by each running instance's EnginePID with
    ``taskkill /T`` — the whole tree — before re-running the task. A
    ``task:Name|match=<regex>`` target makes ``active`` additionally require
    a live process whose CommandLine matches, so a wrapper corpse cannot
    fake liveness. Only root-folder tasks whose names pass
    ``_is_safe_unit_name`` are supported.
    """

    name = "windows-schtasks"

    def resolve(self, service: str, unit_map: dict[str, str]) -> str:
        return unit_map.get(service, service)

    def _parse(self, target: str) -> tuple[str, str | None]:
        """Split ``task:<Name>`` / ``task:<Name>|match=<regex>`` targets."""
        body = target.removeprefix("task:")
        task, sep, opt = body.partition("|")
        match = opt[len("match=") :] if sep and opt.startswith("match=") else None
        return task, match or None

    def exists(self, target: str) -> bool:
        task, _ = self._parse(target)
        if not _is_safe_unit_name(task):
            return False
        try:
            proc = subprocess.run(
                ["schtasks", "/query", "/tn", task],
                capture_output=True,
                text=True,
                timeout=10.0,
                check=False,
                **subprocess_hidden_kwargs(),
            )
        except (OSError, subprocess.SubprocessError):
            return True
        return proc.returncode == 0

    def active(self, target: str) -> tuple[bool, dict[str, Any]]:
        """Read-only active-state probe for continuation evidence."""
        task, match = self._parse(target)
        if not _is_safe_unit_name(task):
            return False, {
                "backend": self.name,
                "target": target,
                "error": "invalid task name",
            }
        evidence: dict[str, Any] = {"backend": self.name, "target": target, "task": task}
        running: bool | None = None
        try:
            proc = subprocess.run(
                ["schtasks", "/query", "/tn", task, "/v", "/fo", "csv"],
                capture_output=True,
                text=True,
                timeout=15.0,
                check=False,
                **subprocess_hidden_kwargs(),
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return False, {**evidence, "error": str(exc)}
        if proc.returncode == 0:
            rows = list(csv.DictReader(io.StringIO(proc.stdout)))
            status = (rows[0].get("Status") or "").strip() if rows else ""
            running = status.lower() == "running"
            evidence["status"] = status or None
        else:
            evidence["returncode"] = proc.returncode
            evidence["error"] = (proc.stderr or proc.stdout or "").strip() or None
        if match:
            pids = _matching_process_pids(match)
            evidence["match_pids"] = pids or None
            process_alive = bool(pids)
            running = process_alive if running is None else (running and process_alive)
        return bool(running), evidence

    def schedule(self, target: str, delay: float) -> subprocess.CompletedProcess:
        task, _ = self._parse(target)
        _validate_unit_name(task)
        safe_delay = max(1, int(float(delay)))
        inner = (
            f"Start-Sleep -Seconds {safe_delay}; "
            "try { $s = New-Object -ComObject Schedule.Service; $s.Connect(); "
            f"$t = $s.GetFolder('\\').GetTask('{task}'); "
            "@($t.GetInstances(0)) | ForEach-Object "
            "{ & taskkill.exe /PID $_.EnginePID /T /F | Out-Null } } catch {}; "
            "Start-Sleep -Seconds 3; "
            f"schtasks.exe /run /tn '{task}'"
        )
        creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(
            subprocess, "DETACHED_PROCESS", 0
        )
        return subprocess.run(
            [
                "cmd",
                "/c",
                "start",
                "",
                "/min",
                "powershell",
                "-NoProfile",
                "-WindowStyle",
                "Hidden",
                "-Command",
                inner,
            ],
            creationflags=creationflags,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )


def _service_backend() -> _SystemdBackend | _LaunchdBackend | _WindowsBackend:
    """Pick the service-manager backend for this platform."""
    if sys.platform == "darwin":
        return _LaunchdBackend()
    if sys.platform == "win32":
        return _WindowsBackend()
    return _SystemdBackend()


def _backend_for(
    target: str,
) -> _SystemdBackend | _LaunchdBackend | _WindowsBackend | _WindowsTasksBackend:
    """Service backend for a resolved unit target.

    ``task:<name>`` targets route to Scheduled Tasks on Windows — the
    deployment shape there runs under Task Scheduler, not the SCM. Any
    other target uses the platform service-manager backend.
    """
    if sys.platform == "win32" and target.startswith("task:"):
        return _WindowsTasksBackend()
    return _service_backend()


class RuntimeRestart:
    """Schedule and supervise graceful service restarts requested by the ACP child.

    The runtime handles two related but distinct lifecycle events: a *shutdown*
    (agent process is terminating) and a *restart* (the service manager should
    restart the unit).  This class owns the restart path so ``AgentRuntime``
    does not have to carry the scheduling, watchdog, and drain logic directly.
    """

    def __init__(
        self,
        *,
        config: Config,
        state: RuntimeState,
        lock: threading.RLock,
        wake_queue: WakeQueue | None,
        continuation_journal: ContinuationJournal | None,
        incidents: PluginIncidentStore | None,
        plugins: PluginManager,
        chat_store: ChatSessionStore,
        active_turns: dict[str, ActiveTurn],
        session_ops: set[str],
        store: dict[str, ChatState],
        instance_id: str,
        instance_started_at: float,
        suppress_auto_continue_fn: Callable[..., None],
        unit_exists_fn: Callable[[str], bool],
        memory_manager: Callable[[str], MemoryManager],
        notify_fn: Callable[[str, str], None] | None = None,
    ) -> None:
        self._config = config
        self._notify_fn = notify_fn
        self._state = state
        self._lock = lock
        self._wake_queue = wake_queue
        self._continuation_journal = continuation_journal
        self._incidents = incidents
        self._plugins = plugins
        self._chat_store = chat_store
        self._active_turns = active_turns
        self._session_ops = session_ops
        self._store = store
        self._instance_id = instance_id
        self._instance_started_at = instance_started_at
        self._suppress_auto_continue = suppress_auto_continue_fn
        self._unit_exists = unit_exists_fn
        self._memory_manager = memory_manager
        self._last_restart_memory_written: dict[str, float] = {}
        self._restart_generation = 0

    def _is_self_unit(self, service: str) -> bool:
        """True when the restart target is this persona's own unit.

        A cross-service peer restart leaves our process alive: the drain
        must be released once the deferred restart is scheduled, and the
        "timer never fired" watchdog must not arm — there is no death of ours
        to observe.
        """
        own = self._config.persona.name if self._config.persona else ""
        return bool(own) and service == f"{own}.service"

    def _resolve_unit_target(self, service: str) -> str:
        """Map the logical unit name to the platform service target."""
        backend = _service_backend()
        return backend.resolve(service, self._config.harness.restart_unit_map)

    def _service_unit_exists(self, service: str) -> bool:
        """Best-effort check that the service target exists before draining.

        Returns True when the check cannot be made (no service-manager tooling
        on this platform) so unmanaged environments are not blocked; only a
        definitive "no such unit" answer refuses the restart.
        """
        target = self._resolve_unit_target(service)
        return _backend_for(target).exists(target)

    def _service_unit_active(self, service: str) -> tuple[bool, dict[str, Any]]:
        """Read-only service-active probe for restart-continuation evidence."""
        target = self._resolve_unit_target(service)
        active, evidence = _backend_for(target).active(target)
        evidence = dict(evidence)
        evidence["service"] = service
        return active, evidence

    def _record_restart_memory(self, chat_id: str, reason: str | None = None) -> None:
        """Record a brief ACP restart observation for memory_recall.

        Deduplicates rapid restarts within a 60-second window per chat so a
        tight restart loop only produces one memory item.
        """
        now = time.time()
        with self._lock:
            last = self._last_restart_memory_written.get(chat_id, 0)
            if now - last < 60:
                return
            self._last_restart_memory_written[chat_id] = now

        ts = datetime.fromtimestamp(now, tz=UTC).isoformat()
        text = f"ACP transport restarted at {ts}."
        if reason:
            text += f" Reason: {reason}."
        try:
            self._memory_manager(chat_id).retain(
                text,
                tags=["system", "acp", "restart"],
            )
        except Exception as exc:
            logger.warning(
                "Failed to record restart memory for %s",
                chat_id,
                exc_info=exc,
            )

    def _agent_restart_verdict(self, service: str, reason: str) -> str | None:
        """Policy check for agent-initiated restarts. ``None`` means allowed.

        Every agent door (the ACP control socket, the ``harness_restart`` MCP
        tool, anything added later) converges on ``_on_service_restart``, so the
        gate lives here — not in the sandbox shim or the tool schema. Operator
        doors (``graceful_service_restart`` via HTTP/Telegram) never pass
        through this function.
        """
        auth: AuthorshipConfig | None = None
        for plugin in self._config.harness.plugins:
            if plugin.name != "authorship":
                continue
            if plugin.enabled:
                try:
                    auth = AuthorshipConfig.model_validate(plugin.config or {})
                except Exception:
                    logger.exception("Invalid authorship plugin config")
                    auth = None
            break
        if auth is None or not auth.restart_enabled:
            return "restart is not enabled for this persona (authorship restart_enabled)"
        if not reason or not reason.strip():
            return "a non-empty reason is required"
        allowed = self._config.harness.restart_allowed_units
        if not allowed:
            own = self._config.persona.name if self._config.persona else ""
            allowed = [f"{own}.service"] if own else []
        if service not in allowed:
            return f"service {service!r} is not in restart_allowed_units"
        return None

    def _notify_agent_restart(self, service: str, reason: str) -> None:
        """Post an operator notice that an agent-initiated restart is scheduled."""
        if self._notify_fn is None:
            return
        chat_id = self._config.harness.mesh.fallback_chat_id
        if not chat_id:
            return
        persona = self._config.persona.name if self._config.persona else "agent"
        text = f"[harness] {persona} scheduled a graceful restart of {service}"
        if reason.strip():
            text += f" — {reason.strip()}"
        try:
            self._notify_fn(chat_id, text)
        except Exception as exc:
            logger.warning("Failed to enqueue agent-restart notice", exc_info=exc)

    def _record_continuation_refusal(
        self,
        service: str,
        chat_id: str | None,
        door: str,
        detail: str,
        *,
        action: str = "schema_refused",
    ) -> None:
        if self._incidents is None:
            return
        try:
            self._incidents.record(
                plugin="self_management",
                phase="restart_continuation",
                error=f"{service}: {detail} (door={door})",
                action=action,
                chat_id=chat_id or "",
            )
        except Exception as exc:
            logger.warning("Failed to record continuation refusal", exc_info=exc)

    def _validate_continuation_probes(self, probes: Any) -> tuple[list[str] | None, str | None]:
        if not isinstance(probes, list) or not probes:
            return None, "intent.probes must be a non-empty list"
        if any(not isinstance(probe, str) or not probe for probe in probes):
            return None, "intent.probes entries must be non-empty strings"
        if len(set(probes)) != len(probes):
            return None, "intent.probes must not contain duplicates"
        unknown = sorted(set(probes) - CONTINUATION_PROBE_NAMES)
        if unknown:
            return None, f"unknown continuation probe(s): {', '.join(unknown)}"
        return list(probes), None

    def _write_continuation_intent(
        self,
        service: str,
        chat_id: str | None,
        reason: str,
        continuation: dict[str, Any],
        door: str,
        *,
        legacy_absent_normalized: bool = False,
    ) -> tuple[bool, str | None, str | None]:
        """Validate and durably write restart-continuation intent.

        Returns ``(accepted, refusal, wake_id)``. Provenance, nonce, and expiry
        are harness-assigned here; caller attempts to supply them are refusal
        evidence, never input. This write is the pre-commit-point intent record:
        callers must not start the drain when ``accepted`` is false.
        """
        if door not in _CONTINUATION_DOORS:
            return False, f"unknown continuation door {door!r}", None
        if not isinstance(continuation, dict):
            detail = "continuation decision must be an object"
            self._record_continuation_refusal(service, chat_id, door, detail)
            return False, detail, None
        if not chat_id:
            detail = "continuation requires a harness-attested chat_id"
            self._record_continuation_refusal(service, chat_id, door, detail)
            return False, detail, None

        supplied_provenance = sorted(set(continuation) & _CONTINUATION_PROVENANCE_KEYS)
        intent_value = continuation.get("intent")
        nested_provenance = []
        if not supplied_provenance and isinstance(intent_value, dict):
            nested_provenance = sorted(set(intent_value) & _CONTINUATION_PROVENANCE_KEYS)
        if supplied_provenance or nested_provenance:
            provenance_keys = supplied_provenance or nested_provenance
            detail = "caller-supplied continuation provenance is forbidden: " + ", ".join(
                str(key) for key in provenance_keys
            )
            action = (
                "forgery_refused"
                if {"witness", "created_by"} & set(provenance_keys)
                else "schema_refused"
            )
            self._record_continuation_refusal(service, chat_id, door, detail, action=action)
            return False, detail, None

        unknown_keys = sorted(
            set(continuation) - _CONTINUATION_INPUT_KEYS - _CONTINUATION_PROVENANCE_KEYS
        )
        if unknown_keys:
            detail = f"unknown continuation field(s): {', '.join(unknown_keys)}"
            self._record_continuation_refusal(service, chat_id, door, detail)
            return False, detail, None

        no_continuation = continuation.get("no_continuation", False)
        if not isinstance(no_continuation, bool):
            detail = "no_continuation must be a boolean"
            self._record_continuation_refusal(service, chat_id, door, detail)
            return False, detail, None
        intent = continuation.get("intent")
        if no_continuation and intent is not None:
            detail = "intent and no_continuation are mutually exclusive"
            self._record_continuation_refusal(service, chat_id, door, detail)
            return False, detail, None

        witness = "operator-witness" if door == "operator" else "agent-intent"
        if no_continuation:
            if self._incidents is None:
                return False, "no-continuation evidence store is unavailable", None
            try:
                self._incidents.record(
                    plugin="self_management",
                    phase="restart_continuation",
                    error=(
                        f"{service}: "
                        + (
                            "legacy absent continuation normalized to no-continuation "
                            if legacy_absent_normalized
                            else "explicit no-continuation "
                        )
                        + f"(witness={witness}, door={door}, reason={reason!r})"
                    ),
                    action=(
                        "legacy_absent_normalized"
                        if legacy_absent_normalized
                        else "no_continuation"
                    ),
                    chat_id=chat_id,
                )
            except Exception as exc:
                logger.warning("Failed to write no-continuation evidence", exc_info=exc)
                return False, "no-continuation evidence write failed", None
            return True, None, None

        if self._wake_queue is None or self._continuation_journal is None:
            return False, "continuation stores are unavailable", None

        if intent is None:
            default_probes = list(self._config.harness.restart_continuation_default_probes)
            if door == "agent" and default_probes:
                probes, probe_error = self._validate_continuation_probes(default_probes)
                witness = "policy-default"
            else:
                probe_error = (
                    "structured continuation intent or explicit no_continuation is required"
                )
                probes = None
        else:
            if not isinstance(intent, dict):
                probe_error = "intent must be an object"
                probes = None
            else:
                unknown_intent_keys = sorted(set(intent) - {"probes"})
                if unknown_intent_keys:
                    probe_error = f"unknown intent field(s): {', '.join(unknown_intent_keys)}"
                    probes = None
                else:
                    probes, probe_error = self._validate_continuation_probes(intent.get("probes"))
        if probes is None:
            detail = probe_error or "invalid continuation intent"
            self._record_continuation_refusal(service, chat_id, door, detail)
            return False, detail, None

        if not self._is_self_unit(service):
            detail = (
                f"continuation intent for non-self service {service!r} is outside 4a scope; "
                "cross-seat continuation requires future 4b architecture"
            )
            self._record_continuation_refusal(
                service,
                chat_id,
                door,
                detail,
                action="4b_out_of_scope",
            )
            return False, detail, None

        now = time.time()
        nonce = uuid.uuid4().hex
        wake_id = f"restart_continue-{nonce}"
        expiry = now + self._config.harness.restart_continuation_expiry_seconds
        event = WakeEvent(
            id=wake_id,
            chat_id=chat_id,
            reason=RESTART_CONTINUE_REASON,
            priority=1,
            scheduled_at=now,
            created_at=now,
            ready=False,
            payload={
                "service": service,
                "intent": {
                    "probes": probes,
                    "report": CONTINUATION_REPORT_SHAPE,
                },
                "restart_nonce": nonce,
                "expiry": expiry,
                "witness": witness,
                "created_by": {
                    "door": door,
                    "instance_id": self._instance_id,
                    "service": service,
                    "reason": reason,
                    "ts": now,
                    "convergence": "schedule_draining_restart",
                },
            },
        )
        try:
            superseded, _existing, created = self._wake_queue.supersede_create_if_absent(
                event,
                chat_id=chat_id,
                reason=RESTART_CONTINUE_REASON,
                key_field="service",
                key=service,
                carry_superseded=True,
            )
        except Exception as exc:
            detail = f"continuation wake write failed: {exc}"
            self._record_continuation_refusal(service, chat_id, door, detail, action="write_failed")
            logger.warning("Continuation wake write failed before restart drain", exc_info=exc)
            return False, detail, None
        if not created:
            detail = "continuation wake id already exists; refusing overwrite"
            self._record_continuation_refusal(service, chat_id, door, detail, action="write_failed")
            return False, detail, None

        for old in superseded:
            try:
                self._continuation_journal.append_terminal(
                    old.id,
                    "obsolete",
                    chat_id=old.chat_id,
                    restart_nonce=old.payload.get("restart_nonce"),
                    evidence={
                        "service": service,
                        "superseded_by": wake_id,
                        "witness": old.payload.get("witness"),
                    },
                    now=now,
                )
            except Exception as exc:
                logger.warning("Failed to journal superseded continuation %s", old.id, exc_info=exc)
                if self._incidents is not None:
                    try:
                        self._incidents.record(
                            plugin="self_management",
                            phase="restart_continuation",
                            error=f"{service}: obsolete evidence write failed for {old.id}",
                            action="evidence_failed",
                            chat_id=chat_id,
                        )
                    except Exception:  # noqa: BLE001
                        logger.warning("Failed to record obsolete-evidence incident")
        return True, None, wake_id

    def reconcile_continuation_boot(self, now: float | None = None) -> dict[str, int]:
        """Reconcile dormant restart-continuation rows once at service boot.

        Unexpired dormant intents are armed; expired intents are journaled
        ``expired`` before removal. If a crash or concurrency seam left duplicate
        dormant intents for the same chat+service, newest wins and older rows are
        journaled ``obsolete`` before removal. The scan is idempotent: already
        armed rows are untouched and terminal journal writes are first-write-wins.
        """
        if now is None:
            now = time.time()
        counts = {"armed": 0, "expired": 0, "obsolete": 0}
        if self._wake_queue is None or self._continuation_journal is None:
            return counts
        try:
            rows = [
                event
                for event in self._wake_queue.pending()
                if event.reason == RESTART_CONTINUE_REASON and not event.ready
            ]
        except Exception:
            logger.warning("Failed to scan dormant restart continuations", exc_info=True)
            self._record_continuation_refusal(
                "restart_continue",
                None,
                "boot",
                "boot reconciliation scan failed",
                action="evidence_failed",
            )
            return counts

        live: list[WakeEvent] = []
        for row in rows:
            expiry = row.payload.get("expiry")
            if isinstance(expiry, (int, float)) and expiry <= now:
                service = str(row.payload.get("service") or "")
                try:
                    self._continuation_journal.append_terminal(
                        row.id,
                        "expired",
                        chat_id=row.chat_id,
                        restart_nonce=row.payload.get("restart_nonce"),
                        evidence={
                            "service": service,
                            "expiry": expiry,
                            "witness": row.payload.get("witness"),
                            "reconciled_at": now,
                        },
                        now=now,
                    )
                except Exception as exc:
                    logger.warning(
                        "Failed to journal expired continuation %s", row.id, exc_info=exc
                    )
                    self._record_continuation_refusal(
                        service,
                        row.chat_id,
                        "boot",
                        f"expired evidence write failed for {row.id}",
                        action="evidence_failed",
                    )
                    continue
                if self._wake_queue.cancel_dormant(row.id, reason=RESTART_CONTINUE_REASON):
                    counts["expired"] += 1
                continue
            live.append(row)

        newest: dict[tuple[str, str], WakeEvent] = {}
        for row in live:
            key = (row.chat_id, str(row.payload.get("service") or ""))
            current = newest.get(key)
            if current is None or (row.created_at, row.id) > (current.created_at, current.id):
                newest[key] = row

        for row in live:
            key = (row.chat_id, str(row.payload.get("service") or ""))
            winner = newest[key]
            if row.id == winner.id:
                continue
            try:
                self._continuation_journal.append_terminal(
                    row.id,
                    "obsolete",
                    chat_id=row.chat_id,
                    restart_nonce=row.payload.get("restart_nonce"),
                    evidence={
                        "service": key[1],
                        "superseded_by": winner.id,
                        "witness": row.payload.get("witness"),
                        "reconciled_at": now,
                    },
                    now=now,
                )
            except Exception as exc:
                logger.warning("Failed to journal obsolete continuation %s", row.id, exc_info=exc)
                self._record_continuation_refusal(
                    key[1],
                    row.chat_id,
                    "boot",
                    f"obsolete evidence write failed for {row.id}",
                    action="evidence_failed",
                )
                continue
            if self._wake_queue.cancel_dormant(row.id, reason=RESTART_CONTINUE_REASON):
                counts["obsolete"] += 1

        for row in newest.values():
            # Replacement rows carry compact supersession linkage from the same
            # queue transaction. If a crash lost the post-transaction obsolete
            # journal append, backfill it deterministically before arming the
            # replacement. Terminal first-write-wins makes repeated boots safe.
            for linkage in row.payload.get("superseded") or []:
                old_id = linkage.get("wake_id") if isinstance(linkage, dict) else None
                if not old_id or self._continuation_journal.terminal_outcome(old_id) is not None:
                    continue
                try:
                    self._continuation_journal.append_terminal(
                        old_id,
                        "obsolete",
                        chat_id=linkage.get("chat_id") or row.chat_id,
                        restart_nonce=linkage.get("restart_nonce"),
                        evidence={
                            "service": row.payload.get("service"),
                            "superseded_by": row.id,
                            "witness": linkage.get("witness"),
                            "recovered_from_replacement_row": True,
                            "reconciled_at": now,
                        },
                        now=now,
                    )
                except Exception as exc:
                    logger.warning(
                        "Failed to backfill superseded continuation %s", old_id, exc_info=exc
                    )
                    self._record_continuation_refusal(
                        str(row.payload.get("service") or ""),
                        row.chat_id,
                        "boot",
                        f"superseded evidence backfill failed for {old_id}",
                        action="evidence_failed",
                    )
            # A loser may have failed its evidence write and remained dormant; it is
            # not in this winner set. Winners are armed even on repeated boots —
            # ready() is idempotent for an already armed row and leaves it unchanged.
            if self._wake_queue.ready(row.id, now=now) is not None:
                counts["armed"] += 1
        return counts

    def _on_service_restart(
        self,
        service: str,
        reason: str,
        *,
        chat_id: str | None = None,
        continuation: dict[str, Any] | None = None,
    ) -> str:
        """Handle a service restart request from the ACP subprocess.

        Instead of letting the subprocess kill the harness directly, we schedule a
        short-delayed service restart that fires after the current turn has a
        chance to finish and the final reply is delivered.

        Returns an ack status string for the control-socket reply:
        ``scheduled``, ``cooldown``, or ``rejected: <why>``.
        """
        verdict = self._agent_restart_verdict(service, reason)
        if verdict is not None:
            logger.warning("Agent restart request refused: %s", verdict)
            if self._incidents is not None:
                try:
                    self._incidents.record(
                        plugin="self_management",
                        phase="agent_restart_gate",
                        error=f"{service}: {verdict}",
                        action="rejected",
                    )
                except Exception as exc:
                    logger.warning(
                        "Failed to record restart-gate incident",
                        exc_info=exc,
                    )
            return f"rejected: {verdict}"
        with self._lock:
            now = time.time()
            prev_restart_at = self._state.last_service_restart_at
            if now - prev_restart_at < self._state.service_restart_cooldown_seconds:
                logger.warning(
                    "Ignoring repeat restart request for %s (cooldown active)",
                    service,
                )
                return "cooldown"
            # Reserve cooldown slot atomically so concurrent requests cannot race.
            self._state.last_service_restart_at = now

        logger.warning(
            "ACP subprocess requested restart of %s (reason: %s); scheduling graceful restart",
            service,
            reason,
        )

        # Cancel any pending auto-continue wakes so the restart does not loop.
        if self._wake_queue is not None:
            try:
                self._wake_queue.cancel(reason="auto_continue")
            except Exception as exc:
                logger.warning(
                    "Failed to cancel auto-continue wakes before restart",
                    exc_info=exc,
                )

        self._suppress_auto_continue()

        # Record the incident for observability.
        if self._incidents is not None:
            try:
                self._incidents.record(
                    plugin="self_management",
                    phase="graceful_restart",
                    error=f"ACP subprocess requested restart of {service}: {reason}",
                    action="scheduled",
                )
            except Exception as exc:
                logger.warning(
                    "Failed to record restart incident",
                    exc_info=exc,
                )

        # Drain in-flight turns, flush plugin state, then schedule the restart.
        try:
            scheduled, refusal = self.schedule_draining_restart(
                service,
                chat_id=chat_id,
                reason=reason,
                door="agent",
                continuation=continuation,
            )
        except Exception:
            with self._lock:
                if self._state.last_service_restart_at == now:
                    self._state.last_service_restart_at = prev_restart_at
            raise
        if not scheduled:
            # Roll back reservation so a rejected request does not burn the window.
            with self._lock:
                if self._state.last_service_restart_at == now:
                    self._state.last_service_restart_at = prev_restart_at
            return f"rejected: {refusal or 'no such unit'}"
        self._notify_agent_restart(service, reason)
        return "scheduled"

    def schedule_draining_restart(
        self,
        service: str,
        chat_id: str | None,
        reason: str,
        drain_cap: float = 120.0,
        *,
        door: str,
        continuation: dict[str, Any] | None = None,
    ) -> tuple[bool, str | None]:
        """Begin the restart drain: block new turns, wait for in-flight turns,
        flush plugin state, then schedule the real service restart.

        Returns ``(False, refusal)`` without setting the drain flag when the
        named unit definitively does not exist or continuation intent cannot
        be durably written. Otherwise returns immediately; the drain runs on a
        background thread so callers never block.
        """
        if not _is_safe_unit_name(service):
            logger.error("Refusing graceful restart: invalid service name %r", service)
            return False, f"invalid service name: {service!r}"
        if not self._unit_exists(service):
            logger.error(
                "Refusing graceful restart: systemd user unit %s is not installed",
                service,
            )
            return False, "no such unit"
        continuation_wake_id = None
        legacy_absent_normalized = False
        if continuation is None:
            if door == "operator":
                continuation = {"no_continuation": True}
                legacy_absent_normalized = True
            else:
                continuation = {}
        accepted, refusal, continuation_wake_id = self._write_continuation_intent(
            service,
            chat_id,
            reason,
            continuation,
            door,
            legacy_absent_normalized=legacy_absent_normalized,
        )
        if not accepted:
            logger.warning(
                "Refusing graceful restart of %s before drain: %s",
                service,
                refusal,
            )
            return False, refusal
        is_self = self._is_self_unit(service)
        generation: int | None = None
        if is_self:
            self._state.restart_draining.set()
            with self._lock:
                self._restart_generation += 1
                generation = self._restart_generation
                self._state.pending_restart = {
                    "service": service,
                    "reason": reason,
                    "chat_id": chat_id,
                    "continuation_wake_id": continuation_wake_id,
                    "draining_since": time.time(),
                    "generation": generation,
                }

        def _drain_then_restart() -> None:
            if is_self:
                try:
                    if not self._wait_for_active_turns(drain_cap):
                        logger.warning(
                            "Restart drain cap (%.0fs) expired with turn(s) still active; "
                            "restarting anyway",
                            drain_cap,
                        )
                    self._flush_plugins_for_restart()
                finally:
                    # Short residual delay so the final reply/outbox can deliver.
                    self._schedule_service_restart(
                        service,
                        delay=5.0,
                        chat_id=chat_id,
                        reason=reason,
                        generation=generation,
                    )
                    self._arm_restart_watchdog(
                        service,
                        due_in=5.0,
                        chat_id=chat_id,
                        generation=generation,
                    )
            else:
                # Peer restart: leave local process alive without draining or sleeping plugins.
                self._schedule_service_restart(
                    service,
                    delay=5.0,
                    chat_id=chat_id,
                    reason=reason,
                    generation=None,
                )

        try:
            drain_thread = threading.Thread(
                target=_drain_then_restart, daemon=True, name="restart-drain"
            )
            drain_thread.start()
        except Exception as exc:
            logger.exception("Failed to start restart drain thread for %s", service)
            self._restart_failed(
                service,
                chat_id,
                f"drain thread failed to start: {exc}",
                generation=generation,
            )
            return False, "restart drain failed to start"
        return True, None

    def pending_restart(self) -> dict[str, Any] | None:
        """Return legible detail of an in-progress graceful restart, if any.

        A drain (restart or shutdown) without recorded detail reports
        ``{"draining": True}`` — still observable, just without a named unit.
        """
        if not self._state.restart_draining.is_set():
            return None
        with self._lock:
            info = dict(self._state.pending_restart or {})
            info["active_turns"] = len(self._active_turns)
            info["session_ops_pending"] = bool(self._session_ops)
        if not info.get("service"):
            info["draining"] = True
        return info

    def _notify_restart_failed(
        self,
        service: str,
        chat_id: str | None,
        detail: str,
    ) -> None:
        """Post an operator notice that a scheduled restart will not fire."""
        if self._notify_fn is None:
            return
        target = chat_id or self._config.harness.mesh.fallback_chat_id
        if not target:
            return
        persona = self._config.persona.name if self._config.persona else "agent"
        text = f"[harness] {persona} restart of {service} did not fire — {detail}"
        try:
            self._notify_fn(target, text)
        except Exception as exc:
            logger.warning("Failed to enqueue restart-failure notice", exc_info=exc)

    def _cancel_continuation_after_failure(
        self,
        wake_id: str | None,
        service: str,
        cause: str,
    ) -> None:
        """Close dormant continuation intent when its restart never happens."""
        if not wake_id or self._wake_queue is None:
            return
        try:
            cancelled = self._wake_queue.cancel_dormant(wake_id, reason=RESTART_CONTINUE_REASON)
        except Exception as exc:
            logger.warning(
                "Failed to cancel continuation %s after restart failure", wake_id, exc_info=exc
            )
            return
        if cancelled is None:
            return
        if self._continuation_journal is None:
            logger.error("Continuation %s cancelled without outcome-journal evidence", wake_id)
            return
        try:
            self._continuation_journal.append_terminal(
                wake_id,
                "cancelled",
                chat_id=cancelled.chat_id,
                restart_nonce=cancelled.payload.get("restart_nonce"),
                evidence={
                    "service": service,
                    "cause": cause,
                    "witness": cancelled.payload.get("witness"),
                    "cancelled_by": "restart_schedule_failure",
                },
            )
        except Exception as exc:
            logger.warning("Failed to journal cancelled continuation %s", wake_id, exc_info=exc)
            if self._incidents is not None:
                try:
                    self._incidents.record(
                        plugin="self_management",
                        phase="restart_continuation",
                        error=f"{service}: cancelled evidence write failed for {wake_id}",
                        action="evidence_failed",
                        chat_id=cancelled.chat_id,
                    )
                except Exception:  # noqa: BLE001
                    logger.warning("Failed to record cancelled-evidence incident")

    def _restart_failed(
        self,
        service: str,
        chat_id: str | None,
        cause: str,
        *,
        generation: int | None = None,
        is_self: bool | None = None,
    ) -> None:
        """A scheduled restart will not fire: reopen the gate, record, notify.

        Called when the backend scheduler fails synchronously and by the
        watchdog when the timer never fires — clears the drain so turns resume
        instead of the service refusing work while still alive, and resets the
        cooldown so a retry is not blocked.
        """
        if is_self is None:
            is_self = self._is_self_unit(service)
        pending: dict[str, Any] = {}
        with self._lock:
            if generation is not None and generation != self._restart_generation:
                logger.debug(
                    "Ignoring stale restart failure for %s (gen=%s, current=%s)",
                    service,
                    generation,
                    self._restart_generation,
                )
                return
            if is_self:
                pending = dict(self._state.pending_restart or {})
                self._state.restart_draining.clear()
                self._state.pending_restart = None
            self._state.last_service_restart_at = 0.0
        if is_self:
            self._cancel_continuation_after_failure(
                pending.get("continuation_wake_id"),
                service,
                cause,
            )
        if self._incidents is not None:
            try:
                self._incidents.record(
                    plugin="self_management",
                    phase="graceful_restart",
                    error=f"Scheduled restart of {service} did not fire: {cause}",
                    action="drain_cleared" if is_self else "peer_schedule_failed",
                    chat_id=chat_id,
                )
            except Exception:
                logger.exception("Failed to record failed-restart incident")
        self._notify_restart_failed(service, chat_id, cause)

    def _arm_restart_watchdog(
        self,
        service: str,
        due_in: float,
        chat_id: str | None,
        margin: float = 60.0,
        *,
        generation: int | None = None,
    ) -> None:
        """Self-heal when a scheduled restart never fires (missing unit,
        timer dropped): clear the drain flag so the service does not wedge
        refusing new turns forever, and tell the requester it is still alive.
        """
        if generation is None:
            with self._lock:
                generation = self._restart_generation

        def _reaper() -> None:
            time.sleep(due_in + margin)
            with self._lock:
                if not self._state.started or not self._state.restart_draining.is_set():
                    # A real restart/shutdown is already underway, or the schedule
                    # itself failed synchronously and was already reported.
                    return
                if generation != self._restart_generation:
                    logger.debug(
                        "Ignoring stale restart watchdog for %s (gen=%s, current=%s)",
                        service,
                        generation,
                        self._restart_generation,
                    )
                    return
            logger.error(
                "Scheduled restart of %s never fired; cleared drain state so turns resume",
                service,
            )
            self._restart_failed(
                service,
                chat_id,
                "scheduled restart never fired",
                generation=generation,
                is_self=True,
            )

        threading.Thread(target=_reaper, daemon=True, name="restart-watchdog").start()

    def _wait_for_active_turns(self, timeout: float) -> bool:
        """Block until every ActiveTurn finishes or ``timeout`` expires.

        Never holds ``self._lock`` while waiting: the turn's ``finally`` needs
        the same RLock to pop ``_active_turns`` and notify ``_condition``, so
        waiting under the lock would deadlock the drain.
        """
        deadline = time.monotonic() + timeout
        while True:
            with self._lock:
                turns = list(self._active_turns.values())
                ops_pending = bool(self._session_ops)
            if not turns and not ops_pending:
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            if turns:
                with turns[0]._condition:
                    turns[0]._condition.wait(timeout=min(remaining, 0.5))
            else:
                # Session ops clear themselves via `finally` — no condition to
                # wait on; they are sub-second, so poll briefly.
                time.sleep(min(remaining, 0.1))

    def _flush_plugins_for_restart(self) -> None:
        """Run shutdown/sleeping hooks on every chat so plugin state persists."""
        now = time.time()
        for chat_id in list(self._store.keys()):
            try:
                with self._lock:
                    record = self._chat_store.active_record(chat_id)
                self._plugins.on_shutdown(
                    chat_id,
                    ShutdownContext(
                        chat_id=chat_id,
                        record=record,
                        reason="restart",
                        now=now,
                        instance_id=self._instance_id,
                        instance_started_at=self._instance_started_at,
                    ),
                )
            except Exception:
                logger.exception("Failed to flush plugins for %s before restart", chat_id)

    def _schedule_service_restart(
        self,
        service: str,
        delay: float,
        chat_id: str | None,
        reason: str,
        *,
        generation: int | None = None,
    ) -> None:
        """Schedule the deferred restart through the platform service backend."""

        def _do_restart() -> None:
            target = self._resolve_unit_target(service)
            backend = _backend_for(target)
            try:
                proc = backend.schedule(target, delay)
            except Exception as exc:
                logger.exception("Failed to schedule graceful restart of %s", service)
                self._restart_failed(
                    service,
                    chat_id,
                    f"{backend.name} scheduler error: {exc}",
                    generation=generation,
                )
                return
            if proc.returncode != 0:
                detail = (proc.stderr or proc.stdout or "").strip() or f"exit {proc.returncode}"
                logger.error(
                    "%s scheduling restart of %s exited %s: %s",
                    backend.name,
                    target,
                    proc.returncode,
                    detail,
                )
                self._restart_failed(service, chat_id, detail, generation=generation)
                return
            if chat_id is not None:
                logger.info(
                    "Scheduled graceful restart of %s (%s -> %s) in %ss (from chat %s)",
                    service,
                    backend.name,
                    target,
                    delay,
                    chat_id,
                )
            else:
                logger.info(
                    "Scheduled graceful restart of %s (%s -> %s) in %ss",
                    service,
                    backend.name,
                    target,
                    delay,
                )

        # Run the scheduler in its own thread so the ACP control listener is not
        # blocked.
        threading.Thread(target=_do_restart, daemon=True).start()
