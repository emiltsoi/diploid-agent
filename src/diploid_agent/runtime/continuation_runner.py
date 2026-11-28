"""Harness-owned restart-continuation runner.

The wake queue only leases and orders work. This runner owns the continuation
lifecycle itself: validate the armed row, dedupe against the terminal journal,
execute deterministic probes harness-side, deliver the visible report, append
terminal evidence, and only then complete the wake. Model-shaped judgement is
not part of outcome selection.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from typing import Any

from diploid_agent._compat import safe_dir_name
from diploid_agent.config import Config
from diploid_agent.engine import TurnRequest
from diploid_agent.models import ChatResult, WakeEvent
from diploid_agent.runtime.continuation_journal import ContinuationJournal
from diploid_agent.runtime.continuation_probes import CONTINUATION_PROBE_NAMES
from diploid_agent.runtime.restart import (
    CONTINUATION_REPORT_SHAPE,
    CONTINUATION_WITNESSES,
    RESTART_CONTINUE_REASON,
)

logger = logging.getLogger(__name__)

_MIN_LEASE_REMAINING_SECONDS = 30.0
_PROBE_TIMEOUT_SECONDS = 5.0


class ContinuationRunner:
    """Execute armed ``restart_continue`` wake rows under harness ownership."""

    def __init__(
        self,
        *,
        config: Config,
        wake_queue: Any,
        continuation_journal: ContinuationJournal,
        outbox: Any,
        runtime_api: Any,
        incidents: Any,
        service_active_fn: Callable[[str], tuple[bool, dict[str, Any]]],
        child_engine_factory: Callable[[], Any],
        now_fn: Callable[[], float] = time.time,
    ) -> None:
        self._config = config
        self._wake_queue = wake_queue
        self._journal = continuation_journal
        self._outbox = outbox
        self._runtime_api = runtime_api
        self._incidents = incidents
        self._service_active_fn = service_active_fn
        self._child_engine_factory = child_engine_factory
        self._now = now_fn

    def run(self, row: WakeEvent) -> None:
        """Run one leased continuation row with per-chat serialization preserved."""
        manager = getattr(self._runtime_api, "instance_manager", None)
        if manager is None:
            self._run_serialized(row)
            return
        if not manager.acquire(row.chat_id):
            retry_after = row.payload.get("retry_after", 30.0)
            self._wake_queue.defer(row.id, retry_after=retry_after)
            return
        try:
            self._run_serialized(row)
        finally:
            manager.release(row.chat_id)

    def _run_serialized(self, row: WakeEvent) -> None:
        """Run one leased continuation row through its terminal lifecycle."""
        now = self._now()
        self._validate_row_state(row, now)
        expiry = row.payload["expiry"]
        if expiry <= now:
            self._close_expired(row, expiry, now)
            return

        terminal = self._journal.terminal_outcome(row.id)
        if terminal is not None:
            self._close_duplicate_visible(row, terminal)
            return

        lease_remaining = self._lease_remaining(row, now)
        if lease_remaining is not None and lease_remaining < _MIN_LEASE_REMAINING_SECONDS:
            # Do not start a bounded but multi-step lifecycle inside a lease that
            # is already nearly gone. Deferral is contention, not a failure.
            self._wake_queue.defer(row.id, retry_after=_MIN_LEASE_REMAINING_SECONDS)
            return

        started = time.monotonic()
        probes = self._execute_intent_probes(row)
        probe_outcome = (
            "cleared" if all(result["ok"] for result in probes.values()) else "escalated"
        )
        report_text, child_evidence = self._format_report_with_child(
            row, probe_outcome, probes, lease_remaining
        )
        outcome = probe_outcome if child_evidence["accepted"] else "escalated"
        if not child_evidence["accepted"]:
            report_text = self._render_report(row, outcome, probes)
            report_text += "\n- child_report: FAILED — " + child_evidence["detail"][:160]
        delivery = self._deliver_report(row, report_text)
        evidence = {
            "service": row.payload.get("service"),
            "witness": row.payload.get("witness"),
            "intent": row.payload.get("intent"),
            "probes": probes,
            "child_report": child_evidence,
            "probe_duration_ms": round((time.monotonic() - started) * 1000, 3),
            "report": {
                "shape": CONTINUATION_REPORT_SHAPE,
                "chars": len(report_text),
                "outcome": outcome,
            },
            "delivery": delivery,
            "lease_remaining_seconds": lease_remaining,
        }
        try:
            self._journal.append_terminal(
                row.id,
                outcome,
                chat_id=row.chat_id,
                restart_nonce=row.payload.get("restart_nonce"),
                evidence=evidence,
                now=self._now(),
            )
        except Exception:
            self._record_runner_incident(
                row,
                "evidence_failed",
                f"{row.payload.get('service')}: terminal evidence write failed for {row.id}",
            )
            raise
        # Completion is strictly after durable terminal evidence. If the process
        # dies in the seam before this line, a later lease expiry may duplicate the
        # visible report, but must never silently lose the outcome.
        self._wake_queue.complete(row.id)

    def _validate_row_state(self, row: WakeEvent, now: float) -> None:
        if row.reason != RESTART_CONTINUE_REASON:
            raise ValueError(f"continuation runner received wrong reason {row.reason!r}")
        if not row.ready:
            raise ValueError(f"continuation wake {row.id} is dormant; refusing execution")
        if row.scheduled_at > now:
            raise ValueError(f"continuation wake {row.id} is not due")
        if row.leased_until is not None and row.leased_until <= now:
            raise ValueError(f"continuation wake {row.id} lease expired before execution")
        if not isinstance(row.payload.get("service"), str) or not row.payload.get("service"):
            raise ValueError(f"continuation wake {row.id} has no service")
        if not isinstance(row.payload.get("restart_nonce"), str) or not row.payload.get(
            "restart_nonce"
        ):
            raise ValueError(f"continuation wake {row.id} has no restart nonce")
        if row.payload.get("witness") not in CONTINUATION_WITNESSES:
            raise ValueError(f"continuation wake {row.id} has invalid witness provenance")
        if not isinstance(row.payload.get("expiry"), (int, float)):
            raise TypeError(f"continuation wake {row.id} has no numeric expiry")

    def _lease_remaining(self, row: WakeEvent, now: float) -> float | None:
        if row.leased_until is None:
            return None
        return max(0.0, row.leased_until - now)

    def _close_expired(self, row: WakeEvent, expiry: float, now: float) -> None:
        try:
            self._journal.append_terminal(
                row.id,
                "expired",
                chat_id=row.chat_id,
                restart_nonce=row.payload.get("restart_nonce"),
                evidence={
                    "service": row.payload.get("service"),
                    "witness": row.payload.get("witness"),
                    "expiry": expiry,
                    "expired_before": "execution",
                    "validated_at": now,
                },
                now=now,
            )
        except Exception:
            self._record_runner_incident(
                row,
                "evidence_failed",
                f"{row.payload.get('service')}: expired evidence write failed for {row.id}",
            )
            raise
        self._wake_queue.complete(row.id)

    def _close_duplicate_visible(self, row: WakeEvent, terminal: dict[str, Any]) -> None:
        text = (
            f"[restart-continuation] duplicate suppressed for "
            f"{row.payload.get('service')}: terminal outcome "
            f"{terminal.get('outcome')} is already recorded for {row.id}."
        )
        self._deliver_report(row, text)
        self._wake_queue.complete(row.id)

    def dead_letter(self, row: WakeEvent, *, last_error: str | None = None) -> bool:
        """Own one quarantined continuation inline: escalation, then terminal evidence.

        Returns True when this call created the terminal ``dead_lettered`` row.
        Existing terminal evidence wins and never produces another logical
        escalation. The deterministic incident id is keyed by wake id, so a
        crash/retry seam may duplicate transport delivery but not the logical
        incident. The row is already quarantined/removed by the wake queue; this
        method never re-arms or re-fires it.
        """
        existing = self._journal.terminal_outcome(row.id)
        if existing is not None:
            return False
        service = row.payload.get("service")
        incident_id = f"restart-continuation-dead-letter-{row.id}"
        incident_created = False
        if self._incidents is not None and hasattr(self._incidents, "record_if_absent"):
            _incident, incident_created = self._incidents.record_if_absent(
                incident_id,
                plugin="self_management",
                phase="restart_continuation",
                error=f"{service}: continuation dead-lettered for {row.id}: {last_error or 'unknown'}",
                action="dead_lettered",
                chat_id=row.chat_id,
            )
        text = (
            f"[restart-continuation escalation] {service}: dead_lettered\n"
            f"- wake: {row.id}\n"
            f"- attempts: {row.attempts}\n"
            f"- error: {(last_error or 'unknown')[:160]}\n"
            "- no automatic re-fire will be attempted"
        )
        delivery = self._deliver_report(row, text)
        evidence = {
            "service": service,
            "witness": row.payload.get("witness"),
            "attempts": row.attempts,
            "last_error": last_error,
            "incident": {"id": incident_id, "created": incident_created},
            "delivery": delivery,
            "no_refire": True,
        }
        _terminal, created = self._journal.append_terminal(
            row.id,
            "dead_lettered",
            chat_id=row.chat_id,
            restart_nonce=row.payload.get("restart_nonce"),
            evidence=evidence,
            now=self._now(),
        )
        return created

    def reconcile_dead_letters(self, *, limit: int = 20) -> dict[str, int]:
        """Bounded backstop for quarantined continuation rows missing evidence."""
        counts = {"scanned": 0, "reconciled": 0, "already_terminal": 0, "errors": 0}
        rows = [
            row
            for row in self._wake_queue.quarantined()
            if row.get("reason") == RESTART_CONTINUE_REASON
        ]
        for data in rows[-limit:]:
            counts["scanned"] += 1
            wake_id = str(data.get("id") or "")
            if not wake_id:
                continue
            if self._journal.terminal_outcome(wake_id) is not None:
                counts["already_terminal"] += 1
                continue
            try:
                event = WakeEvent.from_dict(data)
                if self.dead_letter(event, last_error=data.get("last_error")):
                    counts["reconciled"] += 1
            except Exception:
                counts["errors"] += 1
                logger.warning(
                    "Failed to reconcile continuation dead letter %s", wake_id, exc_info=True
                )
        return counts

    def _execute_intent_probes(self, row: WakeEvent) -> dict[str, dict[str, Any]]:
        intent = row.payload.get("intent")
        probe_names = intent.get("probes") if isinstance(intent, dict) else None
        if not isinstance(probe_names, list) or not probe_names:
            return {
                "intent": {
                    "ok": False,
                    "detail": "missing or malformed continuation intent probes",
                    "evidence": {"intent": intent},
                }
            }
        results: dict[str, dict[str, Any]] = {}
        for name in probe_names:
            if name not in CONTINUATION_PROBE_NAMES:
                results[str(name)] = {
                    "ok": False,
                    "detail": "unknown continuation probe",
                    "evidence": {"probe": name},
                }
                continue
            started = time.monotonic()
            try:
                ok, detail, evidence = self._execute_probe(str(name), row)
            except Exception as exc:  # noqa: BLE001 — probe failure is evidence, never runner death
                ok, detail, evidence = False, f"probe raised: {exc}", {"exception": str(exc)}
            results[str(name)] = {
                "ok": ok,
                "detail": detail,
                "evidence": evidence,
                "duration_ms": round((time.monotonic() - started) * 1000, 3),
            }
        return results

    def _execute_probe(self, name: str, row: WakeEvent) -> tuple[bool, str, dict[str, Any]]:
        service = str(row.payload.get("service") or "")
        if name == "health_endpoint":
            return self._probe_health_endpoint()
        if name == "service_active":
            active, evidence = self._service_active_fn(service)
            return active, "service is active" if active else "service is not active", evidence
        if name == "mcp_tools_loaded":
            return self._probe_mcp_tools_loaded(row.chat_id)
        return False, "unknown continuation probe", {"probe": name}

    def _probe_health_endpoint(self) -> tuple[bool, str, dict[str, Any]]:
        host = self._config.harness.listen_host
        port = self._config.harness.listen_port
        url = f"http://{host}:{port}/health"
        try:
            import httpx
        except Exception as exc:  # noqa: BLE001
            return False, f"HTTP client unavailable: {exc}", {"url": url, "error": str(exc)}

        # The continuation is armed immediately at boot while uvicorn is still
        # finishing lifespan startup. Retry inside one small deterministic probe
        # budget instead of converting that startup race into a false escalation.
        deadline = time.monotonic() + _PROBE_TIMEOUT_SECONDS
        attempts = 0
        while True:
            attempts += 1
            try:
                response = httpx.get(url, timeout=1.0)
                try:
                    body = response.json()
                except Exception:  # noqa: BLE001
                    body = {"unparseable_body": response.text[:500]}
                status = body.get("status") if isinstance(body, dict) else None
                ok = response.status_code == 200 and status == "ok"
                if ok or time.monotonic() >= deadline:
                    detail = "health endpoint is ok" if ok else f"health endpoint status={status!r}"
                    return (
                        ok,
                        detail,
                        {
                            "url": url,
                            "status_code": response.status_code,
                            "body_status": status,
                            "components": body.get("components")
                            if isinstance(body, dict)
                            else None,
                            "attempts": attempts,
                            "timeout_seconds": _PROBE_TIMEOUT_SECONDS,
                        },
                    )
            except Exception as exc:  # noqa: BLE001
                if time.monotonic() >= deadline:
                    return (
                        False,
                        f"health endpoint unreachable: {exc}",
                        {
                            "url": url,
                            "error": str(exc),
                            "attempts": attempts,
                            "timeout_seconds": _PROBE_TIMEOUT_SECONDS,
                        },
                    )
            time.sleep(0.2)

    def _probe_mcp_tools_loaded(self, chat_id: str) -> tuple[bool, str, dict[str, Any]]:
        """Validate the harness-rendered MCP surface for the continuation chat.

        This is deliberately a harness-side configuration/loadability check: the
        continuation fires before any model invocation, so it cannot honestly
        inspect tools inside a child session that does not exist yet.
        """
        manager = getattr(self._runtime_api, "mcp", None)
        if manager is None:
            return False, "MCP manager unavailable", {"chat_id": chat_id}
        servers = manager.enabled_servers(chat_id)
        names = [str(server.get("name") or "") for server in servers]
        invalid = [
            server.get("name") or "<unnamed>"
            for server in servers
            if not server.get("name") or not server.get("command")
        ]
        ok = not invalid
        detail = (
            f"{len(names)} MCP server definition(s) render"
            if ok
            else "invalid MCP server definition(s): " + ", ".join(str(x) for x in invalid)
        )
        return (
            ok,
            detail,
            {
                "chat_id": chat_id,
                "rendered_servers": names,
                "invalid_servers": invalid,
                "semantics": "harness-rendered MCP surface",
            },
        )

    def _format_report_with_child(
        self,
        row: WakeEvent,
        outcome: str,
        probes: dict[str, dict[str, Any]],
        lease_remaining: float | None,
    ) -> tuple[str, dict[str, Any]]:
        """Format the bounded report in a fresh constrained child session.

        The child receives only machine-readable probe evidence. Its MCP surface
        is the explicitly enumerated empty list; it therefore has no restart,
        wake, memory, or mesh authority. Its output is validated mechanically and
        can never change the outcome except that malformed output forces
        escalation, as required by the design.
        """
        fallback = self._render_report(row, outcome, probes)
        probe_json = json.dumps({"outcome": outcome, "probes": probes}, sort_keys=True)
        if len(probe_json) > 5000:
            probe_json = probe_json[:4997] + "..."
        heading = (
            "[restart-continuation escalation]"
            if outcome == "escalated"
            else "[restart-continuation]"
        )
        prompt = (
            "Format one restart-continuation operator report. Return only the report text.\n"
            "Rules: maximum 1200 characters; first line must be exactly the requested heading "
            "plus service and outcome; include every probe name and whether it passed; do not "
            "use tools; do not restart anything; do not create wakes; do not add advice beyond "
            "the evidence.\n"
            f"Required heading: {heading} {row.payload.get('service')}: {outcome}\n"
            f"Machine-readable evidence: {probe_json}"
        )
        cwd = self._config.harness.sessions_root / "_restart_continuation" / safe_dir_name(row.id)
        lease_budget = lease_remaining if lease_remaining is not None else 300.0
        soft_timeout = min(60.0, max(5.0, lease_budget - 10.0))
        evidence: dict[str, Any] = {
            "mode": "constrained-child",
            "mcp_servers": [],
            "cwd": str(cwd),
            "soft_timeout": soft_timeout,
            "accepted": False,
        }
        engine = None
        try:
            engine = self._child_engine_factory()
            result = engine.prompt(
                TurnRequest(
                    prompt=prompt,
                    cwd=cwd,
                    model=self._config.engine.model,
                    mcp_servers=[],
                    soft_timeout=soft_timeout,
                    timeout=soft_timeout + 15.0,
                    chat_id=row.chat_id,
                    background=True,
                )
            )
            text = result.reply.strip()
            evidence.update(
                {
                    "model": result.model,
                    "session_id": result.session_id,
                    "stop_reason": result.stop_reason,
                    "timed_out": result.timed_out,
                    "cancelled": result.cancelled,
                    "chars": len(text),
                }
            )
            valid, detail = self._validate_child_report(
                text, row, outcome, probes, result.timed_out or result.cancelled or result.partial
            )
            evidence["accepted"] = valid
            evidence["detail"] = detail
            return (text, evidence) if valid else (fallback, evidence)
        except Exception as exc:  # noqa: BLE001 — child failure is escalation evidence
            evidence["detail"] = f"child formatting failed: {exc}"
            return fallback, evidence
        finally:
            close = getattr(engine, "close", None) if engine is not None else None
            if close is not None:
                try:
                    close()
                except Exception:
                    logger.warning("Failed to close continuation child engine", exc_info=True)

    def _validate_child_report(
        self,
        text: str,
        row: WakeEvent,
        outcome: str,
        probes: dict[str, dict[str, Any]],
        incomplete: bool,
    ) -> tuple[bool, str]:
        if incomplete:
            return False, "child report incomplete"
        if not text:
            return False, "child report missing"
        if len(text) > 1200:
            return False, "child report exceeds bounded length"
        heading = (
            "[restart-continuation escalation]"
            if outcome == "escalated"
            else "[restart-continuation]"
        )
        first = text.splitlines()[0] if text.splitlines() else ""
        if not first.startswith(f"{heading} {row.payload.get('service')}: {outcome}"):
            return False, "child report heading malformed"
        missing = [name for name in probes if name not in text]
        if missing:
            return False, "child report omits probe(s): " + ", ".join(missing)
        return True, "accepted"

    def _render_report(
        self,
        row: WakeEvent,
        outcome: str,
        probes: dict[str, dict[str, Any]],
    ) -> str:
        service = row.payload.get("service")
        heading = (
            "[restart-continuation escalation]"
            if outcome == "escalated"
            else "[restart-continuation]"
        )
        lines = [f"{heading} {service}: {outcome}"]
        for name, result in probes.items():
            mark = "ok" if result["ok"] else "FAILED"
            detail = str(result["detail"])
            if len(detail) > 160:
                detail = detail[:157] + "..."
            lines.append(f"- {name}: {mark} — {detail}")
        nonce = row.payload.get("restart_nonce")
        if nonce:
            lines.append(f"nonce: {nonce}")
        return "\n".join(lines)

    def _deliver_report(self, row: WakeEvent, text: str) -> dict[str, Any]:
        result = ChatResult(reply=text, transient=True)
        self._outbox._log_result_event(row.chat_id, result)
        self._outbox._deliver_chat_result(row.chat_id, result)
        return {
            "chat_id": row.chat_id,
            "event_logged": True,
            "outbox_delivery_enabled": bool(self._outbox._outbox_delivery_enabled),
            "delivered_at": self._now(),
        }

    def _record_runner_incident(self, row: WakeEvent, action: str, error: str) -> None:
        if self._incidents is None:
            return
        try:
            self._incidents.record(
                plugin="self_management",
                phase="restart_continuation",
                error=error,
                action=action,
                chat_id=row.chat_id,
            )
        except Exception:
            logger.warning("Failed to record continuation runner incident", exc_info=True)
