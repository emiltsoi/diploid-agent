"""Global append-only audit log for operator permission events.

The writer is deliberately narrower than a general event bus: rows are
schema-versioned, durable before acceptance, and accept only allowlisted scalar
evidence. Raw ACP payloads, secrets, file contents, exception text, and model
freeform text are not valid audit evidence.
"""

from __future__ import annotations

import json
import os
import re
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, get_args

from diploid_agent._compat import fsync_dir
from diploid_agent.sanitize import sanitize_json_value

PERMISSION_AUDIT_SCHEMA = "operator-permission-event/v1"
PERMISSION_AUDIT_FILENAME = "permission-events.jsonl"

PermissionAuditEvent = Literal[
    "request_received",
    "prompt_send_started",
    "prompt_sent",
    "prompt_send_failed",
    "decision_accepted",
    "decision_rejected",
    "decision_after_terminal",
    "response_sent",
    "response_send_failed",
    "terminal_render_applied",
    "terminal_render_failed",
    "expired",
    "cancelled_transport",
    "cancelled_shutdown",
    "suppressed_repeat",
]
PermissionAuthorityState = Literal[
    "received",
    "pending",
    "approved_once",
    "denied",
    "expired",
    "cancelled_transport",
    "cancelled_shutdown",
    "unavailable",
    "prompt_send_failed",
    "busy_suppressed",
]
PermissionAcpWireOutcome = Literal[
    "not_applicable",
    "not_attempted",
    "response_written",
    "write_failed",
    "unknown_after_restart",
]
PermissionTelegramRenderState = Literal[
    "initial",
    "terminal_applied",
    "render_failed",
    "stale_after_crash",
    "not_applicable",
]
PermissionLaneClass = Literal[
    "foreground_chat",
    "system_background",
    "continuation_or_resumed",
    "automation",
    "memory_background",
    "task_subagent",
    "unknown",
]

_PERMISSION_AUDIT_EVENTS = frozenset(get_args(PermissionAuditEvent))
_PERMISSION_AUTHORITY_STATES = frozenset(get_args(PermissionAuthorityState))
_PERMISSION_ACP_WIRE_OUTCOMES = frozenset(get_args(PermissionAcpWireOutcome))
_PERMISSION_TELEGRAM_RENDER_STATES = frozenset(get_args(PermissionTelegramRenderState))
_PERMISSION_LANE_CLASSES = frozenset(get_args(PermissionLaneClass))

# Evidence is additive only by deliberate schema change. Keep values scalar so
# a child-controlled request object can never be embedded wholesale.
_ALLOWED_EVIDENCE_KEYS = frozenset(
    {
        "action_class",
        "backend",
        "callback_query_id",
        "cancelled_at",
        "canonical_path",
        "decided_at",
        "decision",
        "decision_variant",
        "error_kind",
        "expires_at",
        "expired_at",
        "failure_kind",
        "operator_chat_id",
        "operator_user_id",
        "requested_path",
        "retry_count",
        "session_id",
        "substrate",
        "suppression_key",
        "telegram_message_id",
        "transport_generation",
    }
)
_PATH_EVIDENCE_KEYS = frozenset({"canonical_path", "requested_path"})
_TIMESTAMP_EVIDENCE_KEYS = frozenset({"cancelled_at", "decided_at", "expires_at", "expired_at"})
_INT_EVIDENCE_KEYS = frozenset(
    {
        "operator_chat_id",
        "operator_user_id",
        "retry_count",
        "telegram_message_id",
        "transport_generation",
    }
)
_CODE_EVIDENCE_KEYS = frozenset(
    {
        "action_class",
        "backend",
        "decision",
        "decision_variant",
        "error_kind",
        "failure_kind",
        "substrate",
    }
)
_STRING_EVIDENCE_KEYS = frozenset({"callback_query_id", "session_id", "suppression_key"})
_TEXT_EVIDENCE_KEYS = _PATH_EVIDENCE_KEYS | _TIMESTAMP_EVIDENCE_KEYS | _STRING_EVIDENCE_KEYS
_CODE_RE = re.compile(r"^[a-z0-9][a-z0-9_:-]{0,79}$")
_MAX_ID_TEXT_CHARS = 256
_MAX_PATH_TEXT_CHARS = 8192


def _require_text(value: str, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"permission audit {field} must be non-empty text")
    if len(value) > _MAX_ID_TEXT_CHARS:
        raise ValueError(f"permission audit {field} exceeds the bounded audit shape")
    if "\x00" in value:
        raise ValueError(f"permission audit {field} must not contain NUL")
    return value


def _validate_choice(value: str, allowed: frozenset[str], field: str) -> str:
    if value not in allowed:
        raise ValueError(f"unsupported permission audit {field}: {value!r}")
    return value


def _clean_text(value: str, *, field: str, limit: int) -> str:
    if len(value) > limit:
        raise ValueError(f"permission audit evidence {field} exceeds the bounded evidence shape")
    if "\x00" in value:
        raise ValueError(f"permission audit evidence {field} must not contain NUL")
    if field not in _PATH_EVIDENCE_KEYS and any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError(f"permission audit evidence {field} must not contain control text")
    return sanitize_json_value(value)


def _validate_evidence_semantics(key: str, value: Any) -> None:
    if key == "canonical_path" and isinstance(value, str) and not Path(value).is_absolute():
        raise ValueError("permission audit canonical_path must be absolute")
    if key == "action_class" and value != "read_file":
        raise ValueError("permission audit action_class must be 'read_file' in schema v1")
    if key == "backend" and value != "telegram":
        raise ValueError("permission audit backend must be 'telegram' in schema v1")
    if key == "decision" and value not in {"allow_once", "deny"}:
        raise ValueError("permission audit decision must be 'allow_once' or 'deny'")
    if key == "decision_variant" and value not in {
        "approved_via_allow_once",
        "denied_via_reject_once",
        "denied_via_cancelled",
    }:
        raise ValueError("unsupported permission audit decision_variant")
    if key in _TIMESTAMP_EVIDENCE_KEYS and isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"permission audit evidence {key} must be ISO-8601") from exc
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError(f"permission audit evidence {key} must be timezone-aware")


def _clean_evidence(evidence: dict[str, Any] | None) -> dict[str, Any]:
    if not evidence:
        return {}
    if any(not isinstance(key, str) for key in evidence):
        raise TypeError("permission audit evidence keys must be strings")
    unsupported = sorted(set(evidence) - _ALLOWED_EVIDENCE_KEYS)
    if unsupported:
        names = ", ".join(unsupported)
        raise ValueError(f"unsupported permission audit evidence keys: {names}")

    clean: dict[str, Any] = {}
    for key, value in evidence.items():
        if key in _TIMESTAMP_EVIDENCE_KEYS and isinstance(value, datetime):
            if value.tzinfo is None or value.utcoffset() is None:
                raise ValueError(f"permission audit evidence {key} must be timezone-aware")
            value = value.isoformat()
        elif key in _PATH_EVIDENCE_KEYS and isinstance(value, Path):
            value = str(value)

        if key in _INT_EVIDENCE_KEYS:
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"permission audit evidence {key} must be an integer")
            clean[key] = value
            continue
        if key in _CODE_EVIDENCE_KEYS:
            if not isinstance(value, str) or not _CODE_RE.fullmatch(value):
                raise ValueError(f"permission audit evidence {key} must be a bounded machine code")
            _validate_evidence_semantics(key, value)
            clean[key] = value
            continue
        if key in _TEXT_EVIDENCE_KEYS:
            if not isinstance(value, str):
                raise TypeError(f"permission audit evidence {key} must be text")
            _validate_evidence_semantics(key, value)
            limit = _MAX_PATH_TEXT_CHARS if key in _PATH_EVIDENCE_KEYS else _MAX_ID_TEXT_CHARS
            clean[key] = _clean_text(value, field=key, limit=limit)
            continue
        raise TypeError(f"permission audit evidence {key} must use its declared scalar type")
    return clean


class PermissionEventsLog:
    """Harness-global permission audit log with fail-closed durable appends.

    ``append_durable`` returns only after write, flush, file fsync, and parent
    directory fsync complete. Unlike the per-chat hot event stream, there is no
    in-memory acceptance path: a failed durable append propagates and no row is
    acknowledged to the caller.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path).expanduser()
        self._lock = threading.RLock()

    def append_durable(
        self,
        event: PermissionAuditEvent,
        *,
        request_id: str,
        fingerprint: str,
        persona: str,
        origin_chat_id: str | int,
        lane_class: PermissionLaneClass,
        authority_state: PermissionAuthorityState,
        acp_wire_outcome: PermissionAcpWireOutcome,
        telegram_render_state: PermissionTelegramRenderState,
        scope: str = "once",
        evidence: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Durably append one schema-versioned row and return it after fsync."""
        if scope != "once":
            raise ValueError("permission audit scope must be 'once' in schema v1")
        if isinstance(origin_chat_id, bool) or not isinstance(origin_chat_id, (str, int)):
            raise TypeError("permission audit origin_chat_id must be text or an integer")
        if isinstance(origin_chat_id, str):
            if not origin_chat_id.strip():
                raise ValueError("permission audit origin_chat_id must be non-empty")
            if len(origin_chat_id) > _MAX_ID_TEXT_CHARS:
                raise ValueError("permission audit origin_chat_id exceeds the bounded audit shape")

        clean_evidence = _clean_evidence(evidence)
        row: dict[str, Any] = {
            "schema": PERMISSION_AUDIT_SCHEMA,
            "event": _validate_choice(event, _PERMISSION_AUDIT_EVENTS, "event"),
            "timestamp": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "request_id": _require_text(request_id, "request_id"),
            "fingerprint": _require_text(fingerprint, "fingerprint"),
            "persona": _require_text(persona, "persona"),
            "origin_chat_id": sanitize_json_value(origin_chat_id),
            "lane_class": _validate_choice(lane_class, _PERMISSION_LANE_CLASSES, "lane_class"),
            "scope": scope,
            "authority_state": _validate_choice(
                authority_state, _PERMISSION_AUTHORITY_STATES, "authority_state"
            ),
            "acp_wire_outcome": _validate_choice(
                acp_wire_outcome, _PERMISSION_ACP_WIRE_OUTCOMES, "acp_wire_outcome"
            ),
            "telegram_render_state": _validate_choice(
                telegram_render_state,
                _PERMISSION_TELEGRAM_RENDER_STATES,
                "telegram_render_state",
            ),
        }
        if clean_evidence:
            row["evidence"] = clean_evidence

        line = (
            json.dumps(
                row,
                ensure_ascii=True,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            + "\n"
        )
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0)
            flags |= getattr(os, "O_NOFOLLOW", 0)
            fd = os.open(self.path, flags, 0o600)
            try:
                stream = os.fdopen(fd, "a", encoding="utf-8")
            except Exception:
                os.close(fd)
                raise
            with stream:
                stream.write(line)
                stream.flush()
                os.fsync(stream.fileno())
            fsync_dir(self.path.parent)
        return row
