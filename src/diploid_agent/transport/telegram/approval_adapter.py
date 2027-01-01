"""Send-only Telegram adapter for operator permission approval prompts."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from datetime import datetime
from typing import Any

import httpx

from diploid_agent.runtime.operator_permissions import (
    OperatorPermissionRequestSnapshot,
    OperatorPermissionTerminalState,
    TerminalRenderResult,
)
from diploid_agent.transport.telegram_format import utf16_len

TELEGRAM_APPROVAL_TEXT_LIMIT_UTF16 = 3800
_FINGERPRINT_HINT_CHARS = 12
_SESSION_HINT_CHARS = 12
_EDIT_ATTEMPTS = 2

_ACK_ACCEPT_ALLOW = "Recorded: allow once"
_ACK_ACCEPT_DENY = "Recorded: deny"
_ACK_ALREADY_TERMINAL = "Already decided"
_ACK_EXPIRED = "Expired"
_ACK_FORBIDDEN = "Not authorized"
_ACK_UNKNOWN = "Unknown or expired request"
_ACK_NOT_RECORDED = "Decision not recorded"


class TelegramApprovalAdapterError(RuntimeError):
    """Sanitized Telegram approval adapter failure."""


class TelegramApprovalRenderError(TelegramApprovalAdapterError):
    """Lossless operator prompt evidence cannot be represented safely."""


def _render_error(message: str) -> TelegramApprovalRenderError:
    return TelegramApprovalRenderError(message)


def _single_line_text(value: object, field: str, *, required: bool = True) -> str | None:
    if value is None:
        if required:
            raise _render_error(f"operator permission {field} is missing")
        return None
    if not isinstance(value, str) or not value:
        raise _render_error(f"operator permission {field} is invalid")
    if any(ord(ch) < 32 or ord(ch) == 127 or 0x80 <= ord(ch) <= 0x9F for ch in value):
        raise _render_error(f"operator permission {field} is not single-line text")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise _render_error(f"operator permission {field} is not valid Unicode text") from exc
    return value


def _machine_hint(value: object, field: str, length: int) -> str:
    text = _single_line_text(value, field)
    if text is None:
        raise _render_error(f"operator permission {field} is missing")
    if any(ch.isspace() for ch in text):
        raise _render_error(f"operator permission {field} is not a bounded hint")
    return text[:length]


def _short_hint(value: object, field: str, length: int) -> str:
    text = _single_line_text(value, field)
    if text is None:
        raise _render_error(f"operator permission {field} is missing")
    return text[:length]


def _iso_seconds(value: object, field: str) -> str:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise _render_error(f"operator permission {field} must be timezone-aware")
    return value.isoformat(timespec="seconds")


def _quoted_path(value: object, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise _render_error(f"operator permission {field} is invalid")
    return json.dumps(value, ensure_ascii=True)


def _path_lines(snapshot: OperatorPermissionRequestSnapshot) -> list[str]:
    lines = [f"Resolved path: {_quoted_path(snapshot.canonical_path, 'canonical path')}"]
    if snapshot.requested_path != snapshot.canonical_path:
        lines.append(f"Requested path: {_quoted_path(snapshot.requested_path, 'requested path')}")
    return lines


def _validate_snapshot_shape(snapshot: OperatorPermissionRequestSnapshot) -> None:
    if type(snapshot) is not OperatorPermissionRequestSnapshot:
        raise _render_error("operator permission request evidence has an invalid shape")
    if snapshot.action_class != "read_file":
        raise _render_error("operator permission action is unsupported")
    if snapshot.lane_class != "foreground_chat":
        raise _render_error("operator permission lane is unsupported")
    if snapshot.scope != "once":
        raise _render_error("operator permission scope is unsupported")
    _single_line_text(snapshot.persona, "persona")
    if snapshot.session_id is not None:
        _single_line_text(snapshot.session_id, "session hint")
    _machine_hint(snapshot.fingerprint, "fingerprint", _FINGERPRINT_HINT_CHARS)


def _check_fit(text: str) -> str:
    try:
        length = utf16_len(text)
    except UnicodeEncodeError as exc:
        raise _render_error("operator permission render is not valid UTF-16 text") from exc
    if length > TELEGRAM_APPROVAL_TEXT_LIMIT_UTF16:
        raise _render_error("operator permission render exceeds the lossless Telegram budget")
    return text


def _session_fingerprint_line(snapshot: OperatorPermissionRequestSnapshot) -> str:
    fingerprint = _machine_hint(snapshot.fingerprint, "fingerprint", _FINGERPRINT_HINT_CHARS)
    if snapshot.session_id is None:
        return f"Fingerprint: {fingerprint}"
    session = _short_hint(snapshot.session_id, "session hint", _SESSION_HINT_CHARS)
    return f"Session: {session}  Fingerprint: {fingerprint}"


def render_initial_prompt(snapshot: OperatorPermissionRequestSnapshot) -> str:
    """Render the exact v3 initial plain-text approval prompt shape."""
    _validate_snapshot_shape(snapshot)
    persona = _single_line_text(snapshot.persona, "persona")
    if persona is None:
        raise _render_error("operator permission persona is missing")
    lines = [
        f"PERMISSION REQUEST — {persona}",
        "Action: read file once",
        *_path_lines(snapshot),
        "Lane: foreground chat",
        "Scope: once",
        _session_fingerprint_line(snapshot),
        f"Expires: {_iso_seconds(snapshot.expires_at, 'expiry')}",
        "",
        "Allow once releases one approval for this exact read request.",
        "Deny refuses this request only; no standing rule is created.",
        (
            "Aliases and symlinks are resolved before approval; if the requested spelling "
            "differs, both paths are shown."
        ),
        "The model's explanation is not shown in v1.",
    ]
    return _check_fit("\n".join(lines))


def _terminal_base_lines(
    snapshot: OperatorPermissionRequestSnapshot,
    decision_line: str,
) -> list[str]:
    _validate_snapshot_shape(snapshot)
    persona = _single_line_text(snapshot.persona, "persona")
    if persona is None:
        raise _render_error("operator permission persona is missing")
    fingerprint = _machine_hint(snapshot.fingerprint, "fingerprint", _FINGERPRINT_HINT_CHARS)
    return [
        f"PERMISSION REQUEST — {persona}",
        decision_line,
        "Action: read file once",
        "Lane: foreground chat",
        *_path_lines(snapshot),
        f"Fingerprint: {fingerprint}",
    ]


def _validate_terminal_shape(
    snapshot: OperatorPermissionRequestSnapshot,
    terminal: OperatorPermissionTerminalState,
) -> None:
    if type(terminal) is not OperatorPermissionTerminalState:
        raise _render_error("operator permission terminal evidence has an invalid shape")
    if terminal.request_id != snapshot.request_id:
        raise _render_error("operator permission terminal evidence does not match the prompt")
    if terminal.scope != "once":
        raise _render_error("operator permission terminal scope is unsupported")
    _iso_seconds(terminal.terminal_at, "terminal timestamp")


def render_terminal_prompt(
    snapshot: OperatorPermissionRequestSnapshot,
    terminal: OperatorPermissionTerminalState,
    *,
    operator_user_id: int,
) -> str:
    """Render the exact v3 terminal edit shape without guessing wire evidence."""
    _validate_terminal_shape(snapshot, terminal)
    decided = (
        f"Decided: {_iso_seconds(terminal.terminal_at, 'terminal timestamp')} "
        f"by operator user {operator_user_id}"
    )
    state = terminal.authority_state
    outcome = terminal.acp_wire_outcome

    if state == "approved_once":
        if terminal.decision != "allow_once":
            raise _render_error("approved terminal evidence is inconsistent")
        if outcome == "response_written":
            lines = _terminal_base_lines(snapshot, "Decision: APPROVED ONCE") + [
                decided,
                "ACP response: written to child transport",
                "Scope: once. No standing rule was created.",
            ]
        elif outcome in {"write_failed", "not_applicable", "not_attempted"}:
            lines = _terminal_base_lines(snapshot, "Decision: APPROVED ONCE — NOT DELIVERED") + [
                decided,
                "ACP response: write failed or request no longer live",
                "The operator decision was recorded, but no reusable approval exists.",
            ]
        else:
            raise _render_error("approved terminal wire evidence is unsupported")
    elif state == "denied":
        if terminal.decision != "deny":
            raise _render_error("denied terminal evidence is inconsistent")
        lines = _terminal_base_lines(snapshot, "Decision: DENIED") + [
            decided,
            "Scope: once. No standing rule was created.",
        ]
        if outcome == "response_written":
            variant_lines = {
                "denied_via_reject_once": "Child response: reject once",
                "denied_via_cancelled": "Child response: request cancelled",
            }
            child_line = variant_lines.get(terminal.decision_variant or "")
            if child_line is None:
                raise _render_error("denied terminal response variant evidence is missing")
            lines.append(child_line)
        elif outcome in {"write_failed", "not_applicable", "not_attempted"}:
            if terminal.decision_variant is not None:
                raise _render_error("denied terminal response variant evidence is inconsistent")
        else:
            raise _render_error("denied terminal wire evidence is unsupported")
    elif state == "expired":
        if terminal.decision is not None:
            raise _render_error("expired terminal evidence is inconsistent")
        lines = _terminal_base_lines(snapshot, "Decision: EXPIRED — NO APPROVAL GRANTED") + [
            f"Expired: {_iso_seconds(terminal.terminal_at, 'terminal timestamp')}",
            "The request was not approved. A retry may appear if the agent still needs it.",
        ]
    elif state in {"cancelled_transport", "cancelled_shutdown"}:
        if terminal.decision is not None:
            raise _render_error("cancelled terminal evidence is inconsistent")
        lines = _terminal_base_lines(
            snapshot, "Decision: CANCELLED — HARNESS OR TRANSPORT ENDED"
        ) + [
            "The pending request did not survive restart or transport loss.",
            "No approval is reusable.",
        ]
    elif state in {"unavailable", "prompt_send_failed", "busy_suppressed"}:
        if terminal.decision is not None:
            raise _render_error("failed-closed terminal evidence is inconsistent")
        lines = _terminal_base_lines(snapshot, "Decision: FAILED CLOSED — NO APPROVAL GRANTED") + [
            "The control plane could not complete the request safely.",
            "No approval was granted.",
        ]
    else:
        raise _render_error("operator permission terminal authority is unsupported")
    return _check_fit("\n".join(lines))


def callback_acknowledgement_text(status: object, *, decision: object = None) -> str:
    """Map authoritative decision/transport status evidence to exact terse ack copy."""
    status_value = getattr(status, "status", status)
    decision_value = decision if decision is not None else getattr(status, "decision", None)
    if status_value == "accepted":
        if decision_value == "allow_once":
            return _ACK_ACCEPT_ALLOW
        if decision_value == "deny":
            return _ACK_ACCEPT_DENY
        return _ACK_NOT_RECORDED
    if status_value == "already_terminal":
        return _ACK_ALREADY_TERMINAL
    if status_value == "expired":
        return _ACK_EXPIRED
    if status_value == "forbidden":
        return _ACK_FORBIDDEN
    if status_value == "unknown":
        return _ACK_UNKNOWN
    return _ACK_NOT_RECORDED


class TelegramApprovalAdapter:
    """Send-only Bot API adapter behind the coordinator's narrow channel seam."""

    def __init__(
        self,
        *,
        token: str,
        operator_chat_id: int,
        operator_user_id: int,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
        timeout: float = 10.0,
        retry_delay_seconds: float = 0.2,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not isinstance(token, str) or not token.strip():
            raise ValueError("Telegram approval adapter requires a non-empty token")
        if (
            isinstance(operator_chat_id, bool)
            or not isinstance(operator_chat_id, int)
            or operator_chat_id == 0
        ):
            raise ValueError("Telegram approval adapter requires a nonzero operator chat id")
        if (
            isinstance(operator_user_id, bool)
            or not isinstance(operator_user_id, int)
            or operator_user_id == 0
        ):
            raise ValueError("Telegram approval adapter requires a nonzero operator user id")
        if client is not None and transport is not None:
            raise ValueError("provide either an httpx client or transport, not both")
        if isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Telegram approval timeout must be finite and positive")
        if (
            isinstance(retry_delay_seconds, bool)
            or not math.isfinite(retry_delay_seconds)
            or retry_delay_seconds < 0
        ):
            raise ValueError("terminal retry delay must be finite and nonnegative")
        if not callable(sleep):
            raise TypeError("terminal retry sleep must be callable")
        self._operator_chat_id = operator_chat_id
        self._operator_user_id = operator_user_id
        self._base_url = f"https://api.telegram.org/bot{token}"
        self._retry_delay_seconds = retry_delay_seconds
        self._sleep = sleep
        if client is None:
            kwargs: dict[str, Any] = {"timeout": timeout}
            if transport is not None:
                kwargs["transport"] = transport
            client = httpx.Client(**kwargs)
        self._client = client
        self._closed = False

    @classmethod
    def from_config(cls, config: Any, **overrides: Any) -> TelegramApprovalAdapter:
        """Construct the production adapter from the merged harness config without probing."""
        operator_config = config.harness.operator_permissions
        return cls(
            token=config.harness.telegram.token or "",
            operator_chat_id=operator_config.operator_chat_id,
            operator_user_id=operator_config.operator_user_id,
            **overrides,
        )

    def close(self) -> None:
        """Close the Bot API client after coordinator terminal rendering has stopped."""
        if self._closed:
            return
        self._closed = True
        self._client.close()

    def _validate_configured_chat(self, snapshot: OperatorPermissionRequestSnapshot) -> None:
        if snapshot.origin_chat_id != self._operator_chat_id:
            raise _render_error("operator permission prompt belongs to a different chat")

    def _api_error(self, method: str, kind: str) -> TelegramApprovalAdapterError:
        error = TelegramApprovalAdapterError(f"Telegram approval {method} failed: {kind}")
        error.__suppress_context__ = True
        return error

    def _post_bot_api(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if method not in {"sendMessage", "editMessageText"}:
            raise self._api_error(method, "unsupported_method")
        try:
            response = self._client.post(f"{self._base_url}/{method}", data=params)
        except Exception:  # noqa: BLE001 - raw client errors can carry the tokenized URL
            raise self._api_error(method, "request_failed") from None

        body: dict[str, Any] | None
        try:
            parsed = response.json()
        except Exception:  # noqa: BLE001 - malformed fake/API JSON is sanitized evidence
            parsed = None
        body = parsed if isinstance(parsed, dict) else None
        description = str(body.get("description", "")).lower() if body is not None else ""
        if (
            method == "editMessageText"
            and response.status_code == 400
            and "message" in description
            and "not modified" in description
        ):
            return {"ok": True, "result": True}
        if response.status_code < 200 or response.status_code >= 300:
            raise self._api_error(method, f"http_{response.status_code}") from None
        if body is None:
            raise self._api_error(method, "invalid_response") from None
        if body.get("ok") is not True:
            raise self._api_error(method, "not_ok") from None
        return body

    @staticmethod
    def _validate_callback_data(snapshot: OperatorPermissionRequestSnapshot) -> None:
        for value in (snapshot.allow_callback_data, snapshot.deny_callback_data):
            if not isinstance(value, str) or not value:
                raise _render_error("operator permission callback data is invalid")
            try:
                byte_length = len(value.encode("utf-8"))
            except UnicodeEncodeError as exc:
                raise _render_error("operator permission callback data is not valid text") from exc
            if byte_length > 64:
                raise _render_error("operator permission callback data exceeds the Telegram limit")

    def send_prompt(self, snapshot: OperatorPermissionRequestSnapshot) -> int:
        """Send exactly one non-retried initial approval prompt."""
        self._validate_configured_chat(snapshot)
        text = render_initial_prompt(snapshot)
        self._validate_callback_data(snapshot)
        keyboard = {
            "inline_keyboard": [
                [{"text": "Allow once", "callback_data": snapshot.allow_callback_data}],
                [{"text": "Deny", "callback_data": snapshot.deny_callback_data}],
            ]
        }
        body = self._post_bot_api(
            "sendMessage",
            {
                "chat_id": self._operator_chat_id,
                "text": text,
                "reply_markup": json.dumps(keyboard, separators=(",", ":")),
            },
        )
        result = body.get("result")
        message_id = result.get("message_id") if isinstance(result, dict) else None
        if isinstance(message_id, bool) or not isinstance(message_id, int) or message_id <= 0:
            raise self._api_error("sendMessage", "invalid_message_id")
        return message_id

    def apply_terminal(
        self,
        snapshot: OperatorPermissionRequestSnapshot,
        terminal: OperatorPermissionTerminalState,
    ) -> TerminalRenderResult:
        """Edit the original prompt terminally, retrying an identical edit at most once."""
        try:
            self._validate_configured_chat(snapshot)
            text = render_terminal_prompt(
                snapshot,
                terminal,
                operator_user_id=self._operator_user_id,
            )
            message_id = snapshot.telegram_message_id
            if isinstance(message_id, bool) or not isinstance(message_id, int) or message_id <= 0:
                raise _render_error("operator permission prompt message id is invalid")
            params = {
                "chat_id": self._operator_chat_id,
                "message_id": message_id,
                "text": text,
                "reply_markup": json.dumps({"inline_keyboard": []}, separators=(",", ":")),
            }
            for attempt in range(_EDIT_ATTEMPTS):
                try:
                    self._post_bot_api("editMessageText", params)
                except TelegramApprovalAdapterError:
                    if attempt + 1 < _EDIT_ATTEMPTS:
                        self._sleep(self._retry_delay_seconds)
                    continue
                return "applied"
        except Exception:  # noqa: BLE001 - render evidence must never alter authority
            return "render_failed"
        return "render_failed"
