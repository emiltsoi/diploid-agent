"""Poller-side interception for operator permission callback queries."""

from __future__ import annotations

import logging
import re
from typing import Any, Literal

from diploid_agent.transport.telegram.approval_adapter import callback_acknowledgement_text
from diploid_agent.transport.telegram.models import ChatInput

logger = logging.getLogger("telegram_poll")

_PERMISSION_PREFIX = "perm:v1:"
_PERMISSION_DATA = re.compile(r"^perm:v1:([ad]):([A-Za-z0-9_-]{8,128})$")

_RESPONSE_KEYS = frozenset({"status", "request_id", "authority_state", "decision"})
_RESPONSE_STATUSES = frozenset(
    {
        "accepted",
        "already_terminal",
        "expired",
        "unknown",
        "forbidden",
        "unavailable",
    }
)
_RESPONSE_AUTHORITY_STATES = frozenset(
    {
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
    }
)
_RESPONSE_DECISIONS = frozenset({"allow_once", "deny"})

PermissionAction = Literal["allow_once", "deny"]


def _is_permission_namespace(text: object) -> bool:
    """Whether text reserves the permission callback namespace."""
    return isinstance(text, str) and text.startswith(_PERMISSION_PREFIX)


def _parse_permission_callback_data(data: object) -> tuple[PermissionAction, str] | None:
    """Parse exactly versioned permission callback data, or return None."""
    if not isinstance(data, str):
        return None
    match = _PERMISSION_DATA.fullmatch(data)
    if match is None:
        return None
    action: PermissionAction = "allow_once" if match.group(1) == "a" else "deny"
    return action, match.group(2)


def _strict_int(value: object) -> int | None:
    """Return an integer identity only for real ints, never bools or coercible text."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _valid_callback_query_id(value: object) -> bool:
    """Match the ingress schema's bounded single-line callback id evidence."""
    if not isinstance(value, str) or not value or len(value) > 256:
        return False
    return not any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


def _parse_decision_response(
    body: object,
    *,
    request_id: str,
    action: PermissionAction,
) -> tuple[str, str | None] | None:
    """Validate the privacy-bounded ingress response shape without retaining it."""
    if not isinstance(body, dict) or set(body) != _RESPONSE_KEYS:
        return None
    status_value = body["status"]
    if not isinstance(status_value, str) or status_value not in _RESPONSE_STATUSES:
        return None
    if body["request_id"] != request_id:
        return None
    authority_state = body["authority_state"]
    if authority_state is not None and (
        not isinstance(authority_state, str) or authority_state not in _RESPONSE_AUTHORITY_STATES
    ):
        return None
    decision = body["decision"]
    if decision is not None and (
        not isinstance(decision, str) or decision not in _RESPONSE_DECISIONS
    ):
        return None
    if status_value == "accepted":
        expected_authority = "approved_once" if action == "allow_once" else "denied"
        if decision != action or authority_state != expected_authority:
            return None
    return status_value, decision


class TelegramPermissionCallbackMixin:
    """Consume permission callbacks before ask state, commands, or user turns."""

    def _operator_permissions_enabled_for_telegram(self) -> bool:
        operator_config = getattr(self, "_operator_permissions", None)
        return (
            getattr(operator_config, "enabled", False) is True
            and getattr(operator_config, "backend", None) == "telegram"
        )

    def _operator_identity_matches(self, chat_input: ChatInput) -> bool:
        operator_config = getattr(self, "_operator_permissions", None)
        expected_chat_id = _strict_int(getattr(operator_config, "operator_chat_id", None))
        expected_user_id = _strict_int(getattr(operator_config, "operator_user_id", None))
        actual_chat_id = _strict_int(chat_input.chat_id)
        actual_user_id = _strict_int(chat_input.callback_user_id)
        if not expected_chat_id or not expected_user_id or not actual_chat_id or not actual_user_id:
            return False
        return actual_chat_id == expected_chat_id and actual_user_id == expected_user_id

    @staticmethod
    def _permission_decision_body(
        chat_input: ChatInput,
        *,
        request_id: str,
        action: PermissionAction,
    ) -> dict[str, Any] | None:
        """Build strict decision evidence, returning None when any evidence is invalid."""
        telegram_message_id = _strict_int(chat_input.message_id)
        operator_chat_id = _strict_int(chat_input.chat_id)
        operator_user_id = _strict_int(chat_input.callback_user_id)
        callback_query_id = chat_input.callback_query_id
        if telegram_message_id is None or telegram_message_id <= 0:
            return None
        if not operator_chat_id or not operator_user_id:
            return None
        if not _valid_callback_query_id(callback_query_id):
            return None
        if not isinstance(callback_query_id, str):
            return None
        return {
            "schema": "operator-permission-decision/v1",
            "request_id": request_id,
            "action": action,
            "scope": "once",
            "operator_chat_id": operator_chat_id,
            "operator_user_id": operator_user_id,
            "telegram_message_id": telegram_message_id,
            "callback_query_id": callback_query_id,
        }

    def _post_permission_decision(
        self,
        body: dict[str, Any],
        *,
        request_id: str,
        action: PermissionAction,
    ) -> tuple[str, bool]:
        """Post decision evidence and return ``(acknowledgement, may_clear_keyboard)``."""
        not_recorded = callback_acknowledgement_text("transport_failure")
        if not self.harness_url or not self._api_key:
            return not_recorded, False
        url = f"{self.harness_url.rstrip('/')}/permissions/decisions"
        try:
            response = self.client.post(
                url,
                json=body,
                headers={"X-API-Key": self._api_key},
                timeout=self._permission_decision_timeout,
            )
        except Exception as exc:  # noqa: BLE001 - exception text can contain request detail
            logger.warning(
                "Operator permission decision post failed: %s",
                type(exc).__name__,
            )
            return not_recorded, False

        try:
            response_body = response.json()
        except Exception as exc:  # noqa: BLE001 - exception text can contain response detail
            logger.warning(
                "Operator permission decision response was not JSON: %s",
                type(exc).__name__,
            )
            return not_recorded, False

        parsed = _parse_decision_response(response_body, request_id=request_id, action=action)
        if parsed is None:
            logger.warning("Operator permission decision response was malformed or mismatched")
            return not_recorded, False
        status_value, decision = parsed

        status_code = getattr(response, "status_code", 200)
        if status_code != 200 and not (status_code == 503 and status_value == "unavailable"):
            logger.warning(
                "Operator permission decision ingress returned non-authoritative HTTP %s",
                status_code,
            )
            return not_recorded, False

        acknowledgement = callback_acknowledgement_text(status_value, decision=decision)
        return acknowledgement, status_value == "accepted"

    def _answer_permission_callback(self, chat_input: ChatInput, text: str) -> None:
        callback_query_id = chat_input.callback_query_id
        if isinstance(callback_query_id, str) and callback_query_id:
            self._answer_callback_query(callback_query_id, text=text)

    def _handle_permission_callback(self, chat_input: ChatInput) -> bool:
        """Consume a permission-namespace input. Return True when consumed."""
        if not _is_permission_namespace(chat_input.text):
            return False

        if chat_input.callback_query_id is None:
            logger.debug(
                "Consumed non-callback text solely because it uses the reserved "
                "operator permission namespace"
            )

        clear_keyboard = False
        parsed = _parse_permission_callback_data(chat_input.text)
        if parsed is None:
            acknowledgement = callback_acknowledgement_text("unknown")
        else:
            action, request_id = parsed
            if not self._operator_permissions_enabled_for_telegram():
                acknowledgement = callback_acknowledgement_text("unknown")
            elif not self._operator_identity_matches(chat_input):
                acknowledgement = callback_acknowledgement_text("forbidden")
            else:
                body = self._permission_decision_body(
                    chat_input,
                    request_id=request_id,
                    action=action,
                )
                if body is None:
                    acknowledgement = callback_acknowledgement_text("unknown")
                else:
                    acknowledgement, clear_keyboard = self._post_permission_decision(
                        body,
                        request_id=request_id,
                        action=action,
                    )

        self._answer_permission_callback(chat_input, acknowledgement)
        if clear_keyboard:
            self._clear_inline_keyboard(chat_input.chat_id, chat_input.message_id)
        return True
