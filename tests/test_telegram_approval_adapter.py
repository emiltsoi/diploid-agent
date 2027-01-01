"""Fake-Bot-API tests for the T6 operator permission Telegram adapter."""

from __future__ import annotations

import json
import traceback
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import parse_qs

import httpx
import pytest

from diploid_agent.runtime.operator_permissions import (
    OperatorPermissionRequestSnapshot,
    OperatorPermissionTerminalState,
)
from diploid_agent.transport.telegram.approval_adapter import (
    TELEGRAM_APPROVAL_TEXT_LIMIT_UTF16,
    TelegramApprovalAdapter,
    TelegramApprovalAdapterError,
    TelegramApprovalRenderError,
    callback_acknowledgement_text,
)

TOKEN = "telegram-test-token"
OPERATOR_CHAT_ID = 111222333
OPERATOR_USER_ID = 444555666
EXPIRES_AT = datetime(2026, 12, 30, 6, 12, 44, tzinfo=timezone(timedelta(hours=8)))
DECIDED_AT = datetime(2026, 12, 30, 6, 10, 4, tzinfo=timezone(timedelta(hours=8)))


class FakeBotAPI:
    """httpx.MockTransport handler that records exact Bot API method calls."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.send_behaviors: list[str] = []
        self.edit_behaviors: list[str] = []
        self.send_message_id = 321

    def __call__(self, request: httpx.Request) -> httpx.Response:
        method = request.url.path.rsplit("/", 1)[-1]
        encoded = request.content.decode("utf-8")
        form = {
            key: values[-1] for key, values in parse_qs(encoded, keep_blank_values=True).items()
        }
        self.calls.append({"method": method, "form": form, "path": request.url.path})
        if method == "sendMessage":
            return self._response(request, "sendMessage", self.send_behaviors)
        if method == "editMessageText":
            return self._response(request, "editMessageText", self.edit_behaviors)
        return httpx.Response(
            404,
            json={"ok": False, "description": "unexpected method"},
            request=request,
        )

    def _response(
        self,
        request: httpx.Request,
        method: str,
        behaviors: list[str],
    ) -> httpx.Response:
        ordinal = sum(1 for call in self.calls if call["method"] == method) - 1
        behavior = behaviors[min(ordinal, len(behaviors) - 1)] if behaviors else "success"
        if behavior == "raise":
            raise httpx.ConnectError(f"connect failed while calling {request.url}", request=request)
        if behavior == "http_500":
            return httpx.Response(
                500,
                json={"ok": False, "description": "synthetic server failure"},
                request=request,
            )
        if behavior == "not_ok":
            return httpx.Response(
                200,
                json={"ok": False, "error_code": 400, "description": "synthetic rejection"},
                request=request,
            )
        if behavior == "invalid_json":
            return httpx.Response(200, content=b"not-json", request=request)
        if behavior == "not_modified":
            return httpx.Response(
                400,
                json={
                    "ok": False,
                    "error_code": 400,
                    "description": "Bad Request: message is not modified",
                },
                request=request,
            )
        if method == "sendMessage":
            if behavior == "missing_message_id":
                result: dict[str, Any] = {}
            elif behavior == "zero_message_id":
                result = {"message_id": 0}
            elif behavior == "bool_message_id":
                result = {"message_id": True}
            else:
                result = {"message_id": self.send_message_id}
            return httpx.Response(200, json={"ok": True, "result": result}, request=request)
        return httpx.Response(200, json={"ok": True, "result": True}, request=request)


@pytest.fixture
def adapter_factory():
    adapters: list[TelegramApprovalAdapter] = []

    def factory(api: FakeBotAPI, **overrides: Any) -> TelegramApprovalAdapter:
        overrides.setdefault("retry_delay_seconds", 0.0)
        adapter = TelegramApprovalAdapter(
            token=TOKEN,
            operator_chat_id=OPERATOR_CHAT_ID,
            operator_user_id=OPERATOR_USER_ID,
            transport=httpx.MockTransport(api),
            **overrides,
        )
        adapters.append(adapter)
        return adapter

    yield factory
    for adapter in adapters:
        adapter.close()


def make_snapshot(**overrides: Any) -> OperatorPermissionRequestSnapshot:
    data: dict[str, Any] = {
        "request_id": "req-test-123456",
        "fingerprint": "0123456789abcdef",
        "persona": "test-pilot",
        "substrate": "agy",
        "action_class": "read_file",
        "requested_path": "/tmp/requested.txt",
        "canonical_path": "/tmp/resolved.txt",
        "origin_chat_id": OPERATOR_CHAT_ID,
        "lane_class": "foreground_chat",
        "session_id": "session-1",
        "transport_generation": 1,
        "expires_at": EXPIRES_AT,
        "scope": "once",
        "allow_callback_data": "perm:v1:a:req-test-123456",
        "deny_callback_data": "perm:v1:d:req-test-123456",
        "telegram_message_id": 42,
        "authority_state": "pending",
        "acp_wire_outcome": "not_attempted",
        "telegram_render_state": "initial",
    }
    data.update(overrides)
    return OperatorPermissionRequestSnapshot(**data)


def make_terminal(**overrides: Any) -> OperatorPermissionTerminalState:
    data: dict[str, Any] = {
        "request_id": "req-test-123456",
        "authority_state": "approved_once",
        "acp_wire_outcome": "response_written",
        "terminal_at": DECIDED_AT,
        "decision": "allow_once",
        "reason": "operator_decision",
        "scope": "once",
    }
    data.update(overrides)
    return OperatorPermissionTerminalState(**data)


def send_prompt(adapter: TelegramApprovalAdapter, api: FakeBotAPI) -> tuple[int, dict[str, Any]]:
    message_id = adapter.send_prompt(make_snapshot())
    assert len(api.calls) == 1
    return message_id, api.calls[0]


def test_constructor_is_shape_only_and_makes_no_network_call(adapter_factory) -> None:
    api = FakeBotAPI()
    adapter = adapter_factory(api)

    assert adapter is not None
    assert api.calls == []


@pytest.mark.parametrize("token", [None, "", "   "])
def test_constructor_requires_nonempty_token(token: str | None) -> None:
    with pytest.raises(ValueError, match="token"):
        TelegramApprovalAdapter(
            token=token,  # type: ignore[arg-type]
            operator_chat_id=OPERATOR_CHAT_ID,
            operator_user_id=OPERATOR_USER_ID,
            transport=httpx.MockTransport(lambda request: httpx.Response(200, request=request)),
        )


def test_initial_prompt_exact_copy_keyboard_and_plain_text_shape(adapter_factory) -> None:
    api = FakeBotAPI()
    adapter = adapter_factory(api)

    message_id, call = send_prompt(adapter, api)

    assert message_id == 321
    assert call["method"] == "sendMessage"
    form = call["form"]
    assert form["chat_id"] == str(OPERATOR_CHAT_ID)
    assert form["text"] == (
        "PERMISSION REQUEST — test-pilot\n"
        "Action: read file once\n"
        'Resolved path: "/tmp/resolved.txt"\n'
        'Requested path: "/tmp/requested.txt"\n'
        "Lane: foreground chat\n"
        "Scope: once\n"
        "Session: session-1  Fingerprint: 0123456789ab\n"
        "Expires: 2026-12-30T06:12:44+08:00\n"
        "\n"
        "Allow once releases one approval for this exact read request.\n"
        "Deny refuses this request only; no standing rule is created.\n"
        "Aliases and symlinks are resolved before approval; if the requested spelling differs, "
        "both paths are shown.\n"
        "The model's explanation is not shown in v1."
    )
    assert "parse_mode" not in form
    assert "entities" not in form
    assert "link_preview_options" not in form
    keyboard = json.loads(form["reply_markup"])
    assert keyboard == {
        "inline_keyboard": [
            [{"text": "Allow once", "callback_data": "perm:v1:a:req-test-123456"}],
            [{"text": "Deny", "callback_data": "perm:v1:d:req-test-123456"}],
        ]
    }
    for row in keyboard["inline_keyboard"]:
        assert len(row) == 1
        assert len(row[0]["callback_data"].encode("utf-8")) <= 64


def test_initial_prompt_omits_requested_path_when_it_matches_resolved(adapter_factory) -> None:
    api = FakeBotAPI()
    adapter = adapter_factory(api)
    snapshot = make_snapshot(
        requested_path="/tmp/same.txt",
        canonical_path="/tmp/same.txt",
    )

    message_id = adapter.send_prompt(snapshot)

    assert message_id == 321
    text = api.calls[0]["form"]["text"]
    assert 'Resolved path: "/tmp/same.txt"' in text
    assert "Requested path:" not in text


def test_initial_prompt_escapes_newline_control_and_nonascii_paths_losslessly(
    adapter_factory,
) -> None:
    api = FakeBotAPI()
    adapter = adapter_factory(api)
    tricky = "/tmp/control\nline-\x01-é-😀.txt"
    snapshot = make_snapshot(requested_path=tricky, canonical_path=tricky)

    adapter.send_prompt(snapshot)

    text = api.calls[0]["form"]["text"]
    quoted = json.dumps(tricky, ensure_ascii=True)
    assert f"Resolved path: {quoted}\n" in text
    assert tricky not in text
    assert "\x01" not in text
    assert "é" not in text
    assert "😀" not in text
    assert "\\n" in quoted
    assert "\\u0001" in quoted
    assert "\\u00e9" in quoted


def test_session_hint_is_short_and_fingerprint_is_prefixed(adapter_factory) -> None:
    api = FakeBotAPI()
    adapter = adapter_factory(api)
    long_session = "session-abcdef1234567890"

    adapter.send_prompt(make_snapshot(session_id=long_session))

    text = api.calls[0]["form"]["text"]
    assert "Session: session-abcd  Fingerprint: 0123456789ab" in text
    assert long_session not in text
    assert "0123456789abcdef" not in text
    assert "req-test-123456" not in text
    assert "perm:v1:" not in text


def test_missing_session_omits_only_the_session_hint(adapter_factory) -> None:
    api = FakeBotAPI()
    adapter = adapter_factory(api)

    adapter.send_prompt(make_snapshot(session_id=None))

    text = api.calls[0]["form"]["text"]
    assert "Session:" not in text
    assert "Fingerprint: 0123456789ab" in text


def test_overlong_initial_render_fails_before_any_api_call(adapter_factory) -> None:
    api = FakeBotAPI()
    adapter = adapter_factory(api)
    snapshot = make_snapshot(canonical_path="/tmp/" + "a" * 3900)

    with pytest.raises(TelegramApprovalRenderError):
        adapter.send_prompt(snapshot)

    assert api.calls == []


def test_nonascii_persona_counts_honestly_toward_utf16_fit(adapter_factory) -> None:
    api = FakeBotAPI()
    adapter = adapter_factory(api)
    snapshot = make_snapshot(persona="test-pilot-" + "😀" * TELEGRAM_APPROVAL_TEXT_LIMIT_UTF16)

    with pytest.raises(TelegramApprovalRenderError):
        adapter.send_prompt(snapshot)

    assert api.calls == []


@pytest.mark.parametrize(
    "behavior",
    [
        "raise",
        "http_500",
        "not_ok",
        "invalid_json",
        "missing_message_id",
        "zero_message_id",
        "bool_message_id",
    ],
)
def test_initial_send_failure_is_single_attempt_and_sanitized(adapter_factory, behavior) -> None:
    api = FakeBotAPI()
    api.send_behaviors = [behavior, "success"]
    adapter = adapter_factory(api)

    with pytest.raises(TelegramApprovalAdapterError) as exc_info:
        adapter.send_prompt(make_snapshot())

    assert len(api.calls) == 1
    assert api.calls[0]["method"] == "sendMessage"
    assert TOKEN not in str(exc_info.value)
    rendered = "".join(traceback.format_exception(exc_info.type, exc_info.value, exc_info.tb))
    assert TOKEN not in rendered


def expected_terminal_text(decision_line: str, *suffix_lines: str) -> str:
    lines = [
        "PERMISSION REQUEST — test-pilot",
        decision_line,
        "Action: read file once",
        "Lane: foreground chat",
        'Resolved path: "/tmp/resolved.txt"',
        'Requested path: "/tmp/requested.txt"',
        "Fingerprint: 0123456789ab",
        *suffix_lines,
    ]
    return "\n".join(lines)


def apply_terminal(
    adapter: TelegramApprovalAdapter,
    api: FakeBotAPI,
    terminal: OperatorPermissionTerminalState,
    snapshot: OperatorPermissionRequestSnapshot | None = None,
) -> tuple[str, dict[str, Any]]:
    result = adapter.apply_terminal(snapshot or make_snapshot(), terminal)
    assert len(api.calls) == 1
    return result, api.calls[0]


def test_terminal_approved_written_exact_copy_and_keyboard_clearing_edit(adapter_factory) -> None:
    api = FakeBotAPI()
    adapter = adapter_factory(api)

    result, call = apply_terminal(adapter, api, make_terminal())

    assert result == "applied"
    assert call["method"] == "editMessageText"
    form = call["form"]
    assert form["chat_id"] == str(OPERATOR_CHAT_ID)
    assert form["message_id"] == "42"
    assert form["text"] == expected_terminal_text(
        "Decision: APPROVED ONCE",
        "Decided: 2026-12-30T06:10:04+08:00 by operator user 444555666",
        "ACP response: written to child transport",
        "Scope: once. No standing rule was created.",
    )
    assert json.loads(form["reply_markup"]) == {"inline_keyboard": []}
    assert "parse_mode" not in form
    assert not any(item["method"] == "sendMessage" for item in api.calls)


@pytest.mark.parametrize("outcome", ["write_failed", "not_applicable", "not_attempted"])
def test_terminal_approved_but_not_delivered_exact_copy(adapter_factory, outcome) -> None:
    api = FakeBotAPI()
    adapter = adapter_factory(api)
    terminal = make_terminal(acp_wire_outcome=outcome)

    result, call = apply_terminal(adapter, api, terminal)

    assert result == "applied"
    assert call["form"]["text"] == expected_terminal_text(
        "Decision: APPROVED ONCE — NOT DELIVERED",
        "Decided: 2026-12-30T06:10:04+08:00 by operator user 444555666",
        "ACP response: write failed or request no longer live",
        "The operator decision was recorded, but no reusable approval exists.",
    )


@pytest.mark.parametrize(
    ("variant", "child_line"),
    [
        ("denied_via_reject_once", "Child response: reject once"),
        ("denied_via_cancelled", "Child response: request cancelled"),
    ],
)
def test_terminal_denied_exact_copy_for_positive_response_variants(
    adapter_factory, variant, child_line
) -> None:
    api = FakeBotAPI()
    adapter = adapter_factory(api)
    terminal = make_terminal(
        authority_state="denied",
        decision="deny",
        decision_variant=variant,
    )

    result, call = apply_terminal(adapter, api, terminal)

    assert result == "applied"
    assert call["form"]["text"] == expected_terminal_text(
        "Decision: DENIED",
        "Decided: 2026-12-30T06:10:04+08:00 by operator user 444555666",
        "Scope: once. No standing rule was created.",
        child_line,
    )


@pytest.mark.parametrize("outcome", ["write_failed", "not_applicable", "not_attempted"])
def test_terminal_denied_without_written_response_makes_no_child_claim(
    adapter_factory, outcome
) -> None:
    api = FakeBotAPI()
    adapter = adapter_factory(api)
    terminal = make_terminal(
        authority_state="denied",
        acp_wire_outcome=outcome,
        decision="deny",
    )

    result, call = apply_terminal(adapter, api, terminal)

    assert result == "applied"
    text = call["form"]["text"]
    assert text == expected_terminal_text(
        "Decision: DENIED",
        "Decided: 2026-12-30T06:10:04+08:00 by operator user 444555666",
        "Scope: once. No standing rule was created.",
    )
    assert "Child response:" not in text


@pytest.mark.parametrize(
    "variant",
    [None, "approved_via_allow_once", "denied_via_typo"],
)
def test_terminal_denied_missing_or_inconsistent_variant_fails_before_edit(
    adapter_factory, variant
) -> None:
    api = FakeBotAPI()
    adapter = adapter_factory(api)
    terminal = make_terminal(
        authority_state="denied",
        decision="deny",
        decision_variant=variant,
    )

    result = adapter.apply_terminal(make_snapshot(), terminal)

    assert result == "render_failed"
    assert api.calls == []


def test_terminal_denied_variant_without_response_write_is_inconsistent(adapter_factory) -> None:
    api = FakeBotAPI()
    adapter = adapter_factory(api)
    terminal = make_terminal(
        authority_state="denied",
        acp_wire_outcome="write_failed",
        decision="deny",
        decision_variant="denied_via_reject_once",
    )

    result = adapter.apply_terminal(make_snapshot(), terminal)

    assert result == "render_failed"
    assert api.calls == []


def test_terminal_expired_exact_copy(adapter_factory) -> None:
    api = FakeBotAPI()
    adapter = adapter_factory(api)
    terminal = make_terminal(
        authority_state="expired",
        acp_wire_outcome="response_written",
        terminal_at=EXPIRES_AT,
        decision=None,
        reason="ttl_expired",
    )

    result, call = apply_terminal(adapter, api, terminal)

    assert result == "applied"
    assert call["form"]["text"] == expected_terminal_text(
        "Decision: EXPIRED — NO APPROVAL GRANTED",
        "Expired: 2026-12-30T06:12:44+08:00",
        "The request was not approved. A retry may appear if the agent still needs it.",
    )


@pytest.mark.parametrize("authority", ["cancelled_transport", "cancelled_shutdown"])
def test_terminal_transport_and_shutdown_cancellation_exact_copy(
    adapter_factory, authority
) -> None:
    api = FakeBotAPI()
    adapter = adapter_factory(api)
    terminal = make_terminal(
        authority_state=authority,
        acp_wire_outcome="not_applicable",
        decision=None,
        reason="transport_generation_cancelled",
    )

    result, call = apply_terminal(adapter, api, terminal)

    assert result == "applied"
    assert call["form"]["text"] == expected_terminal_text(
        "Decision: CANCELLED — HARNESS OR TRANSPORT ENDED",
        "The pending request did not survive restart or transport loss.",
        "No approval is reusable.",
    )


@pytest.mark.parametrize("authority", ["unavailable", "prompt_send_failed", "busy_suppressed"])
def test_terminal_failed_closed_categories_exact_copy(adapter_factory, authority) -> None:
    api = FakeBotAPI()
    adapter = adapter_factory(api)
    terminal = make_terminal(
        authority_state=authority,
        acp_wire_outcome="not_applicable",
        decision=None,
        reason="control_plane_failed",
    )

    result, call = apply_terminal(adapter, api, terminal)

    assert result == "applied"
    assert call["form"]["text"] == expected_terminal_text(
        "Decision: FAILED CLOSED — NO APPROVAL GRANTED",
        "The control plane could not complete the request safely.",
        "No approval was granted.",
    )


def test_terminal_requested_path_is_preserved_only_when_different(adapter_factory) -> None:
    api = FakeBotAPI()
    adapter = adapter_factory(api)
    same = make_snapshot(requested_path="/tmp/same.txt", canonical_path="/tmp/same.txt")

    result, call = apply_terminal(adapter, api, make_terminal(), same)

    assert result == "applied"
    text = call["form"]["text"]
    assert 'Resolved path: "/tmp/same.txt"' in text
    assert "Requested path:" not in text


def test_terminal_render_over_budget_fails_before_edit(adapter_factory) -> None:
    api = FakeBotAPI()
    adapter = adapter_factory(api)
    snapshot = make_snapshot(canonical_path="/tmp/" + "a" * 3900)

    result = adapter.apply_terminal(snapshot, make_terminal())

    assert result == "render_failed"
    assert api.calls == []


def test_terminal_first_failure_then_success_is_exactly_two_idempotent_edits(
    adapter_factory,
) -> None:
    api = FakeBotAPI()
    api.edit_behaviors = ["raise", "success"]
    adapter = adapter_factory(api)

    result = adapter.apply_terminal(make_snapshot(), make_terminal())

    assert result == "applied"
    assert [call["method"] for call in api.calls] == ["editMessageText", "editMessageText"]
    first = api.calls[0]["form"]
    second = api.calls[1]["form"]
    assert first == second
    assert json.loads(first["reply_markup"]) == {"inline_keyboard": []}


def test_terminal_repeated_failure_uses_at_most_two_edits_and_returns_render_failed(
    adapter_factory,
) -> None:
    api = FakeBotAPI()
    api.edit_behaviors = ["raise", "http_500", "success"]
    adapter = adapter_factory(api)

    result = adapter.apply_terminal(make_snapshot(), make_terminal())

    assert result == "render_failed"
    assert [call["method"] for call in api.calls] == ["editMessageText", "editMessageText"]
    assert not any(call["method"] == "sendMessage" for call in api.calls)


def test_terminal_message_not_modified_is_successful_idempotent_edit(adapter_factory) -> None:
    api = FakeBotAPI()
    api.edit_behaviors = ["not_modified"]
    adapter = adapter_factory(api)

    result = adapter.apply_terminal(make_snapshot(), make_terminal())

    assert result == "applied"
    assert [call["method"] for call in api.calls] == ["editMessageText"]


def test_terminal_mismatched_request_or_missing_message_id_fails_before_edit(
    adapter_factory,
) -> None:
    api = FakeBotAPI()
    adapter = adapter_factory(api)

    mismatched = adapter.apply_terminal(
        make_snapshot(),
        make_terminal(request_id="req-other-123456"),
    )
    missing_id = adapter.apply_terminal(
        make_snapshot(telegram_message_id=None),
        make_terminal(),
    )

    assert mismatched == "render_failed"
    assert missing_id == "render_failed"
    assert api.calls == []


@pytest.mark.parametrize(
    ("status", "decision", "expected"),
    [
        ("accepted", "allow_once", "Recorded: allow once"),
        ("accepted", "deny", "Recorded: deny"),
        ("already_terminal", None, "Already decided"),
        ("expired", None, "Expired"),
        ("forbidden", None, "Not authorized"),
        ("unknown", None, "Unknown or expired request"),
        ("transport_failure", None, "Decision not recorded"),
        ("unavailable", None, "Decision not recorded"),
    ],
)
def test_callback_acknowledgement_helper_exact_strings(status, decision, expected) -> None:
    assert callback_acknowledgement_text(status, decision=decision) == expected


def test_callback_acknowledgement_helper_fail_closed_for_inconsistent_accepted() -> None:
    assert callback_acknowledgement_text("accepted") == "Decision not recorded"
    assert callback_acknowledgement_text("accepted", decision="allow_always") == (
        "Decision not recorded"
    )


def test_c1_control_text_fails_closed_in_rendered_evidence(adapter_factory) -> None:
    api = FakeBotAPI()
    adapter = adapter_factory(api)

    with pytest.raises(TelegramApprovalRenderError, match="single-line text"):
        adapter.send_prompt(make_snapshot(persona="unsafe\u0085persona"))

    assert api.calls == []


@pytest.mark.parametrize("timeout", [0.0, -0.1, True, float("nan"), float("inf")])
def test_constructor_rejects_non_finite_or_nonpositive_timeouts(timeout: float) -> None:
    with pytest.raises(ValueError, match="timeout must be finite and positive"):
        TelegramApprovalAdapter(
            token=TOKEN,
            operator_chat_id=OPERATOR_CHAT_ID,
            operator_user_id=OPERATOR_USER_ID,
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"ok": True})),
            timeout=timeout,
        )


@pytest.mark.parametrize("delay", [-0.1, True, float("nan"), float("inf")])
def test_constructor_rejects_non_finite_or_negative_retry_delays(delay: float) -> None:
    with pytest.raises(ValueError, match="retry delay must be finite and nonnegative"):
        TelegramApprovalAdapter(
            token=TOKEN,
            operator_chat_id=OPERATOR_CHAT_ID,
            operator_user_id=OPERATOR_USER_ID,
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"ok": True})),
            retry_delay_seconds=delay,
        )


def test_adapter_public_surface_is_send_only(adapter_factory) -> None:
    api = FakeBotAPI()
    adapter = adapter_factory(api)

    assert sorted(name for name in dir(adapter) if not name.startswith("_")) == [
        "apply_terminal",
        "close",
        "from_config",
        "send_prompt",
    ]
    assert api.calls == []
