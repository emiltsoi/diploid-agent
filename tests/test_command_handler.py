"""Tests for CommandHandler's HTTP fallback: {chat_id} path templating."""

import httpx

from diploid_agent.transport.command_handler import CommandHandler


def _handler_with_mock_client() -> tuple[CommandHandler, list[httpx.Request]]:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"reply": "ok"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    return (
        CommandHandler(harness_url="http://harness", api_key="k", client=client),
        requests,
    )


def test_post_substitutes_chat_id_placeholder_in_path():
    handler, requests = _handler_with_mock_client()
    result = handler.call(
        method="new_session",
        chat_id="42",
        http_path="/new/{chat_id}",
    )
    assert result == {"reply": "ok"}
    assert requests[0].url.path == "/new/42"
    assert requests[0].method == "POST"


def test_get_substitutes_chat_id_placeholder_in_path():
    handler, requests = _handler_with_mock_client()
    handler.call(
        method="status",
        chat_id="42",
        http_path="/status/{chat_id}",
        http_method="GET",
    )
    assert requests[0].url.path == "/status/42"


def test_patch_and_delete_methods_preserved():
    handler, requests = _handler_with_mock_client()
    handler.call(
        method="update_config",
        http_path="/config",
        http_method="PATCH",
        requires_chat_id=False,
        telegram={"enabled": True},
    )
    handler.call(
        method="plugin_remove",
        http_path="/plugins/foo",
        http_method="DELETE",
        requires_chat_id=False,
        force=True,
    )
    assert requests[0].method == "PATCH"
    assert requests[0].url.path == "/config"
    assert requests[1].method == "DELETE"
    assert requests[1].url.path == "/plugins/foo"
    assert requests[1].url.params.get("force") == "true"


def test_http_catch_false_reraises():
    import pytest

    def failing(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"detail": "boom"})

    client = httpx.Client(transport=httpx.MockTransport(failing))
    handler = CommandHandler(harness_url="http://harness", api_key="k", client=client)

    # catch=True returns error dict
    result = handler.call(method="status", http_path="/status", http_method="GET")
    assert "error" in result

    # catch=False re-raises HTTPStatusError
    with pytest.raises(httpx.HTTPStatusError):
        handler.call(method="status", http_path="/status", http_method="GET", catch=False)

    # Unconfigured handler raises when catch=False
    empty = CommandHandler()
    with pytest.raises(RuntimeError, match="No runtime or harness URL"):
        empty.call(method="status", http_path="/status", catch=False)


def test_coerce_chat_result_surfaces_error_when_reply_empty():
    from diploid_agent.transport.command_handler import _coerce_chat_result

    res = _coerce_chat_result({"error": "something broke"})
    assert res.reply == "something broke"

    res2 = _coerce_chat_result({"reply": "explicit", "error": "ignored"})
    assert res2.reply == "explicit"
