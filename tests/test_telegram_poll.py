"""Tests for the Telegram long-polling ingress."""

import json
import logging
import os
import sys
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self

import httpx
import pytest

from diploid_agent.config import (
    NotificationsConfig,
    OperatorPermissionsConfig,
    TaskConfig,
    TelegramConfig,
    TimerConfig,
    WakerConfig,
)
from diploid_agent.models import ChatResult
from diploid_agent.telegram_poll import (
    ChatInput,
    TelegramAttachment,
    TelegramPoller,
    TurnWorker,
)
from diploid_agent.transport.interactive import AskBlock, FileRef
from diploid_agent.transport.telegram import DeliveryWorker, _format_thought


def _update(**kwargs) -> dict:
    """Build a minimal Telegram update with a message."""
    update = {"update_id": 1}
    update.update(kwargs)
    return update


def test_parse_update_text_message() -> None:
    update = _update(
        message={
            "message_id": 1,
            "chat": {"id": 12345, "type": "private"},
            "from": {"id": 1, "is_bot": False},
            "text": "hello",
        }
    )
    parsed = TelegramPoller._parse_update(update)
    assert isinstance(parsed, ChatInput)
    assert parsed.chat_id == 12345
    assert parsed.message_id == 1
    assert parsed.text == "hello"
    assert parsed.reply_to is None
    assert parsed.reply_to_message_id is None


def test_parse_update_with_reply_to_user() -> None:
    update = _update(
        message={
            "message_id": 2,
            "chat": {"id": 12345, "type": "private"},
            "from": {"id": 1, "is_bot": False},
            "text": "explain",
            "reply_to_message": {
                "message_id": 1,
                "from": {"id": 2, "is_bot": False},
                "text": "The previous user message.",
            },
        }
    )
    parsed = TelegramPoller._parse_update(update)
    assert parsed.reply_to == "The previous user message."
    assert parsed.reply_to_is_bot is False
    assert parsed.reply_to_message_id == 1


def test_parse_update_with_reply_to_bot() -> None:
    update = _update(
        message={
            "message_id": 3,
            "chat": {"id": 12345, "type": "private"},
            "from": {"id": 1, "is_bot": False},
            "text": "expand",
            "reply_to_message": {
                "message_id": 2,
                "from": {"id": 0, "is_bot": True},
                "text": "The bot reply.",
            },
        }
    )
    parsed = TelegramPoller._parse_update(update)
    assert parsed.reply_to == "The bot reply."
    assert parsed.reply_to_is_bot is True
    assert parsed.reply_to_message_id == 2


def test_parse_update_uses_caption_when_no_text() -> None:
    update = _update(
        message={
            "message_id": 4,
            "chat": {"id": 12345, "type": "private"},
            "from": {"id": 1, "is_bot": False},
            "text": "describe this",
            "reply_to_message": {
                "message_id": 3,
                "from": {"id": 2, "is_bot": False},
                "caption": "An image caption.",
            },
        }
    )
    parsed = TelegramPoller._parse_update(update)
    assert parsed.reply_to == "An image caption."
    assert parsed.reply_to_message_id == 3


def test_parse_update_skips_bot_messages() -> None:
    update = _update(
        message={
            "message_id": 5,
            "chat": {"id": 12345, "type": "private"},
            "from": {"id": 0, "is_bot": True},
            "text": "bot echo",
        }
    )
    assert TelegramPoller._parse_update(update) is None


def test_parse_update_requires_text() -> None:
    update = _update(
        message={
            "message_id": 6,
            "chat": {"id": 12345, "type": "private"},
            "from": {"id": 1, "is_bot": False},
        }
    )
    assert TelegramPoller._parse_update(update) is None


def test_make_preview_respects_max_chars() -> None:
    text = "word " * 100  # 500 characters
    preview, original_length = TelegramPoller._make_preview(text, 120)
    assert len(preview) <= 120
    assert original_length == 500
    assert preview.startswith("word ")


def test_register_message_ids(tmp_path: Path) -> None:
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
        reply_preview_chars=20,
    )
    poller._register_message_ids(
        chat_id=12345,
        message_ids=[101, 102],
        session_number=1,
        turn_number=3,
        text="This is the longer assistant reply.",
        kind="reply",
    )
    path = poller._message_registry_path(12345)
    assert path.exists()
    lines = path.read_text().strip().splitlines()
    assert len(lines) == 2
    for line in lines:
        entry = json.loads(line)
        assert entry["chat_id"] == 12345
        assert entry["session_number"] == 1
        assert entry["turn_number"] == 3
        assert entry["kind"] == "reply"
        assert "preview" in entry
        assert entry["original_length"] == 35


class _FakeResponse:
    def __init__(self, data: Any) -> None:
        self._data = data

    def raise_for_status(self) -> None:
        pass

    def json(self) -> Any:
        return self._data


class _FakeClient:
    def __init__(self, url_data: dict[str, Any]) -> None:
        self._url_data = url_data

    def get(self, url: str, **kwargs: Any) -> _FakeResponse:
        return _FakeResponse(self._url_data.get(url, {}))

    def post(self, url: str, **kwargs: Any) -> _FakeResponse:
        return _FakeResponse(self._url_data.get(url, {}))

    def patch(self, url: str, **kwargs: Any) -> _FakeResponse:
        return _FakeResponse(self._url_data.get(url, {}))


def test_harness_metrics_with_data() -> None:
    poller = TelegramPoller(token="dummy", harness_url="http://localhost")
    poller._local.client = _FakeClient(
        {
            "http://localhost/metrics/12345": {
                "cumulative": {
                    "turns": 3,
                    "input_tokens": 100,
                    "output_tokens": 200,
                    "total_tokens": 300,
                    "cached_tokens": 50,
                    "latency_seconds": 1.234,
                },
                "last_turn": {
                    "turn_number": 3,
                    "model": "glm-5-2",
                    "total_tokens": 120,
                    "latency_seconds": 0.456,
                },
            },
        }
    )
    result = poller._harness_metrics(12345)
    assert "Turns: 3" in result
    assert "Tokens: 300 total (100 in / 200 out)" in result
    assert "Cached tokens: 50" in result
    assert "Latency: 1.23s" in result
    assert "Last turn: #3 (glm-5-2) — 120 tokens in 0.46s" in result


def test_harness_metrics_empty() -> None:
    poller = TelegramPoller(token="dummy", harness_url="http://localhost")
    poller._local.client = _FakeClient(
        {
            "http://localhost/metrics/12345": {"cumulative": {}, "last_turn": None},
        }
    )
    result = poller._harness_metrics(12345)
    assert result == "No metrics for this chat yet."


def test_harness_metrics_error() -> None:
    class _FailingClient:
        def get(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("boom")

    poller = TelegramPoller(token="dummy", harness_url="http://localhost")
    poller._local.client = _FailingClient()
    result = poller._harness_metrics(12345)
    assert result == "Sorry, I could not fetch your chat metrics."


def test_handle_update_routes_metrics_command(tmp_path: Path) -> None:
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
    )
    sent: list[tuple[int, str, int | None]] = []

    def fake_send(
        chat_id: int,
        text: str,
        *,
        reply_to_message_id: int | None = None,
        first_message_id: int | None = None,
        out_chunks: list[str] | None = None,
    ) -> None:
        sent.append((chat_id, text, reply_to_message_id))

    poller._send_text = fake_send
    poller._harness_metrics = lambda chat_id: "Metrics reply"
    update = _update(
        message={
            "message_id": 1,
            "chat": {"id": 12345, "type": "private"},
            "from": {"id": 1, "is_bot": False},
            "text": "/metrics",
        }
    )
    poller._handle_update(update)
    assert sent == [(12345, "Metrics reply", 1)]


def test_handle_update_routes_metrics_command_with_bot_username(tmp_path: Path) -> None:
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
    )
    sent: list[tuple[int, str, int | None]] = []

    def fake_send(
        chat_id: int,
        text: str,
        *,
        reply_to_message_id: int | None = None,
        first_message_id: int | None = None,
        out_chunks: list[str] | None = None,
    ) -> None:
        sent.append((chat_id, text, reply_to_message_id))

    poller._send_text = fake_send
    poller._harness_metrics = lambda chat_id: "Metrics reply"
    update = _update(
        message={
            "message_id": 1,
            "chat": {"id": 12345, "type": "private"},
            "from": {"id": 1, "is_bot": False},
            "text": "/metrics@devin_pilot_bot",
        }
    )
    poller._handle_update(update)
    assert sent == [(12345, "Metrics reply", 1)]


def test_handle_update_routes_command_with_extra_whitespace(tmp_path: Path) -> None:
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
    )
    sent: list[tuple[int, str, int | None]] = []

    def fake_send(
        chat_id: int,
        text: str,
        *,
        reply_to_message_id: int | None = None,
        first_message_id: int | None = None,
        out_chunks: list[str] | None = None,
    ) -> None:
        sent.append((chat_id, text, reply_to_message_id))

    poller._send_text = fake_send
    poller._harness_metrics = lambda chat_id: "Metrics reply"
    update = _update(
        message={
            "message_id": 1,
            "chat": {"id": 12345, "type": "private"},
            "from": {"id": 1, "is_bot": False},
            "text": "  /metrics   ",
        }
    )
    poller._handle_update(update)
    assert sent == [(12345, "Metrics reply", 1)]


def test_handle_update_routes_recall_command_with_bot_username_and_args(tmp_path: Path) -> None:
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
    )
    calls: list[tuple[int, str]] = []

    def fake_send(
        chat_id: int,
        text: str,
        *,
        reply_to_message_id: int | None = None,
        first_message_id: int | None = None,
        out_chunks: list[str] | None = None,
    ) -> None:
        pass

    poller._send_text = fake_send
    poller._harness_recall = lambda chat_id, query: calls.append((chat_id, query)) or "recalled"
    update = _update(
        message={
            "message_id": 1,
            "chat": {"id": 12345, "type": "private"},
            "from": {"id": 1, "is_bot": False},
            "text": "/recall@devin_pilot_bot project setup",
        }
    )
    poller._handle_update(update)
    assert calls == [(12345, "project setup")]


def test_handle_update_routes_mcp_list(tmp_path: Path) -> None:
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
    )
    sent: list[tuple[int, str, int | None]] = []

    def fake_send(
        chat_id: int,
        text: str,
        *,
        reply_to_message_id: int | None = None,
        first_message_id: int | None = None,
        out_chunks: list[str] | None = None,
    ) -> None:
        sent.append((chat_id, text, reply_to_message_id))

    poller._send_text = fake_send
    poller._harness_mcp_list = lambda chat_id: "MCP servers: github"
    update = _update(
        message={
            "message_id": 1,
            "chat": {"id": 12345, "type": "private"},
            "from": {"id": 1, "is_bot": False},
            "text": "/mcp list",
        }
    )
    poller._handle_update(update)
    assert sent == [(12345, "MCP servers: github", 1)]


def test_handle_update_sub_command_arity_and_usage(tmp_path: Path) -> None:
    """Sub-command table: arity checks, usage fallbacks, first-token vs whole-rest."""
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
    )
    sent: list[tuple[int, str, int | None]] = []

    def fake_send(
        chat_id: int,
        text: str,
        *,
        reply_to_message_id: int | None = None,
        first_message_id: int | None = None,
        out_chunks: list[str] | None = None,
    ) -> None:
        sent.append((chat_id, text, reply_to_message_id))

    poller._send_text = fake_send
    poller._harness_plugin_enable = lambda chat_id, name, enabled: f"plugin {name} {enabled}"
    poller._harness_plugin_list = lambda chat_id: "plugins"
    poller._harness_mcp_enable = lambda chat_id, name: f"mcp {name}"
    poller._harness_skill_create = lambda chat_id, name, content: f"skill {name}: {content}"

    def send(text: str) -> None:
        update = _update(
            message={
                "message_id": 7,
                "chat": {"id": 12345, "type": "private"},
                "from": {"id": 1, "is_bot": False},
                "text": text,
            }
        )
        poller._handle_update(update)

    send("/plugin enable x trailing words")
    send("/plugin enable")
    send("/plugin")
    send("/mcp enable two words")
    send("/mcp list extra")
    send("/skill create name markdown body here")
    send("/skill create")
    assert sent == [
        # plugin takes the first token only; extras are ignored.
        (12345, "plugin x True", 7),
        (
            12345,
            "Usage: /plugin list | /plugin enable <name> | /plugin disable <name> | /plugin reload <name>",
            7,
        ),
        (12345, "plugins", 7),
        # mcp passes the rest through as one name, like the old split(None, 1).
        (12345, "mcp two words", 7),
        # extra tokens on a zero-arg sub-command fall back to usage.
        (12345, "Usage: /mcp list | /mcp enable <name> | /mcp disable <name>", 7),
        # create consumes name + remaining content.
        (12345, "skill name: markdown body here", 7),
        (
            12345,
            "Usage: /skill list | /skill enable <name> | /skill disable <name> | /skill create <name> <markdown>",
            7,
        ),
    ]


def test_handle_update_routes_mcp_enable(tmp_path: Path) -> None:
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
    )
    sent: list[tuple[int, str, int | None]] = []

    def fake_send(
        chat_id: int,
        text: str,
        *,
        reply_to_message_id: int | None = None,
        first_message_id: int | None = None,
        out_chunks: list[str] | None = None,
    ) -> None:
        sent.append((chat_id, text, reply_to_message_id))

    poller._send_text = fake_send
    poller._harness_mcp_enable = lambda chat_id, name: f"enabled {name}"
    update = _update(
        message={
            "message_id": 2,
            "chat": {"id": 12345, "type": "private"},
            "from": {"id": 1, "is_bot": False},
            "text": "/mcp enable github",
        }
    )
    poller._handle_update(update)
    assert sent == [(12345, "enabled github", 2)]


def test_handle_update_routes_skill_list(tmp_path: Path) -> None:
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
    )
    sent: list[tuple[int, str, int | None]] = []

    def fake_send(
        chat_id: int,
        text: str,
        *,
        reply_to_message_id: int | None = None,
        first_message_id: int | None = None,
        out_chunks: list[str] | None = None,
    ) -> None:
        sent.append((chat_id, text, reply_to_message_id))

    poller._send_text = fake_send
    poller._harness_skill_list = lambda chat_id: "Skills: review"
    update = _update(
        message={
            "message_id": 1,
            "chat": {"id": 12345, "type": "private"},
            "from": {"id": 1, "is_bot": False},
            "text": "/skill list",
        }
    )
    poller._handle_update(update)
    assert sent == [(12345, "Skills: review", 1)]


def test_handle_update_routes_skill_disable(tmp_path: Path) -> None:
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
    )
    sent: list[tuple[int, str, int | None]] = []

    def fake_send(
        chat_id: int,
        text: str,
        *,
        reply_to_message_id: int | None = None,
        first_message_id: int | None = None,
        out_chunks: list[str] | None = None,
    ) -> None:
        sent.append((chat_id, text, reply_to_message_id))

    poller._send_text = fake_send
    poller._harness_skill_disable = lambda chat_id, name: f"disabled {name}"
    update = _update(
        message={
            "message_id": 3,
            "chat": {"id": 12345, "type": "private"},
            "from": {"id": 1, "is_bot": False},
            "text": "/skill disable review",
        }
    )
    poller._handle_update(update)
    assert sent == [(12345, "disabled review", 3)]


def test_handle_update_routes_state_command(tmp_path: Path) -> None:
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
    )
    sent: list[tuple[int, str, int | None]] = []

    def fake_send(
        chat_id: int,
        text: str,
        *,
        reply_to_message_id: int | None = None,
        first_message_id: int | None = None,
        out_chunks: list[str] | None = None,
    ) -> None:
        sent.append((chat_id, text, reply_to_message_id))

    poller._send_text = fake_send
    poller._harness_state_event = lambda chat_id, plugin, event, raw_args: (
        f"Set {plugin} {event} with {raw_args!r}."
    )
    update = _update(
        message={
            "message_id": 1,
            "chat": {"id": 12345, "type": "private"},
            "from": {"id": 1, "is_bot": False},
            "text": "/state curriculum set_target_language Klingon",
        }
    )
    poller._handle_update(update)
    assert sent == [(12345, "Set curriculum set_target_language with 'Klingon'.", 1)]


def test_handle_update_routes_help_command(tmp_path: Path) -> None:
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
    )
    sent: list[tuple[int, str, int | None]] = []

    def fake_send(
        chat_id: int,
        text: str,
        *,
        reply_to_message_id: int | None = None,
        first_message_id: int | None = None,
        out_chunks: list[str] | None = None,
    ) -> None:
        sent.append((chat_id, text, reply_to_message_id))

    poller._send_text = fake_send
    update = _update(
        message={
            "message_id": 1,
            "chat": {"id": 12345, "type": "private"},
            "from": {"id": 1, "is_bot": False},
            "text": "/help",
        }
    )
    poller._handle_update(update)
    assert len(sent) == 1
    assert sent[0][0] == 12345
    assert "Available commands:" in sent[0][1]
    assert sent[0][2] == 1


def test_handle_update_routes_restart_command(tmp_path: Path) -> None:
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
    )
    sent: list[tuple[int, str, int | None]] = []

    def fake_send(
        chat_id: int,
        text: str,
        *,
        reply_to_message_id: int | None = None,
        first_message_id: int | None = None,
        out_chunks: list[str] | None = None,
    ) -> None:
        sent.append((chat_id, text, reply_to_message_id))

    poller._send_text = fake_send
    poller._harness_restart = lambda chat_id: {"reply": "Restarted", "notice": None}
    update = _update(
        message={
            "message_id": 1,
            "chat": {"id": 12345, "type": "private"},
            "from": {"id": 1, "is_bot": False},
            "text": "/restart",
        }
    )
    poller._handle_update(update)
    assert sent == [(12345, "Restarted", 1)]


def test_stream_turn_finalizes_thought_before_final(tmp_path: Path) -> None:
    """When thinking is streamed, the thought block is finalized before the final placeholder is created."""
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
        stream_chunk_interval=0.0,
    )
    chat_input = ChatInput(chat_id=12345, message_id=1, text="hello")
    worker = TurnWorker(poller, chat_input)

    class FakeFuture:
        _done = False

        def done(self) -> bool:
            if not self._done:
                self._done = True
                return False
            return True

        def result(self) -> dict[str, Any]:
            return {"reply": "final reply", "notice": None}

        def cancel(self) -> None:
            pass

    next_id = iter([100])
    calls: list[tuple[str, Any]] = []

    worker._harness_turn_status = lambda *args, **kwargs: {  # type: ignore[method-assign]
        "status": "running",
        "message_text": "",
        "thought_text": "some thought",
    }

    def fake_edit_message_text(chat_id: int, message_id: int, text: str) -> None:
        calls.append(("edit", chat_id, message_id, text))

    def fake_delete_message(chat_id: int, message_id: int) -> None:
        calls.append(("delete", chat_id, message_id))

    def fake_send_message(chat_id: int, text: str, **kwargs: Any) -> int:
        calls.append(("send_message", chat_id, text))
        return next(next_id)

    def fake_send_text(
        chat_id: int,
        text: str,
        *,
        first_message_id: int | None = None,
        reply_to_message_id: int | None = None,
        out_chunks: list[str] | None = None,
    ) -> list[int]:
        calls.append(("send_text", chat_id, text, first_message_id))
        return [first_message_id or 100]

    poller._edit_message_text = fake_edit_message_text
    poller._delete_message = fake_delete_message
    poller._send_message = fake_send_message
    poller._send_text = fake_send_text

    worker._stream_turn(FakeFuture(), None, 50)

    send_text_calls = [c for c in calls if c[0] == "send_text"]
    assert len(send_text_calls) == 2
    # The thought placeholder is updated with _edit_message_text during streaming.
    edit_calls = [c for c in calls if c[0] == "edit"]
    assert len(edit_calls) == 1
    assert edit_calls[0][2] == 50
    assert "some thought" in edit_calls[0][3]
    # The full thought is sent as multi-part messages, then the final reply.
    assert send_text_calls[0][2] == "Thinking...\nsome thought"
    assert send_text_calls[1][2] == "final reply"


def test_stream_turn_keeps_thought_when_status_goes_idle(tmp_path: Path) -> None:
    """If the harness pops the active turn before the worker finalises,
    the last streamed thought is still preserved."""
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
        stream_chunk_interval=0.0,
    )
    chat_input = ChatInput(chat_id=12345, message_id=1, text="hello")
    worker = TurnWorker(poller, chat_input)

    class FakeFuture:
        _done = False

        def done(self) -> bool:
            if not self._done:
                self._done = True
                return False
            return True

        def result(self) -> dict[str, Any]:
            return {"reply": "final reply", "notice": None}

        def cancel(self) -> None:
            pass

    next_id = iter([100])
    calls: list[tuple[str, Any]] = []
    status_calls: list[bool] = []

    def fake_turn_status(*args: Any, **kwargs: Any) -> dict[str, Any]:
        status_calls.append(True)
        if len(status_calls) == 1:
            return {
                "status": "running",
                "message_text": "",
                "thought_text": "some thought",
            }
        # On the final call after the future completes, the harness has
        # already popped the active turn and returns idle.
        return {"status": "idle"}

    def fake_send_message(chat_id: int, text: str, **kwargs: Any) -> int:
        calls.append(("send_message", chat_id, text))
        return next(next_id)

    def fake_send_text(
        chat_id: int,
        text: str,
        *,
        first_message_id: int | None = None,
        reply_to_message_id: int | None = None,
        out_chunks: list[str] | None = None,
    ) -> list[int]:
        calls.append(("send_text", chat_id, text, first_message_id))
        return [first_message_id or 100]

    def fake_edit_message_text(chat_id: int, message_id: int, text: str) -> None:
        calls.append(("edit", chat_id, message_id, text))

    def fake_delete_message(chat_id: int, message_id: int) -> None:
        calls.append(("delete", chat_id, message_id))

    worker._harness_turn_status = fake_turn_status
    poller._edit_message_text = fake_edit_message_text
    poller._delete_message = fake_delete_message
    poller._send_message = fake_send_message
    poller._send_text = fake_send_text

    worker._stream_turn(FakeFuture(), None, 50)

    send_text_calls = [c for c in calls if c[0] == "send_text"]
    assert len(send_text_calls) == 2
    assert send_text_calls[0][2] == "Thinking...\nsome thought"
    assert send_text_calls[1][2] == "final reply"

    edit_calls = [c for c in calls if c[0] == "edit"]
    assert len(edit_calls) == 1
    assert edit_calls[0][2] == 50
    assert "some thought" in edit_calls[0][3]


def test_format_thought_short_and_long() -> None:
    """Short thoughts keep the full text; long thoughts roll to the latest tail."""
    short = _format_thought("a quick thought")
    assert short == "Thinking...\na quick thought"

    long_text = "x" * 5000
    long = _format_thought(long_text)
    assert long.startswith("... (thinking continues)")
    assert long.endswith("x" * (4096 - len("... (thinking continues)") - 1))
    assert len(long) <= 4096


def test_stream_turn_thought_tail_updates(tmp_path: Path) -> None:
    """As the thought grows past the Telegram limit the placeholder keeps showing the tail."""
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
        stream_chunk_interval=0.0,
    )
    chat_input = ChatInput(chat_id=12345, message_id=1, text="hello")
    worker = TurnWorker(poller, chat_input)

    class FakeFuture:
        def __init__(self) -> None:
            self._ticks = 0

        def done(self) -> bool:
            self._ticks += 1
            return self._ticks > 3

        def result(self) -> dict[str, Any]:
            return {"reply": "final reply", "notice": None}

        def cancel(self) -> None:
            pass

    thoughts = ["a", "b" * 5000, "c" * 5000]
    edit_history: list[str] = []
    delete_history: list[int] = []

    def fake_turn_status(*args: Any, **kwargs: Any) -> dict[str, Any]:
        if not thoughts:
            return {"status": "idle"}
        thought = thoughts.pop(0)
        return {
            "status": "running",
            "message_text": "",
            "thought_text": thought,
        }

    def fake_edit_message_text(chat_id: int, message_id: int, text: str) -> None:
        edit_history.append(text)

    def fake_delete_message(chat_id: int, message_id: int) -> None:
        delete_history.append(message_id)

    def fake_send_text(
        chat_id: int,
        text: str,
        *,
        first_message_id: int | None = None,
        reply_to_message_id: int | None = None,
        out_chunks: list[str] | None = None,
    ) -> list[int]:
        return [first_message_id or 100]

    worker._harness_turn_status = fake_turn_status
    poller._edit_message_text = fake_edit_message_text
    poller._delete_message = fake_delete_message
    poller._send_message = lambda *args, **kwargs: 100
    poller._send_text = fake_send_text

    worker._stream_turn(FakeFuture(), None, 50)

    assert len(edit_history) == 3
    assert edit_history[0].endswith("a")
    assert edit_history[1].startswith("... (thinking continues)")
    assert edit_history[2].startswith("... (thinking continues)")
    # The live placeholder is deleted and the full thought is sent in multi-part
    # messages once the turn completes.
    assert delete_history == [50]


def test_stream_turn_empty_reply_deletes_placeholder(tmp_path: Path) -> None:
    """If the turn returns an empty reply, the placeholder is deleted rather than left hanging."""
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
        stream_chunk_interval=0.0,
    )
    chat_input = ChatInput(chat_id=12345, message_id=1, text="hello")
    worker = TurnWorker(poller, chat_input)

    class FakeFuture:
        def done(self) -> bool:
            return True

        def result(self) -> dict[str, Any]:
            return {"reply": "", "notice": "nothing here"}

        def cancel(self) -> None:
            pass

    deleted: list[int] = []
    sent: list[tuple[str, Any]] = []

    def fake_turn_status(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {"status": "idle"}

    def fake_delete_message(chat_id: int, message_id: int) -> None:
        deleted.append(message_id)

    def fake_send_text(
        chat_id: int,
        text: str,
        *,
        first_message_id: int | None = None,
        reply_to_message_id: int | None = None,
        out_chunks: list[str] | None = None,
    ) -> list[int]:
        sent.append((text, reply_to_message_id))
        return [first_message_id or 100]

    worker._harness_turn_status = fake_turn_status
    poller._delete_message = fake_delete_message
    poller._send_text = fake_send_text
    poller._send_message = lambda *args, **kwargs: 100
    poller._edit_message_text = lambda *args, **kwargs: None

    worker._stream_turn(FakeFuture(), 42, None)

    assert deleted == [42]
    assert sent == [("System: nothing here", chat_input.message_id)]


def test_stream_turn_continuation_deletes_committed_message(tmp_path: Path) -> None:
    """If an intermediate message is committed and the turn continues, delete the
    committed message so the continuation does not leave a duplicate."""
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
        stream_chunk_interval=0.0,
        intermediate_idle=0.0,
        intermediate_min_chars=1,
    )
    chat_input = ChatInput(chat_id=12345, message_id=1, text="hello")
    worker = TurnWorker(poller, chat_input)

    class FakeFuture:
        calls = 0

        def done(self) -> bool:
            self.calls += 1
            return self.calls > 2

        def result(self) -> dict[str, Any]:
            return {"continuation": True, "reply": "first part then more."}

        def cancel(self) -> None:
            pass

    next_id = iter([100, 101])
    sent: list[tuple[str, Any]] = []
    deleted: list[int] = []
    statuses: list[dict[str, Any]] = [
        {"status": "running", "message_text": "first part.", "thought_text": ""},
        {"status": "running", "message_text": "first part.", "thought_text": ""},
    ]

    def fake_turn_status(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return statuses.pop(0)

    def fake_send_message(chat_id: int, text: str, **kwargs: Any) -> int:
        sent.append(("send_message", chat_id, text))
        return next(next_id)

    def fake_send_text(
        chat_id: int,
        text: str,
        *,
        first_message_id: int | None = None,
        reply_to_message_id: int | None = None,
        out_chunks: list[str] | None = None,
    ) -> list[int]:
        sent.append(("send_text", chat_id, text, first_message_id))
        return [first_message_id or 100]

    def fake_delete_message(chat_id: int, message_id: int) -> None:
        deleted.append(message_id)

    worker._harness_turn_status = fake_turn_status
    poller._send_message = fake_send_message
    poller._send_text = fake_send_text
    poller._delete_message = fake_delete_message
    poller._edit_message_text = lambda *args, **kwargs: None
    poller._save_placeholder_state = lambda *args, **kwargs: None

    worker._stream_turn(FakeFuture(), None, None)

    # The first placeholder (100) is committed, then a second placeholder (101)
    # is created. On continuation the committed one is deleted, not the current
    # placeholder.
    assert 100 in deleted
    assert 101 not in deleted
    assert not any(c[0] == "send_text" for c in sent)


def _fake_response(status_code: int, body: dict[str, Any]) -> httpx.Response:
    request = httpx.Request("POST", "https://api.telegram.org/bottest/test")
    return httpx.Response(status_code, json=body, request=request)


def test_api_retries_429_and_respects_retry_after(tmp_path: Path, monkeypatch) -> None:
    """A 429 response with retry_after triggers a sleep and then a retry."""
    from diploid_agent.transport.telegram import sender as sender_module

    poller = TelegramPoller(
        token="dummy",
        state_dir=tmp_path / ".poller-placeholders",
        max_telegram_retries=2,
        min_telegram_interval=0.0,
    )
    now = [0.0]

    def fake_monotonic() -> float:
        return now[0]

    def fake_sleep(n: float) -> None:
        now[0] += n

    fake_time = type(time)("fake_time", "time stub for tests")
    fake_time.monotonic = fake_monotonic
    fake_time.sleep = fake_sleep
    monkeypatch.setattr(sender_module, "time", fake_time)

    calls: list[int] = []

    def fake_post(url: str, *, data: Any = None, **kwargs: Any) -> httpx.Response:
        calls.append(1)
        if len(calls) == 1:
            return _fake_response(
                429,
                {
                    "ok": False,
                    "error_code": 429,
                    "description": "Too Many Requests: retry after 2",
                    "parameters": {"retry_after": 2.0},
                },
            )
        return _fake_response(200, {"ok": True, "result": {"message_id": 123}})

    poller.client.post = fake_post
    data = poller._api("sendMessage", chat_id=1, text="hi")

    assert data["ok"] is True
    assert data["result"]["message_id"] == 123
    assert len(calls) == 2
    assert now[0] == 2.0


def test_api_treats_message_not_modified_as_noop(tmp_path: Path) -> None:
    """A 400 MESSAGE_NOT_MODIFIED is treated as a no-op and returned as ok."""
    poller = TelegramPoller(
        token="dummy",
        state_dir=tmp_path / ".poller-placeholders",
        max_telegram_retries=1,
    )

    def fake_post(url: str, *, data: Any = None, **kwargs: Any) -> httpx.Response:
        return _fake_response(
            400,
            {
                "ok": False,
                "error_code": 400,
                "description": "Bad Request: MESSAGE NOT MODIFIED",
            },
        )

    poller.client.post = fake_post
    data = poller._api("editMessageText", chat_id=1, message_id=2, text="same")

    assert data["ok"] is True
    assert data["result"] == {}


class _FakeConfigRuntime:
    def __init__(self) -> None:
        self.task = TaskConfig()
        self.waker = WakerConfig()
        self.timer = TimerConfig()
        self.notifications = NotificationsConfig()
        self.telegram = TelegramConfig()
        self.notifier = "noop"

    def _apply(self, current: Any, new: Any) -> None:
        for field in new.model_fields_set:
            setattr(current, field, getattr(new, field))

    def get_task_config(self) -> TaskConfig:
        return self.task

    def update_task_config(self, cfg: TaskConfig) -> str:
        self._apply(self.task, cfg)
        return "Task config updated"

    def get_waker_config(self) -> WakerConfig:
        return self.waker

    def update_waker_config(self, cfg: WakerConfig) -> str:
        self._apply(self.waker, cfg)
        return "Waker config updated"

    def get_timer_config(self) -> TimerConfig:
        return self.timer

    def update_timer_config(self, cfg: TimerConfig) -> str:
        self._apply(self.timer, cfg)
        return "Timer config updated"

    def get_notifications_config(self) -> NotificationsConfig:
        return self.notifications

    def update_notifications_config(self, cfg: NotificationsConfig) -> str:
        self._apply(self.notifications, cfg)
        self.notifier = f"notifier-{cfg.enabled}"
        return "Notifications config updated"

    def get_telegram_config(self) -> TelegramConfig:
        return self.telegram

    def update_telegram_config(self, cfg: TelegramConfig) -> str:
        self._apply(self.telegram, cfg)
        return "Telegram config updated"


def test_parse_config_value() -> None:
    assert TelegramPoller._parse_config_value("4") == 4
    assert TelegramPoller._parse_config_value("5.5") == 5.5
    assert TelegramPoller._parse_config_value("true") is True
    assert TelegramPoller._parse_config_value("false") is False
    assert TelegramPoller._parse_config_value("null") is None
    assert TelegramPoller._parse_config_value('["shell","noop"]') == ["shell", "noop"]
    assert TelegramPoller._parse_config_value("not-json") == "not-json"


def test_harness_config_direct_updates_task() -> None:
    runtime = _FakeConfigRuntime()
    poller = TelegramPoller(token="dummy", runtime=runtime)
    result = poller._harness_config(12345, "task workers=2 shell_timeout=120.0")
    assert "workers" in result
    assert runtime.task.workers == 2
    assert runtime.task.shell_timeout == 120.0


def test_harness_config_direct_partial_update() -> None:
    runtime = _FakeConfigRuntime()
    runtime.timer.enabled = False
    poller = TelegramPoller(token="dummy", runtime=runtime)
    poller._harness_config(12345, "timer interval_seconds=10.0")
    assert runtime.timer.enabled is False
    assert runtime.timer.interval_seconds == 10.0


def test_harness_config_direct_notifications_rebuilds_notifier() -> None:
    runtime = _FakeConfigRuntime()
    poller = TelegramPoller(token="dummy", runtime=runtime)
    poller._harness_config(
        12345, "notifications enabled=false webhook_url=https://example.com/hook"
    )
    assert runtime.notifications.enabled is False
    assert runtime.notifications.webhook_url == "https://example.com/hook"
    assert runtime.notifier == "notifier-False"


def test_harness_config_direct_updates_telegram() -> None:
    runtime = _FakeConfigRuntime()
    poller = TelegramPoller(token="dummy", runtime=runtime)
    result = poller._harness_config(12345, "telegram message_format=markdown_v2")
    assert "markdown_v2" in result
    assert runtime.telegram.message_format == "markdown_v2"


def test_harness_config_direct_invalid_section() -> None:
    runtime = _FakeConfigRuntime()
    poller = TelegramPoller(token="dummy", runtime=runtime)
    result = poller._harness_config(12345, "bad workers=2")
    assert "Unknown config section" in result


def test_harness_config_direct_invalid_pair() -> None:
    runtime = _FakeConfigRuntime()
    poller = TelegramPoller(token="dummy", runtime=runtime)
    result = poller._harness_config(12345, "task workers")
    assert "Invalid pair" in result


def test_harness_config_http_posts_to_endpoint() -> None:
    poller = TelegramPoller(token="dummy", harness_url="http://localhost")
    poller._local.client = _FakeClient(
        {
            "http://localhost/task/config": {
                "workers": 2,
                "shell_timeout": 120.0,
                "enabled_types": ["shell", "noop", "acp", "subagent"],
            },
        }
    )
    result = poller._harness_config(12345, "task workers=2")
    assert "workers" in result
    assert "120.0" in result


def test_harness_config_http_telegram_uses_patch_config() -> None:
    """No /telegram/config route exists — telegram goes through PATCH /config."""
    poller = TelegramPoller(token="dummy", harness_url="http://localhost")
    calls: list[tuple[str, str, dict[str, Any]]] = []

    class _PatchRecorder(_FakeClient):
        def patch(self, url: str, **kwargs: Any) -> _FakeResponse:
            calls.append(("PATCH", url, kwargs.get("json", {})))
            return _FakeResponse({"ok": True})

        def post(self, url: str, **kwargs: Any) -> _FakeResponse:
            calls.append(("POST", url, kwargs.get("json", {})))
            return _FakeResponse({})

    poller._local.client = _PatchRecorder({})
    result = poller._harness_config(12345, "telegram message_format=markdown_v2")
    assert calls == [
        ("PATCH", "http://localhost/config", {"telegram": {"message_format": "markdown_v2"}})
    ]
    assert "restart" in result


def test_stream_turn_heartbeat_wait_has_minimum_floor(tmp_path: Path, monkeypatch: Any) -> None:
    """The /turn long-poll wait must never drop below 5 s, even when a heartbeat is due."""
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
        stream_chunk_interval=0.0,
    )
    chat_input = ChatInput(chat_id=12345, message_id=1, text="hello")
    worker = TurnWorker(poller, chat_input)

    # Speed up the heartbeat interval so we hit the due path quickly.
    monkeypatch.setattr("diploid_agent.transport.telegram._HEARTBEAT_INTERVAL", 0.1)

    class FakeFuture:
        _ticks = 0

        def done(self) -> bool:
            self._ticks += 1
            return self._ticks > 4

        def result(self) -> dict[str, Any]:
            return {"reply": "", "notice": None}

        def cancel(self) -> None:
            pass

    waits: list[float] = []

    def fake_turn_status(*args: Any, **kwargs: Any) -> dict[str, Any]:
        waits.append(kwargs.get("wait", 0.0))
        return {"status": "running", "message_text": "", "thought_text": ""}

    worker._harness_turn_status = fake_turn_status  # type: ignore[method-assign]
    poller._edit_message_text = lambda *args, **kwargs: None
    poller._delete_message = lambda *args, **kwargs: None
    poller._send_text = lambda *args, **kwargs: []
    poller._send_message = lambda *args, **kwargs: 100

    worker._stream_turn(FakeFuture(), 42, None)

    assert all(w >= 5.0 for w in waits), waits


def test_stream_turn_floors_poll_rate_on_instant_replies(tmp_path: Path, monkeypatch: Any) -> None:
    """A stopped turn makes the harness return /turn instantly forever; the
    worker must pace itself instead of spinning into a hot poll loop, and
    must exit on _should_stop instead of waiting for chat_future forever."""
    from diploid_agent.transport.telegram import workers as workers_mod

    monkeypatch.setattr(workers_mod, "_MIN_POLL_INTERVAL", 0.05)
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
        stream_chunk_interval=0.0,
    )
    chat_input = ChatInput(chat_id=12345, message_id=1, text="hello")
    worker = TurnWorker(poller, chat_input)

    calls = 0

    def fake_turn_status(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if calls >= 5:
            worker._should_stop.set()
        return {
            "status": "running",
            "stopped": True,
            "message_text": "",
            "thought_text": "",
        }

    class PendingFuture:
        def done(self) -> bool:
            return False

        def result(self, timeout: float | None = None) -> dict[str, Any]:
            raise TimeoutError()

        def cancel(self) -> None:
            pass

    worker._harness_turn_status = fake_turn_status  # type: ignore[method-assign]
    poller._edit_message_text = lambda *args, **kwargs: None
    poller._delete_message = lambda *args, **kwargs: None
    poller._send_text = lambda *args, **kwargs: []
    poller._send_message = lambda *args, **kwargs: 100

    start = time.monotonic()
    result = worker._stream_turn(PendingFuture(), None, None)
    elapsed = time.monotonic() - start

    assert calls == 5
    # Without the floor this would be hundreds of calls per second.
    assert elapsed >= 4 * 0.05
    assert result["notice"].startswith("Turn stopped")


def test_stream_turn_splits_intermediate_messages(tmp_path: Path, monkeypatch: Any) -> None:
    """When the streamed reply pauses after a complete sentence, it is committed
    as its own message and the final reply is sent below it without duplicating
    the committed text.
    """
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
        intermediate_messages=True,
        intermediate_idle=0.0,
        intermediate_min_chars=1,
    )
    chat_input = ChatInput(chat_id=12345, message_id=1, text="hello")
    worker = TurnWorker(poller, chat_input)

    statuses = [
        {"status": "running", "message_text": "I’ll check.", "thought_text": ""},
        {"status": "running", "message_text": "I’ll check.", "thought_text": ""},
        {
            "status": "running",
            "message_text": "I’ll check.\n\nDone, thanks.",
            "thought_text": "",
        },
    ]
    status_iter = iter(statuses)

    class FakeFuture:
        ticks = 0

        def done(self) -> bool:
            self.ticks += 1
            return self.ticks > len(statuses)

        def result(self) -> dict[str, Any]:
            return {"reply": "I’ll check.\n\nDone, thanks.", "notice": None}

        def cancel(self) -> None:
            pass

    next_ids = iter([101, 102, 103])
    sent_messages: list[tuple[int, str, dict[str, Any], int]] = []
    send_text_calls: list[tuple[int, str, int | None]] = []
    edit_history: list[tuple[int, str]] = []

    tick = [0.0]

    def fake_monotonic() -> float:
        tick[0] += 0.1
        return tick[0]

    def fake_send_message(chat_id: int, text: str, **kwargs: Any) -> int:
        message_id = next(next_ids)
        sent_messages.append((chat_id, text, kwargs, message_id))
        return message_id

    def fake_send_text(
        chat_id: int,
        text: str,
        *,
        first_message_id: int | None = None,
        reply_to_message_id: int | None = None,
        out_chunks: list[str] | None = None,
    ) -> list[int]:
        send_text_calls.append((chat_id, text, first_message_id))
        return [first_message_id or 100]

    def fake_edit_message_text(chat_id: int, message_id: int, text: str) -> None:
        edit_history.append((message_id, text))

    monkeypatch.setattr("diploid_agent.transport.telegram.time.monotonic", fake_monotonic)
    worker._harness_turn_status = lambda *args, **kwargs: next(status_iter)  # type: ignore[method-assign]
    poller._send_message = fake_send_message  # type: ignore[method-assign]
    poller._send_text = fake_send_text  # type: ignore[method-assign]
    poller._edit_message_text = fake_edit_message_text  # type: ignore[method-assign]

    worker._stream_turn(FakeFuture(), 42, None)

    # The first chunk was committed as message 42, then a new placeholder (101)
    # was started below it.
    assert any(mid == 42 and "I’ll check." in txt for mid, txt in edit_history)
    assert any(item[3] == 101 and item[1] == "..." for item in sent_messages)
    reply_kwargs = next(item[2] for item in sent_messages if item[3] == 101)
    assert reply_kwargs.get("reply_to_message_id") == chat_input.message_id

    # The new placeholder was edited with only the uncommitted tail — the
    # committed prefix is not duplicated into the second message.
    assert any(
        mid == 101 and "Done, thanks." in txt and "I’ll check." not in txt
        for mid, txt in edit_history
    )

    # The final reply was sliced to avoid duplicating the committed text.
    assert len(send_text_calls) == 1
    assert send_text_calls[0][1] == "Done, thanks."
    assert send_text_calls[0][2] == 101


def test_stream_turn_no_split_when_intermediate_messages_disabled(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """With intermediate_messages disabled, the full reply edits the original
    placeholder even when the text pauses.
    """
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
        intermediate_messages=False,
        intermediate_idle=0.0,
        intermediate_min_chars=1,
    )
    chat_input = ChatInput(chat_id=12345, message_id=1, text="hello")
    worker = TurnWorker(poller, chat_input)

    statuses = [
        {"status": "running", "message_text": "I’ll check.", "thought_text": ""},
        {"status": "running", "message_text": "I’ll check.", "thought_text": ""},
        {
            "status": "running",
            "message_text": "I’ll check.\n\nDone, thanks.",
            "thought_text": "",
        },
    ]
    status_iter = iter(statuses)

    class FakeFuture:
        ticks = 0

        def done(self) -> bool:
            self.ticks += 1
            return self.ticks > len(statuses)

        def result(self) -> dict[str, Any]:
            return {"reply": "I’ll check.\n\nDone, thanks.", "notice": None}

        def cancel(self) -> None:
            pass

    send_text_calls: list[tuple[int, str, int | None]] = []
    sent_messages: list[tuple[int, str, dict[str, Any], int]] = []

    tick = [0.0]

    def fake_monotonic() -> float:
        tick[0] += 0.1
        return tick[0]

    def fake_send_message(chat_id: int, text: str, **kwargs: Any) -> int:
        sent_messages.append((chat_id, text, kwargs, 999))
        return 999

    def fake_send_text(
        chat_id: int,
        text: str,
        *,
        first_message_id: int | None = None,
        reply_to_message_id: int | None = None,
        out_chunks: list[str] | None = None,
    ) -> list[int]:
        send_text_calls.append((chat_id, text, first_message_id))
        return [first_message_id or 100]

    monkeypatch.setattr("diploid_agent.transport.telegram.time.monotonic", fake_monotonic)
    worker._harness_turn_status = lambda *args, **kwargs: next(status_iter)  # type: ignore[method-assign]
    poller._send_message = fake_send_message  # type: ignore[method-assign]
    poller._send_text = fake_send_text  # type: ignore[method-assign]
    poller._edit_message_text = lambda *args, **kwargs: None  # type: ignore[method-assign]

    worker._stream_turn(FakeFuture(), 42, None)

    # No extra placeholder was sent and the full reply replaced message 42.
    assert not sent_messages
    assert len(send_text_calls) == 1
    assert send_text_calls[0][1] == "I’ll check.\n\nDone, thanks."
    assert send_text_calls[0][2] == 42


def test_stream_turn_no_duplicate_when_ask_block_added_after_commit(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """If the model commits an intermediate sentence and then appends an ask
    block, the final reply must not duplicate the committed visible text."""
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
        intermediate_messages=True,
        intermediate_idle=0.0,
        intermediate_min_chars=1,
    )
    chat_input = ChatInput(chat_id=12345, message_id=1, text="hello")
    worker = TurnWorker(poller, chat_input)

    ask_block = '\n\n```ask\n{"question": "Shall I start?", "options": ["yes"]}\n```'
    final_raw = f"I’ll check.{ask_block}"

    statuses = [
        {"status": "running", "message_text": "I’ll check.", "thought_text": ""},
        {"status": "running", "message_text": "I’ll check.", "thought_text": ""},
        {"status": "running", "message_text": final_raw, "thought_text": ""},
    ]
    status_iter = iter(statuses)

    class FakeFuture:
        ticks = 0

        def done(self) -> bool:
            self.ticks += 1
            return self.ticks > len(statuses)

        def result(self) -> dict[str, Any]:
            return {"reply": final_raw, "notice": None}

        def cancel(self) -> None:
            pass

    sent_messages: list[tuple[int, str, dict[str, Any], int]] = []
    send_text_calls: list[tuple[int, str, int | None]] = []
    edit_history: list[tuple[int, str]] = []

    tick = [0.0]

    def fake_monotonic() -> float:
        tick[0] += 0.1
        return tick[0]

    def fake_send_message(chat_id: int, text: str, **kwargs: Any) -> int:
        sent_messages.append((chat_id, text, kwargs, 101))
        return 101

    def fake_send_text(
        chat_id: int,
        text: str,
        *,
        first_message_id: int | None = None,
        reply_to_message_id: int | None = None,
        out_chunks: list[str] | None = None,
    ) -> list[int]:
        send_text_calls.append((chat_id, text, first_message_id))
        return [first_message_id or 100]

    def fake_edit_message_text(chat_id: int, message_id: int, text: str) -> None:
        edit_history.append((message_id, text))

    monkeypatch.setattr("diploid_agent.transport.telegram.time.monotonic", fake_monotonic)
    worker._harness_turn_status = lambda *args, **kwargs: next(status_iter)  # type: ignore[method-assign]
    poller._send_message = fake_send_message  # type: ignore[method-assign]
    poller._send_text = fake_send_text  # type: ignore[method-assign]
    poller._edit_message_text = fake_edit_message_text  # type: ignore[method-assign]

    worker._stream_turn(FakeFuture(), 42, None)

    # The first chunk was committed as message 42 and a new placeholder (101)
    # started below it.
    assert any(mid == 42 and "I’ll check." in txt for mid, txt in edit_history)
    assert any(item[1] == "..." for item in sent_messages)

    # No second commit happened: the ask block added no new *visible* content,
    # so only one new placeholder was sent.
    assert len([m for m in sent_messages if m[1] == "..."]) == 1

    # The final reply is the ask block suffix, not the duplicated visible text.
    assert len(send_text_calls) == 1
    assert "I’ll check." not in send_text_calls[0][1]
    assert send_text_calls[0][1].startswith("```ask")
    assert send_text_calls[0][2] == 101


def test_stream_turn_no_duplicate_when_final_reply_stripped_of_ask_block(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """If the committed text already included an ask block and the final
    raw reply was stripped to the visible text, the placeholder is deleted
    instead of re-sending the same visible content."""
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
        intermediate_messages=True,
        intermediate_idle=0.0,
        intermediate_min_chars=1,
    )
    chat_input = ChatInput(chat_id=12345, message_id=1, text="hello")
    worker = TurnWorker(poller, chat_input)

    ask_block = '\n\n```ask\n{"question": "Shall I start?", "options": ["yes"]}\n```'
    raw_text = f"I’ll check.{ask_block}"

    statuses = [
        {"status": "running", "message_text": raw_text, "thought_text": ""},
        {"status": "running", "message_text": raw_text, "thought_text": ""},
    ]
    status_iter = iter(statuses)

    class FakeFuture:
        ticks = 0

        def done(self) -> bool:
            self.ticks += 1
            return self.ticks > len(statuses)

        def result(self) -> dict[str, Any]:
            # The runtime returned only the visible text (ask block stripped).
            return {"reply": "I’ll check.", "notice": None}

        def cancel(self) -> None:
            pass

    sent_messages: list[tuple[int, str, dict[str, Any], int]] = []
    send_text_calls: list[tuple[int, str, int | None]] = []
    delete_history: list[int] = []

    tick = [0.0]

    def fake_monotonic() -> float:
        tick[0] += 0.1
        return tick[0]

    def fake_send_message(chat_id: int, text: str, **kwargs: Any) -> int:
        sent_messages.append((chat_id, text, kwargs, 101))
        return 101

    def fake_send_text(
        chat_id: int,
        text: str,
        *,
        first_message_id: int | None = None,
        reply_to_message_id: int | None = None,
        out_chunks: list[str] | None = None,
    ) -> list[int]:
        send_text_calls.append((chat_id, text, first_message_id))
        return [first_message_id or 100]

    def fake_delete_message(chat_id: int, message_id: int) -> None:
        delete_history.append(message_id)

    monkeypatch.setattr("diploid_agent.transport.telegram.time.monotonic", fake_monotonic)
    worker._harness_turn_status = lambda *args, **kwargs: next(status_iter)  # type: ignore[method-assign]
    poller._send_message = fake_send_message  # type: ignore[method-assign]
    poller._send_text = fake_send_text  # type: ignore[method-assign]
    poller._edit_message_text = lambda *args, **kwargs: None  # type: ignore[method-assign]
    poller._delete_message = fake_delete_message  # type: ignore[method-assign]

    worker._stream_turn(FakeFuture(), 42, None)

    # The commit created one new placeholder below message 42.
    assert any(item[1] == "..." for item in sent_messages)

    # The final visible text is exactly what was already committed, so no
    # final sendMessage is issued; the dangling placeholder is deleted.
    assert not send_text_calls
    assert delete_history == [101]


def test_stream_turn_no_duplicate_when_stream_text_has_trailing_whitespace(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """If the streamed text has a trailing space at commit but the final
    reply does not, the final placeholder must be deleted instead of
    re-sending the same visible text."""
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
        intermediate_messages=True,
        intermediate_idle=0.0,
        intermediate_min_chars=1,
    )
    chat_input = ChatInput(chat_id=12345, message_id=1, text="hello")
    worker = TurnWorker(poller, chat_input)

    # Streaming includes a trailing space; final reply is the same but trimmed.
    statuses = [
        {"status": "running", "message_text": "I’ll check. ", "thought_text": ""},
        {"status": "running", "message_text": "I’ll check. ", "thought_text": ""},
    ]
    status_iter = iter(statuses)

    class FakeFuture:
        ticks = 0

        def done(self) -> bool:
            self.ticks += 1
            return self.ticks > len(statuses)

        def result(self) -> dict[str, Any]:
            return {"reply": "I’ll check.", "notice": None}

        def cancel(self) -> None:
            pass

    sent_messages: list[tuple[int, str, dict[str, Any], int]] = []
    send_text_calls: list[tuple[int, str, int | None]] = []
    delete_history: list[int] = []

    tick = [0.0]

    def fake_monotonic() -> float:
        tick[0] += 0.1
        return tick[0]

    def fake_send_message(chat_id: int, text: str, **kwargs: Any) -> int:
        sent_messages.append((chat_id, text, kwargs, 101))
        return 101

    def fake_send_text(
        chat_id: int,
        text: str,
        *,
        first_message_id: int | None = None,
        reply_to_message_id: int | None = None,
        out_chunks: list[str] | None = None,
    ) -> list[int]:
        send_text_calls.append((chat_id, text, first_message_id))
        return [first_message_id or 100]

    def fake_delete_message(chat_id: int, message_id: int) -> None:
        delete_history.append(message_id)

    monkeypatch.setattr("diploid_agent.transport.telegram.time.monotonic", fake_monotonic)
    worker._harness_turn_status = lambda *args, **kwargs: next(status_iter)  # type: ignore[method-assign]
    poller._send_message = fake_send_message  # type: ignore[method-assign]
    poller._send_text = fake_send_text  # type: ignore[method-assign]
    poller._edit_message_text = lambda *args, **kwargs: None  # type: ignore[method-assign]
    poller._delete_message = fake_delete_message  # type: ignore[method-assign]

    worker._stream_turn(FakeFuture(), 42, None)

    # The streaming text was committed as message 42 and a new placeholder (101)
    # started below it.
    assert any(item[1] == "..." for item in sent_messages)

    # The final reply matches the committed visible text, so the final
    # placeholder is deleted and no second message is sent.
    assert not send_text_calls
    assert delete_history == [101]


def test_send_message_forwards_parse_mode(tmp_path: Path) -> None:
    """_send_message should pass parse_mode to the Telegram API."""
    poller = TelegramPoller(
        token="dummy",
        state_dir=tmp_path / ".poller-placeholders",
    )
    calls: list[dict[str, Any]] = []

    def fake_post(url: str, *, data: Any = None, **kwargs: Any) -> httpx.Response:
        calls.append(data or {})
        return _fake_response(200, {"ok": True, "result": {"message_id": 42}})

    poller.client.post = fake_post  # type: ignore[method-assign]
    msg_id = poller._send_message(123, "*bold*", parse_mode="MarkdownV2")

    assert msg_id == 42
    assert calls[0].get("parse_mode") == "MarkdownV2"


def test_send_message_fallback_on_parse_error(tmp_path: Path) -> None:
    """A 400 parse/markdown error should fall back to plain text."""
    poller = TelegramPoller(
        token="dummy",
        state_dir=tmp_path / ".poller-placeholders",
    )
    calls: list[dict[str, Any]] = []

    def fake_post(url: str, *, data: Any = None, **kwargs: Any) -> httpx.Response:
        calls.append(data or {})
        if len(calls) == 1:
            return _fake_response(
                400,
                {
                    "ok": False,
                    "error_code": 400,
                    "description": "Bad Request: can't parse message text",
                },
            )
        return _fake_response(200, {"ok": True, "result": {"message_id": 42}})

    poller.client.post = fake_post  # type: ignore[method-assign]
    msg_id = poller._send_message(123, "*bold*", parse_mode="MarkdownV2")

    assert msg_id == 42
    assert len(calls) == 2
    assert calls[0].get("parse_mode") == "MarkdownV2"
    assert calls[1].get("parse_mode") is None


def test_send_text_uses_markdown_v2_when_configured(tmp_path: Path, monkeypatch: Any) -> None:
    """_send_text should format replies as MarkdownV2 when configured."""
    runtime = _FakeConfigRuntime()
    runtime.telegram.message_format = "markdown_v2"
    poller = TelegramPoller(
        token="dummy",
        state_dir=tmp_path / ".poller-placeholders",
        runtime=runtime,
    )

    calls: list[dict[str, Any]] = []

    def fake_post(url: str, *, data: Any = None, **kwargs: Any) -> httpx.Response:
        calls.append(data or {})
        return _fake_response(200, {"ok": True, "result": {"message_id": 42}})

    poller.client.post = fake_post  # type: ignore[method-assign]

    sent = poller._send_text(123, "**bold**")

    assert sent == [42]
    assert calls[0].get("parse_mode") == "MarkdownV2"
    assert calls[0].get("text") == "*bold*"


def test_send_message_forwards_reply_markup(tmp_path: Path) -> None:
    """_send_message should forward a reply_markup JSON payload."""
    poller = TelegramPoller(
        token="dummy",
        state_dir=tmp_path / ".poller-placeholders",
    )
    calls: list[dict[str, Any]] = []

    def fake_post(url: str, *, data: Any = None, **kwargs: Any) -> httpx.Response:
        calls.append(data or {})
        return _fake_response(200, {"ok": True, "result": {"message_id": 42}})

    poller.client.post = fake_post  # type: ignore[method-assign]
    markup = {"keyboard": [[{"text": "A"}]], "resize_keyboard": True}
    msg_id = poller._send_message(123, "Pick one", reply_markup=markup)

    assert msg_id == 42
    assert calls[0].get("reply_markup") == json.dumps(markup)


def test_keyboard_sweep_rides_first_markup_free_send(tmp_path: Path) -> None:
    """First send per chat clears legacy reply-keyboard fossils; later sends don't."""
    poller = TelegramPoller(
        token="dummy",
        state_dir=tmp_path / ".poller-placeholders",
    )
    calls: list[dict[str, Any]] = []

    def fake_post(url: str, *, data: Any = None, **kwargs: Any) -> httpx.Response:
        calls.append(data or {})
        return _fake_response(200, {"ok": True, "result": {"message_id": 42}})

    poller.client.post = fake_post  # type: ignore[method-assign]

    poller._send_message(123, "first")
    poller._send_message(123, "second")
    poller._send_message(456, "other chat")

    assert json.loads(calls[0]["reply_markup"]) == {"remove_keyboard": True}
    assert "reply_markup" not in calls[1]
    assert json.loads(calls[2]["reply_markup"]) == {"remove_keyboard": True}


def test_keyboard_sweep_skips_pending_question(tmp_path: Path) -> None:
    """A live pending question may own the keyboard — don't remove it."""
    poller = TelegramPoller(
        token="dummy",
        state_dir=tmp_path / ".poller-placeholders",
    )
    calls: list[dict[str, Any]] = []

    def fake_post(url: str, *, data: Any = None, **kwargs: Any) -> httpx.Response:
        calls.append(data or {})
        return _fake_response(200, {"ok": True, "result": {"message_id": 42}})

    poller.client.post = fake_post  # type: ignore[method-assign]
    (tmp_path / ".poller-placeholders").mkdir(parents=True, exist_ok=True)
    (tmp_path / ".poller-placeholders" / "123.ask.json").write_text(
        json.dumps({"chat_id": 123, "options": ["a", "b"]})
    )

    poller._send_message(123, "first")
    poller._send_message(123, "second")

    assert "reply_markup" not in calls[0]
    assert "reply_markup" not in calls[1]


def test_send_text_extracts_ask_block_and_sends_keyboard(tmp_path: Path) -> None:
    """A reply with a ```ask block should be sent as an inline keyboard question."""
    poller = TelegramPoller(
        token="dummy",
        state_dir=tmp_path / ".poller-placeholders",
    )
    calls: list[dict[str, Any]] = []

    def fake_post(url: str, *, data: Any = None, **kwargs: Any) -> httpx.Response:
        calls.append(data or {})
        return _fake_response(200, {"ok": True, "result": {"message_id": 42}})

    poller.client.post = fake_post  # type: ignore[method-assign]

    text = (
        "Which file should I edit?\n\n"
        "```ask\n"
        '{"question": "Which file should I edit?", "options": ["a.py", "b.py"]}\n'
        "```"
    )
    sent = poller._send_text(123, text)

    assert sent == [42]
    assert "Which file should I edit?" in calls[0].get("text", "")
    assert "```ask" not in calls[0].get("text", "")
    assert "a.py" not in calls[0].get("text", "")
    reply_markup = json.loads(calls[0].get("reply_markup", "{}"))
    assert reply_markup["inline_keyboard"] == [
        [{"text": "a.py", "callback_data": "ask_0"}],
        [{"text": "b.py", "callback_data": "ask_1"}],
        [{"text": "Cancel", "callback_data": "ask_cancel"}],
    ]


def test_send_text_cancellable_ask_block(tmp_path: Path) -> None:
    """A cancellable ask block appends a cancel row to the inline keyboard."""
    poller = TelegramPoller(
        token="dummy",
        state_dir=tmp_path / ".poller-placeholders",
    )
    calls: list[dict[str, Any]] = []

    def fake_post(url: str, *, data: Any = None, **kwargs: Any) -> httpx.Response:
        calls.append(data or {})
        return _fake_response(200, {"ok": True, "result": {"message_id": 42}})

    poller.client.post = fake_post  # type: ignore[method-assign]

    text = (
        "Which file?\n\n"
        "```ask\n"
        '{"question": "Which file?", "options": ["a.py", "b.py"], "cancellable": true}\n'
        "```"
    )
    sent = poller._send_text(123, text)

    assert sent == [42]
    reply_markup = json.loads(calls[0].get("reply_markup", "{}"))
    assert reply_markup["inline_keyboard"] == [
        [{"text": "a.py", "callback_data": "ask_0"}],
        [{"text": "b.py", "callback_data": "ask_1"}],
        [{"text": "Cancel", "callback_data": "ask_cancel"}],
    ]


def test_save_and_load_pending_question(tmp_path: Path) -> None:
    """Pending questions can be saved, loaded, and removed."""
    from diploid_agent.transport.interactive import AskBlock

    poller = TelegramPoller(
        token="dummy",
        state_dir=tmp_path / ".poller-placeholders",
    )
    ask = AskBlock(question="Which file?", options=["a.py", "b.py"])
    poller._save_pending_question(123, ask, 42)

    loaded = poller._load_pending_question(123)
    assert loaded is not None
    assert loaded["question"] == "Which file?"
    assert loaded["options"] == ["a.py", "b.py"]
    assert loaded["message_id"] == 42

    poller._remove_pending_question(123)
    assert poller._load_pending_question(123) is None


def test_maybe_answer_pending_question(tmp_path: Path) -> None:
    """A button-press answer is rewritten into a contextual message."""
    from diploid_agent.transport.interactive import AskBlock

    poller = TelegramPoller(
        token="dummy",
        state_dir=tmp_path / ".poller-placeholders",
    )
    poller._save_pending_question(
        123,
        AskBlock(question="Which file?", options=["a.py", "b.py"]),
        42,
    )

    chat_input = ChatInput(chat_id=123, message_id=2, text="a.py")
    answered = poller._maybe_answer_pending_question(chat_input)
    assert "Which file?" in answered.text
    assert "a.py" in answered.text
    assert answered.reply_to == "Which file?"
    assert answered.reply_to_is_bot is True
    assert answered.reply_to_message_id == 42

    # A non-option should clear the pending question and not rewrite.
    poller._save_pending_question(
        123,
        AskBlock(question="Which file?", options=["a.py", "b.py"]),
        42,
    )
    chat_input = ChatInput(chat_id=123, message_id=3, text="something else")
    unchanged = poller._maybe_answer_pending_question(chat_input)
    assert unchanged.text == "something else"
    assert poller._load_pending_question(123) is None


def test_cancel_pending_question(tmp_path: Path) -> None:
    """A cancellable question's cancel button is swallowed and removes the keyboard."""
    poller = TelegramPoller(
        token="dummy",
        state_dir=tmp_path / ".poller-placeholders",
    )

    sent: list[tuple[int, str, dict[str, Any] | None]] = []
    deleted: list[tuple[int, int]] = []

    def fake_send(
        chat_id: int,
        text: str,
        *,
        reply_to_message_id: int | None = None,
        parse_mode: str | None = None,
        reply_markup: dict[str, Any] | None = None,
    ) -> int | None:
        sent.append((chat_id, text, reply_markup))
        return 100

    def fake_delete(chat_id: int, message_id: int) -> None:
        deleted.append((chat_id, message_id))

    poller._send_message = fake_send  # type: ignore[method-assign]
    poller._delete_message = fake_delete  # type: ignore[method-assign]

    poller._save_pending_question(
        123,
        AskBlock(
            question="Which file?",
            options=["a.py", "b.py"],
            cancellable=True,
        ),
        42,
    )

    chat_input = ChatInput(chat_id=123, message_id=2, text="Cancel")
    result = poller._maybe_answer_pending_question(chat_input)
    assert result is None
    assert poller._load_pending_question(123) is None
    assert len(sent) == 1
    assert sent[0][0] == 123
    assert sent[0][1] == "Cancelled."
    assert sent[0][2] == {"remove_keyboard": True}
    assert deleted == [(123, 2)]


def test_parse_update_callback_query() -> None:
    """A callback query from an inline keyboard is parsed as a ChatInput."""
    update = _update(
        callback_query={
            "id": "cq1",
            "from": {"id": 1, "is_bot": False},
            "message": {
                "message_id": 42,
                "chat": {"id": 12345, "type": "private"},
                "text": "Which file?",
            },
            "data": "ask_0",
        }
    )
    parsed = TelegramPoller._parse_update(update)
    assert parsed is not None
    assert parsed.chat_id == 12345
    assert parsed.message_id == 42
    assert parsed.text == "ask_0"
    assert parsed.callback_query_id == "cq1"
    assert parsed.reply_to == "Which file?"
    assert parsed.reply_to_is_bot is True
    assert parsed.reply_to_message_id == 42


def test_parse_update_skips_bot_callback_query() -> None:
    """Callback queries from other bots are ignored."""
    update = _update(
        callback_query={
            "id": "cq1",
            "from": {"id": 0, "is_bot": True},
            "message": {
                "message_id": 42,
                "chat": {"id": 12345, "type": "private"},
                "text": "Which file?",
            },
            "data": "ask_0",
        }
    )
    assert TelegramPoller._parse_update(update) is None


def test_answer_ask_callback(tmp_path: Path) -> None:
    """A valid inline option callback is translated back to the option text."""
    poller = TelegramPoller(
        token="dummy",
        state_dir=tmp_path / ".poller-placeholders",
    )
    answered: list[str] = []
    cleared: list[tuple[int, int]] = []

    def fake_answer(callback_query_id: str) -> None:
        answered.append(callback_query_id)

    def fake_clear(chat_id: int, message_id: int) -> None:
        cleared.append((chat_id, message_id))

    poller._answer_callback_query = fake_answer  # type: ignore[method-assign]
    poller._clear_inline_keyboard = fake_clear  # type: ignore[method-assign]

    poller._save_pending_question(
        123,
        AskBlock(question="Which file?", options=["a.py", "b.py"]),
        42,
    )

    chat_input = ChatInput(
        chat_id=123,
        message_id=42,
        text="ask_0",
        callback_query_id="cq1",
    )
    result = poller._maybe_answer_pending_question(chat_input)

    assert result is not None
    assert "Which file?" in result.text
    assert "a.py" in result.text
    assert result.reply_to == "Which file?"
    assert result.reply_to_message_id == 42
    assert result.callback_query_id is None
    assert poller._load_pending_question(123) is None
    assert answered == ["cq1"]
    assert cleared == [(123, 42)]


def test_cancel_ask_callback(tmp_path: Path) -> None:
    """A cancellable inline cancel callback edits the question and starts no turn."""
    poller = TelegramPoller(
        token="dummy",
        state_dir=tmp_path / ".poller-placeholders",
    )
    answered: list[str] = []
    cleared: list[tuple[int, int]] = []
    edited: list[tuple[int, int, str]] = []

    def fake_answer(callback_query_id: str) -> None:
        answered.append(callback_query_id)

    def fake_clear(chat_id: int, message_id: int) -> None:
        cleared.append((chat_id, message_id))

    def fake_edit(chat_id: int, message_id: int, text: str, *, parse_mode: Any = None) -> bool:
        edited.append((chat_id, message_id, text))
        return True

    poller._answer_callback_query = fake_answer  # type: ignore[method-assign]
    poller._clear_inline_keyboard = fake_clear  # type: ignore[method-assign]
    poller._edit_message_text = fake_edit  # type: ignore[method-assign]

    poller._save_pending_question(
        123,
        AskBlock(
            question="Which file?",
            options=["a.py", "b.py"],
            cancellable=True,
        ),
        42,
    )

    chat_input = ChatInput(
        chat_id=123,
        message_id=42,
        text="ask_cancel",
        callback_query_id="cq1",
    )
    result = poller._maybe_answer_pending_question(chat_input)

    assert result is None
    assert poller._load_pending_question(123) is None
    assert answered == ["cq1"]
    assert edited == [(123, 42, "Cancelled.")]
    assert cleared == [(123, 42)]


def test_stale_ask_callback_ignored(tmp_path: Path) -> None:
    """A callback for an unknown question is ignored and the keyboard is cleared."""
    poller = TelegramPoller(
        token="dummy",
        state_dir=tmp_path / ".poller-placeholders",
    )
    answered: list[str] = []
    cleared: list[tuple[int, int]] = []

    def fake_answer(callback_query_id: str) -> None:
        answered.append(callback_query_id)

    def fake_clear(chat_id: int, message_id: int) -> None:
        cleared.append((chat_id, message_id))

    poller._answer_callback_query = fake_answer  # type: ignore[method-assign]
    poller._clear_inline_keyboard = fake_clear  # type: ignore[method-assign]

    chat_input = ChatInput(
        chat_id=123,
        message_id=42,
        text="ask_0",
        callback_query_id="cq1",
    )
    result = poller._maybe_answer_pending_question(chat_input)

    assert result is None
    assert answered == ["cq1"]
    assert cleared == [(123, 42)]


def test_stream_turn_strips_ask_block(tmp_path: Path, monkeypatch: Any) -> None:
    """The streaming placeholder text does not contain the ```ask fence."""
    poller = TelegramPoller(
        token="dummy",
        state_dir=tmp_path / ".poller-placeholders",
    )
    poller._stream_thoughts[123] = False

    edited: list[str] = []

    def fake_edit(chat_id: int, message_id: int, text: str, *, parse_mode: Any = None) -> None:
        edited.append(text)

    def fake_delete(chat_id: int, message_id: int) -> bool:
        return True

    poller._edit_message_text = fake_edit  # type: ignore[method-assign]
    poller._delete_message = fake_delete  # type: ignore[method-assign]

    chat_input = ChatInput(chat_id=123, message_id=1, text="hi")
    worker = TurnWorker(poller, chat_input)

    status_calls = 0

    def fake_turn_status(wait: float = 0.0) -> dict[str, Any]:
        nonlocal status_calls
        status_calls += 1
        if status_calls == 1:
            return {
                "status": "running",
                "message_text": (
                    'Which file?\n\n```ask\n{"question": "Which file?", "options": ["a.py"]}\n```'
                ),
            }
        return {"status": "idle"}

    worker._harness_turn_status = fake_turn_status  # type: ignore[method-assign]

    class FakeFuture:
        def __init__(self) -> None:
            self._checks = 0
            self._result: dict[str, Any] = {"reply": "", "notice": None}

        def done(self) -> bool:
            self._checks += 1
            return self._checks > 1

        def result(self) -> dict[str, Any]:
            return self._result

        def cancel(self) -> None:
            pass

    worker._stream_turn(FakeFuture(), 1, None)

    assert edited
    assert "```ask" not in edited[0]
    assert "a.py" not in edited[0]
    assert "Which file?" in edited[0]


class _FailingClient:
    def get(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("boom")

    def post(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("boom")


def test_harness_subagent_status_with_subagents() -> None:
    poller = TelegramPoller(token="dummy", harness_url="http://localhost")
    poller._local.client = _FakeClient(
        {
            "http://localhost/subagents/12345": {
                "chat_id": "12345",
                "subagents": [
                    {
                        "dispatch_id": "d-1",
                        "status": "running",
                        "summary": "Working on it",
                        "started_at": 0.0,
                        "finished_at": None,
                    },
                    {
                        "dispatch_id": "d-2",
                        "status": "completed",
                        "summary": "Done",
                        "started_at": 0.0,
                        "finished_at": 1.0,
                    },
                ],
            },
        }
    )
    result = poller._harness_subagent_status(12345)
    assert "running: d-1" in result
    assert "completed: d-2" in result
    assert "Working on it" in result
    assert "Done" in result
    assert "00:00:00" in result


def test_harness_subagent_status_empty() -> None:
    poller = TelegramPoller(token="dummy", harness_url="http://localhost")
    poller._local.client = _FakeClient(
        {
            "http://localhost/subagents/12345": {
                "chat_id": "12345",
                "subagents": [],
            },
        }
    )
    result = poller._harness_subagent_status(12345)
    assert result == "No background subagents for this chat."


def test_harness_subagent_status_error() -> None:
    poller = TelegramPoller(token="dummy", harness_url="http://localhost")
    poller._local.client = _FailingClient()
    result = poller._harness_subagent_status(12345)
    assert "Sorry" in result


def test_handle_update_routes_subagents_command(tmp_path: Path) -> None:
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
    )
    sent: list[tuple[int, str, int | None]] = []

    def fake_send(
        chat_id: int,
        text: str,
        *,
        reply_to_message_id: int | None = None,
        first_message_id: int | None = None,
        out_chunks: list[str] | None = None,
    ) -> None:
        sent.append((chat_id, text, reply_to_message_id))

    poller._send_text = fake_send
    poller._harness_subagent_status = lambda chat_id: "Subagent status"
    update = _update(
        message={
            "message_id": 1,
            "chat": {"id": 12345, "type": "private"},
            "from": {"id": 1, "is_bot": False},
            "text": "/subagents",
        }
    )
    poller._handle_update(update)
    assert sent == [(12345, "Subagent status", 1)]


class _FakeDeliveryRuntime:
    """Runtime stub for delivery and queue tests."""

    def __init__(self, outbox: list[ChatResult] | None = None) -> None:
        self._outbox = outbox or []
        self.outbox_calls: list[tuple[str, float]] = []
        self.process_calls: list[ChatInput] = []
        self.config = _FakeConfigRuntime()

    def get_config(self) -> dict[str, Any]:
        return {
            "harness": {
                "notifications": {"enabled": True, "outbox_delivery": True},
                "telegram": self.config.telegram.model_dump(mode="json"),
            }
        }

    def outbox_pop(
        self,
        chat_id: str | None = None,
        wait: float = 0.0,
        return_chat_id: bool = False,
    ) -> ChatResult | tuple[str, ChatResult] | None:
        self.outbox_calls.append((chat_id or "", wait, return_chat_id))
        if not self._outbox:
            return None
        result = self._outbox.pop(0)
        if return_chat_id:
            return (chat_id or "12345", result)
        return result

    def process(
        self,
        chat_id: str,
        message: str,
        *,
        reply_to: str | None = None,
        reply_to_is_bot: bool | None = None,
        reply_to_message_id: int | None = None,
        notify: bool = False,
        lane_class: str = "unknown",
    ) -> ChatResult:
        self.process_calls.append(
            ChatInput(
                chat_id=int(chat_id),
                message_id=0,
                text=message,
                reply_to=reply_to,
                reply_to_is_bot=reply_to_is_bot,
                reply_to_message_id=reply_to_message_id,
            )
        )
        return ChatResult(reply=f"reply: {message}", turn_number=1)

    def stop(self, chat_id: str) -> None:
        pass


def test_delivery_worker_sends_outbox_result(tmp_path: Path) -> None:
    """A DeliveryWorker long-polls the outbox and sends new results."""
    runtime = _FakeDeliveryRuntime(
        outbox=[
            ChatResult(reply="outbox reply", turn_number=1),
        ]
    )
    poller = TelegramPoller(
        token="dummy",
        runtime=runtime,  # type: ignore[arg-type]
        state_dir=tmp_path / ".poller-placeholders",
    )
    sent: list[tuple[int, str, int | None]] = []

    def fake_send(
        chat_id: int,
        text: str,
        *,
        reply_to_message_id: int | None = None,
        first_message_id: int | None = None,
        out_chunks: list[str] | None = None,
    ) -> list[int]:
        sent.append((chat_id, text, reply_to_message_id))
        return [100]

    poller._send_text = fake_send  # type: ignore[method-assign]
    poller._last_user_message_ids[12345] = 50

    worker = DeliveryWorker(poller, 12345)
    worker.start()
    time.sleep(0.2)
    worker.stop()
    worker.join(timeout=2.0)

    assert sent == [(12345, "outbox reply", 50)]


def _make_wake_poller(
    tmp_path: Path,
    runtime: _FakeDeliveryRuntime,
) -> tuple[TelegramPoller, SimpleNamespace]:
    """Poller with send/edit/delete captures for wake-display tests."""
    poller = TelegramPoller(
        token="dummy",
        runtime=runtime,  # type: ignore[arg-type]
        state_dir=tmp_path / ".poller-placeholders",
    )
    io = SimpleNamespace(sent=[], edits=[], deleted=[], placeholders=[])
    sent_ids = iter(range(9000, 9999))

    poller._send_message = lambda chat_id, text, **kw: (  # type: ignore[method-assign]
        io.placeholders.append((chat_id, text)) or next(sent_ids)
    )
    poller._send_text = lambda chat_id, text, **kw: (  # type: ignore[method-assign]
        io.sent.append((chat_id, text)) or [next(sent_ids)]
    )
    poller._edit_message_text = lambda chat_id, message_id, text: (  # type: ignore[method-assign]
        io.edits.append((chat_id, text))
    )
    poller._delete_message = lambda chat_id, message_id: io.deleted.append(message_id)  # type: ignore[method-assign]
    return poller, io


def test_wake_display_streams_marker_result(tmp_path: Path) -> None:
    """A turn_started marker spawns a display; the routed result finalizes it."""
    runtime = _FakeDeliveryRuntime(
        outbox=[
            {"kind": "turn_started", "chat_id": "12345", "result": None},
            ChatResult(reply="wake reply", turn_number=2, session_number=1),
        ]
    )
    statuses = iter(
        [
            {"status": "running", "message_text": "wake rep", "thought_text": ""},
            {"status": "idle", "message_text": "", "thought_text": ""},
        ]
    )
    runtime.turn_status = lambda chat_id, wait=0.0: next(  # type: ignore[attr-defined]
        statuses, {"status": "idle", "message_text": "", "thought_text": ""}
    )
    poller, io = _make_wake_poller(tmp_path, runtime)
    poller._last_user_message_ids[12345] = 50

    worker = DeliveryWorker(poller, 12345)
    worker.start()
    time.sleep(0.8)
    worker.stop()
    worker.join(timeout=2.0)

    assert any("wake reply" in text for _, text in io.sent)
    assert poller._wake_displays == {}
    assert not (tmp_path / ".poller-placeholders" / "12345.json").exists()


def test_wake_display_marker_swallowed_for_non_telegram_chat(tmp_path: Path) -> None:
    """A marker for a non-Telegram chat is consumed without spawning a display."""
    runtime = _FakeDeliveryRuntime(
        outbox=[
            {"kind": "turn_started", "chat_id": "webchat-1", "result": None},
            ChatResult(reply="normal reply", turn_number=1),
        ]
    )
    poller, io = _make_wake_poller(tmp_path, runtime)

    worker = DeliveryWorker(poller, 12345)
    worker.start()
    time.sleep(0.4)
    worker.stop()
    worker.join(timeout=2.0)

    assert poller._wake_displays == {}
    assert io.sent == [(12345, "normal reply")]


def test_wake_display_disabled_by_flag(tmp_path: Path) -> None:
    """wake_stream=False: marker is consumed but no display is spawned."""
    runtime = _FakeDeliveryRuntime(
        outbox=[
            {"kind": "turn_started", "chat_id": "12345", "result": None},
            ChatResult(reply="wake reply", turn_number=2),
        ]
    )
    runtime.turn_status = lambda chat_id, wait=0.0: {  # type: ignore[attr-defined]
        "status": "idle",
        "message_text": "",
        "thought_text": "",
    }
    poller, io = _make_wake_poller(tmp_path, runtime)
    poller._static_telegram_config = TelegramConfig(wake_stream=False)

    worker = DeliveryWorker(poller, 12345)
    worker.start()
    time.sleep(0.4)
    worker.stop()
    worker.join(timeout=2.0)

    assert poller._wake_displays == {}
    assert io.sent == [(12345, "wake reply")]


def test_wake_display_finalize_without_routed_result(tmp_path: Path, monkeypatch: Any) -> None:
    """If the result never routes, the display finalizes from streamed text."""
    from diploid_agent.transport.telegram.workers import WakeDisplayWorker

    monkeypatch.setattr(WakeDisplayWorker, "_RESULT_GRACE", 0.5)
    runtime = _FakeDeliveryRuntime(
        outbox=[{"kind": "turn_started", "chat_id": "12345", "result": None}]
    )
    statuses = iter(
        [
            {"status": "running", "message_text": "partial text", "thought_text": ""},
            {"status": "idle", "message_text": "", "thought_text": ""},
        ]
    )
    runtime.turn_status = lambda chat_id, wait=0.0: next(  # type: ignore[attr-defined]
        statuses, {"status": "idle", "message_text": "", "thought_text": ""}
    )
    poller, io = _make_wake_poller(tmp_path, runtime)

    worker = WakeDisplayWorker(poller, 12345)
    poller._wake_displays[12345] = worker
    worker.start()
    worker.join(timeout=10.0)

    assert not worker.is_alive()
    assert any("partial text" in text for _, text in io.sent)
    assert poller._wake_displays == {}


def test_wake_display_stale_marker_leaves_no_message(tmp_path: Path, monkeypatch: Any) -> None:
    """A marker for an already-terminal turn must not leave a stray message.

    The outcome today is a benign flicker — the display creates a "..."
    placeholder, gets an empty reply, and deletes it. This pins that
    outcome so it can't quietly regress into a visible post.
    """
    from diploid_agent.transport.telegram.workers import WakeDisplayWorker

    monkeypatch.setattr(WakeDisplayWorker, "_RESULT_GRACE", 0.3)
    runtime = _FakeDeliveryRuntime(
        outbox=[{"kind": "turn_started", "chat_id": "12345", "result": None}]
    )
    runtime.turn_status = lambda chat_id, wait=0.0: {  # type: ignore[attr-defined]
        "status": "idle",
        "message_text": "",
        "thought_text": "",
    }
    poller, io = _make_wake_poller(tmp_path, runtime)

    worker = DeliveryWorker(poller, 12345)
    worker.start()
    deadline = time.time() + 5.0
    while time.time() < deadline:
        if io.deleted and not poller._wake_displays:
            break
        time.sleep(0.1)
    worker.stop()
    worker.join(timeout=2.0)

    assert io.sent == []
    assert io.deleted  # the "..." placeholder was deleted, not left behind
    assert poller._wake_displays == {}


def test_wake_display_transient_result_does_not_finish(tmp_path: Path) -> None:
    """Transient items (heartbeat nudge, mesh float) deliver standalone —
    they must not finish() the live display and strand the real reply."""
    runtime = _FakeDeliveryRuntime(
        outbox=[
            {"kind": "turn_started", "chat_id": "12345", "result": None},
            ChatResult(reply="⏳ Still thinking... (30s)", transient=True),
            ChatResult(reply="wake reply", turn_number=2, session_number=1),
        ]
    )
    statuses = iter(
        [
            {"status": "running", "message_text": "wake rep", "thought_text": ""},
            {"status": "idle", "message_text": "", "thought_text": ""},
        ]
    )
    runtime.turn_status = lambda chat_id, wait=0.0: next(  # type: ignore[attr-defined]
        statuses, {"status": "idle", "message_text": "", "thought_text": ""}
    )
    poller, io = _make_wake_poller(tmp_path, runtime)
    poller._last_user_message_ids[12345] = 50
    sent_detail: list[dict[str, Any]] = []
    poller._send_text = lambda chat_id, text, **kw: (  # type: ignore[method-assign]
        sent_detail.append({"chat_id": chat_id, "text": text, **kw}) or [999]
    )

    worker = DeliveryWorker(poller, 12345)
    worker.start()
    deadline = time.time() + 5.0
    while time.time() < deadline:
        if any(s["text"] == "wake reply" for s in sent_detail):
            break
        time.sleep(0.1)
    worker.stop()
    worker.join(timeout=2.0)

    # The display posts its placeholder eagerly so a thinking-phase turn is
    # visible before any reply text streams.
    assert io.placeholders[0] == (12345, "...")
    # The nudge went out standalone (direct outbox path, reply_to the user
    # message) instead of finalizing the display...
    nudge = next(s for s in sent_detail if "Still thinking" in s["text"])
    assert nudge.get("first_message_id") is None
    # ...and the real reply finalized through the placeholder edit path.
    final = next(s for s in sent_detail if s["text"] == "wake reply")
    assert final.get("first_message_id") is not None
    # The wake worker pops itself from _wake_displays in its own cleanup,
    # which can land after the final send — wait rather than assert a race.
    deadline = time.time() + 5.0
    while poller._wake_displays and time.time() < deadline:
        time.sleep(0.05)
    assert poller._wake_displays == {}


def _seed_tombstone(
    poller: TelegramPoller,
    chat_id: int = 12345,
    *,
    full_text: str = "wake reply",
    last_message_id: int | None = 9001,
    last_bubble_content: str = "wake reply",
    session_number: int | None = 1,
    turn_number: int | None = 2,
) -> None:
    from diploid_agent.transport.telegram.models import WakeTombstone

    poller._wake_tombstones[chat_id] = WakeTombstone(
        full_text=full_text,
        last_message_id=last_message_id,
        last_bubble_content=last_bubble_content,
        session_number=session_number,
        turn_number=turn_number,
        finalized_at=time.monotonic(),
    )


def test_tombstone_drops_pure_duplicate(tmp_path: Path) -> None:
    """A late result identical to the finalized text is dropped, not resent."""
    runtime = _FakeDeliveryRuntime()
    poller, io = _make_wake_poller(tmp_path, runtime)
    _seed_tombstone(poller)
    worker = DeliveryWorker(poller, 12345)

    worker._deliver(12345, ChatResult(reply="wake reply", session_number=1, turn_number=2))

    assert io.sent == []
    assert io.edits == []
    assert poller._wake_tombstones == {}


def test_tombstone_folds_extended_result(tmp_path: Path) -> None:
    """A late result extending the finalized text edits the delta into the last bubble."""
    runtime = _FakeDeliveryRuntime()
    poller, io = _make_wake_poller(tmp_path, runtime)
    _seed_tombstone(poller)
    worker = DeliveryWorker(poller, 12345)

    worker._deliver(
        12345, ChatResult(reply="wake reply — plus a late tail", session_number=1, turn_number=2)
    )

    assert io.sent == []
    assert io.edits == [(12345, "wake reply — plus a late tail")]
    assert poller._wake_tombstones == {}


def test_tombstone_overflow_sends_delta_alone(tmp_path: Path) -> None:
    """A delta that would overflow 4096 goes out as its own bounded message."""
    runtime = _FakeDeliveryRuntime()
    poller, io = _make_wake_poller(tmp_path, runtime)
    _seed_tombstone(poller, last_bubble_content="x" * 4000)
    worker = DeliveryWorker(poller, 12345)

    worker._deliver(
        12345, ChatResult(reply="wake reply" + "y" * 200, session_number=1, turn_number=2)
    )

    assert io.edits == []
    assert io.sent == [(12345, "y" * 200)]
    assert poller._wake_tombstones == {}


def test_tombstone_turn_mismatch_sends_and_keeps(tmp_path: Path) -> None:
    """A (session, turn) mismatch direct-sends and leaves the tombstone."""
    runtime = _FakeDeliveryRuntime()
    poller, io = _make_wake_poller(tmp_path, runtime)
    _seed_tombstone(poller)
    worker = DeliveryWorker(poller, 12345)

    worker._deliver(12345, ChatResult(reply="wake reply", session_number=1, turn_number=3))

    assert io.sent == [(12345, "wake reply")]
    assert io.edits == []
    assert 12345 in poller._wake_tombstones


def test_tombstone_diverged_result_fails_open(tmp_path: Path) -> None:
    """A matched turn whose text diverged direct-sends — and consumes the tombstone."""
    runtime = _FakeDeliveryRuntime()
    poller, io = _make_wake_poller(tmp_path, runtime)
    _seed_tombstone(poller)
    worker = DeliveryWorker(poller, 12345)

    worker._deliver(
        12345, ChatResult(reply="something else entirely", session_number=1, turn_number=2)
    )

    assert io.sent == [(12345, "something else entirely")]
    assert io.edits == []
    assert poller._wake_tombstones == {}


def test_tombstone_ignores_transient(tmp_path: Path) -> None:
    """Transient results bypass the tombstone entirely."""
    runtime = _FakeDeliveryRuntime()
    poller, io = _make_wake_poller(tmp_path, runtime)
    _seed_tombstone(poller)
    worker = DeliveryWorker(poller, 12345)

    worker._deliver(
        12345,
        ChatResult(reply="wake reply", session_number=1, turn_number=2, transient=True),
    )

    assert io.sent == [(12345, "wake reply")]
    assert 12345 in poller._wake_tombstones


def test_turn_started_clears_tombstone(tmp_path: Path) -> None:
    """A new turn_started marker clears any stale tombstone for the chat."""
    runtime = _FakeDeliveryRuntime()
    poller, _io = _make_wake_poller(tmp_path, runtime)
    _seed_tombstone(poller)

    poller._start_wake_display(12345)
    try:
        assert poller._wake_tombstones == {}
        assert 12345 in poller._wake_displays
    finally:
        spawned = poller._wake_displays.pop(12345, None)
        if spawned is not None:
            spawned.finish({})
            spawned.join(timeout=5.0)


def test_wake_display_tombstone_written_on_grace_miss(tmp_path: Path, monkeypatch: Any) -> None:
    """Grace-miss exit writes a tombstone carrying marker ids + sent bubble id."""
    from diploid_agent.transport.telegram.workers import WakeDisplayWorker

    monkeypatch.setattr(WakeDisplayWorker, "_RESULT_GRACE", 0.5)
    runtime = _FakeDeliveryRuntime(
        outbox=[
            {
                "kind": "turn_started",
                "chat_id": "12345",
                "session_number": 3,
                "turn_number": 7,
                "result": None,
            }
        ]
    )
    statuses = iter(
        [
            {"status": "running", "message_text": "partial text", "thought_text": ""},
            {"status": "idle", "message_text": "", "thought_text": ""},
        ]
    )
    runtime.turn_status = lambda chat_id, wait=0.0: next(  # type: ignore[attr-defined]
        statuses, {"status": "idle", "message_text": "", "thought_text": ""}
    )
    poller, io = _make_wake_poller(tmp_path, runtime)

    worker = DeliveryWorker(poller, 12345)
    worker.start()
    deadline = time.time() + 10.0
    while time.time() < deadline and 12345 not in poller._wake_tombstones:
        time.sleep(0.05)
    worker.stop()
    worker.join(timeout=2.0)

    assert any("partial text" in text for _, text in io.sent)
    tombstone = poller._wake_tombstones[12345]
    assert tombstone.full_text == "partial text"
    assert tombstone.session_number == 3
    assert tombstone.turn_number == 7
    assert tombstone.last_message_id is not None
    assert tombstone.finalized_at > 0


def test_wake_display_routed_result_leaves_no_tombstone(tmp_path: Path) -> None:
    """A finish()-routed exit must not write a tombstone."""
    runtime = _FakeDeliveryRuntime(
        outbox=[
            {"kind": "turn_started", "chat_id": "12345", "result": None},
            ChatResult(reply="wake reply", turn_number=2, session_number=1),
        ]
    )
    statuses = iter(
        [
            {"status": "running", "message_text": "wake rep", "thought_text": ""},
            {"status": "idle", "message_text": "", "thought_text": ""},
        ]
    )
    runtime.turn_status = lambda chat_id, wait=0.0: next(  # type: ignore[attr-defined]
        statuses, {"status": "idle", "message_text": "", "thought_text": ""}
    )
    poller, io = _make_wake_poller(tmp_path, runtime)
    poller._last_user_message_ids[12345] = 50

    worker = DeliveryWorker(poller, 12345)
    worker.start()
    deadline = time.time() + 5.0
    while not io.sent and time.time() < deadline:
        time.sleep(0.05)
    worker.stop()
    worker.join(timeout=2.0)

    assert any("wake reply" in text for _, text in io.sent)
    assert poller._wake_tombstones == {}


def test_send_text_out_chunks_captures_rendered(tmp_path: Path, monkeypatch: Any) -> None:
    """out_chunks captures exactly the content each sent bubble carries."""
    runtime = _FakeDeliveryRuntime()
    poller = TelegramPoller(
        token="dummy",
        runtime=runtime,  # type: ignore[arg-type]
        state_dir=tmp_path / ".poller-placeholders",
    )
    ids = iter(range(100, 200))
    sent_contents: list[str] = []
    monkeypatch.setattr(
        poller,
        "_send_message",
        lambda chat_id, text, **kw: sent_contents.append(text) or next(ids),
    )

    chunks: list[str] = []
    sent = poller._send_text(12345, "a" * 5000, out_chunks=chunks)

    assert len(sent) == 2
    assert chunks == sent_contents


def test_turn_worker_queued_input_is_processed(tmp_path: Path) -> None:
    """A second message sent while a turn is running is queued and processed next."""
    slow_runtime = _FakeDeliveryRuntime()
    slow_calls: list[str] = []

    def slow_process(chat_id: str, message: str, **kwargs: Any) -> ChatResult:
        slow_calls.append(message)
        time.sleep(0.2)
        return ChatResult(reply=f"reply: {message}", turn_number=1)

    slow_runtime.process = slow_process  # type: ignore[method-assign]
    slow_poller = TelegramPoller(
        token="dummy",
        runtime=slow_runtime,  # type: ignore[arg-type]
        state_dir=tmp_path / ".poller-placeholders",
    )
    sent: list[str] = []

    def fake_send(
        chat_id: int,
        text: str,
        *,
        reply_to_message_id: int | None = None,
        first_message_id: int | None = None,
        out_chunks: list[str] | None = None,
    ) -> list[int]:
        sent.append(text)
        return [100]

    slow_poller._send_text = fake_send  # type: ignore[method-assign]
    slow_poller._send_message = lambda *args, **kwargs: 100  # type: ignore[method-assign]
    slow_poller._edit_message_text = lambda *args, **kwargs: None  # type: ignore[method-assign]
    slow_poller._delete_message = lambda *args, **kwargs: None  # type: ignore[method-assign]
    slow_poller._register_message_ids = lambda *args, **kwargs: None  # type: ignore[method-assign]
    slow_poller._typing_context = lambda chat_id: nullcontext()  # type: ignore[method-assign]

    TurnWorker._harness_turn_status = (  # type: ignore[method-assign]
        lambda self, *args, **kwargs: {"status": "idle"}
    )

    worker = TurnWorker(slow_poller, ChatInput(chat_id=123, message_id=1, text="first"))
    worker.start()
    time.sleep(0.05)

    # Queue a second message while the first is running.
    second = ChatInput(chat_id=123, message_id=2, text="second")
    worker.steer(second)

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and worker.is_alive():
        time.sleep(0.05)
    worker.join(timeout=1.0)

    assert slow_calls == ["first", "second"]
    assert not worker.is_alive()


def test_handle_update_starts_worker_and_queues_messages(tmp_path: Path) -> None:
    """Two messages arriving in quick succession are queued and processed in order."""
    runtime = _FakeDeliveryRuntime()
    poller = TelegramPoller(
        token="dummy",
        runtime=runtime,  # type: ignore[arg-type]
        state_dir=tmp_path / ".poller-placeholders",
    )
    sent: list[str] = []

    def fake_send(
        chat_id: int,
        text: str,
        *,
        reply_to_message_id: int | None = None,
        first_message_id: int | None = None,
        out_chunks: list[str] | None = None,
    ) -> list[int]:
        sent.append(text)
        return [100]

    poller._send_text = fake_send  # type: ignore[method-assign]
    poller._send_message = lambda *args, **kwargs: 100  # type: ignore[method-assign]
    poller._edit_message_text = lambda *args, **kwargs: None  # type: ignore[method-assign]
    poller._delete_message = lambda *args, **kwargs: None  # type: ignore[method-assign]
    poller._register_message_ids = lambda *args, **kwargs: None  # type: ignore[method-assign]

    # Patch the worker harness to be deterministic and fast.
    def fake_harness_chat(self: TurnWorker, chat_input: ChatInput) -> dict[str, Any]:
        time.sleep(0.05)
        return {"reply": f"reply: {chat_input.text}", "turn_number": 1}

    def fake_harness_turn_status(self: TurnWorker, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return {"status": "idle"}

    TurnWorker._harness_turn_status = fake_harness_turn_status  # type: ignore[method-assign]
    TurnWorker._harness_chat = fake_harness_chat  # type: ignore[method-assign]

    poller._handle_update(
        _update(
            message={
                "message_id": 1,
                "chat": {"id": 123, "type": "private"},
                "from": {"id": 1, "is_bot": False},
                "text": "first",
            }
        )
    )

    # Give the worker a chance to start, then send a second message.
    time.sleep(0.02)
    poller._handle_update(
        _update(
            message={
                "message_id": 2,
                "chat": {"id": 123, "type": "private"},
                "from": {"id": 1, "is_bot": False},
                "text": "second",
            }
        )
    )

    # Wait for both to be processed and the worker to finish.
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        with poller._worker_lock:
            if not poller._active_workers.get(123) and not poller._pending_inputs.get(123):
                break
        time.sleep(0.05)

    assert "reply: first" in sent
    assert "reply: second" in sent


def test_handle_update_routes_graceful_restart_command(tmp_path: Path) -> None:
    """/graceful_restart without an argument uses the runtime persona name."""
    runtime = _FakeConfigRuntime()
    runtime.config = SimpleNamespace(persona=SimpleNamespace(name="test-pilot"))
    poller = TelegramPoller(
        token="dummy",
        runtime=runtime,
        state_dir=tmp_path / ".poller-placeholders",
    )
    sent: list[tuple[int, str, int | None]] = []

    def fake_send(
        chat_id: int,
        text: str,
        *,
        reply_to_message_id: int | None = None,
        first_message_id: int | None = None,
        out_chunks: list[str] | None = None,
    ) -> None:
        sent.append((chat_id, text, reply_to_message_id))

    poller._send_text = fake_send
    poller._harness_graceful_restart = lambda chat_id, service: {
        "reply": f"Restarting {service}",
        "notice": None,
    }
    update = _update(
        message={
            "message_id": 1,
            "chat": {"id": 12345, "type": "private"},
            "from": {"id": 1, "is_bot": False},
            "text": "/graceful_restart",
        }
    )
    poller._handle_update(update)
    assert sent == [(12345, "Restarting test-pilot.service", 1)]


def test_handle_update_routes_graceful_restart_with_explicit_service(tmp_path: Path) -> None:
    """/graceful_restart with an explicit service name uses that name."""
    runtime = _FakeConfigRuntime()
    runtime.config = SimpleNamespace(persona=SimpleNamespace(name="test-pilot"))
    poller = TelegramPoller(
        token="dummy",
        runtime=runtime,
        state_dir=tmp_path / ".poller-placeholders",
    )
    sent: list[tuple[int, str, int | None]] = []

    def fake_send(
        chat_id: int,
        text: str,
        *,
        reply_to_message_id: int | None = None,
        first_message_id: int | None = None,
        out_chunks: list[str] | None = None,
    ) -> None:
        sent.append((chat_id, text, reply_to_message_id))

    poller._send_text = fake_send
    poller._harness_graceful_restart = lambda chat_id, service: {
        "reply": f"Restarting {service}",
        "notice": None,
    }
    update = _update(
        message={
            "message_id": 1,
            "chat": {"id": 12345, "type": "private"},
            "from": {"id": 1, "is_bot": False},
            "text": "/graceful_restart my-service.service",
        }
    )
    poller._handle_update(update)
    assert sent == [(12345, "Restarting my-service.service", 1)]


def test_sync_bot_menu_posts_setmycommands(tmp_path: Path) -> None:
    """Startup pushes the command menu via setMyCommands."""
    from diploid_agent.transport.telegram.commands import _BOT_COMMAND_RE

    poller = TelegramPoller(
        token="dummy",
        runtime=_FakeConfigRuntime(),
        state_dir=tmp_path / ".poller-placeholders",
    )
    calls: list[tuple[str, dict]] = []
    poller._api = lambda method, **kw: calls.append((method, kw)) or {"ok": True}

    poller._sync_bot_menu()

    assert len(calls) == 1
    method, params = calls[0]
    assert method == "setMyCommands"
    assert params["throttle"] is False
    commands = json.loads(params["commands"])
    names = {c["command"] for c in commands}
    assert {"graceful_restart", "help", "new", "stop"} <= names
    for c in commands:
        assert _BOT_COMMAND_RE.fullmatch(c["command"])
        assert c["description"]


def test_sync_bot_menu_disabled_by_flag(tmp_path: Path) -> None:
    """telegram.bot_menu=false skips the sync entirely."""
    runtime = _FakeConfigRuntime()
    runtime.telegram.bot_menu = False
    poller = TelegramPoller(
        token="dummy",
        runtime=runtime,
        state_dir=tmp_path / ".poller-placeholders",
    )
    calls: list[tuple[str, dict]] = []
    poller._api = lambda method, **kw: calls.append((method, kw)) or {"ok": True}

    poller._sync_bot_menu()

    assert calls == []


def test_sync_bot_menu_failure_is_nonfatal(tmp_path: Path) -> None:
    """A Telegram failure logs a warning and never blocks the poller."""

    def boom(method: str, **kw: Any) -> dict:
        raise RuntimeError("telegram down")

    poller = TelegramPoller(
        token="dummy",
        runtime=_FakeConfigRuntime(),
        state_dir=tmp_path / ".poller-placeholders",
    )
    poller._api = boom

    poller._sync_bot_menu()  # must not raise


# ---------------------------------------------------------------------------
# Attachment transfer
# ---------------------------------------------------------------------------


def test_parse_update_photo_uses_largest_variant() -> None:
    update = _update(
        message={
            "message_id": 7,
            "chat": {"id": 12345, "type": "private"},
            "from": {"id": 1, "is_bot": False},
            "caption": "look at this",
            "photo": [
                {"file_id": "small", "width": 90, "height": 90, "file_size": 100},
                {"file_id": "big", "width": 800, "height": 800, "file_size": 5000},
                {"file_id": "mid", "width": 320, "height": 320, "file_size": 800},
            ],
        }
    )
    parsed = TelegramPoller._parse_update(update)
    assert isinstance(parsed, ChatInput)
    assert parsed.text == "look at this"
    assert len(parsed.attachments) == 1
    att = parsed.attachments[0]
    assert att.kind == "photo"
    assert att.file_id == "big"
    assert att.file_size == 5000


def test_parse_update_captionless_media_still_parsed() -> None:
    update = _update(
        message={
            "message_id": 8,
            "chat": {"id": 12345, "type": "private"},
            "from": {"id": 1, "is_bot": False},
            "document": {
                "file_id": "doc1",
                "file_name": "notes.txt",
                "mime_type": "text/plain",
                "file_size": 42,
            },
        }
    )
    parsed = TelegramPoller._parse_update(update)
    assert isinstance(parsed, ChatInput)
    assert parsed.text == ""
    assert len(parsed.attachments) == 1
    att = parsed.attachments[0]
    assert att.kind == "document"
    assert att.file_name == "notes.txt"
    assert att.mime_type == "text/plain"


def test_parse_update_all_media_keys() -> None:
    for key in ("voice", "video", "video_note", "sticker", "animation", "audio"):
        update = _update(
            message={
                "message_id": 9,
                "chat": {"id": 12345, "type": "private"},
                "from": {"id": 1, "is_bot": False},
                key: {"file_id": f"{key}-id"},
            }
        )
        parsed = TelegramPoller._parse_update(update)
        assert parsed is not None, key
        assert parsed.attachments[0].kind == key


class _FakeStreamResponse:
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        pass

    def raise_for_status(self) -> None:
        pass

    def iter_bytes(self, size: int) -> Any:
        yield from self._chunks


class _AttachmentClient:
    """Fake httpx client: post() answers getFile, stream() serves file bytes."""

    def __init__(
        self,
        file_path: str = "photos/f.jpg",
        file_size: int = 4,
        chunks: list[bytes] | None = None,
    ) -> None:
        self._file_path = file_path
        self._file_size = file_size
        self._chunks = chunks if chunks is not None else [b"data"]
        self.streamed_urls: list[str] = []

    def post(self, url: str, **kwargs: Any) -> _FakeResponse:
        return _FakeResponse(
            {
                "ok": True,
                "result": {"file_path": self._file_path, "file_size": self._file_size},
            }
        )

    def stream(self, method: str, url: str, **kwargs: Any) -> _FakeStreamResponse:
        self.streamed_urls.append(url)
        return _FakeStreamResponse(self._chunks)


def _attachment_poller(tmp_path: Path, client: Any) -> TelegramPoller:
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
        sessions_root=tmp_path / "sessions",
    )
    poller._local.client = client
    return poller


def test_ingest_saves_attachment_and_annotates(tmp_path: Path) -> None:
    client = _AttachmentClient(file_path="documents/notes.txt", chunks=[b"hello file"])
    poller = _attachment_poller(tmp_path, client)
    ci = ChatInput(
        chat_id=12345,
        message_id=11,
        text="read this",
        attachments=(
            TelegramAttachment(
                kind="document",
                file_id="doc1",
                file_name="notes.txt",
                mime_type="text/plain",
            ),
        ),
    )
    out = poller._ingest_attachments(ci)
    dest = tmp_path / "sessions" / "12345" / "inbox" / "11-notes.txt"
    assert dest.read_bytes() == b"hello file"
    assert "read this\n[attachment saved: inbox/11-notes.txt (document, text/plain)]" == out.text


def test_ingest_captionless_media_text_is_annotation(tmp_path: Path) -> None:
    client = _AttachmentClient(file_path="photos/f.jpg", chunks=[b"\xff"])
    poller = _attachment_poller(tmp_path, client)
    ci = ChatInput(
        chat_id=12345,
        message_id=12,
        text="",
        attachments=(TelegramAttachment(kind="photo", file_id="p1"),),
    )
    out = poller._ingest_attachments(ci)
    dest = tmp_path / "sessions" / "12345" / "inbox" / "12-f.jpg"
    assert dest.read_bytes() == b"\xff"
    assert out.text == "[attachment saved: inbox/12-f.jpg (photo)]"


def test_ingest_disabled_leaves_text_alone(tmp_path: Path) -> None:
    client = _AttachmentClient()
    poller = _attachment_poller(tmp_path, client)
    poller._static_telegram_config = TelegramConfig(attachments_enabled=False)
    ci = ChatInput(
        chat_id=12345,
        message_id=13,
        text="cap",
        attachments=(TelegramAttachment(kind="document", file_id="d"),),
    )
    out = poller._ingest_attachments(ci)
    assert out.text == "cap"
    assert client.streamed_urls == []
    assert not (tmp_path / "sessions").exists()


def test_ingest_oversized_annotates_and_writes_nothing(tmp_path: Path) -> None:
    client = _AttachmentClient(file_size=50_000_000)
    poller = _attachment_poller(tmp_path, client)
    ci = ChatInput(
        chat_id=12345,
        message_id=14,
        text="",
        attachments=(TelegramAttachment(kind="video", file_id="v", file_size=50_000_000),),
    )
    out = poller._ingest_attachments(ci)
    assert "could not be saved" in out.text
    assert client.streamed_urls == []


def test_ingest_stream_overrun_annotates_and_removes_partial(tmp_path: Path) -> None:
    client = _AttachmentClient(
        file_path="documents/big.bin",
        file_size=None,
        chunks=[b"x" * 65_536] * 400,
    )
    client._file_size = None
    poller = _attachment_poller(tmp_path, client)
    poller._static_telegram_config = TelegramConfig(attachments_max_bytes=100_000)
    ci = ChatInput(
        chat_id=12345,
        message_id=15,
        text="",
        attachments=(TelegramAttachment(kind="document", file_id="d", file_name="big.bin"),),
    )
    out = poller._ingest_attachments(ci)
    assert "could not be saved" in out.text
    assert not (tmp_path / "sessions" / "12345" / "inbox" / "15-big.bin").exists()


def test_ingest_getfile_failure_annotates(tmp_path: Path) -> None:
    class _NoFile:
        def post(self, url: str, **kwargs: Any) -> _FakeResponse:
            return _FakeResponse({"ok": True, "result": {}})

    poller = _attachment_poller(tmp_path, _NoFile())
    ci = ChatInput(
        chat_id=12345,
        message_id=16,
        text="",
        attachments=(TelegramAttachment(kind="photo", file_id="p"),),
    )
    out = poller._ingest_attachments(ci)
    assert "could not be saved" in out.text


def test_safe_filename_strips_path_components() -> None:
    from diploid_agent.transport.telegram.poller import _safe_filename

    assert _safe_filename("../../etc/passwd", fallback="f") == "passwd"
    expected = "evil.exe" if sys.platform == "win32" else "win_evil.exe"
    assert _safe_filename("..\\win\\evil.exe", fallback="f") == expected
    assert _safe_filename(".../..", fallback="f") == "f"
    assert _safe_filename("normal-name_v2.jpg", fallback="f") == "normal-name_v2.jpg"


# ---------------------------------------------------------------------------
# STT (voice transcription)
# ---------------------------------------------------------------------------


def test_ingest_voice_transcribes_with_command_provider(tmp_path: Path) -> None:
    client = _AttachmentClient(file_path="voice/v.oga", chunks=[b"ogg-bytes"])
    poller = _attachment_poller(tmp_path, client)
    poller._static_telegram_config = TelegramConfig(
        stt_provider="command", stt_command="echo heard:"
    )
    ci = ChatInput(
        chat_id=12345,
        message_id=20,
        text="",
        attachments=(TelegramAttachment(kind="voice", file_id="v1", mime_type="audio/ogg"),),
    )
    out = poller._ingest_attachments(ci)
    assert "[attachment saved: inbox/20-v.oga (voice, audio/ogg)]" in out.text
    assert '[transcript: "heard:' in out.text


def test_ingest_provider_none_adds_no_transcript(tmp_path: Path) -> None:
    client = _AttachmentClient(file_path="voice/v.oga", chunks=[b"ogg"])
    poller = _attachment_poller(tmp_path, client)
    ci = ChatInput(
        chat_id=12345,
        message_id=21,
        text="",
        attachments=(TelegramAttachment(kind="voice", file_id="v"),),
    )
    out = poller._ingest_attachments(ci)
    assert "transcript" not in out.text


def test_ingest_photo_never_transcribes(tmp_path: Path) -> None:
    client = _AttachmentClient(file_path="photos/p.jpg", chunks=[b"\xff"])
    poller = _attachment_poller(tmp_path, client)
    poller._static_telegram_config = TelegramConfig(
        stt_provider="command", stt_command="echo should-not-run"
    )
    ci = ChatInput(
        chat_id=12345,
        message_id=22,
        text="",
        attachments=(TelegramAttachment(kind="photo", file_id="p"),),
    )
    out = poller._ingest_attachments(ci)
    assert "transcript" not in out.text


def test_ingest_failing_stt_command_annotates_unavailable(tmp_path: Path) -> None:
    client = _AttachmentClient(file_path="voice/v.oga", chunks=[b"ogg"])
    poller = _attachment_poller(tmp_path, client)
    poller._static_telegram_config = TelegramConfig(stt_provider="command", stt_command="false")
    ci = ChatInput(
        chat_id=12345,
        message_id=23,
        text="",
        attachments=(TelegramAttachment(kind="voice", file_id="v"),),
    )
    out = poller._ingest_attachments(ci)
    assert "[transcript unavailable]" in out.text


def test_transcribe_faster_whisper_dispatch(tmp_path: Path, monkeypatch: Any) -> None:
    import sys
    import types

    import diploid_agent.transport.telegram.voice as voice_mod

    class _Seg:
        def __init__(self, text: str) -> None:
            self.text = text

    class _Model:
        def __init__(self, name: str, **kwargs: Any) -> None:
            assert name == "tiny"

        def transcribe(self, path: str) -> tuple[list[_Seg], Any]:
            return [_Seg(" hello "), _Seg(" world ")], SimpleNamespace()

    fake = types.ModuleType("faster_whisper")
    fake.WhisperModel = _Model
    monkeypatch.setitem(sys.modules, "faster_whisper", fake)
    voice_mod._model_cache.clear()

    cfg = TelegramConfig(stt_provider="faster-whisper", stt_model="tiny")
    assert voice_mod.transcribe(tmp_path / "x.oga", cfg) == "hello world"
    # Second call reuses the cached model (no second __init__ assertion needed —
    # a re-instantiation would just re-run the same fake; the cache key is
    # pinned by the model name).
    assert "tiny" in voice_mod._model_cache


def test_transcribe_unknown_provider_returns_none(tmp_path: Path) -> None:
    from diploid_agent.transport.telegram.voice import transcribe

    cfg = TelegramConfig()
    object.__setattr__(cfg, "stt_provider", "bogus")
    assert transcribe(tmp_path / "x.oga", cfg) is None


def test_poller_stt_kwargs_reach_static_config() -> None:
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        stt_provider="command",
        stt_command="whisper-cli",
        stt_model="base",
    )
    cfg = poller._live_telegram_config
    assert cfg.stt_provider == "command"
    assert cfg.stt_command == "whisper-cli"
    assert cfg.stt_model == "base"


# ---------------------------------------------------------------------------
# TTS (say blocks → voice notes)
# ---------------------------------------------------------------------------


def test_extract_say_block() -> None:
    from diploid_agent.transport.interactive import extract_say_block

    text, say = extract_say_block("hello there\n```say\nThe report is ready.\n```")
    assert text == "hello there"
    assert say == "The report is ready."
    assert extract_say_block("no block") == ("no block", None)
    assert extract_say_block("```say\n\n```") == ("```say\n\n```", None)


def _cat_cmd() -> str:
    """A `cat`-equivalent tts command on platforms without a POSIX `cat`."""
    if sys.platform == "win32":
        # Forward slashes: shlex.split would eat backslashes in the exe path.
        return (
            sys.executable.replace("\\", "/")
            + ' -c "import sys;sys.stdout.buffer.write(open(sys.argv[1],'
            + chr(39)
            + "rb"
            + chr(39)
            + ').read())"'
        )
    return "cat"


def test_say_block_sends_voice_via_command_provider(tmp_path: Path) -> None:
    ogg = tmp_path / "voice.ogg"
    ogg.write_bytes(b"OggS" + b"\x00" * 64)
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
        tts_provider="command",
        # as_posix: the command template goes through shlex.split, which
        # would eat the backslashes in a Windows path.
        tts_command=f"{_cat_cmd()} {ogg.as_posix()}",
    )
    calls: list[tuple[str, dict, dict]] = []

    def fake_api(method: str, *, files: Any = None, **params: Any) -> dict:
        calls.append((method, params, files or {}))
        return {"ok": True, "result": {"message_id": 99}}

    poller._api = fake_api
    poller._send_text(12345, "text reply\n```say\nThe report is ready.\n```")

    send = [c for c in calls if c[0] == "sendMessage"]
    voice = [c for c in calls if c[0] == "sendVoice"]
    assert len(send) == 1 and send[0][1]["text"] == "text reply"
    assert len(voice) == 1
    assert voice[0][1]["chat_id"] == 12345
    field = voice[0][2]["voice"]
    assert field[1][:4] == b"OggS"


def test_say_block_non_ogg_uses_sendaudio(tmp_path: Path) -> None:
    wav = tmp_path / "clip.bin"
    wav.write_bytes(b"RIFF" + b"\x00" * 32)
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
        tts_provider="command",
        tts_command=f"{_cat_cmd()} {wav.as_posix()}",
    )
    calls: list[str] = []
    poller._api = lambda method, **kw: (
        calls.append(method) or {"ok": True, "result": {"message_id": 1}}
    )
    poller._send_text(12345, "```say\nhi\n```")
    assert "sendAudio" in calls


def test_say_block_provider_none_falls_back_to_text(tmp_path: Path) -> None:
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
    )
    sent: list[str] = []
    poller._api = lambda method, **kw: (
        sent.append(kw["text"]) or {"ok": True, "result": {"message_id": 1}}
    )
    poller._send_text(12345, "main text\n```say\nspoken words\n```")
    assert sent == ["main text", "[say] spoken words"]


def test_say_block_over_max_chars_falls_back_to_text(tmp_path: Path) -> None:
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
        tts_provider="command",
        tts_command="false",
        tts_max_chars=5,
    )
    sent: list[str] = []
    poller._api = lambda method, **kw: (
        sent.append(kw["text"]) or {"ok": True, "result": {"message_id": 1}}
    )
    poller._send_text(12345, "```say\nthis is far too long to speak\n```")
    assert sent == ["[say] this is far too long to speak"]


def test_say_block_synth_failure_falls_back_to_text(tmp_path: Path) -> None:
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
        tts_provider="command",
        tts_command="false",
    )
    sent: list[str] = []
    poller._api = lambda method, **kw: (
        sent.append(kw["text"]) or {"ok": True, "result": {"message_id": 1}}
    )
    poller._send_text(12345, "```say\nsomething\n```")
    assert sent == ["[say] something"]


# ---------------------------------------------------------------------------
# Outbound files (```file blocks → workspace uploads)
# ---------------------------------------------------------------------------


def test_extract_file_blocks() -> None:
    from diploid_agent.transport.interactive import extract_file_blocks

    text, refs = extract_file_blocks(
        "here you go\n```file\noutbox/a.pdf\nreport for you\n```\ntail"
    )
    assert text == "here you go\n\ntail"
    assert refs == [FileRef(path="outbox/a.pdf", caption="report for you")]

    text2, refs2 = extract_file_blocks("```file\na.txt\n```\nmiddle\n```file\nb.jpg\n```")
    assert [r.path for r in refs2] == ["a.txt", "b.jpg"]
    assert refs2[0].caption == ""
    assert "file" not in text2

    assert extract_file_blocks("no block") == ("no block", [])
    assert extract_file_blocks("```file\n\n```") == ("", [])


def test_file_block_sends_document(tmp_path: Path) -> None:
    workspace = tmp_path / "12345"
    (workspace / "outbox").mkdir(parents=True)
    (workspace / "outbox" / "report.pdf").write_bytes(b"%PDF-fake")
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
        sessions_root=tmp_path,
    )
    calls: list[tuple[str, dict, dict]] = []

    def fake_api(method: str, *, files: Any = None, **params: Any) -> dict:
        calls.append((method, params, files or {}))
        return {"ok": True, "result": {"message_id": 42}}

    poller._api = fake_api
    poller._send_text(12345, "made this\n```file\noutbox/report.pdf\nSeptember notes\n```")

    send = [c for c in calls if c[0] == "sendMessage"]
    doc = [c for c in calls if c[0] == "sendDocument"]
    assert len(send) == 1 and send[0][1]["text"] == "made this"
    assert len(doc) == 1
    assert doc[0][1]["caption"] == "September notes"
    field = doc[0][2]["document"]
    assert field[0] == "report.pdf" and field[1] == b"%PDF-fake"


def test_file_block_image_uses_sendphoto(tmp_path: Path) -> None:
    workspace = tmp_path / "7"
    workspace.mkdir(parents=True)
    (workspace / "pic.png").write_bytes(b"\x89PNG" + b"\x00" * 16)
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
        sessions_root=tmp_path,
    )
    calls: list[str] = []
    poller._api = lambda method, **kw: (
        calls.append(method) or {"ok": True, "result": {"message_id": 1}}
    )
    poller._send_text(7, "```file\npic.png\n```")
    assert "sendPhoto" in calls


def test_file_block_escape_falls_back_to_text(tmp_path: Path) -> None:
    (tmp_path / "secret.txt").write_text("nope")
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
        sessions_root=tmp_path,
    )
    sent: list[str] = []
    poller._api = lambda method, **kw: (
        sent.append(kw.get("text", method)) or {"ok": True, "result": {"message_id": 1}}
    )
    poller._send_text(12345, "```file\n../secret.txt\n```")
    poller._send_text(12345, f"```file\n{tmp_path}/secret.txt\n```")
    poller._send_text(12345, "```file\nmissing.txt\n```")
    assert sent == [
        "[file] ../secret.txt",
        f"[file] {tmp_path}/secret.txt",
        "[file] missing.txt",
    ]


def test_file_block_oversize_falls_back(tmp_path: Path) -> None:
    workspace = tmp_path / "9"
    workspace.mkdir(parents=True)
    (workspace / "big.bin").write_bytes(b"\x00" * 64)
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
        sessions_root=tmp_path,
        attachments_max_bytes=8,
    )
    sent: list[str] = []
    poller._api = lambda method, **kw: (
        sent.append(kw.get("text", method)) or {"ok": True, "result": {"message_id": 1}}
    )
    poller._send_text(9, "```file\nbig.bin\n```")
    assert sent == ["[file] big.bin"]


def test_file_block_caption_preserved_on_failure(tmp_path: Path) -> None:
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
        sessions_root=tmp_path,
    )
    sent: list[str] = []
    poller._api = lambda method, **kw: (
        sent.append(kw.get("text", method)) or {"ok": True, "result": {"message_id": 1}}
    )
    poller._send_text(5, "```file\ngone.txt\nkeep these words\n```")
    assert sent == ["[file] gone.txt\nkeep these words"]


# ---------------------------------------------------------------------------
# P3 review fixes — turn-worker ordering, delivery backoff, voice, stream caps
# ---------------------------------------------------------------------------


def test_placeholder_sent_before_attachment_ingest(tmp_path: Path) -> None:
    """The "..." placeholder is visible before any download/STT work begins."""
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
    )
    chat_input = ChatInput(
        chat_id=12345,
        message_id=1,
        text="hi",
        attachments=[TelegramAttachment(kind="document", file_id="f1")],
    )
    worker = TurnWorker(poller, chat_input)
    order: list[str] = []

    poller._send_message = lambda chat_id, text, **kw: order.append("placeholder") or 100

    def fake_ingest(ci: ChatInput) -> ChatInput:
        order.append("ingest")
        return ci

    poller._ingest_attachments = fake_ingest
    poller._api = lambda method, **kw: {"ok": True, "result": {}}
    poller._save_placeholder_state = lambda *a, **kw: None
    poller._remove_placeholder_state = lambda *a, **kw: None
    worker._harness_chat = lambda ci: {"reply": "ok"}
    worker._stream_turn = lambda future, message_id, thought_id: {"reply": "ok"}

    worker._run_turn(chat_input)

    assert order[:2] == ["placeholder", "ingest"]


def test_delivery_worker_empty_backoff_is_interruptible(tmp_path: Path, monkeypatch: Any) -> None:
    """An empty outbox must not park the worker on an uninterruptible sleep."""
    monkeypatch.setattr(DeliveryWorker, "_EMPTY_BACKOFF", 60.0)
    runtime = _FakeDeliveryRuntime()
    poller = TelegramPoller(
        token="dummy",
        runtime=runtime,  # type: ignore[arg-type]
        state_dir=tmp_path / ".poller-placeholders",
    )
    worker = DeliveryWorker(poller, 12345)
    worker.start()
    time.sleep(0.3)
    worker.stop()
    worker.join(timeout=5.0)
    # With Event.wait the worker exits promptly; time.sleep(60) would still be parked.
    assert not worker.is_alive()


def test_ask_keyboard_attached_to_last_chunk(tmp_path: Path) -> None:
    """A multi-chunk ask puts the keyboard on the final chunk, not nowhere."""
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
    )
    calls: list[tuple[str, dict]] = []
    next_id = iter(range(100, 110))

    def fake_api(method: str, **params: Any) -> dict:
        calls.append((method, params))
        return {"ok": True, "result": {"message_id": next(next_id)}}

    poller._api = fake_api  # type: ignore[method-assign]
    saved: list[int | None] = []
    poller._save_pending_question = lambda chat_id, block, msg_id: saved.append(msg_id)  # type: ignore[method-assign]

    text = ("word " * 900).strip() + '\n```ask\n{"options": ["a", "b"]}\n```'
    poller._send_text(12345, text)

    sends = [p for m, p in calls if m == "sendMessage"]
    assert len(sends) == 2
    # Earlier chunks may carry the one-time keyboard sweep, never the ask.
    assert "inline_keyboard" not in sends[0].get("reply_markup", "")
    markup = json.loads(sends[1]["reply_markup"])
    assert markup["inline_keyboard"]
    # The pending question is bound to the message that carries the keyboard.
    assert saved == [101]


# ---------------------------------------------------------------------------
# Voice synthesis bounds and piper cache/compat
# ---------------------------------------------------------------------------


def test_voice_synthesis_runs_outside_send_lock(tmp_path: Path) -> None:
    """A slow TTS call must not serialize every outbound message for the chat."""
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
        tts_provider="command",
        tts_command="cat /dev/null",
    )
    poller._api = lambda method, **kw: {"ok": True, "result": {"message_id": 1}}
    held: list[bool] = []

    def spy(chat_id: int, say_text: str, *, reply_to_message_id: int | None = None) -> None:
        held.append(poller._send_locks[chat_id]._is_owned())

    poller._maybe_send_voice = spy  # type: ignore[method-assign]
    poller._send_text(12345, "text reply\n```say\nhi there\n```")

    assert held == [False]


def test_synthesize_bounded_times_out(tmp_path: Path, monkeypatch: Any) -> None:
    """A wedged provider surfaces as None after the join deadline."""
    from diploid_agent.transport.telegram import voice as voice_mod

    monkeypatch.setattr(voice_mod, "synthesize", lambda *a, **kw: time.sleep(5))
    config = TelegramConfig(tts_provider="command", tts_command="cat")
    assert voice_mod.synthesize_bounded("hi", config, tmp_path, timeout=0.1) is None


def test_synthesize_bounded_passthrough_and_raise(tmp_path: Path, monkeypatch: Any) -> None:
    from diploid_agent.transport.telegram import voice as voice_mod

    out = tmp_path / "say.ogg"
    monkeypatch.setattr(voice_mod, "synthesize", lambda *a, **kw: out)
    config = TelegramConfig()
    assert voice_mod.synthesize_bounded("hi", config, tmp_path) is out

    def boom(*a: Any, **kw: Any) -> None:
        raise RuntimeError("wedged")

    monkeypatch.setattr(voice_mod, "synthesize", boom)
    try:
        voice_mod.synthesize_bounded("hi", config, tmp_path, timeout=1.0)
    except RuntimeError:
        pass
    else:
        raise AssertionError("synthesize exception should propagate")


class _FakeAudioChunk:
    sample_channels = 1
    sample_width = 2
    sample_rate = 22050
    audio_int16_bytes = b"\x00\x01" * 64


def _fake_ffmpeg(monkeypatch: Any, voice_mod: Any) -> None:
    def run(cmd: list[str], **kw: Any) -> SimpleNamespace:
        Path(cmd[-1]).write_bytes(b"OggS" + b"\x00" * 32)
        return SimpleNamespace(returncode=0, stderr=b"")

    monkeypatch.setattr(voice_mod, "subprocess", SimpleNamespace(run=run))


def test_piper_voice_cache_idle_eviction(tmp_path: Path, monkeypatch: Any) -> None:
    """Loaded piper voices are evicted after the idle TTL."""
    import sys

    from diploid_agent.transport.telegram import voice as voice_mod

    loads: list[str] = []

    class FakePiperVoice:
        @classmethod
        def load(cls, path: str) -> Self:
            loads.append(path)
            return cls()

        def synthesize(self, text: str) -> Any:
            return iter([_FakeAudioChunk()])

    monkeypatch.setitem(sys.modules, "piper", SimpleNamespace(PiperVoice=FakePiperVoice))
    _fake_ffmpeg(monkeypatch, voice_mod)

    stale_voice = object()
    voice_mod._voice_cache["/stale.onnx"] = (
        stale_voice,
        time.monotonic() - voice_mod._VOICE_IDLE_TTL - 1.0,
    )
    try:
        out = voice_mod._synthesize_piper("hi", "/new.onnx", tmp_path)
        assert out is not None
        assert "/stale.onnx" not in voice_mod._voice_cache
        assert loads == [os.path.normpath("/new.onnx")]
    finally:
        voice_mod._voice_cache.clear()


def test_piper_typeerror_mid_iteration_is_real_failure(tmp_path: Path, monkeypatch: Any) -> None:
    """A TypeError while consuming synthesis output must not retry the legacy API."""
    import sys

    from diploid_agent.transport.telegram import voice as voice_mod

    calls: list[int] = []

    class FakePiperVoice:
        @classmethod
        def load(cls, path: str) -> Self:
            return cls()

        def synthesize(self, *args: Any) -> Any:
            calls.append(len(args))
            if len(args) != 1:
                raise AssertionError("legacy path must not be used")

            def gen() -> Any:
                yield _FakeAudioChunk()
                raise TypeError("mid-stream failure")

            return gen()

    monkeypatch.setitem(sys.modules, "piper", SimpleNamespace(PiperVoice=FakePiperVoice))
    _fake_ffmpeg(monkeypatch, voice_mod)

    try:
        assert voice_mod._synthesize_piper("hi", "/m.onnx", tmp_path) is None
        assert calls == [1]
    finally:
        voice_mod._voice_cache.clear()


def test_piper_legacy_signature_fallback(tmp_path: Path, monkeypatch: Any) -> None:
    """Old piper releases (synthesize(text, wav)) still work via the TypeError shim."""
    import sys

    from diploid_agent.transport.telegram import voice as voice_mod

    calls: list[int] = []

    class FakePiperVoice:
        @classmethod
        def load(cls, path: str) -> Self:
            return cls()

        def synthesize(self, *args: Any) -> Any:
            calls.append(len(args))
            if len(args) == 1:
                raise TypeError("synthesize() missing wav arg")
            args[1].setnchannels(1)
            args[1].setsampwidth(2)
            args[1].setframerate(22050)
            args[1].writeframes(b"\x00\x01" * 64)
            return None

    monkeypatch.setitem(sys.modules, "piper", SimpleNamespace(PiperVoice=FakePiperVoice))
    _fake_ffmpeg(monkeypatch, voice_mod)

    try:
        out = voice_mod._synthesize_piper("hi", "/m.onnx", tmp_path)
        assert out is not None
        assert calls == [1, 2]
    finally:
        voice_mod._voice_cache.clear()


# ---------------------------------------------------------------------------
# StreamDisplay — heartbeat cap and continuation commit lifecycle
# ---------------------------------------------------------------------------


def _stream_display(poller: TelegramPoller, **overrides: Any) -> Any:
    from diploid_agent.transport.telegram.stream_display import StreamDisplay

    config = SimpleNamespace(
        intermediate_messages=True,
        intermediate_idle=0.0,
        intermediate_min_chars=10,
        tool_progress=True,
    )
    return StreamDisplay(
        poller=poller,
        chat_id=12345,
        reply_to_message_id=None,
        config=config,
        message_id=overrides.get("message_id"),
        thought_id=None,
    )


def test_next_wait_derives_cap_from_heartbeat_interval(tmp_path: Path) -> None:
    """The long-poll cap follows _HEARTBEAT_INTERVAL, not a stale constant."""
    from diploid_agent.transport.telegram.formatting import _HEARTBEAT_INTERVAL

    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
    )
    display = _stream_display(poller)
    wait = display.next_wait()
    # With the old 25.0 constant this would return exactly 25.0.
    assert 25.0 < wait <= _HEARTBEAT_INTERVAL


def test_continuation_deletes_committed_and_restreams(tmp_path: Path) -> None:
    """On continuation the committed intermediate is deleted because the next
    turn's fresh display re-streams the cumulative text — the live placeholder
    survives so the continuing stream has a message to fill."""
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
    )
    sent_ids = iter(range(100, 110))
    edits: list[tuple[int, str]] = []
    deletes: list[int] = []

    poller._send_message = lambda chat_id, text, **kw: next(sent_ids)
    poller._edit_message_text = lambda chat_id, mid, text, **kw: edits.append((mid, text)) or True
    poller._delete_message = lambda chat_id, mid: deletes.append(mid)
    poller._save_placeholder_state = lambda *a, **kw: None

    display = _stream_display(poller)
    status = {"status": "running", "message_text": "First paragraph ends here. "}
    display.update(status)  # creates placeholder 100, shows the paragraph
    display.update(status)  # idle tail → commits 100, opens placeholder 101
    assert display.committed_message_id == 100
    assert display.message_id == 101

    display.finalize({"continuation": True})
    # The already-visible committed message is deleted; the live placeholder
    # is kept for the continuing stream.
    assert deletes == [100]

    # The continuation turn builds a fresh display with no committed baseline,
    # so the cumulative message_text re-streams the deleted paragraph.
    cont = _stream_display(poller)
    cont.update(
        {
            "status": "running",
            "message_text": "First paragraph ends here. Second part arrives.",
        }
    )
    assert edits[-1][1].startswith("First paragraph ends here.")


# ---------------------------------------------------------------------------
# StreamDisplay — tool-progress line (last_side_effect)
# ---------------------------------------------------------------------------


def _tool_display(
    poller: TelegramPoller, *, tool_progress: bool = True, message_id: int | None = 100
) -> Any:
    from diploid_agent.transport.telegram.stream_display import StreamDisplay

    config = SimpleNamespace(
        intermediate_messages=True,
        intermediate_idle=0.0,
        intermediate_min_chars=10,
        tool_progress=tool_progress,
    )
    return StreamDisplay(
        poller=poller,
        chat_id=12345,
        reply_to_message_id=None,
        config=config,
        message_id=message_id,
        thought_id=None,
    )


def _edit_poller(tmp_path: Path) -> tuple[TelegramPoller, list[tuple[int, str]]]:
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
    )
    edits: list[tuple[int, str]] = []
    poller._edit_message_text = lambda chat_id, mid, text, **kw: edits.append((mid, text)) or True
    poller._save_placeholder_state = lambda *a, **kw: None
    return poller, edits


def test_tool_progress_renders_on_empty_tail(tmp_path: Path) -> None:
    """A new side effect replaces the bare '...' while no text is streaming."""
    poller, edits = _edit_poller(tmp_path)
    display = _tool_display(poller)
    display.update(
        {"status": "running", "message_text": "", "last_side_effect": "exec: pytest (running)"}
    )
    assert edits == [(100, "· exec: pytest (running)")]


def test_tool_progress_dedupes_unchanged_side_effect(tmp_path: Path) -> None:
    """Identical progress chunks do not churn placeholder edits."""
    poller, edits = _edit_poller(tmp_path)
    display = _tool_display(poller)
    status = {
        "status": "running",
        "message_text": "",
        "last_side_effect": "exec: pytest (running)",
    }
    display.update(status)
    display.update(status)
    display.update(status)
    assert edits == [(100, "· exec: pytest (running)")]


def test_tool_progress_renders_each_transition(tmp_path: Path) -> None:
    """Each distinct tool title/status replaces the previous line."""
    poller, edits = _edit_poller(tmp_path)
    display = _tool_display(poller)
    for se in ("exec: pytest (running)", "exec: pytest (completed)", "read: foo.py (running)"):
        display.update({"status": "running", "message_text": "", "last_side_effect": se})
    assert [t for _, t in edits] == [
        "· exec: pytest (running)",
        "· exec: pytest (completed)",
        "· read: foo.py (running)",
    ]


def test_tool_progress_hidden_while_text_streams(tmp_path: Path) -> None:
    """Streaming reply text wins — the tool line is an empty-tail-only render."""
    poller, edits = _edit_poller(tmp_path)
    display = _tool_display(poller)
    display.update(
        {
            "status": "running",
            "message_text": "Working on it",
            "last_side_effect": "exec: pytest (running)",
        }
    )
    assert edits == [(100, "Working on it")]


def test_tool_progress_flag_off_keeps_bare_placeholder(tmp_path: Path) -> None:
    """tool_progress=False never renders the side effect."""
    poller, edits = _edit_poller(tmp_path)
    display = _tool_display(poller, tool_progress=False)
    display.update(
        {"status": "running", "message_text": "", "last_side_effect": "exec: pytest (running)"}
    )
    assert edits == []


def test_tool_progress_heartbeat_composes_side_effect(tmp_path: Path) -> None:
    """The idle heartbeat keeps the tool line and adds the liveness suffix."""
    from diploid_agent.transport.telegram.formatting import _HEARTBEAT_INTERVAL

    poller, edits = _edit_poller(tmp_path)
    display = _tool_display(poller)
    display.update(
        {"status": "running", "message_text": "", "last_side_effect": "exec: pytest (running)"}
    )
    display.last_edit_at = time.monotonic() - _HEARTBEAT_INTERVAL - 1
    display.update(
        {"status": "running", "message_text": "", "last_side_effect": "exec: pytest (running)"}
    )
    assert edits[-1][1].startswith("· exec: pytest (running)\n\n(still working,")


def test_error_reply_exposes_exception_detail() -> None:
    """The failure fallback names the real error instead of a bare apology."""
    from diploid_agent.transport.telegram.formatting import _error_reply

    msg = _error_reply("Sorry, the harness is having trouble.", ConnectionError("refused\nby peer"))
    assert "ConnectionError" in msg
    assert "refused by peer" in msg  # newlines collapse to one line
    assert "Try again in a moment." in msg

    long = _error_reply("Sorry.", RuntimeError("x" * 500))
    assert len(long) < 320
    assert long.endswith("Try again in a moment.")


def test_handle_update_drops_non_allowed_chat(tmp_path: Path) -> None:
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
        allowed_chats=[12345],
    )
    poller._handle_update(
        _update(
            message={
                "message_id": 1,
                "chat": {"id": 999, "type": "private"},
                "from": {"id": 1, "is_bot": False},
                "text": "hello",
            }
        )
    )
    assert 999 not in poller._last_user_message_ids
    assert poller._pending_inputs == {}
    assert poller._active_workers == {}


def test_handle_update_allows_listed_chat(tmp_path: Path) -> None:
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
        allowed_chats=[12345],
    )
    poller._handle_update(
        _update(
            message={
                "message_id": 1,
                "chat": {"id": 12345, "type": "private"},
                "from": {"id": 1, "is_bot": False},
                "text": "hello",
            }
        )
    )
    assert poller._last_user_message_ids.get(12345) == 1


def test_handle_update_empty_allowlist_is_open(tmp_path: Path) -> None:
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
    )
    poller._handle_update(
        _update(
            message={
                "message_id": 1,
                "chat": {"id": 999, "type": "private"},
                "from": {"id": 1, "is_bot": False},
                "text": "hello",
            }
        )
    )
    assert poller._last_user_message_ids.get(999) == 1


def test_typing_worker_closes_thread_client_on_exit(tmp_path: Path) -> None:
    """Typing threads must close their thread-local httpx.Client on exit.

    A leaked Client per turn pins connection-pool sockets forever; over days
    of runtime that exhausts the launchd fd budget (~256) and silently kills
    both outbound Telegram calls and the /chat forward.
    """
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
    )
    stop = threading.Event()
    seen: list[httpx.Client] = []

    def send_then_stop(chat_id: int) -> None:
        seen.append(poller.client)
        stop.set()

    poller._send_typing = send_then_stop  # type: ignore[method-assign]
    poller._typing_worker(12345, stop)

    assert seen
    assert not poller._clients


def test_wake_display_worker_closes_thread_client_on_exit(tmp_path: Path, monkeypatch: Any) -> None:
    """WakeDisplayWorker must close its thread-local httpx.Client on exit."""
    from diploid_agent.transport.telegram.workers import WakeDisplayWorker

    monkeypatch.setattr(WakeDisplayWorker, "_RESULT_GRACE", 0.3)
    runtime = _FakeDeliveryRuntime(
        outbox=[{"kind": "turn_started", "chat_id": "12345", "result": None}]
    )
    runtime.turn_status = lambda chat_id, wait=0.0: {  # type: ignore[attr-defined]
        "status": "idle",
        "message_text": "",
        "thought_text": "",
    }
    poller, io = _make_wake_poller(tmp_path, runtime)

    worker = WakeDisplayWorker(poller, 12345)
    poller._wake_displays[12345] = worker
    worker.start()
    worker.join(timeout=10.0)

    assert not worker.is_alive()
    assert io.sent or io.deleted or io.placeholders  # display ran
    assert not poller._clients


# ---------------------------------------------------------------------------
# Wave 2A regression tests
# ---------------------------------------------------------------------------


def test_send_message_sweep_keyboard_false_skips_remove_keyboard(tmp_path: Path) -> None:
    poller = TelegramPoller(
        token="dummy",
        state_dir=tmp_path / ".poller-placeholders",
    )
    calls: list[dict[str, Any]] = []

    def fake_post(url: str, *, data: Any = None, **kwargs: Any) -> httpx.Response:
        calls.append(data or {})
        return _fake_response(200, {"ok": True, "result": {"message_id": 10}})

    poller.client.post = fake_post  # type: ignore[method-assign]
    poller._send_message(123, "...", sweep_keyboard=False)
    assert "reply_markup" not in calls[0]
    assert 123 not in poller._keyboard_swept

    # Subsequent regular send still runs the one-time sweep.
    poller._send_message(123, "final")
    assert json.loads(calls[1]["reply_markup"]) == {"remove_keyboard": True}
    assert 123 in poller._keyboard_swept


def test_placeholders_pass_sweep_keyboard_false(tmp_path: Path) -> None:
    poller = TelegramPoller(
        token="dummy",
        state_dir=tmp_path / ".poller-placeholders",
    )
    kwargs_seen: list[dict[str, Any]] = []
    poller._send_message = lambda chat_id, text, **kw: kwargs_seen.append(kw) or 100  # type: ignore[method-assign]

    display = _stream_display(poller)
    display._send_placeholder("...")
    worker = TurnWorker(poller, ChatInput(chat_id=12345, message_id=1, text="hi"))
    worker._send_placeholder("...")

    assert len(kwargs_seen) == 2
    assert all(kw.get("sweep_keyboard") is False for kw in kwargs_seen)


def test_api_records_throttle_timestamp_on_http_400(tmp_path: Path) -> None:
    poller = TelegramPoller(
        token="dummy",
        state_dir=tmp_path / ".poller-placeholders",
        max_telegram_retries=1,
    )

    def fake_post(url: str, *, data: Any = None, **kwargs: Any) -> httpx.Response:
        return _fake_response(
            400,
            {"ok": False, "error_code": 400, "description": "Bad Request: message can't be edited"},
        )

    poller.client.post = fake_post  # type: ignore[method-assign]
    try:
        poller._api("editMessageText", chat_id=99, message_id=1, text="x")
    except httpx.HTTPStatusError:
        pass
    assert 99 in poller._chat_last_telegram_api_call


def test_edit_message_text_status_uneditable_caches_and_skips_traceback(
    tmp_path: Path, caplog: Any
) -> None:
    poller = TelegramPoller(
        token="dummy",
        state_dir=tmp_path / ".poller-placeholders",
        max_telegram_retries=1,
    )
    post_count = 0

    def fake_post(url: str, *, data: Any = None, **kwargs: Any) -> httpx.Response:
        nonlocal post_count
        post_count += 1
        return _fake_response(
            400,
            {"ok": False, "error_code": 400, "description": "Bad Request: message can't be edited"},
        )

    poller.client.post = fake_post  # type: ignore[method-assign]
    with caplog.at_level("WARNING"):
        assert poller._edit_message_text_status(123, 7, "hello") == "uneditable"
        assert poller._edit_message_text(123, 7, "hello again") is False
    assert (123, 7) in poller._uneditable_messages
    assert post_count == 1  # second call short-circuits without hitting the API
    assert "Traceback" not in caplog.text


def test_stream_display_clears_uneditable_and_caps_resend(tmp_path: Path) -> None:
    poller = TelegramPoller(
        token="dummy",
        state_dir=tmp_path / ".poller-placeholders",
    )
    next_id = iter([200, 201])
    placeholders: list[int] = []

    def fake_send(chat_id: int, text: str, **kw: Any) -> int:
        mid = next(next_id)
        placeholders.append(mid)
        return mid

    def fake_edit(chat_id: int, message_id: int, text: str, **kw: Any) -> bool:
        poller._uneditable_messages.add((chat_id, message_id))
        return False

    poller._send_message = fake_send  # type: ignore[method-assign]
    poller._edit_message_text = fake_edit  # type: ignore[method-assign]
    poller._save_placeholder_state = lambda *a, **kw: None  # type: ignore[method-assign]

    display = _stream_display(poller, message_id=100)
    display.thought_id = 300
    display.update({"status": "running", "message_text": "hello", "thought_text": "hmm"})

    # Main placeholder 100 failed -> resent ONCE as 200; thought 300 cleared; last_text_sent reset.
    assert placeholders == [200]
    assert display.message_id == 200
    assert display.thought_id is None
    assert display.last_text_sent == "..."
    assert display.last_thought_sent == ""

    # Second uneditable failure on 200 must NOT resend again (cap=1 per turn).
    display.update({"status": "running", "message_text": "hello world", "thought_text": "hmm"})
    assert placeholders == [200]
    assert display.message_id is None


def test_stream_display_transient_edit_error_does_not_advance_last_text(tmp_path: Path) -> None:
    poller = TelegramPoller(
        token="dummy",
        state_dir=tmp_path / ".poller-placeholders",
    )
    poller._edit_message_text = lambda chat_id, message_id, text, **kw: False  # type: ignore[method-assign]
    display = _stream_display(poller, message_id=100)
    display.last_text_sent = "..."
    display.update({"status": "running", "message_text": "draft"})
    assert display.message_id == 100
    assert display.last_text_sent == "..."


def test_tombstone_edit_failure_falls_back_to_send_text(tmp_path: Path) -> None:
    runtime = _FakeDeliveryRuntime()
    poller, io = _make_wake_poller(tmp_path, runtime)
    poller._edit_message_text = lambda chat_id, message_id, text, **kw: False  # type: ignore[method-assign]
    _seed_tombstone(poller)
    worker = DeliveryWorker(poller, 12345)

    worker._deliver(
        12345, ChatResult(reply="wake reply — late delta", session_number=1, turn_number=2)
    )
    assert io.sent == [(12345, " — late delta")]
    assert poller._wake_tombstones == {}


def test_delivery_worker_poll_wait_and_http_query_params(tmp_path: Path) -> None:
    assert DeliveryWorker._POLL_WAIT == 25.0
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
    )
    seen: list[dict[str, Any]] = []
    poller.command_handler.call = lambda **kw: seen.append(kw) or None  # type: ignore[method-assign]
    worker = DeliveryWorker(poller, chat_id=None)
    worker._fetch_outbox()
    assert seen
    assert seen[0]["wait"] == 25.0
    assert "return_chat_id" not in seen[0]


def test_turn_worker_run_turn_closes_pool_thread_client(tmp_path: Path) -> None:
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
    )
    created_clients: list[httpx.Client] = []

    def fake_harness_chat(ci: ChatInput) -> dict[str, Any]:
        created_clients.append(poller.client)
        return {"reply": "ok"}

    worker = TurnWorker(poller, ChatInput(chat_id=12345, message_id=1, text="hi"))
    worker._harness_chat = fake_harness_chat  # type: ignore[method-assign]
    worker._stream_turn = lambda future, message_id, thought_id: future.result()  # type: ignore[method-assign]
    poller._send_message = lambda *a, **kw: 100  # type: ignore[method-assign]
    poller._save_placeholder_state = lambda *a, **kw: None  # type: ignore[method-assign]
    poller._remove_placeholder_state = lambda *a, **kw: None  # type: ignore[method-assign]

    worker._run_turn(worker.chat_input)
    assert created_clients
    assert created_clients[0].is_closed
    assert not poller._clients


def test_telegram_transport_stop_stops_global_delivery_and_wake_displays() -> None:
    from diploid_agent.transport.telegram.transport import TelegramTransport

    transport = TelegramTransport(token="dummy", harness_url="http://localhost")
    events: list[str] = []

    class _FakeWorker:
        def __init__(self, label: str) -> None:
            self.label = label

        def stop(self) -> None:
            events.append(f"stop:{self.label}")

        def join(self, timeout: float | None = None) -> None:
            events.append(f"join:{self.label}")

    transport._poller._global_delivery_worker = _FakeWorker("global")  # type: ignore[assignment]
    transport._poller._wake_displays[123] = _FakeWorker("wake-123")  # type: ignore[assignment]

    transport.stop()
    assert "stop:global" in events
    assert "join:global" in events
    assert "stop:wake-123" in events
    assert "join:wake-123" in events


def test_ingest_attachment_error_redacts_token(tmp_path: Path, caplog: Any) -> None:
    secret_token = ":".join(["123456789", "FAKE" + "x" * 22])

    class _TokenErrorClient:
        def post(self, url: str, **kwargs: Any) -> _FakeResponse:
            return _FakeResponse(
                {"ok": True, "result": {"file_path": "docs/a.txt", "file_size": 5}}
            )

        def stream(self, method: str, url: str, **kwargs: Any) -> Any:
            raise httpx.ConnectError(
                f"failed GET https://api.telegram.org/file/bot{secret_token}/docs/a.txt"
            )

    poller = TelegramPoller(
        token=secret_token,
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
        sessions_root=tmp_path / "sessions",
    )
    poller._local.client = _TokenErrorClient()
    ci = ChatInput(
        chat_id=12345,
        message_id=1,
        text="",
        attachments=(TelegramAttachment(kind="document", file_id="d1", file_name="a.txt"),),
    )
    with caplog.at_level("WARNING"):
        out = poller._ingest_attachments(ci)
    assert secret_token not in out.text
    assert "ConnectError" in out.text
    assert secret_token not in caplog.text
    assert "bot<REDACTED>" in caplog.text


def test_file_block_denies_dotfiles_and_internal_files(tmp_path: Path) -> None:
    workspace = tmp_path / "12345"
    (workspace / ".archive").mkdir(parents=True)
    (workspace / ".archive" / "old.txt").write_text("secret")
    (workspace / ".env").write_text("SECRET=1")
    (workspace / "chat_transcript.jsonl").write_text("{}")
    (workspace / "chat_MEMORY.md").write_text("memory")
    (workspace / "outbox").mkdir(parents=True)
    (workspace / "outbox" / "ok.txt").write_text("hello")

    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
        sessions_root=tmp_path,
    )
    methods: list[str] = []
    sent: list[str] = []

    def fake_api(method: str, **kw: Any) -> dict[str, Any]:
        methods.append(method)
        if "text" in kw:
            sent.append(kw["text"])
        return {"ok": True, "result": {"message_id": 1}}

    poller._api = fake_api  # type: ignore[method-assign]
    for blocked in (".archive/old.txt", ".env", "chat_transcript.jsonl", "chat_MEMORY.md"):
        poller._send_text(12345, f"```file\n{blocked}\n```")
    assert "sendDocument" not in methods
    assert sent == [
        "[file] .archive/old.txt",
        "[file] .env",
        "[file] chat_transcript.jsonl",
        "[file] chat_MEMORY.md",
    ]

    poller._send_text(12345, "```file\noutbox/ok.txt\n```")
    assert "sendDocument" in methods


def test_send_text_ask_only_uses_question_and_keeps_keyboard(tmp_path: Path) -> None:
    poller = TelegramPoller(
        token="dummy",
        state_dir=tmp_path / ".poller-placeholders",
    )
    calls: list[dict[str, Any]] = []

    def fake_post(url: str, *, data: Any = None, **kwargs: Any) -> httpx.Response:
        calls.append(data or {})
        return _fake_response(200, {"ok": True, "result": {"message_id": 55}})

    poller.client.post = fake_post  # type: ignore[method-assign]
    text = '```ask\n{"question": "Proceed with deploy?", "options": ["Yes", "No"]}\n```'
    sent = poller._send_text(123, text, first_message_id=10)
    assert sent == [55]
    send_calls = [c for c in calls if "text" in c]
    assert len(send_calls) == 1
    assert send_calls[0]["text"] == "Proceed with deploy?"
    markup = json.loads(send_calls[0]["reply_markup"])
    assert markup["inline_keyboard"][0][0]["text"] == "Yes"


def test_parse_update_ignores_edited_message() -> None:
    update = _update(
        edited_message={
            "message_id": 1,
            "chat": {"id": 12345, "type": "private"},
            "from": {"id": 1, "is_bot": False},
            "text": "edited text",
        }
    )
    assert TelegramPoller._parse_update(update) is None


def test_synthesized_audio_defers_cleanup_on_timeout(monkeypatch: Any) -> None:
    from diploid_agent.transport.telegram import voice as voice_mod

    started = threading.Event()
    release = threading.Event()
    seen_dir: list[Path] = []
    existed_after_timeout: list[bool] = []

    def slow_synth(text: str, config: TelegramConfig, work_dir: Path) -> Path | None:
        seen_dir.append(work_dir)
        started.set()
        release.wait(timeout=5.0)
        existed_after_timeout.append(work_dir.exists())
        return None

    monkeypatch.setattr(voice_mod, "synthesize", slow_synth)
    config = TelegramConfig(tts_provider="command", tts_command="cat")
    with voice_mod.synthesized_audio("hi", config, timeout=0.05) as path:
        assert path is None
        assert started.wait(timeout=1.0)
        # Directory must still exist while worker is running.
        assert seen_dir[0].exists()
    assert seen_dir[0].exists()

    release.set()
    deadline = time.monotonic() + 2.0
    while seen_dir[0].exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert existed_after_timeout == [True]
    assert not seen_dir[0].exists()


def test_handle_update_advances_offset_only_after_success(tmp_path: Path) -> None:
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        state_dir=tmp_path / ".poller-placeholders",
        allowed_chats=[12345],
    )
    poller.offset = 5

    # Ignored (bot message) update still advances offset.
    poller._handle_update(
        {
            "update_id": 10,
            "message": {
                "message_id": 1,
                "chat": {"id": 12345, "type": "private"},
                "from": {"id": 0, "is_bot": True},
                "text": "bot",
            },
        }
    )
    assert poller.offset == 11

    # Non-allowed chat update still advances offset.
    poller._handle_update(
        {
            "update_id": 11,
            "message": {
                "message_id": 2,
                "chat": {"id": 99999, "type": "private"},
                "from": {"id": 1, "is_bot": False},
                "text": "stranger",
            },
        }
    )
    assert poller.offset == 12

    # Handled command advances offset.
    poller._send_text = lambda *a, **kw: []  # type: ignore[method-assign]
    poller._harness_metrics = lambda chat_id: "ok"  # type: ignore[method-assign]
    poller._handle_update(
        {
            "update_id": 12,
            "message": {
                "message_id": 3,
                "chat": {"id": 12345, "type": "private"},
                "from": {"id": 1, "is_bot": False},
                "text": "/metrics",
            },
        }
    )
    assert poller.offset == 13

    # Exception in _handle_command must NOT advance offset.
    def boom_cmd(*a: Any, **kw: Any) -> bool:
        raise RuntimeError("command boom")

    poller._handle_command = boom_cmd  # type: ignore[method-assign]
    try:
        poller._handle_update(
            {
                "update_id": 13,
                "message": {
                    "message_id": 4,
                    "chat": {"id": 12345, "type": "private"},
                    "from": {"id": 1, "is_bot": False},
                    "text": "/metrics",
                },
            }
        )
        raise AssertionError("expected RuntimeError")
    except RuntimeError as exc:
        assert "command boom" in str(exc)
    assert poller.offset == 13

    # Exception in _ensure_delivery_worker must NOT advance offset.
    def boom_worker(chat_id: int) -> None:
        raise RuntimeError("delivery boom")

    poller._ensure_delivery_worker = boom_worker  # type: ignore[method-assign]
    try:
        poller._handle_update(
            {
                "update_id": 14,
                "message": {
                    "message_id": 5,
                    "chat": {"id": 12345, "type": "private"},
                    "from": {"id": 1, "is_bot": False},
                    "text": "hello",
                },
            }
        )
        raise AssertionError("expected RuntimeError")
    except RuntimeError as exc:
        assert "delivery boom" in str(exc)
    assert poller.offset == 13


def test_run_halts_batch_and_preserves_offset_on_update_error(tmp_path: Path) -> None:
    poller = TelegramPoller(
        token="dummy",
        harness_url="http://localhost",
        poll_interval=0.0,
        state_dir=tmp_path / ".poller-placeholders",
    )
    poller._cleanup_orphaned_placeholders = lambda: None  # type: ignore[method-assign]
    poller._sync_bot_menu = lambda: None  # type: ignore[method-assign]
    poller._ensure_delivery_worker = lambda chat_id: None  # type: ignore[method-assign]

    processed: list[int] = []
    batch = [
        {
            "update_id": 20,
            "message": {
                "message_id": 1,
                "chat": {"id": 12345, "type": "private"},
                "from": {"id": 0, "is_bot": True},
                "text": "skip",
            },
        },
        {
            "update_id": 21,
            "message": {
                "message_id": 2,
                "chat": {"id": 12345, "type": "private"},
                "from": {"id": 1, "is_bot": False},
                "text": "fail",
            },
        },
        {
            "update_id": 22,
            "message": {
                "message_id": 3,
                "chat": {"id": 12345, "type": "private"},
                "from": {"id": 0, "is_bot": True},
                "text": "after",
            },
        },
    ]

    calls: list[dict[str, Any]] = []

    def fake_api(method: str, **kw: Any) -> dict[str, Any]:
        assert method == "getUpdates"
        calls.append(dict(kw))
        if len(calls) == 1:
            return {"ok": True, "result": batch}
        poller._stop.set()
        return {"ok": True, "result": []}

    def fake_dispatch(update: dict) -> None:
        uid = update["update_id"]
        processed.append(uid)
        if uid == 21:
            raise RuntimeError("transient failure")

    # Skip the 10s startup loop by pre-marking a fake alive delivery worker.
    poller._global_delivery_worker = SimpleNamespace(is_alive=lambda: True)  # type: ignore[assignment]
    poller._api = fake_api  # type: ignore[method-assign]
    poller._dispatch_update = fake_dispatch  # type: ignore[method-assign]

    poller.run()

    assert processed == [20, 21]
    assert poller.offset == 21
    assert len(calls) == 2
    assert calls[1].get("offset") == 21


# ---------------------------------------------------------------------------
# T7 operator permission callback interception

_PERMISSION_OPERATOR_CHAT_ID = 12345
_PERMISSION_OPERATOR_USER_ID = 67890
_PERMISSION_MESSAGE_ID = 789
_PERMISSION_CALLBACK_ID = "cq-permission"
_PERMISSION_REQUEST_ID = "req12345"
_PERMISSION_ALLOW_DATA = f"perm:v1:a:{_PERMISSION_REQUEST_ID}"
_PERMISSION_DENY_DATA = f"perm:v1:d:{_PERMISSION_REQUEST_ID}"
_MISSING_CALLBACK_USER_ID = object()


def _permission_operator_config(**overrides: Any) -> OperatorPermissionsConfig:
    values: dict[str, Any] = {
        "enabled": True,
        "backend": "telegram",
        "operator_chat_id": _PERMISSION_OPERATOR_CHAT_ID,
        "operator_user_id": _PERMISSION_OPERATOR_USER_ID,
    }
    values.update(overrides)
    return OperatorPermissionsConfig(**values)


def _permission_response(
    status_value: str,
    *,
    request_id: str = _PERMISSION_REQUEST_ID,
    authority_state: str | None = None,
    decision: str | None = None,
) -> dict[str, Any]:
    return {
        "status": status_value,
        "request_id": request_id,
        "authority_state": authority_state,
        "decision": decision,
    }


class _PermissionIngressClient:
    """Fake ingress client. It records the exact post and never uses the network."""

    def __init__(
        self,
        *,
        body: dict[str, Any] | None = None,
        status_code: int = 200,
        behavior: str = "ok",
        events: list[tuple[Any, ...]] | None = None,
    ) -> None:
        self.body = body if body is not None else {}
        self.status_code = status_code
        self.behavior = behavior
        self.events = events
        self.calls: list[dict[str, Any]] = []

    def post(self, url: str, **kwargs: Any) -> httpx.Response:
        self.calls.append({"url": url, **kwargs})
        if self.events is not None:
            self.events.append(("post", url))
        request = httpx.Request("POST", url)
        if self.behavior == "timeout":
            raise httpx.TimeoutException("timed out", request=request)
        if self.behavior == "network":
            raise httpx.ConnectError("connect failed", request=request)
        if self.behavior == "invalid_json":
            return httpx.Response(self.status_code, content=b"not-json", request=request)
        return httpx.Response(self.status_code, json=self.body, request=request)


def _make_permission_poller(tmp_path: Path, **overrides: Any) -> TelegramPoller:
    kwargs: dict[str, Any] = {
        "token": "dummy",
        "harness_url": "http://harness.test",
        "api_key": "test-key",
        "state_dir": tmp_path / ".poller-placeholders",
        "operator_permissions": _permission_operator_config(),
        "permission_decision_timeout": 0.25,
    }
    kwargs.update(overrides)
    return TelegramPoller(**kwargs)


def _capture_permission_telegram(
    poller: TelegramPoller,
    *,
    events: list[tuple[Any, ...]] | None = None,
) -> tuple[list[tuple[str, str | None]], list[tuple[int, int]]]:
    answers: list[tuple[str, str | None]] = []
    cleared: list[tuple[int, int]] = []

    def fake_answer(callback_query_id: str, *, text: str | None = None) -> None:
        answers.append((callback_query_id, text))
        if events is not None:
            events.append(("answer", callback_query_id, text))

    def fake_clear(chat_id: int, message_id: int) -> None:
        cleared.append((chat_id, message_id))
        if events is not None:
            events.append(("clear", chat_id, message_id))

    poller._answer_callback_query = fake_answer  # type: ignore[method-assign]
    poller._clear_inline_keyboard = fake_clear  # type: ignore[method-assign]
    return answers, cleared


def _forbid_permission_fallthrough(poller: TelegramPoller, monkeypatch: Any) -> dict[str, int]:
    calls = {"command": 0, "worker": 0}

    def forbidden_command(*args: Any, **kwargs: Any) -> bool:
        calls["command"] += 1
        raise AssertionError("permission callback reached command handling")

    def forbidden_worker(*args: Any, **kwargs: Any) -> None:
        calls["worker"] += 1
        raise AssertionError("permission callback reached the TurnWorker queue")

    monkeypatch.setattr(poller, "_handle_command", forbidden_command)
    monkeypatch.setattr(poller, "_ensure_delivery_worker", lambda chat_id: None)
    monkeypatch.setattr(
        "diploid_agent.transport.telegram.poller.TurnWorker",
        forbidden_worker,
    )
    return calls


def _permission_callback_update(
    *,
    data: str = _PERMISSION_ALLOW_DATA,
    chat_id: int = _PERMISSION_OPERATOR_CHAT_ID,
    user_id: Any = _PERMISSION_OPERATOR_USER_ID,
    message_id: int = _PERMISSION_MESSAGE_ID,
    callback_query_id: str | None = _PERMISSION_CALLBACK_ID,
) -> dict[str, Any]:
    from_user: dict[str, Any] = {"is_bot": False}
    if user_id is not _MISSING_CALLBACK_USER_ID:
        from_user["id"] = user_id
    return _update(
        callback_query={
            "id": callback_query_id,
            "from": from_user,
            "message": {
                "message_id": message_id,
                "chat": {"id": chat_id, "type": "private"},
                "text": "PERMISSION REQUEST — test-pilot",
            },
            "data": data,
        }
    )


def test_parse_update_callback_query_preserves_exact_user_id() -> None:
    parsed = TelegramPoller._parse_update(_permission_callback_update())

    assert parsed is not None
    assert parsed.callback_user_id == _PERMISSION_OPERATOR_USER_ID

    ordinary = TelegramPoller._parse_update(
        _update(
            message={
                "message_id": 1,
                "chat": {"id": 12345, "type": "private"},
                "from": {"id": _PERMISSION_OPERATOR_USER_ID, "is_bot": False},
                "text": "hello",
            }
        )
    )
    assert ordinary is not None
    assert ordinary.callback_user_id is None


@pytest.mark.parametrize(
    "user_id",
    [None, True, "67890", _MISSING_CALLBACK_USER_ID],
)
def test_parse_update_callback_query_rejects_invalid_user_id_shape(user_id: Any) -> None:
    parsed = TelegramPoller._parse_update(_permission_callback_update(user_id=user_id))

    assert parsed is not None
    assert parsed.callback_user_id is None


def test_answer_callback_query_text_is_optional(tmp_path: Path) -> None:
    poller = TelegramPoller(
        token="dummy",
        state_dir=tmp_path / ".poller-placeholders",
        min_telegram_interval=0.0,
    )
    calls: list[dict[str, Any]] = []

    def fake_post(url: str, *, data: Any = None, **kwargs: Any) -> httpx.Response:
        calls.append(data or {})
        return _fake_response(200, {"ok": True, "result": True})

    poller.client.post = fake_post  # type: ignore[method-assign]

    poller._answer_callback_query("cq-plain")
    poller._answer_callback_query("cq-text", text="Recorded: deny")

    assert calls[0] == {"callback_query_id": "cq-plain"}
    assert calls[1] == {"callback_query_id": "cq-text", "text": "Recorded: deny"}


def test_permission_allow_callback_posts_exact_evidence_and_consumes_turn(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    events: list[tuple[Any, ...]] = []
    client = _PermissionIngressClient(
        body=_permission_response(
            "accepted",
            authority_state="approved_once",
            decision="allow_once",
        ),
        events=events,
    )
    poller = _make_permission_poller(tmp_path)
    poller._local.client = client
    answers, cleared = _capture_permission_telegram(poller, events=events)
    fallthrough = _forbid_permission_fallthrough(poller, monkeypatch)

    poller._handle_update(_permission_callback_update())

    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["url"] == "http://harness.test/permissions/decisions"
    assert call["json"] == {
        "schema": "operator-permission-decision/v1",
        "request_id": _PERMISSION_REQUEST_ID,
        "action": "allow_once",
        "scope": "once",
        "operator_chat_id": _PERMISSION_OPERATOR_CHAT_ID,
        "operator_user_id": _PERMISSION_OPERATOR_USER_ID,
        "telegram_message_id": _PERMISSION_MESSAGE_ID,
        "callback_query_id": _PERMISSION_CALLBACK_ID,
    }
    assert call["headers"] == {"X-API-Key": "test-key"}
    assert call["timeout"] == 0.25
    assert answers == [(_PERMISSION_CALLBACK_ID, "Recorded: allow once")]
    assert cleared == [(_PERMISSION_OPERATOR_CHAT_ID, _PERMISSION_MESSAGE_ID)]
    assert events == [
        ("post", "http://harness.test/permissions/decisions"),
        ("answer", _PERMISSION_CALLBACK_ID, "Recorded: allow once"),
        ("clear", _PERMISSION_OPERATOR_CHAT_ID, _PERMISSION_MESSAGE_ID),
    ]
    assert fallthrough == {"command": 0, "worker": 0}
    assert poller._pending_inputs == {}
    assert poller._active_workers == {}
    assert _PERMISSION_OPERATOR_CHAT_ID not in poller._last_user_message_ids


def test_permission_deny_callback_posts_deny_and_answers_exactly(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    client = _PermissionIngressClient(
        body=_permission_response("accepted", authority_state="denied", decision="deny")
    )
    poller = _make_permission_poller(tmp_path)
    poller._local.client = client
    answers, cleared = _capture_permission_telegram(poller)
    fallthrough = _forbid_permission_fallthrough(poller, monkeypatch)

    poller._handle_update(_permission_callback_update(data=_PERMISSION_DENY_DATA))

    assert client.calls[0]["json"]["action"] == "deny"
    assert answers == [(_PERMISSION_CALLBACK_ID, "Recorded: deny")]
    assert cleared == [(_PERMISSION_OPERATOR_CHAT_ID, _PERMISSION_MESSAGE_ID)]
    assert fallthrough == {"command": 0, "worker": 0}
    assert poller._pending_inputs == {}


def test_permission_interception_precedes_pending_ask_handling(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    client = _PermissionIngressClient(
        body=_permission_response(
            "accepted",
            authority_state="approved_once",
            decision="allow_once",
        )
    )
    poller = _make_permission_poller(tmp_path)
    poller._local.client = client
    _capture_permission_telegram(poller)
    _forbid_permission_fallthrough(poller, monkeypatch)
    poller._save_pending_question(
        _PERMISSION_OPERATOR_CHAT_ID,
        AskBlock(question="Which file?", options=["a.py", "b.py"]),
        42,
    )
    ask_calls: list[str] = []
    original_ask_handler = poller._maybe_answer_pending_question

    def spy_ask_handler(chat_input: ChatInput) -> ChatInput | None:
        ask_calls.append(chat_input.text)
        return original_ask_handler(chat_input)

    monkeypatch.setattr(poller, "_maybe_answer_pending_question", spy_ask_handler)

    poller._handle_update(_permission_callback_update())

    assert ask_calls == []
    pending = poller._load_pending_question(_PERMISSION_OPERATOR_CHAT_ID)
    assert pending is not None
    assert pending["question"] == "Which file?"
    assert pending["message_id"] == 42


@pytest.mark.parametrize(
    ("callback_chat_id", "callback_user_id"),
    [
        (_PERMISSION_OPERATOR_CHAT_ID, 99999),
        (99999, _PERMISSION_OPERATOR_USER_ID),
    ],
)
def test_permission_wrong_chat_or_user_never_posts_and_is_not_authorized(
    tmp_path: Path,
    monkeypatch: Any,
    callback_chat_id: int,
    callback_user_id: int,
) -> None:
    client = _PermissionIngressClient(
        body=_permission_response(
            "accepted",
            authority_state="approved_once",
            decision="allow_once",
        )
    )
    poller = _make_permission_poller(tmp_path, allowed_chats=[callback_chat_id])
    poller._local.client = client
    answers, cleared = _capture_permission_telegram(poller)
    _forbid_permission_fallthrough(poller, monkeypatch)

    poller._handle_update(
        _permission_callback_update(chat_id=callback_chat_id, user_id=callback_user_id)
    )

    assert client.calls == []
    assert answers == [(_PERMISSION_CALLBACK_ID, "Not authorized")]
    assert cleared == []
    assert poller._pending_inputs == {}


@pytest.mark.parametrize(
    "user_id",
    [None, True, "67890", _MISSING_CALLBACK_USER_ID],
)
def test_permission_invalid_callback_user_identity_never_posts(
    tmp_path: Path,
    monkeypatch: Any,
    user_id: Any,
) -> None:
    client = _PermissionIngressClient(
        body=_permission_response(
            "accepted",
            authority_state="approved_once",
            decision="allow_once",
        )
    )
    poller = _make_permission_poller(tmp_path)
    poller._local.client = client
    answers, cleared = _capture_permission_telegram(poller)
    _forbid_permission_fallthrough(poller, monkeypatch)

    poller._handle_update(_permission_callback_update(user_id=user_id))

    assert client.calls == []
    assert answers == [(_PERMISSION_CALLBACK_ID, "Not authorized")]
    assert cleared == []
    assert poller._pending_inputs == {}


@pytest.mark.parametrize(
    "data",
    [
        "perm:v1:x:req12345",
        "perm:v1:a:short",
        "perm:v1:a:bad+id12",
        "perm:v1:a:",
    ],
)
def test_permission_malformed_namespace_is_unknown_and_preserves_ask_state(
    tmp_path: Path,
    monkeypatch: Any,
    data: str,
) -> None:
    client = _PermissionIngressClient()
    poller = _make_permission_poller(tmp_path)
    poller._local.client = client
    answers, cleared = _capture_permission_telegram(poller)
    _forbid_permission_fallthrough(poller, monkeypatch)
    poller._save_pending_question(
        _PERMISSION_OPERATOR_CHAT_ID,
        AskBlock(question="Which file?", options=["a.py", "b.py"]),
        42,
    )

    poller._handle_update(_permission_callback_update(data=data))

    assert client.calls == []
    assert answers == [(_PERMISSION_CALLBACK_ID, "Unknown or expired request")]
    assert cleared == []
    pending = poller._load_pending_question(_PERMISSION_OPERATOR_CHAT_ID)
    assert pending is not None
    assert pending["question"] == "Which file?"
    assert poller._pending_inputs == {}


@pytest.mark.parametrize(
    (
        "status_value",
        "authority_state",
        "decision",
        "http_status",
        "expected_acknowledgement",
    ),
    [
        ("already_terminal", "denied", "deny", 200, "Already decided"),
        ("expired", "expired", None, 200, "Expired"),
        ("unknown", None, None, 200, "Unknown or expired request"),
        ("forbidden", None, None, 200, "Not authorized"),
        ("unavailable", "unavailable", None, 503, "Decision not recorded"),
    ],
)
def test_permission_ingress_statuses_map_to_exact_acknowledgements_without_clear(
    tmp_path: Path,
    monkeypatch: Any,
    status_value: str,
    authority_state: str | None,
    decision: str | None,
    http_status: int,
    expected_acknowledgement: str,
) -> None:
    client = _PermissionIngressClient(
        body=_permission_response(
            status_value,
            authority_state=authority_state,
            decision=decision,
        ),
        status_code=http_status,
    )
    poller = _make_permission_poller(tmp_path)
    poller._local.client = client
    answers, cleared = _capture_permission_telegram(poller)
    _forbid_permission_fallthrough(poller, monkeypatch)

    poller._handle_update(_permission_callback_update())

    assert len(client.calls) == 1
    assert answers == [(_PERMISSION_CALLBACK_ID, expected_acknowledgement)]
    assert cleared == []
    assert poller._pending_inputs == {}


@pytest.mark.parametrize(
    "behavior",
    [
        "timeout",
        "network",
        "invalid_json",
        "mismatched_request_id",
        "wrong_decision",
        "extra_response_field",
        "nonauthoritative_accepted",
        "wrong_authority",
    ],
)
def test_permission_post_and_response_failures_are_not_recorded_or_cleared(
    tmp_path: Path,
    monkeypatch: Any,
    behavior: str,
) -> None:
    body = _permission_response(
        "accepted",
        authority_state="approved_once",
        decision="allow_once",
    )
    if behavior == "mismatched_request_id":
        body["request_id"] = "other123"
    elif behavior == "wrong_decision":
        body["decision"] = "deny"
    elif behavior == "wrong_authority":
        body["authority_state"] = "denied"
    elif behavior == "extra_response_field":
        body["unexpected"] = "not authoritative"
    status_code = 500 if behavior == "nonauthoritative_accepted" else 200
    client = _PermissionIngressClient(body=body, status_code=status_code, behavior=behavior)
    poller = _make_permission_poller(tmp_path)
    poller._local.client = client
    answers, cleared = _capture_permission_telegram(poller)
    _forbid_permission_fallthrough(poller, monkeypatch)

    poller._handle_update(_permission_callback_update())

    assert answers == [(_PERMISSION_CALLBACK_ID, "Decision not recorded")]
    assert cleared == []
    assert poller._pending_inputs == {}
    assert poller._active_workers == {}


@pytest.mark.parametrize(
    ("harness_url", "api_key"),
    [(None, "test-key"), ("http://harness.test", "")],
)
def test_permission_missing_harness_url_or_api_key_never_posts(
    tmp_path: Path,
    monkeypatch: Any,
    harness_url: str | None,
    api_key: str,
) -> None:
    client = _PermissionIngressClient()
    poller = _make_permission_poller(tmp_path, harness_url=harness_url, api_key=api_key)
    poller._local.client = client
    answers, cleared = _capture_permission_telegram(poller)
    _forbid_permission_fallthrough(poller, monkeypatch)

    poller._handle_update(_permission_callback_update())

    assert client.calls == []
    assert answers == [(_PERMISSION_CALLBACK_ID, "Decision not recorded")]
    assert cleared == []
    assert poller._pending_inputs == {}


def test_permission_callback_never_reaches_command_or_turn_worker(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    client = _PermissionIngressClient(
        body=_permission_response(
            "accepted",
            authority_state="approved_once",
            decision="allow_once",
        )
    )
    poller = _make_permission_poller(tmp_path)
    poller._local.client = client
    _capture_permission_telegram(poller)
    fallthrough = _forbid_permission_fallthrough(poller, monkeypatch)

    poller._handle_update(_permission_callback_update())

    assert fallthrough == {"command": 0, "worker": 0}
    assert poller._pending_inputs == {}
    assert poller._active_workers == {}


def test_permission_namespace_typed_text_is_consumed_and_debug_logged(
    tmp_path: Path, caplog: Any, monkeypatch: Any
) -> None:
    poller = _make_permission_poller(tmp_path)
    client = _PermissionIngressClient()
    poller._local.client = client
    answers, cleared = _capture_permission_telegram(poller)
    fallthrough = _forbid_permission_fallthrough(poller, monkeypatch)

    with caplog.at_level(logging.DEBUG, logger="telegram_poll"):
        poller._handle_update(
            _update(
                message={
                    "message_id": 777,
                    "chat": {"id": _PERMISSION_OPERATOR_CHAT_ID, "type": "private"},
                    "from": {"id": _PERMISSION_OPERATOR_USER_ID, "is_bot": False},
                    "text": "perm:v1:typed-not-a-callback",
                }
            )
        )

    assert client.calls == []
    assert answers == []
    assert cleared == []
    assert fallthrough == {"command": 0, "worker": 0}
    assert poller._pending_inputs == {}
    assert poller._active_workers == {}
    assert "reserved operator permission namespace" in caplog.text


def test_valid_ask_callback_still_dispatches_model_visible_answer(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    poller = _make_permission_poller(tmp_path)
    answers: list[tuple[str, str | None]] = []
    cleared: list[tuple[int, int]] = []

    def fake_answer(callback_query_id: str, *, text: str | None = None) -> None:
        answers.append((callback_query_id, text))

    def fake_clear(chat_id: int, message_id: int) -> None:
        cleared.append((chat_id, message_id))

    poller._answer_callback_query = fake_answer  # type: ignore[method-assign]
    poller._clear_inline_keyboard = fake_clear  # type: ignore[method-assign]
    monkeypatch.setattr(poller, "_ensure_delivery_worker", lambda chat_id: None)
    poller._save_pending_question(
        _PERMISSION_OPERATOR_CHAT_ID,
        AskBlock(question="Which file?", options=["a.py", "b.py"]),
        42,
    )
    workers: list[Any] = []

    class RecordingTurnWorker:
        def __init__(self, owner: TelegramPoller, chat_input: ChatInput) -> None:
            self.chat_input = chat_input
            self.started = False
            workers.append(self)

        def is_alive(self) -> bool:
            return False

        def start(self) -> None:
            self.started = True

    monkeypatch.setattr(
        "diploid_agent.transport.telegram.poller.TurnWorker",
        RecordingTurnWorker,
    )

    poller._handle_update(
        _permission_callback_update(data="ask_0", message_id=42, callback_query_id="cq-ask")
    )

    assert answers == [("cq-ask", None)]
    assert cleared == [(_PERMISSION_OPERATOR_CHAT_ID, 42)]
    assert len(workers) == 1
    assert workers[0].started is True
    assert workers[0].chat_input.text == (
        'The user answered the question "Which file?" by selecting: a.py'
    )
    assert workers[0].chat_input.callback_query_id is None
    assert poller._load_pending_question(_PERMISSION_OPERATOR_CHAT_ID) is None


def test_telegram_main_passes_exact_operator_permissions_object(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    from diploid_agent.config import (
        Config,
        EngineConfig,
        HarnessConfig,
        Secrets,
        SubstrateConfig,
        TelegramConfig,
    )
    from diploid_agent.transport.telegram import transport as transport_module

    operator_permissions = _permission_operator_config()
    harness = HarnessConfig(
        sessions_root=tmp_path / "sessions",
        session_store_path=tmp_path / "sessions.jsonl",
        telegram=TelegramConfig(token="test-token"),
        operator_permissions=operator_permissions,
    )
    config = Config(
        persona={"name": "test-pilot", "profile_root": tmp_path},
        engine=EngineConfig(
            substrate=SubstrateConfig(
                kind="agy",
                state_layout="isolated-seat",
                seat_root=tmp_path / "seat",
            )
        ),
        harness=harness,
        secrets=Secrets(HARNESS_API_KEY="test-key"),
    )
    monkeypatch.setattr(transport_module.Config, "load", lambda path: config)
    captured: dict[str, Any] = {}

    class FakePoller:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

        def run(self) -> None:
            captured["run_called"] = True

    monkeypatch.setattr(transport_module, "TelegramPoller", FakePoller)
    monkeypatch.setattr(
        sys,
        "argv",
        ["telegram-poll", "--config", str(tmp_path / "harness.yaml")],
    )

    assert transport_module.main() == 0
    assert captured["operator_permissions"] is config.harness.operator_permissions
    assert captured["operator_permissions"].enabled is True
    assert captured["run_called"] is True


@pytest.mark.parametrize("mode", ["disabled", "non_telegram", "missing"])
def test_permission_disabled_or_nontelegram_backend_consumes_unknown_without_post(
    tmp_path: Path,
    monkeypatch: Any,
    mode: str,
) -> None:
    if mode == "disabled":
        operator_config: Any = _permission_operator_config(enabled=False)
    elif mode == "non_telegram":
        operator_config = SimpleNamespace(
            enabled=True,
            backend="webhook",
            operator_chat_id=_PERMISSION_OPERATOR_CHAT_ID,
            operator_user_id=_PERMISSION_OPERATOR_USER_ID,
        )
    else:
        operator_config = None
    client = _PermissionIngressClient()
    poller = _make_permission_poller(tmp_path, operator_permissions=operator_config)
    poller._local.client = client
    answers, cleared = _capture_permission_telegram(poller)
    _forbid_permission_fallthrough(poller, monkeypatch)

    poller._handle_update(_permission_callback_update())

    assert client.calls == []
    assert answers == [(_PERMISSION_CALLBACK_ID, "Unknown or expired request")]
    assert cleared == []
    assert poller._pending_inputs == {}


def test_permission_callback_respects_allowed_chats_admission_first(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    client = _PermissionIngressClient()
    poller = _make_permission_poller(tmp_path, allowed_chats=[99999])
    poller._local.client = client
    answers, cleared = _capture_permission_telegram(poller)
    _forbid_permission_fallthrough(poller, monkeypatch)

    poller._handle_update(_permission_callback_update())

    assert client.calls == []
    assert answers == []
    assert cleared == []
    assert poller._pending_inputs == {}


@pytest.mark.parametrize("timeout", [0.0, -0.1, True, float("nan"), float("inf")])
def test_permission_decision_timeout_is_finite_positive(tmp_path: Path, timeout: float) -> None:
    with pytest.raises(ValueError, match="permission decision timeout"):
        TelegramPoller(
            token="dummy",
            state_dir=tmp_path / ".poller-placeholders",
            permission_decision_timeout=timeout,
        )
