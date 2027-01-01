"""Telegram sender mixin for the long-polling transport.

This mixin holds the low-level Telegram Bot API send/edit/delete helpers
used by ``TelegramPoller``. It is not intended to be used on its own; it
expects the host class to provide attributes such as ``client``,
``base_url``, ``_live_telegram_config``, ``_method_backoff_until``,
``_chat_last_telegram_api_call``, ``_rate_limit_lock``, ``_send_locks``,
``_max_telegram_retries``, ``_max_telegram_backoff``, and ``metrics``.
"""

from __future__ import annotations

import json
import logging
import mimetypes
import re
import threading
import time
from pathlib import Path
from typing import Any, ClassVar, Literal

import httpx

from diploid_agent.transport.interactive import (
    AskBlock,
    FileRef,
    build_empty_inline_keyboard,
    build_inline_keyboard,
    build_keyboard_remove,
    extract_ask_block,
    extract_file_blocks,
    extract_say_block,
)
from diploid_agent.transport.telegram.voice import synthesized_audio
from diploid_agent.transport.telegram_format import (
    _prefix_within_utf16_limit,
    _strip_mdv2,
    format_markdown_v2,
    separate_chunk_indicator_from_fence,
    split_telegram_text,
    utf16_len,
)

logger = logging.getLogger("telegram_poll")

_TOKEN_RE = re.compile(r"bot\d{6,}:[A-Za-z0-9_-]{10,}")

# Telegram 400 descriptions indicating the target message can never be edited.
_UNEDITABLE_MARKERS = (
    "can't be edited",
    "message to edit not found",
    "message_id_invalid",
    "message identifier is not specified",
)

# Internal harness durable files that must never be exfiltrated via ```file blocks.
_DENIED_WORKSPACE_FILES = frozenset(
    {
        "chat_transcript.jsonl",
        "chat_events.jsonl",
        "chat_MEMORY.md",
        "chat_MEMORY_archive.md",
        "chat_PROMOTED.md",
        "chat_last_turn.json",
        "chat_active_turn.json",
        "chat_interrupted_turn.json",
        "telegram_messages.jsonl",
        "chat_mesh_history.jsonl",
        "chat_body_state.json",
    }
)


def _redact_token(text: str) -> str:
    """Redact Telegram bot tokens from URLs or exception messages."""
    return _TOKEN_RE.sub("bot<REDACTED>", text)


class TelegramSenderMixin:
    def _throttle_telegram(
        self, method: str, chat_id: int | None, *, throttle: bool = True
    ) -> None:
        """Wait for any active method-specific rate-limit backoff and per-chat min spacing."""
        while True:
            with self._rate_limit_lock:
                now = time.monotonic()
                backoff = max(self._method_backoff_until.get(method, 0.0) - now, 0.0)
                min_interval = self._live_telegram_config.min_telegram_interval
                if method in ("editMessageText", "deleteMessage"):
                    min_interval = self._live_telegram_config.min_edit_message_interval
                chat_wait = 0.0
                if throttle and chat_id is not None:
                    chat_wait = max(
                        self._chat_last_telegram_api_call.get(chat_id, 0.0) + min_interval - now,
                        0.0,
                    )
                wait = max(backoff, chat_wait)
                if wait <= 0.0:
                    return
            time.sleep(wait)

    def _api(
        self,
        method: str,
        *,
        throttle: bool = True,
        files: dict[str, Any] | None = None,
        **params,
    ) -> dict:
        """Call the Telegram Bot API, respecting rate limits and retries.

        * 429 responses are honoured via the ``retry_after`` parameter (capped
          to ``_max_telegram_backoff``) and retried up to ``_max_telegram_retries``.
        * ``MESSAGE_NOT_MODIFIED`` 400s are treated as a no-op and returned as a
          synthetic ok response so callers do not crash.
        * Other errors are logged with the full Telegram body and re-raised.
        """
        chat_id = params.get("chat_id")
        if self.metrics is not None:
            self.metrics.inc("telegram_api_calls_total", method=method)
        for attempt in range(1, self._max_telegram_retries + 1):
            self._throttle_telegram(method, chat_id, throttle=throttle)
            try:
                # Use POST with form data to avoid leaking the token in URL
                # query strings and to side-step GET URL-length limits for long
                # replies.
                resp = self.client.post(f"{self.base_url}/{method}", data=params, files=files)
                with self._rate_limit_lock:
                    if chat_id is not None:
                        self._chat_last_telegram_api_call[chat_id] = time.monotonic()
                resp.raise_for_status()
                data = resp.json()
                if not data.get("ok"):
                    raise RuntimeError(f"Telegram API {method} failed: {data}")
                return data
            except httpx.HTTPStatusError as exc:
                try:
                    body = exc.response.json()
                except (ValueError, TypeError):
                    body = {}
                description = (body.get("description") or "").lower()

                if exc.response.status_code == 429:
                    if self.metrics is not None:
                        self.metrics.inc("telegram_api_rate_limited_total", method=method)
                    params_data = body.get("parameters") or {}
                    retry_after = params_data.get("retry_after")
                    if retry_after is not None:
                        delay = float(retry_after)
                    else:
                        delay = 2 ** (attempt - 1)
                    delay = min(delay, self._max_telegram_backoff)
                    with self._rate_limit_lock:
                        self._method_backoff_until[method] = max(
                            self._method_backoff_until.get(method, 0.0),
                            time.monotonic() + delay,
                        )
                    logger.warning(
                        "Telegram rate limit on %s (attempt %d/%d), backing off %.1fs",
                        method,
                        attempt,
                        self._max_telegram_retries,
                        delay,
                    )
                    if attempt < self._max_telegram_retries:
                        continue
                    logger.error(
                        "Telegram %s still rate-limited after %d attempts", method, attempt
                    )
                    raise

                if exc.response.status_code == 400 and "not modified" in description:
                    logger.debug("Telegram edit not modified for %s; treating as no-op", method)
                    return {"ok": True, "result": {}}

                if 500 <= exc.response.status_code < 600:
                    if self.metrics is not None:
                        self.metrics.inc("telegram_api_5xx_total", method=method)
                    delay = min(2 ** (attempt - 1), self._max_telegram_backoff)
                    with self._rate_limit_lock:
                        self._method_backoff_until[method] = max(
                            self._method_backoff_until.get(method, 0.0),
                            time.monotonic() + delay,
                        )
                    logger.warning(
                        "Telegram %s returned %d (attempt %d/%d), retrying in %.1fs",
                        method,
                        exc.response.status_code,
                        attempt,
                        self._max_telegram_retries,
                        delay,
                    )
                    if attempt < self._max_telegram_retries:
                        continue

                if self.metrics is not None:
                    self.metrics.inc("telegram_api_errors_total", method=method)
                is_expected_uneditable = (
                    exc.response.status_code == 400
                    and method == "editMessageText"
                    and any(marker in description for marker in _UNEDITABLE_MARKERS)
                )
                if is_expected_uneditable:
                    logger.warning(
                        "Telegram API %s failed: %s - %s",
                        method,
                        exc.response.status_code,
                        body,
                    )
                else:
                    logger.error(
                        "Telegram API %s failed: %s - %s",
                        method,
                        exc.response.status_code,
                        body,
                    )
                raise

            except httpx.RequestError as exc:
                delay = min(2 ** (attempt - 1), self._max_telegram_backoff)
                with self._rate_limit_lock:
                    self._method_backoff_until[method] = max(
                        self._method_backoff_until.get(method, 0.0),
                        time.monotonic() + delay,
                    )
                redacted = _redact_token(str(exc))
                logger.warning(
                    "Telegram %s request error on attempt %d/%d: %s; retrying in %.1fs",
                    method,
                    attempt,
                    self._max_telegram_retries,
                    redacted,
                    delay,
                )
                if attempt < self._max_telegram_retries:
                    continue
                logger.error(
                    "Telegram %s request failed after %d attempts: %s: %s",
                    method,
                    attempt,
                    type(exc).__name__,
                    redacted,
                )
                raise

    def _send_message(
        self,
        chat_id: int,
        text: str,
        *,
        reply_to_message_id: int | None = None,
        parse_mode: str | None = None,
        reply_markup: dict[str, Any] | None = None,
        sweep_keyboard: bool = True,
    ) -> int | None:
        """Send a Telegram message and return its message_id."""
        text = _prefix_within_utf16_limit(text, 4096)
        # Piggyback a keyboard sweep on the first markup-free send per chat:
        # legacy ReplyKeyboardMarkup fossils persist client-side until a
        # message carries remove_keyboard. Skipped when a pending question
        # may legitimately own the keyboard, or when sending an editable
        # streaming placeholder (Telegram forbids editing ReplyKeyboardRemove).
        if sweep_keyboard and reply_markup is None and chat_id not in self._keyboard_swept:
            self._keyboard_swept.add(chat_id)
            if self._load_pending_question(chat_id) is None:
                reply_markup = build_keyboard_remove()
        try:
            params: dict[str, Any] = {"chat_id": chat_id, "text": text}
            if parse_mode:
                params["parse_mode"] = parse_mode
            if reply_to_message_id is not None:
                params["reply_to_message_id"] = reply_to_message_id
            if reply_markup is not None:
                params["reply_markup"] = json.dumps(reply_markup)
            data = self._api("sendMessage", **params)
            logger.info("Reply sent to chat %s", chat_id)
            return data.get("result", {}).get("message_id")
        except httpx.HTTPStatusError as exc:
            body: dict[str, Any] = {}
            try:
                body = exc.response.json()
            except (ValueError, TypeError):
                pass
            description = (body.get("description") or "").lower()
            is_parse_error = (
                exc.response.status_code == 400
                and ("parse" in description or "markdown" in description)
                and parse_mode is not None
            )
            if is_parse_error:
                logger.warning(
                    "Telegram %s parse failed for chat %s, falling back to plain",
                    parse_mode,
                    chat_id,
                )
                plain = _strip_mdv2(text)
                try:
                    return self._send_message(
                        chat_id,
                        plain,
                        reply_to_message_id=reply_to_message_id,
                        reply_markup=reply_markup,
                        sweep_keyboard=sweep_keyboard,
                    )
                except Exception as fallback_exc:  # noqa: BLE001
                    logger.error(
                        "Failed to send plain-text fallback to chat %s: %s: %s",
                        chat_id,
                        type(fallback_exc).__name__,
                        _redact_token(str(fallback_exc)),
                    )
            else:
                logger.error(
                    "Failed to send Telegram message: %s: %s",
                    type(exc).__name__,
                    _redact_token(str(exc)),
                )
            return None
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "Failed to send Telegram message: %s: %s",
                type(exc).__name__,
                _redact_token(str(exc)),
            )
            return None

    def _mark_uneditable(self, chat_id: int, message_id: int) -> None:
        uneditable: set[tuple[int, int]] | None = getattr(self, "_uneditable_messages", None)
        if uneditable is None:
            uneditable = set()
            self._uneditable_messages = uneditable
        if len(uneditable) >= 2048:
            uneditable.clear()
        uneditable.add((chat_id, message_id))

    def _edit_message_text_status(
        self,
        chat_id: int,
        message_id: int,
        text: str,
        *,
        parse_mode: str | None = None,
    ) -> Literal["ok", "uneditable", "error"]:
        """Edit an existing Telegram message, returning ``ok | uneditable | error``."""
        if message_id is None:
            return "error"
        uneditable: set[tuple[int, int]] = getattr(self, "_uneditable_messages", set())
        if (chat_id, message_id) in uneditable:
            return "uneditable"
        text = _prefix_within_utf16_limit(text, 4096)
        if not text:
            return "error"
        try:
            params: dict[str, Any] = {
                "chat_id": chat_id,
                "message_id": message_id,
                "text": text,
            }
            if parse_mode:
                params["parse_mode"] = parse_mode
            self._api("editMessageText", **params)
            return "ok"
        except httpx.HTTPStatusError as exc:
            body: dict[str, Any] = {}
            try:
                body = exc.response.json()
            except (ValueError, TypeError):
                pass
            description = (body.get("description") or "").lower()
            if exc.response.status_code == 400 and any(
                marker in description for marker in _UNEDITABLE_MARKERS
            ):
                self._mark_uneditable(chat_id, message_id)
                logger.warning(
                    "Telegram message %s in chat %s is uneditable: %s",
                    message_id,
                    chat_id,
                    body.get("description", ""),
                )
                return "uneditable"
            is_parse_error = (
                exc.response.status_code == 400
                and ("parse" in description or "markdown" in description)
                and parse_mode is not None
            )
            if is_parse_error:
                logger.warning(
                    "Telegram %s edit parse failed for chat %s, falling back to plain",
                    parse_mode,
                    chat_id,
                )
                plain = _strip_mdv2(text)
                try:
                    self._api(
                        "editMessageText",
                        chat_id=chat_id,
                        message_id=message_id,
                        text=plain,
                    )
                    return "ok"
                except httpx.HTTPStatusError as fb_exc:
                    fb_desc = ""
                    try:
                        fb_desc = (fb_exc.response.json().get("description") or "").lower()
                    except (ValueError, TypeError):
                        pass
                    if fb_exc.response.status_code == 400 and any(
                        marker in fb_desc for marker in _UNEDITABLE_MARKERS
                    ):
                        self._mark_uneditable(chat_id, message_id)
                        logger.warning(
                            "Telegram message %s in chat %s is uneditable on fallback: %s",
                            message_id,
                            chat_id,
                            fb_desc,
                        )
                        return "uneditable"
                    logger.warning(
                        "Failed to edit plain-text fallback in chat %s: %s",
                        chat_id,
                        fb_exc.response.status_code,
                    )
                    return "error"
                except Exception as fb_exc:  # noqa: BLE001
                    logger.error(
                        "Failed to edit plain-text fallback in chat %s: %s: %s",
                        chat_id,
                        type(fb_exc).__name__,
                        _redact_token(str(fb_exc)),
                    )
                    return "error"
            if exc.response.status_code == 400:
                logger.warning(
                    "Failed to edit Telegram message %s in chat %s: 400 - %s",
                    message_id,
                    chat_id,
                    body.get("description", ""),
                )
            else:
                logger.error(
                    "Failed to edit Telegram message %s in chat %s: %s: %s",
                    message_id,
                    chat_id,
                    type(exc).__name__,
                    _redact_token(str(exc)),
                )
            return "error"
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "Failed to edit Telegram message %s in chat %s: %s: %s",
                message_id,
                chat_id,
                type(exc).__name__,
                _redact_token(str(exc)),
            )
            return "error"

    def _edit_message_text(
        self,
        chat_id: int,
        message_id: int,
        text: str,
        *,
        parse_mode: str | None = None,
    ) -> bool:
        """Edit an existing Telegram message in place. Return True on success."""
        return (
            self._edit_message_text_status(
                chat_id,
                message_id,
                text,
                parse_mode=parse_mode,
            )
            == "ok"
        )

    def _send_audio_file(
        self,
        chat_id: int,
        path: Path,
        *,
        reply_to_message_id: int | None = None,
    ) -> int | None:
        """Upload an audio file: sendVoice for ogg/opus, sendAudio otherwise."""
        try:
            payload = path.read_bytes()
        except OSError:
            logger.exception("Failed to read audio file %s", path)
            return None
        is_voice = payload[:4] == b"OggS"
        method, field = ("sendVoice", "voice") if is_voice else ("sendAudio", "audio")
        params: dict[str, Any] = {"chat_id": chat_id}
        if reply_to_message_id is not None:
            params["reply_to_message_id"] = reply_to_message_id
        files = {
            field: (
                path.name,
                payload,
                "audio/ogg" if is_voice else "application/octet-stream",
            )
        }
        try:
            data = self._api(method, files=files, **params)
            return data.get("result", {}).get("message_id")
        except Exception:
            logger.exception("Failed to send %s for chat %s", method, chat_id)
            return None

    def _maybe_send_voice(
        self,
        chat_id: int,
        say_text: str,
        *,
        reply_to_message_id: int | None = None,
    ) -> None:
        """Synthesize a ```say block and send it; fall back to text on failure.

        The block is always stripped from the text message, so when TTS is off
        or the send fails the words still reach the user as ``[say] ...``.
        """
        config = self._live_telegram_config
        sent = False
        if config.tts_provider != "none" and len(say_text) <= config.tts_max_chars:
            try:
                with synthesized_audio(say_text, config) as path:
                    if path is not None:
                        sent = (
                            self._send_audio_file(
                                chat_id, path, reply_to_message_id=reply_to_message_id
                            )
                            is not None
                        )
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "Voice send failed for chat %s: %s: %s",
                    chat_id,
                    type(exc).__name__,
                    _redact_token(str(exc)),
                )
        if not sent:
            self._send_message(
                chat_id, f"[say] {say_text}", reply_to_message_id=reply_to_message_id
            )

    _FILE_METHOD_BY_EXT: ClassVar[dict[str, tuple[str, str]]] = {
        **dict.fromkeys((".jpg", ".jpeg", ".png", ".webp"), ("sendPhoto", "photo")),
        ".gif": ("sendAnimation", "animation"),
        **dict.fromkeys((".mp4", ".mov", ".webm", ".mkv"), ("sendVideo", "video")),
    }
    _FILE_CAPTION_LIMIT = 1024

    def _send_workspace_file(
        self,
        chat_id: int,
        path: Path,
        *,
        caption: str = "",
        reply_to_message_id: int | None = None,
    ) -> int | None:
        """Upload a workspace file via sendPhoto/Video/Animation/Document."""
        try:
            payload = path.read_bytes()
        except OSError:
            logger.exception("Failed to read file %s", path)
            return None
        method, field = self._FILE_METHOD_BY_EXT.get(
            path.suffix.lower(), ("sendDocument", "document")
        )
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        params: dict[str, Any] = {"chat_id": chat_id}
        if caption:
            params["caption"] = caption[: self._FILE_CAPTION_LIMIT]
        if reply_to_message_id is not None:
            params["reply_to_message_id"] = reply_to_message_id
        try:
            data = self._api(method, files={field: (path.name, payload, mime)}, **params)
            return data.get("result", {}).get("message_id")
        except Exception:
            logger.exception("Failed to send %s for chat %s", method, chat_id)
            return None

    def _maybe_send_files(
        self,
        chat_id: int,
        refs: list[FileRef],
        *,
        reply_to_message_id: int | None = None,
    ) -> None:
        """Deliver ```file blocks from the chat workspace; fall back to text.

        The block is always stripped from the message, so when the path is
        missing, escapes the workspace, exceeds ``attachments_max_bytes``, or
        the upload fails, the reference still reaches the user as
        ``[file] ...`` — authored content is never silently dropped.
        """
        workspace = (self.sessions_root / str(chat_id)).resolve()
        max_bytes = self._live_telegram_config.attachments_max_bytes
        for ref in refs:
            sent = False
            try:
                candidate = Path(ref.path)
                if candidate.is_absolute():
                    full = candidate.resolve()
                else:
                    full = (workspace / candidate).resolve()
                is_safe = False
                if full.is_relative_to(workspace):
                    rel = full.relative_to(workspace)
                    has_dot_segment = any(part.startswith(".") for part in rel.parts)
                    is_internal = full.name in _DENIED_WORKSPACE_FILES
                    is_safe = not has_dot_segment and not is_internal
                if is_safe and full.is_file() and full.stat().st_size <= max_bytes:
                    sent = (
                        self._send_workspace_file(
                            chat_id,
                            full,
                            caption=ref.caption,
                            reply_to_message_id=reply_to_message_id,
                        )
                        is not None
                    )
                else:
                    logger.warning(
                        "file block path %r not deliverable for chat %s (workspace-relative file required)",
                        ref.path,
                        chat_id,
                    )
            except Exception:
                logger.exception("File send failed for chat %s", chat_id)
            if not sent:
                fallback = f"[file] {ref.path}"
                if ref.caption:
                    fallback += f"\n{ref.caption}"
                self._send_message(chat_id, fallback, reply_to_message_id=reply_to_message_id)

    def _delete_message(self, chat_id: int, message_id: int) -> None:
        """Delete a Telegram message."""
        try:
            self._api("deleteMessage", chat_id=chat_id, message_id=message_id)
        except Exception:
            logger.exception("Failed to delete Telegram message")

    def _answer_callback_query(self, callback_query_id: str, *, text: str | None = None) -> None:
        """Answer a Telegram callback query so the client stops showing a spinner."""
        try:
            params: dict[str, Any] = {"callback_query_id": callback_query_id}
            if text is not None:
                params["text"] = text
            self._api("answerCallbackQuery", **params)
        except Exception:
            logger.exception("Failed to answer callback query")

    def _clear_inline_keyboard(self, chat_id: int, message_id: int) -> None:
        """Remove the inline keyboard from an existing message."""
        try:
            self._api(
                "editMessageReplyMarkup",
                chat_id=chat_id,
                message_id=message_id,
                reply_markup=json.dumps(build_empty_inline_keyboard()),
            )
        except Exception:
            logger.exception(
                "Failed to clear inline keyboard in chat %s message %s",
                chat_id,
                message_id,
            )

    @staticmethod
    def _split_telegram_text(text: str, reserve: int = 16) -> list[str]:
        """Split a long message into Telegram-sized chunks.

        Tries to keep paragraphs together, then lines, then sentences, then words.
        Each chunk will be at most ``4096 - reserve`` characters, so the caller
        can append a marker like `` (1/3)`` without exceeding Telegram's limit.
        """
        if not text:
            return [text]

        max_len = 4096 - reserve
        if len(text) <= 4096:
            return [text]

        def split_paragraphs(src: str) -> list[str]:
            out: list[str] = []
            current = ""
            for p in src.split("\n\n"):
                if not p:
                    continue
                if len(p) > max_len:
                    if current:
                        out.append(current)
                        current = ""
                    out.extend(split_lines(p))
                elif current and len(current) + 2 + len(p) <= max_len:
                    current += "\n\n" + p
                else:
                    if current:
                        out.append(current)
                    current = p
            if current:
                out.append(current)
            return out or [src]

        def split_lines(src: str) -> list[str]:
            out: list[str] = []
            current = ""
            for line in src.split("\n"):
                if not line:
                    continue
                if len(line) > max_len:
                    if current:
                        out.append(current)
                        current = ""
                    out.extend(split_sentences(line))
                elif current and len(current) + 1 + len(line) <= max_len:
                    current += "\n" + line
                else:
                    if current:
                        out.append(current)
                    current = line
            if current:
                out.append(current)
            return out or [src]

        def split_sentences(src: str) -> list[str]:
            out: list[str] = []
            current = ""
            # Split on whitespace after sentence-ending punctuation.
            parts = re.split(r"(?<=[.!?])\s+", src)
            for part in parts:
                if not part:
                    continue
                if len(part) > max_len:
                    if current:
                        out.append(current)
                        current = ""
                    out.extend(split_words(part))
                elif current and len(current) + 1 + len(part) <= max_len:
                    current += " " + part
                else:
                    if current:
                        out.append(current)
                    current = part
            if current:
                out.append(current)
            return out or [src]

        def split_words(src: str) -> list[str]:
            out: list[str] = []
            current = ""
            for word in src.split(" "):
                if not word:
                    continue
                if len(word) > max_len:
                    if current:
                        out.append(current)
                        current = ""
                    for i in range(0, len(word), max_len):
                        out.append(word[i : i + max_len])
                    continue
                if current and len(current) + 1 + len(word) <= max_len:
                    current += " " + word
                else:
                    if current:
                        out.append(current)
                    current = word
            if current:
                out.append(current)
            return out or [src]

        return split_paragraphs(text)

    def _send_text(
        self,
        chat_id: int,
        text: str,
        *,
        first_message_id: int | None = None,
        reply_to_message_id: int | None = None,
        out_chunks: list[str] | None = None,
    ) -> list[int]:
        """Send or edit a message, splitting it into multiple Telegram messages if needed.

        If ``first_message_id`` is provided, the first chunk edits that message
        in place and the remaining chunks are sent as new messages. Each message
        in a multi-part reply is tagged with ``(X/Y)`` at the end.

        Sends for a given chat are serialised with an RLock so a turn and its
        delivery worker do not interleave or duplicate messages.
        """
        if not text:
            return []
        send_lock = self._send_locks.setdefault(chat_id, threading.RLock())
        with send_lock:
            sent, say_text = self._send_text_locked(
                chat_id,
                text,
                first_message_id=first_message_id,
                reply_to_message_id=reply_to_message_id,
                out_chunks=out_chunks,
            )
        # Voice synthesis + upload run outside the send lock: a slow or wedged
        # piper call must not serialize every outbound message for this chat.
        if say_text is not None:
            self._maybe_send_voice(chat_id, say_text, reply_to_message_id=reply_to_message_id)
        return sent

    def _send_text_locked(
        self,
        chat_id: int,
        text: str,
        *,
        first_message_id: int | None = None,
        reply_to_message_id: int | None = None,
        out_chunks: list[str] | None = None,
    ) -> tuple[list[int], str | None]:
        """Implementation of _send_text; caller must hold the per-chat send lock.

        Returns the sent message ids and any extracted ```say text, which the
        caller synthesizes and sends after the lock is released. When
        ``out_chunks`` is given, the rendered content of each successfully
        sent chunk is appended to it — lets a wake tombstone know exactly
        what text the last bubble carries.
        """
        ask_block: AskBlock | None = None
        display_text = text

        say_text: str | None = None
        file_refs: list[FileRef] = []
        if text:
            display_text, ask_block = extract_ask_block(text)
            display_text, say_text = extract_say_block(display_text)
            display_text, file_refs = extract_file_blocks(display_text)

        if ask_block is not None and not display_text.strip():
            display_text = ask_block.question or "Please choose an option:"

        if ask_block is not None and first_message_id is not None:
            self._delete_message(chat_id, first_message_id)
            first_message_id = None

        config = self._live_telegram_config
        if config.message_format == "markdown_v2":
            parse_mode = "MarkdownV2"
            formatted = format_markdown_v2(display_text, code_style=config.code_style)
            len_fn: Any = utf16_len
            reserve = 16
            marker_prefix = " \\("
            marker_suffix = "\\)"
        else:
            parse_mode = None
            formatted = display_text
            len_fn = len
            reserve = 16
            marker_prefix = " ("
            marker_suffix = ")"

        logger.info(
            "_send_text chat=%s message_format=%s parse_mode=%s first_message_id=%s has_ask=%s",
            chat_id,
            config.message_format,
            parse_mode,
            first_message_id,
            ask_block is not None,
        )

        chunks = (
            split_telegram_text(formatted, max_length=4096, len_fn=len_fn, reserve=reserve)
            if display_text
            else []
        )
        total = len(chunks)
        sent: list[int] = []

        if first_message_id is not None and parse_mode is not None:
            self._delete_message(chat_id, first_message_id)
            first_message_id = None

        for i, chunk in enumerate(chunks, start=1):
            if total > 1:
                marker = f"{marker_prefix}{i}/{total}{marker_suffix}"
                max_chunk = 4096 - (len_fn(marker) if len_fn is not len else len(marker))
                if (len_fn or len)(chunk) > max_chunk:
                    if len_fn is utf16_len:
                        chunk = _prefix_within_utf16_limit(chunk, max_chunk)
                    else:
                        chunk = chunk[:max_chunk]
                content = separate_chunk_indicator_from_fence(chunk + marker)
            else:
                content = chunk

            reply_markup: dict[str, Any] | None = None
            if ask_block is not None and i == total:
                cancel = ask_block.cancel_label if ask_block.cancellable else None
                reply_markup = build_inline_keyboard(ask_block.options, cancel=cancel)

            if i == 1 and first_message_id is not None:
                if self._edit_message_text(
                    chat_id, first_message_id, content, parse_mode=parse_mode
                ):
                    sent.append(first_message_id)
                else:
                    self._delete_message(chat_id, first_message_id)
                    msg_id = self._send_message(
                        chat_id,
                        content,
                        reply_to_message_id=reply_to_message_id,
                        parse_mode=parse_mode,
                        reply_markup=reply_markup,
                    )
                    if msg_id is None:
                        logger.error("Failed to send first chunk of reply to chat %s", chat_id)
                        break
                    sent.append(msg_id)
            else:
                msg_id = self._send_message(
                    chat_id,
                    content,
                    reply_to_message_id=reply_to_message_id,
                    parse_mode=parse_mode,
                    reply_markup=reply_markup,
                )
                if msg_id is None:
                    logger.error(
                        "Failed to send chunk %d/%d of reply to chat %s",
                        i,
                        total,
                        chat_id,
                    )
                    break
                sent.append(msg_id)
            if out_chunks is not None:
                out_chunks.append(content)

            if i == total and ask_block is not None:
                self._save_pending_question(chat_id, ask_block, msg_id if sent else None)

        if not chunks and first_message_id is not None:
            # The whole reply was consumed by a say block; clear the placeholder.
            self._delete_message(chat_id, first_message_id)

        if file_refs:
            self._maybe_send_files(chat_id, file_refs, reply_to_message_id=reply_to_message_id)

        return sent, say_text
