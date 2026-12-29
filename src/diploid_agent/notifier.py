"""Outbound notification delivery."""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal

import httpx

from diploid_agent._compat import atomic_replace, fsync_dir, safe_dir_name
from diploid_agent.transport.telegram_format import _prefix_within_utf16_limit

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"bot\d{6,}:[A-Za-z0-9_-]{10,}")


def _redact_token(text: str) -> str:
    """Redact Telegram bot tokens from URLs or exception messages."""
    return _TOKEN_RE.sub("bot<REDACTED>", text)


def _telegram_api_error(data: dict[str, Any]) -> RuntimeError:
    """Build a RuntimeError from an ``ok=False`` Telegram payload without raw body dumps."""
    code = data.get("error_code")
    desc = _redact_token(str(data.get("description", "unknown error")))
    return RuntimeError(f"Telegram API error {code}: {desc}")


# editMessageText descriptions that mean the board message is gone and a
# fresh send should re-key the board (Telegram reports a deleted message as
# 400 "message to edit not found", not 404).
_BOARD_EDIT_MISSING_MARKERS = ("not found", "can't be edited", "identifier is not specified")


class Notifier(ABC):
    @abstractmethod
    def send(self, chat_id: str, text: str, *, reply_to_message_id: int | None = None) -> Any:
        """Send a notification and return any delivery metadata."""

    @abstractmethod
    def typing(self, chat_id: str) -> Any:
        """Send a typing/action indicator, if the backend supports it."""

    @abstractmethod
    def health(self) -> bool:
        """Return True if the notifier can deliver messages."""

    def send_placeholder(
        self, chat_id: str, text: str, *, reply_to_message_id: int | None = None
    ) -> Any:
        """Send a placeholder message and return its delivery metadata.

        Backends that cannot edit messages may return None and the caller
        will fall back to ``send`` for the final result.
        """
        return None

    def edit_message(self, chat_id: str, message_id: Any, text: str) -> bool:
        """Edit an existing message in place, if the backend supports it."""
        return False

    def delete_message(self, chat_id: str, message_id: Any) -> bool:
        """Delete an existing message, if the backend supports it."""
        return False

    def update_task_board(self, chat_id: str, text: str) -> bool:
        """Send or edit the per-chat task board message, if supported."""
        return False

    def begin_typing(self, chat_id: str) -> None:
        """Start a continuous typing indicator for this chat."""
        self.typing(chat_id)

    def end_typing(self, chat_id: str) -> None:
        """Stop the continuous typing indicator for this chat."""
        return

    def close(self) -> None:
        """Release any background threads or HTTP client resources."""
        return


class NoopNotifier(Notifier):
    def send(self, chat_id: str, text: str, *, reply_to_message_id: int | None = None) -> None:
        return None

    def typing(self, chat_id: str) -> None:
        return None

    def health(self) -> bool:
        return True


class TelegramNotifier(Notifier):
    def __init__(
        self,
        token: str,
        *,
        client: httpx.Client | None = None,
        metrics: Any | None = None,
        state_dir: Path | str | None = None,
    ) -> None:
        self.token = token
        self.base_url = f"https://api.telegram.org/bot{token}"
        self.client = client or httpx.Client(timeout=30.0)
        self.metrics = metrics
        self.state_dir = Path(state_dir) if state_dir is not None else None
        self._board_ids: dict[str, int] = {}
        self._lock = threading.Lock()
        self._typing_threads: dict[str, tuple[threading.Thread, threading.Event]] = {}
        self._typing_lock = threading.RLock()

    def _post(self, url: str, data: dict[str, Any] | None = None) -> httpx.Response:
        with self._lock:
            client = self.client
        return client.post(url, data=data)

    def send(
        self, chat_id: str, text: str, *, reply_to_message_id: int | None = None
    ) -> int | None:
        text = _prefix_within_utf16_limit(text, 4096)
        payload: dict[str, Any] = {"chat_id": chat_id, "text": text}
        if reply_to_message_id is not None:
            payload["reply_to_message_id"] = reply_to_message_id
        if self.metrics is not None:
            self.metrics.inc("telegram_send_total")
        max_retries = 3
        max_backoff = 30.0
        for attempt in range(1, max_retries + 1):
            try:
                resp = self._post(f"{self.base_url}/sendMessage", data=payload)
                resp.raise_for_status()
                data = resp.json()
                if not data.get("ok"):
                    raise _telegram_api_error(data)
                return data.get("result", {}).get("message_id")
            except httpx.HTTPStatusError as exc:
                try:
                    body = exc.response.json()
                except (ValueError, TypeError):
                    body = {}
                if exc.response.status_code == 429 and attempt < max_retries:
                    params = body.get("parameters") or {}
                    retry_after = params.get("retry_after")
                    delay = min(
                        float(retry_after) if retry_after is not None else 2 ** (attempt - 1),
                        max_backoff,
                    )
                    logger.warning(
                        "Telegram rate limit on notification to %s (attempt %d/%d), backing off %.1fs",
                        chat_id,
                        attempt,
                        max_retries,
                        delay,
                    )
                    if self.metrics is not None:
                        self.metrics.inc("telegram_rate_limited_total")
                    time.sleep(delay)
                    continue
                if 500 <= exc.response.status_code < 600 and attempt < max_retries:
                    delay = min(2 ** (attempt - 1), max_backoff)
                    logger.warning(
                        "Telegram %s on notification to %s (attempt %d/%d), retrying in %.1fs",
                        exc.response.status_code,
                        chat_id,
                        attempt,
                        max_retries,
                        delay,
                    )
                    time.sleep(delay)
                    continue
                if self.metrics is not None:
                    self.metrics.inc("telegram_send_failures_total")
                logger.error(
                    "Failed to send Telegram notification to %s: %s - %s",
                    chat_id,
                    exc.response.status_code,
                    body,
                )
                return None
            except httpx.RequestError as exc:
                redacted = _redact_token(str(exc))
                if attempt < max_retries:
                    delay = min(2 ** (attempt - 1), max_backoff)
                    logger.warning(
                        "Telegram notification request error for %s (attempt %d/%d): %s; retrying in %.1fs",
                        chat_id,
                        attempt,
                        max_retries,
                        redacted,
                        delay,
                    )
                    time.sleep(delay)
                    continue
                if self.metrics is not None:
                    self.metrics.inc("telegram_send_failures_total")
                logger.error(
                    "Failed to send Telegram notification to %s after %d attempts: %s: %s",
                    chat_id,
                    attempt,
                    type(exc).__name__,
                    redacted,
                )
                return None
            except Exception as exc:  # noqa: BLE001
                if self.metrics is not None:
                    self.metrics.inc("telegram_send_failures_total")
                logger.error(
                    "Failed to send Telegram notification to %s: %s: %s",
                    chat_id,
                    type(exc).__name__,
                    _redact_token(str(exc)),
                )
                return None
        if self.metrics is not None:
            self.metrics.inc("telegram_send_failures_total")
        return None

    def typing(self, chat_id: str) -> None:
        payload: dict[str, Any] = {"chat_id": chat_id, "action": "typing"}
        try:
            resp = self._post(f"{self.base_url}/sendChatAction", data=payload)
            resp.raise_for_status()
            data = resp.json()
            if not data.get("ok"):
                raise _telegram_api_error(data)
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "Failed to send Telegram typing to %s: %s: %s",
                chat_id,
                type(exc).__name__,
                _redact_token(str(exc)),
            )

    def send_placeholder(
        self, chat_id: str, text: str, *, reply_to_message_id: int | None = None
    ) -> int | None:
        """Send a placeholder message that can be edited later."""
        return self.send(chat_id, text, reply_to_message_id=reply_to_message_id)

    def edit_message(self, chat_id: str, message_id: Any, text: str) -> bool:
        """Edit an existing Telegram message in place."""
        if message_id is None:
            return False
        text = _prefix_within_utf16_limit(text, 4096)
        if not text:
            return False
        payload: dict[str, Any] = {
            "chat_id": chat_id,
            "message_id": message_id,
            "text": text,
        }
        try:
            resp = self._post(f"{self.base_url}/editMessageText", data=payload)
            resp.raise_for_status()
            data = resp.json()
            if not data.get("ok"):
                raise _telegram_api_error(data)
            return True
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "Failed to edit Telegram message %s in chat %s: %s: %s",
                message_id,
                chat_id,
                type(exc).__name__,
                _redact_token(str(exc)),
            )
            return False

    def delete_message(self, chat_id: str, message_id: Any) -> bool:
        """Delete an existing Telegram message."""
        if message_id is None:
            return False
        try:
            resp = self._post(
                f"{self.base_url}/deleteMessage",
                data={"chat_id": chat_id, "message_id": message_id},
            )
            resp.raise_for_status()
            data = resp.json()
            if not data.get("ok"):
                raise _telegram_api_error(data)
            return True
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "Failed to delete Telegram message %s in chat %s: %s: %s",
                message_id,
                chat_id,
                type(exc).__name__,
                _redact_token(str(exc)),
            )
            return False

    def update_task_board(self, chat_id: str, text: str) -> bool:
        """Send or edit the per-chat task board message.

        Edits the stored board message when one exists; a deleted board
        (Telegram 400 "message to edit not found") triggers a fresh send
        and re-keys the stored id. Rendered text is sent without
        parse_mode so task names never hit the markdown fallback path.
        Returns False on transient failure, keeping the stored id so the
        next debounced update retries the edit.
        """
        try:
            int(chat_id)
        except (TypeError, ValueError):
            return False
        text = _prefix_within_utf16_limit(text, 4096)
        if not text:
            return False
        message_id = self._board_message_id(chat_id)
        missing = False
        if message_id is not None:
            result = self._edit_board_message(chat_id, message_id, text)
            if result == "ok":
                return True
            if result != "missing":
                return False
            missing = True
        new_id = self.send(chat_id, text)
        if new_id is None:
            if missing:
                path = self._board_state_path(chat_id)
                if path is not None:
                    try:
                        path.unlink(missing_ok=True)
                    except OSError:
                        logger.warning(
                            "Could not remove stale task board state for chat %s", chat_id
                        )
            return False
        self._board_ids[chat_id] = new_id
        self._save_board_id(chat_id, new_id)
        return True

    def _board_state_path(self, chat_id: str) -> Path | None:
        if self.state_dir is None:
            return None
        return self.state_dir / f"{safe_dir_name(chat_id)}.board.json"

    def _board_message_id(self, chat_id: str) -> int | None:
        if chat_id in self._board_ids:
            return self._board_ids[chat_id]
        path = self._board_state_path(chat_id)
        if path is None or not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            message_id = int(data["message_id"])
        except (OSError, ValueError, KeyError, TypeError):
            return None
        self._board_ids[chat_id] = message_id
        return message_id

    def _save_board_id(self, chat_id: str, message_id: int) -> None:
        path = self._board_state_path(chat_id)
        if path is None:
            return
        tmp: Path | None = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
            tmp = Path(tmp_name)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(json.dumps({"message_id": message_id}))
                f.flush()
                os.fsync(f.fileno())
            atomic_replace(tmp, path)
            fsync_dir(path.parent)
        except OSError:
            logger.warning("Could not persist task board id for chat %s", chat_id)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)

    def _edit_board_message(
        self, chat_id: str, message_id: int, text: str
    ) -> Literal["ok", "missing", "error"]:
        """Edit the board message, preserving the failure reason.

        Unlike ``edit_message`` this does not collapse the Telegram error
        into a bare bool: a deleted board needs a resend while a transient
        failure must keep the stored id for the next update.
        """
        payload: dict[str, Any] = {
            "chat_id": chat_id,
            "message_id": message_id,
            "text": text,
        }
        description = ""
        try:
            resp = self._post(f"{self.base_url}/editMessageText", data=payload)
            resp.raise_for_status()
            data = resp.json()
            if data.get("ok"):
                return "ok"
            description = str(data.get("description", ""))
        except httpx.HTTPStatusError as exc:
            try:
                description = str(exc.response.json().get("description", ""))
            except (ValueError, TypeError):
                description = ""
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "Failed to edit task board message %s in chat %s: %s: %s",
                message_id,
                chat_id,
                type(exc).__name__,
                _redact_token(str(exc)),
            )
            return "error"
        lowered = description.lower()
        if "not modified" in lowered:
            return "ok"
        if any(marker in lowered for marker in _BOARD_EDIT_MISSING_MARKERS):
            logger.info(
                "Task board message %s in chat %s is gone (%s); resending",
                message_id,
                chat_id,
                description,
            )
            self._board_ids.pop(chat_id, None)
            return "missing"
        logger.warning(
            "Task board edit failed for message %s in chat %s: %s",
            message_id,
            chat_id,
            description,
        )
        return "error"

    def begin_typing(self, chat_id: str) -> None:
        """Start a continuous typing indicator for this chat."""
        with self._typing_lock:
            self.end_typing(chat_id)
            stop_event = threading.Event()
            thread = threading.Thread(
                target=self._typing_heartbeat,
                args=(chat_id, stop_event),
                daemon=True,
                name=f"notifier-typing-{chat_id}",
            )
            self._typing_threads[chat_id] = (thread, stop_event)
            thread.start()

    def end_typing(self, chat_id: str) -> None:
        """Stop the continuous typing indicator for this chat."""
        with self._typing_lock:
            entry = self._typing_threads.pop(chat_id, None)
        if entry is None:
            return
        thread, stop_event = entry
        stop_event.set()
        if thread.is_alive():
            thread.join(timeout=2.0)

    def _typing_heartbeat(self, chat_id: str, stop_event: threading.Event) -> None:
        """Send a typing action every few seconds until stopped."""
        self.typing(chat_id)
        while not stop_event.is_set():
            if stop_event.wait(timeout=4.0):
                break
            self.typing(chat_id)

    def close(self) -> None:
        """Stop all typing threads and close the underlying HTTP client."""
        with self._typing_lock:
            chat_ids = list(self._typing_threads)
        for chat_id in chat_ids:
            self.end_typing(chat_id)
        self.client.close()

    def health(self) -> bool:
        try:
            resp = self._post(f"{self.base_url}/getMe")
            resp.raise_for_status()
            data = resp.json()
            return bool(data.get("ok"))
        except Exception:  # noqa: BLE001
            return False


class WebhookNotifier(Notifier):
    def __init__(self, url: str, *, client: httpx.Client | None = None) -> None:
        self.url = url
        self.client = client or httpx.Client(timeout=30.0)

    def send(
        self, chat_id: str, text: str, *, reply_to_message_id: int | None = None
    ) -> dict | None:
        payload: dict[str, Any] = {"chat_id": chat_id, "text": text}
        if reply_to_message_id is not None:
            payload["reply_to_message_id"] = reply_to_message_id
        try:
            resp = self.client.post(self.url, json=payload)
            resp.raise_for_status()
            if resp.status_code == 204 or not resp.content:
                return None
            try:
                return resp.json()
            except (ValueError, TypeError):
                return None
        except Exception:
            logger.exception("Webhook notification failed for %s", chat_id)
            return None

    def close(self) -> None:
        """Close the underlying HTTP client."""
        self.client.close()

    def typing(self, chat_id: str) -> None:
        return None

    def health(self) -> bool:
        try:
            resp = self.client.head(self.url, timeout=5.0)
            return resp.status_code < 500
        except Exception:  # noqa: BLE001
            return False
