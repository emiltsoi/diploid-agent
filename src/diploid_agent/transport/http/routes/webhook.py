from __future__ import annotations

import hmac
import os
from collections.abc import Callable

from fastapi import Depends, FastAPI, HTTPException, Request, status
from starlette.concurrency import run_in_threadpool

from diploid_agent.config import (
    Config,
)
from diploid_agent.transport.base import RuntimeAPI
from diploid_agent.transport.command_handler import CommandHandler
from diploid_agent.transport.http.models import *


def register_webhook(
    app: FastAPI,
    runtime: RuntimeAPI,
    command_handler: CommandHandler,
    config: Config,
    _require_api_key: Callable[[str | None], None],
) -> None:
    @app.post("/webhook", dependencies=[Depends(_require_api_key)])
    async def telegram_webhook(request: Request) -> dict[str, object]:
        """Minimal Telegram webhook: extracts text and chat_id from update."""
        expected_secret = (
            config.harness.telegram.webhook_secret
            or os.environ.get("TELEGRAM_WEBHOOK_SECRET")
            or None
        )
        if expected_secret:
            provided_secret = request.headers.get("X-Telegram-Bot-Api-Secret-Token")
            if not provided_secret or not hmac.compare_digest(provided_secret, expected_secret):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Invalid or missing X-Telegram-Bot-Api-Secret-Token",
                )

        payload = await request.json()
        if not isinstance(payload, dict):
            return {"ok": False, "error": "invalid payload"}
        message = payload.get("message") or payload.get("edited_message") or {}
        if not isinstance(message, dict):
            return {"ok": False, "error": "missing chat_id or text"}
        chat = message.get("chat") or {}
        raw_chat_id = chat.get("id") if isinstance(chat, dict) else None
        if raw_chat_id is None:
            return {"ok": False, "error": "missing chat_id or text"}
        chat_id = str(raw_chat_id).strip()
        text = message.get("text", "")

        if not chat_id or not isinstance(text, str) or not text:
            return {"ok": False, "error": "missing chat_id or text"}

        allowed_chats = config.harness.telegram.allowed_chats
        if allowed_chats and chat_id not in {str(cid) for cid in allowed_chats}:
            return {"ok": False, "error": "chat not allowed"}

        reply_to = message.get("reply_to_message") or {}
        if not isinstance(reply_to, dict):
            reply_to = {}
        reply_to_text = reply_to.get("text", "") or reply_to.get("caption", "")
        reply_to_from = reply_to.get("from") or {}
        reply_to_is_bot = reply_to_from.get("is_bot") if isinstance(reply_to_from, dict) else None
        reply_to_message_id = reply_to.get("message_id")

        result = await run_in_threadpool(
            runtime.process,
            chat_id,
            text,
            reply_to=reply_to_text or None,
            reply_to_is_bot=reply_to_is_bot,
            reply_to_message_id=reply_to_message_id,
        )
        return {
            "ok": True,
            "reply": result.reply,
            "notice": result.notice,
            "metrics": result.metrics,
        }
