"""Scoped broker routes for harness-owned MCP children."""

from __future__ import annotations

import uuid
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field, field_validator

from diploid_agent.config import Config
from diploid_agent.harness_broker import BrokerCredential
from diploid_agent.transport.base import RuntimeAPI
from diploid_agent.transport.command_handler import CommandHandler
from diploid_agent.transport.http.utils import _to_response

_BROKER_HEADER = "X-Broker-Token"


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class BrokerMemoryRecallRequest(_StrictModel):
    chat_id: str = Field(min_length=1, max_length=256)
    query: str = Field(max_length=8192)
    tags: list[str] = Field(default_factory=list, max_length=32)
    kind: str | None = Field(default=None, max_length=128)
    max_tokens: int | None = Field(default=None, gt=0, le=32768)


class BrokerMemoryRetainRequest(_StrictModel):
    chat_id: str = Field(min_length=1, max_length=256)
    content: str = Field(max_length=32768)
    tags: list[str] = Field(default_factory=list, max_length=32)
    context: str | None = Field(default=None, max_length=8192)


class BrokerMemoryPromoteRequest(_StrictModel):
    chat_id: str = Field(min_length=1, max_length=256)
    message: str = Field(max_length=8192)


class BrokerMeshNotifyRequest(_StrictModel):
    sender: str = Field(min_length=1, max_length=256)
    recipient: str = Field(min_length=1, max_length=256)
    body: str = Field(max_length=8192)
    action: Literal["", "do", "info"] = ""
    reply: Literal["", "yes", "no", "end"] = ""
    msg_id: str = Field(min_length=1, max_length=128)

    @field_validator("sender", "recipient")
    @classmethod
    def _reject_control_characters(cls, v: str) -> str:
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in v):
            raise ValueError("mesh notify names must not contain control characters")
        return v


def _forbidden() -> HTTPException:
    return HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Forbidden")


def _credential(request: Request, runtime: RuntimeAPI, scope: str) -> BrokerCredential:
    issuer = getattr(runtime, "broker_credentials", None)
    credential = (
        issuer.authenticate(request.headers.get(_BROKER_HEADER), scope=scope)
        if issuer is not None
        else None
    )
    if credential is None:
        raise _forbidden()
    return credential


def _require_chat(credential: BrokerCredential, chat_id: str) -> None:
    if not chat_id or chat_id != credential.chat_id:
        raise _forbidden()


def _memory_stats_projection(stats: dict[str, Any]) -> dict[str, Any]:
    """Return a small scalar-only memory statistics projection."""
    out: dict[str, Any] = {}
    backend = stats.get("backend")
    if isinstance(backend, str):
        out["backend"] = backend
    for key, value in stats.items():
        if key == "backend":
            continue
        if isinstance(value, bool) or (
            isinstance(value, (int, float)) and not isinstance(value, bool)
        ):
            out[key] = value
    return out


def register_broker(
    app: FastAPI,
    runtime: RuntimeAPI,
    command_handler: CommandHandler,
    config: Config,
) -> None:
    """Register exact scoped broker routes.

    These routes intentionally do not use the generic harness key dependency;
    their only accepted credential is the matching ephemeral broker token.
    """

    @app.post("/broker/memory/recall")
    def broker_memory_recall(req: BrokerMemoryRecallRequest, request: Request):
        credential = _credential(request, runtime, "memory")
        _require_chat(credential, req.chat_id)
        raw = command_handler.call(
            method="recall",
            chat_id=req.chat_id,
            query=req.query,
            tags=req.tags,
            kind=req.kind,
            max_tokens=req.max_tokens,
            catch=False,
        )
        return _to_response(raw)

    @app.post("/broker/memory/retain")
    def broker_memory_retain(req: BrokerMemoryRetainRequest, request: Request):
        credential = _credential(request, runtime, "memory")
        _require_chat(credential, req.chat_id)
        raw = command_handler.call(
            method="retain",
            chat_id=req.chat_id,
            content=req.content,
            tags=req.tags,
            context=req.context,
            catch=False,
        )
        return _to_response(raw)

    @app.post("/broker/memory/promote")
    def broker_memory_promote(req: BrokerMemoryPromoteRequest, request: Request):
        credential = _credential(request, runtime, "memory")
        _require_chat(credential, req.chat_id)
        raw = command_handler.call(
            method="promote",
            chat_id=req.chat_id,
            fact=req.message,
            http_body={"message": req.message},
            catch=False,
        )
        return _to_response(raw)

    @app.get("/broker/memory/status/{chat_id}")
    def broker_memory_status(chat_id: str, request: Request) -> dict[str, Any]:
        credential = _credential(request, runtime, "memory")
        _require_chat(credential, chat_id)
        stats_fn = getattr(runtime, "memory_stats", None)
        if not callable(stats_fn):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Memory status unavailable",
            )
        stats = stats_fn(chat_id)
        if not isinstance(stats, dict):
            return {}
        return _memory_stats_projection(stats)

    @app.get("/broker/mesh/turn-state/{chat_id}")
    def broker_mesh_turn_state(chat_id: str, request: Request) -> dict[str, Any]:
        credential = _credential(request, runtime, "mesh-runtime")
        _require_chat(credential, chat_id)
        raw = command_handler.call(
            method="turn_status",
            chat_id=chat_id,
            wait=0.0,
            http_path="/turn/{chat_id}",
            http_method="GET",
            catch=False,
        )
        if not isinstance(raw, dict):
            return {"chat_id": chat_id, "status": "idle", "start_time": None}
        return {
            "chat_id": chat_id,
            "status": raw.get("status", "idle"),
            "start_time": raw.get("start_time"),
        }

    @app.post("/broker/mesh/notify/{chat_id}", status_code=status.HTTP_202_ACCEPTED)
    def broker_mesh_notify(
        chat_id: str, req: BrokerMeshNotifyRequest, request: Request
    ) -> dict[str, str]:
        credential = _credential(request, runtime, "mesh-runtime")
        _require_chat(credential, chat_id)
        if not credential.sender or req.sender != credential.sender:
            raise _forbidden()
        try:
            uuid.UUID(req.msg_id)
        except (TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Invalid msg_id",
            ) from exc
        runtime.float_mesh_to_telegram(
            chat_id,
            sender=credential.sender,
            recipient=req.recipient,
            body=req.body,
            action=req.action,
            reply=req.reply,
            msg_id=req.msg_id,
        )
        return {"status": "accepted"}
