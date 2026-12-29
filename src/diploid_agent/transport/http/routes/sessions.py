from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, status

from diploid_agent.config import (
    Config,
)
from diploid_agent.transport.base import RuntimeAPI
from diploid_agent.transport.command_handler import CommandHandler
from diploid_agent.transport.http.models import *
from diploid_agent.transport.http.utils import _to_response


def _validate_subagent_cwd(cwd_str: str, config: Config) -> Path:
    if "\x00" in cwd_str or not cwd_str.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Invalid subagent cwd",
        )
    if ".." in Path(cwd_str).parts:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Subagent cwd must not contain '..' segments",
        )
    resolved = Path(cwd_str).expanduser().resolve()
    allowed_roots: list[Path] = [Path(config.harness.sessions_root).expanduser().resolve()]
    if config.persona and config.persona.profile_root:
        allowed_roots.append(Path(config.persona.profile_root).expanduser().resolve())
    if config.persona and config.persona.fleet_root:
        allowed_roots.append(Path(config.persona.fleet_root).expanduser().resolve())
    if not any(resolved.is_relative_to(root) for root in allowed_roots):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Subagent cwd must stay within allowed workspace/sessions roots",
        )
    return resolved


def register_sessions(
    app: FastAPI,
    runtime: RuntimeAPI,
    command_handler: CommandHandler,
    config: Config,
    _require_api_key: Callable[[str | None], None],
) -> None:
    @app.post(
        "/new/{chat_id}", response_model=ChatResponse, dependencies=[Depends(_require_api_key)]
    )
    def new_session(chat_id: str) -> ChatResponse:
        raw = command_handler.call(
            method="new_session",
            chat_id=chat_id,
            http_path="/new/{chat_id}",
            catch=False,
        )
        return _to_response(raw)

    @app.get("/sessions/{chat_id}", dependencies=[Depends(_require_api_key)])
    def sessions(chat_id: str) -> dict[str, Any]:
        return command_handler.call(
            method="list_sessions",
            chat_id=chat_id,
            http_path="/sessions/{chat_id}",
            http_method="GET",
            catch=False,
        )

    @app.get("/subagents/{chat_id}", dependencies=[Depends(_require_api_key)])
    def subagents(chat_id: str) -> dict[str, Any]:
        return command_handler.call(
            method="subagent_status",
            chat_id=chat_id,
            http_path="/subagents/{chat_id}",
            http_method="GET",
            catch=False,
        )

    def _outbox_response(chat_id: str | None, item: Any) -> OutboxResponse:
        # Marker dicts (e.g. turn_started) carry no ChatResult; serialize them
        # with their own kind and a null result so consumers can branch.
        if isinstance(item, dict) and item.get("kind") == "turn_started":
            return OutboxResponse(
                chat_id=chat_id or item.get("chat_id"),
                kind="turn_started",
                result=None,
                session_number=item.get("session_number"),
                turn_number=item.get("turn_number"),
            )
        return OutboxResponse(chat_id=chat_id, result=_to_response(item))

    @app.get("/outbox", response_model=OutboxResponse, dependencies=[Depends(_require_api_key)])
    def outbox_global(wait: float = Query(0.0, ge=0, le=60)) -> OutboxResponse:
        """Long-poll the next outbox item for any chat."""
        raw = command_handler.call(
            method="outbox_pop",
            http_path="/outbox",
            http_method="GET",
            wait=wait,
            requires_chat_id=False,
            return_chat_id=True,
            catch=False,
        )
        if raw is None:
            return OutboxResponse(chat_id=None, result=None)
        if isinstance(raw, tuple):
            return _outbox_response(raw[0], raw[1])
        # Fallback for older runtimes that don't support return_chat_id.
        return _outbox_response(None, raw)

    @app.get(
        "/outbox/{chat_id}", response_model=OutboxResponse, dependencies=[Depends(_require_api_key)]
    )
    def outbox(chat_id: str, wait: float = Query(0.0, ge=0, le=60)) -> OutboxResponse:
        raw = command_handler.call(
            method="outbox_pop",
            chat_id=chat_id,
            http_path="/outbox/{chat_id}",
            http_method="GET",
            wait=wait,
            catch=False,
        )
        if raw is None:
            return OutboxResponse(chat_id=chat_id, result=None)
        return _outbox_response(chat_id, raw)

    @app.post("/fold", response_model=ChatResponse, dependencies=[Depends(_require_api_key)])
    def fold(req: FoldRequest) -> ChatResponse:
        raw = command_handler.call(
            method="manual_fold",
            chat_id=req.chat_id,
            action=req.action,
            catch=False,
        )
        return _to_response(raw)

    @app.post("/resume", response_model=ChatResponse, dependencies=[Depends(_require_api_key)])
    def resume(req: ResumeRequest) -> ChatResponse:
        raw = command_handler.call(
            method="resume_session",
            chat_id=req.chat_id,
            session_number=req.session_number,
            catch=False,
        )
        return _to_response(raw)

    @app.post("/branch", response_model=ChatResponse, dependencies=[Depends(_require_api_key)])
    def branch(req: BranchRequest) -> ChatResponse:
        raw = command_handler.call(
            method="branch_session",
            chat_id=req.chat_id,
            session_number=req.session_number,
            catch=False,
        )
        return _to_response(raw)

    @app.post(
        "/subagent",
        response_model=ChatResponse,
        dependencies=[Depends(_require_api_key)],
    )
    def subagent(req: SubagentRequest) -> ChatResponse:
        cwd = _validate_subagent_cwd(req.cwd, config) if req.cwd else None
        raw = command_handler.call(
            method="subagent_start",
            chat_id=req.chat_id,
            prompt=req.prompt,
            context=req.context,
            model=req.model,
            cwd=cwd,
            acp_timeout=req.acp_timeout,
            catch=False,
        )
        return _to_response(raw)
