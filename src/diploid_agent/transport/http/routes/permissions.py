"""Strict operator-permission decision endpoint."""

from __future__ import annotations

import hmac
import json
import logging
from collections.abc import Callable
from typing import Any

from fastapi import Depends, FastAPI, Request, status
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse

from diploid_agent.config import Config
from diploid_agent.runtime.operator_permissions import (
    OperatorPermissionDecision,
    OperatorPermissionDecisionResult,
)
from diploid_agent.transport.base import RuntimeAPI
from diploid_agent.transport.command_handler import CommandHandler
from diploid_agent.transport.http.models import (
    OperatorPermissionDecisionRequest,
    OperatorPermissionDecisionResponse,
)

logger = logging.getLogger(__name__)

_AUTH_DETAIL = "Invalid or missing X-API-Key"
_BODY_DETAIL = "Invalid operator permission decision"
_PERMISSION_DECISION_BODY_LIMIT_BYTES = 16_384


async def _read_bounded_body(request: Request) -> bytes | None:
    """Read at most the small strict-decision body budget before JSON parsing."""
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            if int(content_length) > _PERMISSION_DECISION_BODY_LIMIT_BYTES:
                return None
        except ValueError:
            return None
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > _PERMISSION_DECISION_BODY_LIMIT_BYTES:
            return None
        chunks.append(chunk)
    return b"".join(chunks)


def _response_payload(
    *,
    status_value: str,
    request_id: str | None,
    authority_state: str | None = None,
    decision: str | None = None,
) -> dict[str, Any]:
    return OperatorPermissionDecisionResponse.model_validate(
        {
            "status": status_value,
            "request_id": request_id,
            "authority_state": authority_state,
            "decision": decision,
        }
    ).model_dump()


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result


def _result_response(result: OperatorPermissionDecisionResult) -> JSONResponse:
    return JSONResponse(
        status_code=(
            status.HTTP_503_SERVICE_UNAVAILABLE
            if result.status == "unavailable"
            else status.HTTP_200_OK
        ),
        content=_response_payload(
            status_value=result.status,
            request_id=result.request_id,
            authority_state=result.authority_state,
            decision=result.decision,
        ),
    )


def _unavailable_response(request_id: str | None) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content=_response_payload(
            status_value="unavailable",
            request_id=request_id,
            authority_state="unavailable",
        ),
    )


def register_permissions(
    app: FastAPI,
    runtime: RuntimeAPI,
    command_handler: CommandHandler,
    config: Config,
    _require_api_key: Callable[[str | None], None],
) -> None:
    """Register the permission-minting decision route.

    Authentication is intentionally local to this route. It must fail closed
    even though the generic HTTP auth dependency permits unauthenticated
    deployments when no global harness key is configured.
    """

    @app.post("/permissions/decisions", dependencies=[Depends(_require_api_key)])
    async def operator_permission_decision(request: Request) -> JSONResponse:
        configured_key = (config.secrets.harness_api_key if config.secrets else None) or None
        provided_key = request.headers.get("X-API-Key")
        if (
            not configured_key
            or not provided_key
            or not hmac.compare_digest(
                provided_key.encode("utf-8"),
                configured_key.encode("utf-8"),
            )
        ):
            return JSONResponse(
                status_code=status.HTTP_403_FORBIDDEN,
                content={"detail": _AUTH_DETAIL},
            )

        raw_bytes = await _read_bounded_body(request)
        if raw_bytes is None:
            return JSONResponse(
                status_code=422,
                content={"detail": _BODY_DETAIL},
            )
        try:
            raw_body: Any = json.loads(
                raw_bytes,
                object_pairs_hook=_reject_duplicate_keys,
            )
        except (ValueError, RecursionError):
            return JSONResponse(
                status_code=422,
                content={"detail": _BODY_DETAIL},
            )
        try:
            body = OperatorPermissionDecisionRequest.model_validate(raw_body)
        except ValidationError:
            return JSONResponse(
                status_code=422,
                content={"detail": _BODY_DETAIL},
            )

        operator_config = config.harness.operator_permissions
        coordinator = getattr(runtime, "operator_permission_coordinator", None)
        if not operator_config.enabled or coordinator is None:
            return _unavailable_response(body.request_id)

        decision = OperatorPermissionDecision(
            schema=body.schema_version,
            action=body.action,
            scope=body.scope,
            request_id=body.request_id,
            operator_chat_id=body.operator_chat_id,
            operator_user_id=body.operator_user_id,
            telegram_message_id=body.telegram_message_id,
            callback_query_id=body.callback_query_id,
        )
        try:
            result = await run_in_threadpool(coordinator.apply_decision, decision)
        except Exception:
            logger.exception("Operator permission decision application failed")
            return _unavailable_response(body.request_id)
        return _result_response(result)
