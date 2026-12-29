from __future__ import annotations

import json
import re
from collections.abc import Callable

from fastapi import Depends, FastAPI, HTTPException, status
from pydantic import ValidationError

from diploid_agent.config import (
    Config,
    ConfigPersistenceError,
    PluginConfig,
)
from diploid_agent.models import ChatResult
from diploid_agent.transport.base import RuntimeAPI
from diploid_agent.transport.command_handler import CommandHandler
from diploid_agent.transport.http.models import *
from diploid_agent.transport.http.utils import _to_response

_SAFE_MODULE_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")


def _validate_module_name(module: str | None) -> None:
    if module is None:
        return
    if (
        not module
        or "\x00" in module
        or ".." in module
        or module.startswith(".")
        or module.endswith(".")
        or not _SAFE_MODULE_NAME_RE.fullmatch(module)
    ):
        raise ValueError(f"Invalid or unsafe plugin module name: {module!r}")


def register_plugins(
    app: FastAPI,
    runtime: RuntimeAPI,
    command_handler: CommandHandler,
    config: Config,
    _require_api_key: Callable[[str | None], None],
) -> None:
    @app.get(
        "/plugins/{chat_id}",
        response_model=PluginListResponse,
        dependencies=[Depends(_require_api_key)],
    )
    def plugin_list(chat_id: str) -> PluginListResponse:
        raw = command_handler.call(
            method="plugin_list",
            chat_id=chat_id,
            http_path="/plugins/{chat_id}",
            http_method="GET",
            catch=False,
        )
        return PluginListResponse(plugins=raw if isinstance(raw, list) else [])

    @app.post(
        "/plugin/enable", response_model=ChatResponse, dependencies=[Depends(_require_api_key)]
    )
    def plugin_enable(req: PluginEnableRequest) -> ChatResponse:
        raw = command_handler.call(
            method="plugin_set_enabled",
            chat_id=req.chat_id,
            name=req.name,
            enabled=req.enabled,
            catch=False,
        )
        return _to_response(raw)

    @app.post(
        "/plugin/reload", response_model=ChatResponse, dependencies=[Depends(_require_api_key)]
    )
    def plugin_reload(req: PluginCommandRequest) -> ChatResponse:
        raw = command_handler.call(
            method="plugin_reload",
            chat_id=req.chat_id,
            name=req.name,
            catch=False,
        )
        return _to_response(raw)

    def _sandbox_validate_plugin(plugin_cfg: PluginConfig) -> None:
        if not plugin_cfg.module:
            return
        try:
            _validate_module_name(plugin_cfg.module)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        try:
            sandbox_res = command_handler.call(
                method="plugin_sandbox",
                module=plugin_cfg.module,
                plugin=plugin_cfg.model_dump(mode="json", exclude_none=True),
                requires_chat_id=False,
                catch=False,
            )
        except Exception as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        if not isinstance(sandbox_res, dict) or not sandbox_res.get("ok"):
            err = (
                sandbox_res.get("error", "sandbox validation failed")
                if isinstance(sandbox_res, dict)
                else "sandbox validation failed"
            )
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(err))

    @app.post(
        "/plugins",
        response_model=ChatResponse,
        dependencies=[Depends(_require_api_key)],
    )
    def plugin_add(req: PluginAddRequest) -> ChatResponse:
        try:
            plugin_cfg = PluginConfig(**req.plugin)
        except (ValidationError, ValueError, TypeError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
            ) from exc
        _sandbox_validate_plugin(plugin_cfg)
        if req.dry_run:
            return _to_response(ChatResult(reply=f"Dry run OK for {plugin_cfg.name}"))
        try:
            raw = command_handler.call(
                method="plugin_add",
                config=plugin_cfg,
                requires_chat_id=False,
                catch=False,
            )
            return _to_response(raw)
        except ValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
            ) from exc
        except ConfigPersistenceError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
            ) from exc
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    @app.post(
        "/plugin/sandbox",
        response_model=ChatResponse,
        dependencies=[Depends(_require_api_key)],
    )
    def plugin_sandbox(req: PluginSandboxRequest) -> ChatResponse:
        try:
            _validate_module_name(req.module)
            raw = command_handler.call(
                method="plugin_sandbox",
                module=req.module,
                plugin=req.plugin or {},
                requires_chat_id=False,
                catch=False,
            )
        except ValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
            ) from exc
        except Exception as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return _to_response(ChatResult(reply=json.dumps(raw, ensure_ascii=False)))

    @app.post(
        "/plugins/create",
        response_model=ChatResponse,
        dependencies=[Depends(_require_api_key)],
    )
    def plugin_create(req: PluginCreateRequest) -> ChatResponse:
        try:
            raw = command_handler.call(
                method="plugin_create",
                name=req.name,
                module=req.module,
                prompt_slot=req.prompt_slot,
                state_file=req.state_file,
                mcp_server=req.mcp_server,
                config=req.config,
                requires_chat_id=False,
                catch=False,
            )
            return _to_response(ChatResult(reply=json.dumps(raw, ensure_ascii=False)))
        except ValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
            ) from exc
        except ConfigPersistenceError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
            ) from exc
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    @app.delete(
        "/plugins/{name}",
        response_model=ChatResponse,
        dependencies=[Depends(_require_api_key)],
    )
    def plugin_remove(name: str) -> ChatResponse:
        try:
            raw = command_handler.call(
                method="plugin_remove",
                name=name,
                requires_chat_id=False,
                catch=False,
            )
            return _to_response(raw)
        except ConfigPersistenceError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
            ) from exc
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    @app.patch(
        "/plugins/{name}",
        response_model=ChatResponse,
        dependencies=[Depends(_require_api_key)],
    )
    def plugin_update(name: str, req: PluginUpdateRequest) -> ChatResponse:
        if req.name != name:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Name mismatch")
        try:
            # Validate the merged config before mutating runtime state.
            merged = dict(req.plugin)
            merged["name"] = name
            plugin_cfg = PluginConfig(**merged)
        except (ValidationError, ValueError, TypeError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
            ) from exc
        _sandbox_validate_plugin(plugin_cfg)
        if req.dry_run:
            return _to_response(ChatResult(reply=f"Dry run OK for {name}"))
        # Merge via the existing update_plugins_config path, then reload.
        patch = {"plugins": [{"name": name, **req.plugin}]}
        try:
            command_handler.call(
                method="update_config",
                patch=patch,
                requires_chat_id=False,
                catch=False,
            )
            command_handler.call(
                method="plugin_reload",
                name=name,
                chat_id="0",  # chat_id is ignored by reload for modules
                catch=False,
            )
        except (ValidationError, ValueError, TypeError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
            ) from exc
        except ConfigPersistenceError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
            ) from exc
        return _to_response(ChatResult(reply=f"Plugin {name} updated"))

    @app.post(
        "/plugins/{name}/toggle",
        response_model=ChatResponse,
        dependencies=[Depends(_require_api_key)],
    )
    def plugin_toggle(name: str, req: PluginToggleRequest) -> ChatResponse:
        try:
            raw = command_handler.call(
                method="plugin_toggle",
                name=name,
                enabled=req.enabled,
                chat_id=req.chat_id,
                catch=False,
            )
            return _to_response(raw)
        except ConfigPersistenceError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
            ) from exc
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    @app.post(
        "/config/rollback",
        response_model=ChatResponse,
        dependencies=[Depends(_require_api_key)],
    )
    def config_rollback(req: PluginRollbackRequest) -> ChatResponse:
        try:
            raw = command_handler.call(
                method="plugin_rollback",
                steps=req.steps,
                requires_chat_id=False,
                catch=False,
            )
            return _to_response(raw)
        except ConfigPersistenceError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
            ) from exc
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    @app.get(
        "/plugin-incidents",
        response_model=PluginIncidentListResponse,
        dependencies=[Depends(_require_api_key)],
    )
    def plugin_incidents() -> PluginIncidentListResponse:
        raw = command_handler.call(
            method="incidents",
            requires_chat_id=False,
            catch=False,
        )
        return PluginIncidentListResponse(incidents=raw if isinstance(raw, list) else [])

    @app.get(
        "/plugin-incidents/{plugin_name}",
        response_model=PluginIncidentListResponse,
        dependencies=[Depends(_require_api_key)],
    )
    def plugin_incidents_for(plugin_name: str) -> PluginIncidentListResponse:
        return PluginIncidentListResponse(incidents=runtime.incidents_for_plugin(plugin_name))

    @app.post(
        "/plugin-incidents",
        response_model=ChatResponse,
        dependencies=[Depends(_require_api_key)],
    )
    def plugin_incident_create(req: PluginIncidentCreateRequest) -> ChatResponse:
        runtime.record_incident(
            plugin=req.plugin,
            phase=req.phase,
            error=req.error,
            action=req.action,
            chat_id=req.chat_id,
        )
        return _to_response(ChatResult(reply="incident recorded"))
