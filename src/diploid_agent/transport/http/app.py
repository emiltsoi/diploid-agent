"""HTTP transport for the conversational harness.

Provides a generic `/chat` endpoint and a Telegram-compatible `/webhook`.
The generic endpoint lets any caller (Telegram bot, other clients, curl) send a
message and receive a reply.
"""

from __future__ import annotations

import argparse
import contextlib
import hmac
import logging
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request, status

from diploid_agent.config import Config
from diploid_agent.runtime.agent_runtime import AgentRuntime
from diploid_agent.transport.base import OutboundMessage, RuntimeAPI, Transport
from diploid_agent.transport.command_handler import CommandHandler
from diploid_agent.transport.http.routes import (
    register_broker,
    register_chat,
    register_config,
    register_cron,
    register_events,
    register_health,
    register_mesh,
    register_models,
    register_permissions,
    register_plans,
    register_plugins,
    register_runtime,
    register_sessions,
    register_skills,
    register_state,
    register_webhook,
)

logger = logging.getLogger(__name__)

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
_QUIET_ACCESS_PREFIXES = ("/outbox/", "/turn/", "/events/")
_QUIET_ACCESS_EXACT = frozenset({"/outbox", "/health"})


class _AccessLogNoiseFilter(logging.Filter):
    """Suppress routine 200 OK access logs for high-frequency polling endpoints."""

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if isinstance(args, tuple) and len(args) >= 5:
            method = str(args[1])
            path = str(args[2]).split("?", 1)[0]
            status_code = args[4]
            return not (
                method == "GET"
                and status_code == 200
                and (path in _QUIET_ACCESS_EXACT or path.startswith(_QUIET_ACCESS_PREFIXES))
            )
        msg = record.getMessage()
        if '"GET ' in msg and '" 200' in msg:
            for exact in _QUIET_ACCESS_EXACT:
                if f'"GET {exact} ' in msg or f'"GET {exact}?' in msg:
                    return False
            for prefix in _QUIET_ACCESS_PREFIXES:
                if f'"GET {prefix}' in msg:
                    return False
        return True


def _install_access_log_filter() -> None:
    access_logger = logging.getLogger("uvicorn.access")
    if not any(isinstance(f, _AccessLogNoiseFilter) for f in access_logger.filters):
        access_logger.addFilter(_AccessLogNoiseFilter())


def create_app(
    config: Config,
    runtime: RuntimeAPI | None = None,
    *,
    enable_docs: bool = False,
) -> FastAPI:
    runtime = runtime or AgentRuntime(config)
    command_handler = CommandHandler(runtime=runtime)

    api_key = (config.secrets.harness_api_key if config.secrets else None) or None
    listen_host = config.harness.listen_host if config.harness else "127.0.0.1"
    if api_key is None and listen_host not in _LOOPBACK_HOSTS:
        logger.warning(
            "HTTP transport configured for non-loopback host %s without HARNESS_API_KEY; "
            "endpoints are unauthenticated",
            listen_host,
        )

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            runtime.start()
            yield
        finally:
            runtime.shutdown()

    docs_kwargs = {} if enable_docs else {"docs_url": None, "redoc_url": None, "openapi_url": None}
    app = FastAPI(title="diploid-agent", lifespan=lifespan, **docs_kwargs)
    app.state.runtime = runtime
    # Backward-compatible alias used by existing tests.
    app.state.harness = runtime

    @app.middleware("http")
    async def _ui_security_headers(request: Request, call_next):
        response = await call_next(request)
        if request.url.path == "/ui":
            response.headers.setdefault("X-Content-Type-Options", "nosniff")
            response.headers.setdefault("X-Frame-Options", "DENY")
        return response

    def _require_api_key(
        x_api_key: str | None = Header(None, alias="X-API-Key"),
    ) -> None:
        """Require X-API-Key when HARNESS_API_KEY is configured.

        Applied to every endpoint except ``GET /health``, which stays open
        for uptime probes (it returns only status booleans). Mesh ingress
        POSTs are separately authenticated by the signed mesh envelope.
        """
        token = (config.secrets.harness_api_key if config.secrets else None) or None
        if token is None:
            return
        if x_api_key is None or not hmac.compare_digest(
            x_api_key.encode("utf-8"), token.encode("utf-8")
        ):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Invalid or missing X-API-Key",
            )

    register_broker(app, runtime, command_handler, config)
    register_health(app, runtime, command_handler, config, _require_api_key)
    register_cron(app, runtime, command_handler, config, _require_api_key)
    register_events(app, runtime, command_handler, _require_api_key)
    register_mesh(app, runtime, command_handler, config, _require_api_key)
    register_chat(app, runtime, command_handler, config, _require_api_key)
    register_sessions(app, runtime, command_handler, config, _require_api_key)
    register_models(app, runtime, command_handler, config, _require_api_key)
    register_permissions(app, runtime, command_handler, config, _require_api_key)
    register_skills(app, runtime, command_handler, config, _require_api_key)
    register_plugins(app, runtime, command_handler, config, _require_api_key)
    register_plans(app, runtime, command_handler, config, _require_api_key)
    register_runtime(app, runtime, command_handler, config, _require_api_key)
    register_state(app, runtime, command_handler, config, _require_api_key)
    register_config(app, runtime, command_handler, config, _require_api_key)
    register_webhook(app, runtime, command_handler, config, _require_api_key)

    return app


class HttpTransport(Transport):
    """HTTP transport exposing the harness as a FastAPI application."""

    def __init__(self, config: Config, runtime: RuntimeAPI | None = None) -> None:
        self._config = config
        self._runtime = runtime
        self._app: FastAPI | None = None
        self._server: uvicorn.Server | None = None

    def start(self, runtime: RuntimeAPI | None = None) -> None:
        if runtime is not None:
            self._runtime = runtime
        _install_access_log_filter()
        self._app = create_app(self._config, self._runtime)
        uvicorn.run(
            self._app,
            host=self._config.harness.listen_host,
            port=self._config.harness.listen_port,
        )

    def stop(self) -> None:
        """HTTP transport currently has no running background server to stop."""
        return

    def send(self, message: OutboundMessage) -> None:
        """HTTP transport does not send outbound messages; it returns None."""
        return


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).parent.parent / "config" / "harness.yaml",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
    )
    args = parser.parse_args()

    config = Config.load(args.config)
    if args.port is not None:
        config.harness.listen_port = args.port
    transport = HttpTransport(config)
    transport.start()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
