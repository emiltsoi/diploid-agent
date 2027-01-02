"""ACP engine implementation for the Devin CLI and other ACP-compatible binaries."""

from __future__ import annotations

import logging
import os
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from diploid_agent.acp_client import (
    AcpClient,
    AcpCompactionResult,
    AcpContextUsage,
    AcpError,
    AcpLifecycleLog,
    AcpMcpError,
    AcpModelError,
    AcpPromptResult,
    AcpSessionStaleError,
    AcpTransportError,
)
from diploid_agent.acp_client.substrate import (
    AgySubstrateProfile,
    SubstrateProfile,
    default_substrate_profile,
)
from diploid_agent.config import EngineConfig
from diploid_agent.context_window import ContextWindowResolution, resolve_context_window
from diploid_agent.engine.base import AgentEngine, TurnRequest, TurnResult
from diploid_agent.lanes import LANE_UNKNOWN, LaneClass

logger = logging.getLogger(__name__)


def _operator_home() -> Path:
    """Return the operating-system account home, ignoring child-process HOME overrides."""
    try:
        import pwd

        return Path(pwd.getpwuid(os.getuid()).pw_dir)
    except (ImportError, KeyError, OSError):
        return Path.home()


def _devin_reference_paths() -> set[Path]:
    """Resolve known Devin binary locations without trusting ambient HOME alone."""
    candidates = [EngineConfig.model_fields["bin"].default]
    candidates.append(str(_operator_home() / ".local" / "bin" / "devin"))
    resolved: set[Path] = set()
    for candidate in candidates:
        path = Path(candidate).expanduser()
        if path.exists():
            resolved.add(path.resolve())
    found = shutil.which("devin")
    if found:
        resolved.add(Path(found).resolve())
    return resolved


class AcpEngine(AgentEngine):
    """AgentEngine that drives an ACP-compatible binary over stdio.

    When `provider` is `"diploid"` (the default), the engine reads the
    Windsurf API key from the Devin credentials file and spawns `devin acp`.
    """

    def __init__(
        self,
        config: EngineConfig,
        *,
        api_key: str | None = None,
        metrics: Any | None = None,
        service_name: str | None = None,
        on_service_restart: Callable[[str, str], None] | None = None,
        lifecycle_log: AcpLifecycleLog | None = None,
        substrate: SubstrateProfile | None = None,
        on_session_model: Callable[[str, str, list[str]], None] | None = None,
        operator_permission_bridge: Any | None = None,
        harness_api_key: str | None = None,
    ) -> None:
        self.config = config
        self.metrics = metrics
        self.substrate = substrate or (
            AgySubstrateProfile(
                seat_root=config.substrate.seat_root,
                state_layout=config.substrate.state_layout,
                containment=config.substrate.containment,
                writable_roots=config.substrate.writable_roots,
                auth_method=config.substrate.auth_method,
                mcp_policy=config.substrate.mcp_policy,
                read_file_allowlist=config.substrate.read_file_allowlist,
                write_file_allowlist=config.substrate.write_file_allowlist,
                harness_api_key=harness_api_key,
                agy_terminal_sandbox=config.substrate.agy_terminal_sandbox,
                agy_settings=config.substrate.agy_settings,
            )
            if config.substrate.kind == "agy"
            else default_substrate_profile()
        )
        self._context_window_cache: dict[str, int | None] | None = None

        if api_key is None:
            api_key = self.substrate.load_engine_api_key()

        if config.start_args is None:
            start_args = self.substrate.default_start_args(config.model)
        else:
            start_args = config.start_args

        if config.provider == "agy":
            raise ValueError("provider=agy is not a substrate selector; use substrate.kind='agy'")

        self.substrate.validate_start_args(start_args or [])

        if self.substrate.name == "agy":
            configured_bin = Path(config.bin).expanduser().resolve()
            if Path(config.bin).name == "devin" or configured_bin in _devin_reference_paths():
                raise ValueError("agy substrate requires a binary distinct from the Devin default")
            if config.model == EngineConfig.model_fields["model"].default:
                raise ValueError("agy substrate requires an explicit agy model")

        self._client = AcpClient(
            model=config.model,
            thought_level=getattr(config, "thought_level", None),
            permission_mode=config.permission_mode,
            timeout=config.timeout,
            startup_timeout=config.acp_startup_timeout,
            control_timeout=config.acp_control_timeout,
            watchdog_interval=config.acp_watchdog_interval,
            watchdog_timeout=config.acp_watchdog_timeout,
            silence_warn_after=config.acp_silence_warn_after,
            max_restarts=config.acp_max_restarts,
            max_mcp_restarts=config.acp_max_mcp_restarts,
            max_user_restarts=config.acp_max_user_restarts,
            restart_backoff_window=config.acp_restart_backoff_window,
            acp_resume_max_retries=config.acp_resume_max_retries,
            acp_resume_retry_base_seconds=config.acp_resume_retry_base_seconds,
            acp_resume_retry_max_seconds=config.acp_resume_retry_max_seconds,
            acp_ephemeral_data_home=getattr(config, "acp_ephemeral_data_home", False),
            agent_bin=config.bin,
            start_args=start_args,
            api_key=api_key,
            substrate=self.substrate,
            metrics=metrics,
            service_name=service_name,
            on_service_restart=on_service_restart,
            lifecycle_log=lifecycle_log,
            on_session_model=on_session_model,
            operator_permission_bridge=operator_permission_bridge,
        )

    def _to_result(self, result: AcpPromptResult) -> TurnResult:
        return TurnResult(
            reply=result.reply,
            session_id=result.session_id,
            model=result.model,
            applied_effort=result.applied_effort,
            stop_reason=result.stop_reason,
            usage=result.usage,
            cancelled=result.cancelled,
            partial=result.partial,
            timed_out=result.timed_out,
            updates=result.updates,
        )

    def create_session(
        self,
        prompt: str,
        *,
        cwd: Path | None = None,
        model: str | None = None,
        mcp_servers: list[dict[str, Any]] | None = None,
        soft_timeout: float | None = None,
        timeout: float | None = None,
        chat_id: str | None = None,
        lane_class: LaneClass = LANE_UNKNOWN,
        background: bool = False,
        on_chunk: Callable[[str], None] | None = None,
        on_update: Callable[[dict[str, Any]], None] | None = None,
    ) -> AcpPromptResult:
        """Create a new ACP session. Exposed for test compatibility."""
        if cwd is not None:
            cwd = Path(cwd)
        return self._client.create_session(
            prompt,
            cwd=cwd,
            model=model,
            mcp_servers=mcp_servers,
            soft_timeout=soft_timeout,
            timeout=timeout,
            chat_id=chat_id,
            lane_class=lane_class,
            background=background,
            on_chunk=on_chunk,
            on_update=on_update,
        )

    def send_message(
        self,
        session_id: str,
        prompt: str,
        *,
        cwd: Path | None = None,
        model: str | None = None,
        soft_timeout: float | None = None,
        timeout: float | None = None,
        chat_id: str | None = None,
        lane_class: LaneClass = LANE_UNKNOWN,
        background: bool = False,
        on_chunk: Callable[[str], None] | None = None,
        on_update: Callable[[dict[str, Any]], None] | None = None,
    ) -> AcpPromptResult:
        """Send a follow-up prompt. Exposed for test compatibility."""
        if cwd is not None:
            cwd = Path(cwd)
        return self._client.send_message(
            session_id,
            prompt,
            cwd=cwd,
            model=model,
            soft_timeout=soft_timeout,
            timeout=timeout,
            chat_id=chat_id,
            lane_class=lane_class,
            background=background,
            on_chunk=on_chunk,
            on_update=on_update,
        )

    def _coerce_result(self, result: AcpPromptResult | TurnResult) -> TurnResult:
        if isinstance(result, TurnResult):
            return result
        return self._to_result(result)

    def prompt(
        self,
        request: TurnRequest,
        *,
        session_id: str | None = None,
        on_chunk: Callable[[str], None] | None = None,
        on_update: Callable[[dict[str, Any]], None] | None = None,
    ) -> TurnResult:
        if session_id is None:
            result = self.create_session(
                request.prompt,
                cwd=request.cwd,
                model=request.model,
                mcp_servers=request.mcp_servers,
                soft_timeout=request.soft_timeout,
                timeout=request.timeout,
                chat_id=request.chat_id,
                lane_class=request.lane_class,
                background=request.background,
                on_chunk=on_chunk,
                on_update=on_update,
            )
        else:
            result = self.send_message(
                session_id,
                request.prompt,
                cwd=request.cwd,
                model=request.model,
                soft_timeout=request.soft_timeout,
                timeout=request.timeout,
                chat_id=request.chat_id,
                lane_class=request.lane_class,
                background=request.background,
                on_chunk=on_chunk,
                on_update=on_update,
            )
        return self._coerce_result(result)

    def cancel(self, session_id: str) -> None:
        self._client.cancel(session_id)

    def list_models(self) -> list[str]:
        return self._client.list_models()

    def health(self) -> bool:
        return self._client.health()

    def transport_started(self) -> bool:
        """Return True once the ACP transport has initialized a session."""
        return self._client.transport_started()

    def update_mcp_policy(self, policy: Any) -> None:
        """Synchronously update substrate MCP containment policy when supported."""
        update = getattr(self.substrate, "update_mcp_policy", None)
        if update is None:
            raise RuntimeError("MCP containment policy updates are not supported by this substrate")
        update(policy)

    def session_alive(self, session_id: str) -> bool:
        return self._client.session_alive(session_id)

    def drain_session_replay(self, session_id: str) -> list[dict[str, Any]]:
        """Buffered ``session/update`` replays for a session; see client."""
        return self._client.drain_session_replay(session_id)

    def latest_context_usage(self, session_id: str) -> AcpContextUsage | None:
        """Latest privacy-safe server-reported context usage for ``session_id``."""
        return self._client.latest_context_usage(session_id)

    def resume_session(
        self,
        session_id: str,
        *,
        cwd: Path | None = None,
        model: str | None = None,
        mcp_servers: list[dict[str, Any]] | None = None,
        timeout: float | None = None,
    ) -> str:
        if cwd is not None:
            cwd = Path(cwd)
        return self._client.resume_session(
            session_id,
            cwd=cwd,
            model=model,
            mcp_servers=mcp_servers,
            timeout=timeout if timeout is not None else self.config.acp_resume_timeout,
        )

    def set_session_model(self, session_id: str, model: str) -> str:
        return self._client.set_session_model(session_id, model)

    def compact_session(
        self,
        session_id: str,
        *,
        timeout: float | None = None,
        wait_timeout: float = 30.0,
    ) -> AcpCompactionResult:
        """Request compaction on a live ACP session and classify observed evidence."""
        return self._client.compact_session(
            session_id,
            timeout=timeout,
            wait_timeout=wait_timeout,
        )

    def set_session_config_option(
        self,
        session_id: str,
        config_id: str,
        value: str,
        *,
        fallback_to_requested: bool = True,
    ) -> str | None:
        return self._client.set_session_config_option(
            session_id, config_id, value, fallback_to_requested=fallback_to_requested
        )

    def active_session_id(self) -> str | None:
        """Return the ACP session id currently in flight, if any."""
        return self._client.active_session_id()

    @property
    def transport_pid(self) -> int | None:
        """Return the OS pid of the ACP child process, or None if not running."""
        return self._client.transport_pid

    def restart(self, reason: str | None = None, chat_id: str | None = None) -> None:
        self.restart_transport(reason=reason, chat_id=chat_id)

    def restart_transport(self, reason: str | None = None, chat_id: str | None = None) -> None:
        """Restart the ACP transport."""
        self._client.restart_transport(reason=reason, chat_id=chat_id)

    def close(self) -> None:
        self._client.close()

    def is_stale_session_error(self, exc: BaseException) -> bool:
        if isinstance(exc, AcpSessionStaleError):
            return True
        if not isinstance(exc, RuntimeError):
            return False
        return bool(self._client._is_stale_session_error(exc))  # type: ignore[attr-defined]

    def is_transport_error(self, exc: BaseException) -> bool:
        return isinstance(exc, (TimeoutError, AcpTransportError))

    def is_fatal_acp_error(self, exc: BaseException) -> bool:
        return isinstance(exc, (AcpModelError, AcpMcpError))

    def is_acp_error(self, exc: BaseException) -> bool:
        return isinstance(exc, AcpError)

    def context_window_resolution(
        self,
        model: str,
        *,
        session_id: str | None = None,
        persisted_usage: Any = None,
    ) -> ContextWindowResolution:
        """Resolve the applicable context window with source/freshness evidence.

        The explicit ``engine.context_window`` override always wins. Without
        it, fresh exact-session ``usage_update`` evidence beats the substrate
        catalog; stale or pre-generation evidence remains visible but never
        drives the live decision.
        """
        live_usage = self.latest_context_usage(session_id) if session_id else None
        return resolve_context_window(
            model=model,
            session_id=session_id,
            explicit_override=self.config.context_window,
            catalog_lookup=self._catalog_model_context_window,
            live_usage=live_usage,
            persisted_usage=persisted_usage,
        )

    def model_context_window(self, model: str, session_id: str | None = None) -> int | None:
        """Return the context-window size for ``model`` in tokens, if known.

        This preserves the historical narrow accessor while routing it
        through the same precedence rules as pressure, reporting, and manual
        fold. ``session_id`` is optional for backwards compatibility; server
        truth participates only when an exact session is supplied.
        """
        return self.context_window_resolution(model, session_id=session_id).tokens

    def _catalog_model_context_window(self, model: str) -> int | None:
        """Return only the substrate catalog's window for ``model``."""
        if self._context_window_cache is None:
            self._context_window_cache = self._load_model_context_windows()
        canonical = model.replace(".", "-")
        return self._context_window_cache.get(canonical)

    def _load_model_context_windows(self) -> dict[str, int | None]:
        """Load the substrate model-id to context-window map."""
        return self.substrate.load_model_context_windows(self.config.bin)


# Backward-compatible alias.
