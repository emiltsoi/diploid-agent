"""Session-level ACP JSON-RPC operations.

``AcpSessionOps`` owns the async calls that sit above the raw transport:
``session/new``, ``session/resume``/``session/load``, ``session/prompt``,
``session/cancel``, and the per-session mode/model re-apply.  Shared state
(``_active_prompts``, ``_pending``, ``_mcp_servers``, ``_session_models``)
lives on the client's ``AcpClientState`` (``self._state``); sibling
components and metrics/lifecycle log are still reached through
``self._client``, matching the ``AcpTransport`` / ``PromptWatchdog``
pattern.

Cross-calls deliberately go through the ``AcpClient._*`` delegates (e.g.
``self._client._call``, ``self._client._prompt``) rather than calling sibling
methods directly, so the historical client-level seams -- including methods
monkeypatched by tests -- keep intercepting.
"""

from __future__ import annotations

import asyncio
import logging
import os
import random
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from diploid_agent.acp_client.errors import (
    AcpError,
    AcpModelError,
    AcpSessionStaleError,
    AcpTransportError,
    _acp_error_from_response,
)
from diploid_agent.acp_client.types import (
    AcpCompactionResult,
    AcpPromptResult,
    _CompactionWaiter,
    _Prompt,
)
from diploid_agent.lanes import LANE_UNKNOWN, LaneClass

logger = logging.getLogger(__name__)


def _effective_session_cwd(client: Any, cwd: Path | None) -> str:
    if cwd is not None:
        return str(cwd)
    default_cwd = getattr(client.substrate, "default_session_cwd", lambda: None)()
    return str(default_cwd or os.getcwd())


def _extract_config_current(session_result: dict[str, Any], config_id: str) -> str | None:
    """Return a config option's server-reported currentValue, or None.

    ``session/new``/``session/resume``/``session/load`` results carry a
    ``currentValue`` per option — the server-side truth after any clamping.
    Absent options mean unknown, not default.
    """
    for opt in session_result.get("configOptions", []):
        if opt.get("id") == config_id:
            value = opt.get("currentValue")
            return str(value) if value else None
    return None


class AcpSessionOps:
    """Session-level ACP calls bound to an ``AcpClient`` instance."""

    def __init__(
        self,
        client: Any,
        *,
        on_session_model: Callable[[str, str, list[str]], None] | None = None,
    ) -> None:
        self._client = client
        self._on_session_model = on_session_model
        # Shared mutable state; a test fake without ``_state`` is used as the
        # state namespace directly (its ``_x`` attrs stand in for the fields).
        self._state = getattr(client, "_state", None) or client
        # Models rejected by session/set_config_option per (transport_gen, session_id).
        # Prevents follow-up turns from retrying a doomed set and invalidating fresh
        # server-reported context usage.
        self._rejected_models: dict[tuple[int, str], set[str]] = {}
        # Sessions for which we already warned that follow-up model/thought
        # re-apply was skipped due to missing server-advertised configOptions.
        self._unadvertised_model_warned: set[tuple[int, str]] = set()

    @contextmanager
    def _report_outcome(
        self,
        event: str,
        *,
        method: str | Callable[[], str],
        log_fields: dict[str, Any],
        detail: dict[str, Any],
    ) -> Iterator[dict[str, Any]]:
        """Wrap a session RPC with acp_resume metrics + lifecycle logging.

        Emits ``<event>.success``/``<event>.failure`` and the
        ``acp_resume_total`` / ``acp_resume_latency_ms`` metrics, then
        re-raises on failure. ``detail`` is mutated in place by the caller
        during the block. The yielded ctx lets the caller add
        ``failure_detail`` keys (logged only on failure, e.g. which phase
        stalled) and extra ``log_fields`` (e.g. a session_id learned mid-call).
        ``method`` may be a callable so a mid-flight method switch
        (resume -> load) reports the method actually used.
        """
        ctx: dict[str, Any] = {"log_fields": dict(log_fields), "failure_detail": {}}
        start = time.perf_counter()
        try:
            yield ctx
        except (AcpError, TimeoutError) as exc:
            duration_ms = round((time.perf_counter() - start) * 1000, 2)
            used_method = method() if callable(method) else method
            if self._client.metrics is not None:
                self._client.metrics.inc("acp_resume_total", result="failure", method=used_method)
                self._client.metrics.set("acp_resume_latency_ms", duration_ms, result="failure")
            if self._client._lifecycle_log is not None:
                self._client._lifecycle_log.write(
                    f"{event}.failure",
                    **ctx["log_fields"],
                    detail={
                        **detail,
                        "error": str(exc),
                        **ctx["failure_detail"],
                        "duration_ms": duration_ms,
                    },
                )
            raise
        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        used_method = method() if callable(method) else method
        if self._client.metrics is not None:
            self._client.metrics.inc("acp_resume_total", result="success", method=used_method)
            self._client.metrics.set("acp_resume_latency_ms", duration_ms, result="success")
        if self._client._lifecycle_log is not None:
            self._client._lifecycle_log.write(
                f"{event}.success",
                **ctx["log_fields"],
                detail={**detail, "duration_ms": duration_ms},
            )

    async def _send_cancel_notification(self, session_id: str) -> None:
        """Send a fire-and-forget `session/cancel` notification."""
        await self._client._transport._send(
            {
                "jsonrpc": "2.0",
                "method": "session/cancel",
                "params": {"sessionId": session_id},
            },
            timeout=self._client._control_timeout,
        )

    async def _session_alive(self, session_id: str) -> bool:
        """Try a cheap config update to see if the session still exists."""
        try:
            await self._client._call(
                "session/set_config_option",
                {
                    "sessionId": session_id,
                    "configId": "mode",
                    "value": self._client.acp_mode,
                },
                timeout=10.0,
            )
            return True
        except (AcpError, RuntimeError) as exc:
            if self._client._is_stale_session_error(exc):
                return False
            raise

    def _resume_jitter(self, attempt: int) -> float:
        """Return an exponential-backoff delay with a small amount of jitter."""
        base = self._client.acp_resume_retry_base_seconds
        cap = self._client.acp_resume_retry_max_seconds
        delay = min(base * (2**attempt), cap) + random.uniform(0, 0.1)
        return min(delay, cap)

    async def _call_with_resume_retry(
        self,
        method: str,
        params: dict[str, Any],
        call_timeout: float,
        budget: Callable[[], float] | None = None,
    ) -> Any:
        """Call an ACP resume method, retrying transient errors with jitter.

        Does not retry a JSON-RPC "method not found" error; that is the
        caller's signal to try a different method.  ``budget`` is an optional
        callable returning the remaining seconds of the overall resume
        budget; each attempt is capped by it.
        """
        last_exc: Exception | None = None
        max_attempts = self._client.acp_resume_max_retries + 1
        for attempt in range(max_attempts):
            attempt_timeout = min(call_timeout, budget()) if budget is not None else call_timeout
            try:
                return await self._client._call(method, params, timeout=attempt_timeout)
            except AcpError as exc:
                if self._client._is_method_not_found(exc):
                    raise
                last_exc = exc
            except TimeoutError as exc:
                last_exc = exc
            if attempt < max_attempts - 1:
                delay = self._client._resume_jitter(attempt)
                if budget is not None:
                    delay = min(delay, budget())
                if delay > 0:
                    await asyncio.sleep(delay)
        if last_exc is None:
            raise RuntimeError(f"resume call made zero attempts for {method}")
        raise last_exc

    def _invalidate_context_usage_for_config_mutation(
        self, session_id: str, config_id: str
    ) -> None:
        """Invalidate server usage truth before a model/thought mutation is sent."""
        if config_id not in {"model", "thought_level"}:
            return
        self._client._invalidate_context_usage(session_id, f"{config_id}_mutation")

    def _rewrite_mcp_configs(self) -> None:
        """Re-write ``mcp_config.json`` before a session-establishing call.

        devin resolves the session's server set from that file, not from the
        payload (3000.6.7+ rejects inline ``mcpServers``). If the file vanished
        since spawn — e.g. the macOS $TMPDIR sweeper deleting aged entries
        while the child still ran (2026-11-07) — the next session op would
        resolve an empty server map. Rewriting here makes the loss self-heal
        without a transport restart; a ``None`` list is a no-op.
        """
        self._client.substrate.mcp_delivery.rewrite_before_session(
            self._client._sandbox,
            self._state._mcp_servers,
        )

    async def _resume_session(
        self,
        session_id: str,
        *,
        cwd: Path | None = None,
        model: str | None = None,
        mcp_servers: list[dict[str, Any]] | None = None,
        timeout: float | None = None,
    ) -> str:
        """Resume a persisted ACP session.

        ``session/resume`` is the ACP-unstable method intended for continuing a
        user-visible session; ``session/load`` is the stable equivalent used by
        the Devin CLI.  We try ``session/resume`` first and fall back to
        ``session/load`` so the harness works with both current and future ACP
        servers.

        The active MCP server list is prepared and translated by the substrate
        profile. Devin writes it to ``mcp_config.json`` and sends an empty wire
        payload because ``devin acp`` rejects inline definitions; future
        substrates may instead return inline payloads from their delivery
        strategy.
        """
        use_cwd = _effective_session_cwd(self._client, cwd)
        use_model = self._client.substrate.normalize_model(model or self._client.model)
        # Keep the client-side MCP list in sync so future transport restarts
        # write the correct mcp_config.json.
        if mcp_servers is not None:
            self._state._mcp_servers = self._client.substrate.mcp_delivery.normalize(
                self._client._sandbox, mcp_servers
            )
        self._rewrite_mcp_configs()
        mcp_payload = self._client.substrate.mcp_delivery.resume_payload(self._state._mcp_servers)
        resume_params: dict[str, Any] = {
            "sessionId": session_id,
            "cwd": use_cwd,
            "mcpServers": mcp_payload,
        }
        load_params: dict[str, Any] = {
            "sessionId": session_id,
            "cwd": use_cwd,
            "mcpServers": mcp_payload,
        }

        if self._client._lifecycle_log is not None:
            self._client._lifecycle_log.write(
                "session.resume.attempt",
                session_id=session_id,
                model=use_model,
                detail={"cwd": str(use_cwd)},
            )

        resume_method = "resume"
        deadline = time.monotonic() + timeout if timeout is not None and timeout > 0 else None

        def _remaining() -> float:
            if deadline is None:
                return self._client._control.call_timeout()
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError(f"ACP resume budget of {timeout}s exhausted for {session_id}")
            return left

        # Per-phase timing: when a resume eats its budget, the lifecycle log
        # should say which phase consumed it (resume/load call vs the mode and
        # model re-apply) rather than a single opaque duration.
        detail: dict[str, Any] = {"cwd": str(use_cwd), "resume_ms": None, "config_ms": None}
        with self._report_outcome(
            "session.resume",
            method=lambda: resume_method,
            log_fields={"session_id": session_id, "model": use_model},
            detail=detail,
        ) as ctx:
            call_timeout = self._client._control.call_timeout()
            ctx["failure_detail"]["phase"] = "resume"
            try:
                phase_start = time.perf_counter()
                resume_result = await self._client._call_with_resume_retry(
                    "session/resume",
                    resume_params,
                    call_timeout,
                    budget=_remaining,
                )
                detail["resume_ms"] = round((time.perf_counter() - phase_start) * 1000, 2)
            except AcpError as exc:
                if self._client._is_method_not_found(exc):
                    logger.debug(
                        "session/resume not supported; trying session/load for %s", session_id
                    )
                    resume_method = "load"
                    ctx["failure_detail"]["phase"] = "load"
                    phase_start = time.perf_counter()
                    resume_result = await self._client._call_with_resume_retry(
                        "session/load",
                        load_params,
                        call_timeout,
                        budget=_remaining,
                    )
                    detail["resume_ms"] = round((time.perf_counter() - phase_start) * 1000, 2)
                else:
                    raise
            if isinstance(resume_result, dict):
                options = self._extract_model_options(resume_result)
                if options:
                    self._state._model_options = options
            self._warn_if_model_unavailable(use_model)
            ctx["failure_detail"]["phase"] = "config"
            phase_start = time.perf_counter()
            await self._client._apply_session_config(
                session_id,
                use_model,
                timeout=min(call_timeout, _remaining()),
                session_result=resume_result if isinstance(resume_result, dict) else None,
            )
            detail["config_ms"] = round((time.perf_counter() - phase_start) * 1000, 2)
            detail["method"] = resume_method
        return session_id

    async def _session_load(
        self,
        session_id: str,
        *,
        cwd: Path | None = None,
        model: str | None = None,
        mcp_servers: list[dict[str, Any]] | None = None,
    ) -> str:
        """Load a persisted ACP session with ``session/load``.

        Exposed separately so callers can force the stable load path.
        """
        use_cwd = _effective_session_cwd(self._client, cwd)
        use_model = self._client.substrate.normalize_model(model or self._client.model)
        # Keep the client-side MCP list in sync so future transport restarts
        # write the correct mcp_config.json.
        if mcp_servers is not None:
            self._state._mcp_servers = self._client.substrate.mcp_delivery.normalize(
                self._client._sandbox, mcp_servers
            )
        self._rewrite_mcp_configs()
        if self._client._lifecycle_log is not None:
            self._client._lifecycle_log.write(
                "session.load.attempt",
                session_id=session_id,
                model=use_model,
                detail={"cwd": str(use_cwd)},
            )
        call_timeout = self._client._control.call_timeout()
        detail: dict[str, Any] = {"cwd": str(use_cwd)}
        with self._report_outcome(
            "session.load",
            method="load",
            log_fields={"session_id": session_id, "model": use_model},
            detail=detail,
        ):
            load_result = await self._client._call(
                "session/load",
                {
                    "sessionId": session_id,
                    "cwd": use_cwd,
                    "mcpServers": self._client.substrate.mcp_delivery.resume_payload(
                        self._state._mcp_servers
                    ),
                },
                timeout=call_timeout,
            )
            await self._client._apply_session_config(
                session_id,
                use_model,
                timeout=call_timeout,
                session_result=load_result if isinstance(load_result, dict) else None,
            )
        return session_id

    async def _apply_session_config(
        self,
        session_id: str,
        use_model: str,
        *,
        timeout: float | None = None,
        session_result: dict[str, Any] | None = None,
    ) -> tuple[str, str | None]:
        """Set mode and model on a freshly created or resumed session.

        Returns a tuple of the model the session is actually running and the
        server-reported applied thought_level when known (``None`` when never
        pinned nor observed). The model is
        the model-set readback (or ``use_model`` if absent); on rejection it is the
        session's ``configOptions`` ``currentValue`` when known — a rejected
        ``set_config_option`` leaves the session on whatever it already had,
        which on ``devin acp`` 3000.11.x is the server-side fallback, *not*
        the launch flag (a ``--model swe-2-max`` child reports sessions on
        ``swe-2-high``). Stamping the effective model keeps
        ``_session_models`` — and the session records built from it —
        truthful instead of claiming a model that was never applied.
        """
        call_timeout = timeout or self._client._control.call_timeout()
        advertised_models = self._extract_model_options(session_result or {})
        advertised_thoughts = self._extract_thought_options(session_result or {})
        if advertised_models:
            self._state._model_options = advertised_models
        if advertised_thoughts:
            self._state._thought_options = advertised_thoughts
        use_model, derived_thought = self._client.substrate.decompose_model_thought(
            use_model, advertised_models, advertised_thoughts
        )
        if self._client.thought_level is not None:
            self._client.substrate.validate_thought_level(
                self._client.thought_level, advertised_thoughts
            )
        thought_level = self._client.thought_level or derived_thought
        await self._client._call(
            "session/set_config_option",
            {"sessionId": session_id, "configId": "mode", "value": self._client.acp_mode},
            timeout=call_timeout,
        )
        try:
            effective = (
                await self._set_session_config_option(
                    session_id, "model", use_model, timeout=call_timeout
                )
                or use_model
            )
        except AcpModelError:
            if self._client.substrate.requires_observed_thought_readback():
                raise
            # The child's advertised picker list is a curated subset of the
            # account catalog — a model the launch flag accepts can be missing
            # from configOptions (e.g. swe-2-max on 3000.11.x). A rejection
            # must not brick session start.
            gen = getattr(self._state, "generation", 0)
            self._rejected_models.setdefault((gen, session_id), set()).add(use_model)
            effective = self._extract_model_current(session_result or {}) or use_model
            logger.warning(
                "Model %r rejected by session/set_config_option; session %s "
                "keeps its current model %r",
                use_model,
                session_id,
                effective,
            )
            if self._client._lifecycle_log is not None:
                self._client._lifecycle_log.write(
                    "session.model.set_rejected",
                    session_id=session_id,
                    model=use_model,
                    detail={"effective_model": effective},
                )
        applied_effort: str | None = None
        if thought_level is not None:
            # Effort is a separate config axis from the model name
            # (devin acp exposes thought_level + speed alongside model). A
            # rejected pin must not brick session start, same as model.
            # The readback captures the server-side truth after clamping —
            # a requested `max` the server clamps to `high` must record
            # `high`, or the durable record rebuilds the silent-clamp hole
            # one axis over.
            try:
                applied_effort = await self._set_session_config_option(
                    session_id,
                    "thought_level",
                    thought_level,
                    timeout=call_timeout,
                    fallback_to_requested=False,
                )
                if (
                    applied_effort != thought_level
                    and self._client.substrate.requires_observed_thought_readback()
                ):
                    raise ValueError("agy thought_level application was not server-observed")
            except AcpModelError:
                if self._client.substrate.requires_observed_thought_readback():
                    raise
                logger.warning(
                    "thought_level %r rejected by session/set_config_option; "
                    "session %s keeps its default",
                    thought_level,
                    session_id,
                )
        if applied_effort is None:
            # No pin configured (or the pin was rejected): the session runs
            # whatever the server already had. Read the truth opportunistically
            # from configOptions when the response carries it — but never
            # invent it; unknown stays unknown.
            applied_effort = _extract_config_current(session_result or {}, "thought_level")
        if applied_effort is not None:
            self._state._session_efforts[session_id] = applied_effort
        self._state._session_models[session_id] = effective
        # A dedicated task engine can veto a fallback before any prompt is sent.
        if self._on_session_model is not None:
            self._on_session_model(use_model, effective, advertised_models)
        return effective, applied_effort

    async def _set_session_model(
        self,
        session_id: str,
        model: str,
        *,
        timeout: float | None = None,
    ) -> str:
        """Switch the model on a live session via `session/set_config_option`.

        Returns the normalized model id actually applied. A no-op (without a
        `session/set_config_option` call) when the session already runs the
        requested model, because repeated no-op model changes re-render the
        session's system prefix and can destabilize the ACP subprocess.
        """
        use_model = self._client.substrate.normalize_model(model)
        use_model, derived_thought = self._client.substrate.decompose_model_thought(
            use_model,
            self._state._model_options,
            self._state._thought_options,
        )
        call_timeout = timeout or self._client._control.call_timeout()
        if self._state._session_models.get(session_id) == use_model:
            if (
                derived_thought is None
                or self._state._session_efforts.get(session_id) == derived_thought
            ):
                return use_model
            applied = await self._set_session_config_option(
                session_id,
                "thought_level",
                derived_thought,
                timeout=call_timeout,
                fallback_to_requested=False,
            )
            if (
                applied != derived_thought
                and self._client.substrate.requires_observed_thought_readback()
            ):
                raise ValueError("agy thought_level application was not server-observed")
            if applied is not None:
                self._state._session_efforts[session_id] = applied
            return use_model
        self._invalidate_context_usage_for_config_mutation(session_id, "model")
        await self._client._call(
            "session/set_config_option",
            {"sessionId": session_id, "configId": "model", "value": use_model},
            timeout=call_timeout,
        )
        if derived_thought is not None:
            applied = await self._set_session_config_option(
                session_id,
                "thought_level",
                derived_thought,
                timeout=call_timeout,
                fallback_to_requested=False,
            )
            if (
                applied != derived_thought
                and self._client.substrate.requires_observed_thought_readback()
            ):
                raise ValueError("agy thought_level application was not server-observed")
            if applied is not None:
                self._state._session_efforts[session_id] = applied
        self._state._session_models[session_id] = use_model
        gen = getattr(self._state, "generation", 0)
        rejected = self._rejected_models.get((gen, session_id))
        if rejected is not None:
            rejected.discard(use_model)
        return use_model

    async def _set_session_config_option(
        self,
        session_id: str,
        config_id: str,
        value: str,
        *,
        timeout: float | None = None,
        fallback_to_requested: bool = True,
    ) -> str | None:
        """Set an arbitrary config option on a live session.

        Returns the option's ``currentValue`` from the response's updated
        ``configOptions`` when present (the server-side truth after clamping).
        When the response carries no observable value the fallback depends on
        the caller's use: ``fallback_to_requested=True`` (the default) returns
        the requested value as best-known — fine for user-facing text. Record
        stamping must pass ``False`` instead: an unobserved application is
        unknown, and unknown must never persist as if it were truth.
        """
        self._invalidate_context_usage_for_config_mutation(session_id, config_id)
        result = await self._client._call(
            "session/set_config_option",
            {"sessionId": session_id, "configId": config_id, "value": value},
            timeout=timeout or self._client._control.call_timeout(),
        )
        if isinstance(result, dict):
            for opt in result.get("configOptions") or []:
                if opt.get("id") == config_id and opt.get("currentValue") is not None:
                    observed = str(opt["currentValue"])
                    if config_id == "thought_level":
                        # The cache must track every observed truth, not only
                        # creation-time pins — an in-place effort switch that
                        # bypassed it would otherwise let a later follow-up
                        # re-stamp the stale value over the newer one.
                        self._state._session_efforts[session_id] = observed
                    return observed
        return value if fallback_to_requested else None

    async def _create_session(
        self,
        prompt_text: str,
        cwd: Path | None = None,
        model: str | None = None,
        mcp_servers: list[dict[str, Any]] | None = None,
        soft_timeout: float | None = None,
        timeout: float | None = None,
        chat_id: str | None = None,
        lane_class: LaneClass = LANE_UNKNOWN,
        on_chunk: Callable[[str], None] | None = None,
        on_update: Callable[[dict[str, Any]], None] | None = None,
    ) -> AcpPromptResult:
        use_model = self._client.substrate.normalize_model(model or self._client.model)
        use_cwd = _effective_session_cwd(self._client, cwd)
        if cwd is not None:
            cwd.mkdir(parents=True, exist_ok=True)

        # `devin acp` 3000.6.7+ loads MCP servers from the isolated
        # `mcp_config.json` written by `AcpSandbox.prepare`.  `session/new`
        # no longer accepts inline server definitions in its `mcpServers`
        # parameter; passing them produces "data did not match any variant of
        # untagged enum McpServer".  Pass an empty list and rely on the config
        # file so the active server list is still honored.
        # Cap session/new so a hung subprocess restart (e.g. slow MCP server init)
        # does not hold the harness lock for multiple minutes. The watchdog
        # stall threshold is also bounded by _watchdog_timeout, so align the
        # call timeout with that ceiling (at least 60s to allow normal init).
        self._rewrite_mcp_configs()
        if self._client._lifecycle_log is not None:
            self._client._lifecycle_log.write(
                "session.new.attempt",
                chat_id=chat_id,
                model=use_model,
                detail={"cwd": str(use_cwd)},
            )

        session_new_timeout = self._client._control.call_timeout()
        detail: dict[str, Any] = {"cwd": str(use_cwd)}
        with self._report_outcome(
            "session.new",
            method="new",
            log_fields={"chat_id": chat_id, "model": use_model},
            detail=detail,
        ) as ctx:
            session = await self._client._call(
                "session/new",
                {
                    "cwd": use_cwd,
                    "mcpServers": self._client.substrate.mcp_delivery.new_payload(
                        mcp_servers or []
                    ),
                },
                timeout=session_new_timeout,
            )
            session_id = session["sessionId"]
            ctx["log_fields"]["session_id"] = session_id

        if not self._state._model_options:
            extracted_models = self._extract_model_options(session)
            if extracted_models:
                self._state._model_options = extracted_models
        # Honor the requested mode and model for this session.
        effective, applied_effort = await self._client._apply_session_config(
            session_id, use_model, timeout=session_new_timeout, session_result=session
        )
        self._warn_if_model_unavailable(effective)

        result = await self._client._prompt(
            session_id,
            prompt_text,
            soft_timeout=soft_timeout,
            timeout=timeout,
            on_chunk=on_chunk,
            on_update=on_update,
            chat_id=chat_id,
            lane_class=lane_class,
        )
        result.model = effective
        result.applied_effort = applied_effort
        return result

    async def _send_message(
        self,
        session_id: str,
        prompt_text: str,
        cwd: Path | None = None,
        model: str | None = None,
        soft_timeout: float | None = None,
        timeout: float | None = None,
        chat_id: str | None = None,
        lane_class: LaneClass = LANE_UNKNOWN,
        on_chunk: Callable[[str], None] | None = None,
        on_update: Callable[[dict[str, Any]], None] | None = None,
    ) -> AcpPromptResult:
        use_model = self._client.substrate.normalize_model(model or self._client.model)
        # Only set the session model on follow-up when it has changed. Repeated
        # no-op model changes can re-render the session's system prefix and
        # destabilize the ACP subprocess. Also skip models already rejected for
        # this (transport_gen, session_id) so follow-ups neither spam failed RPCs
        # nor invalidate fresh context usage.
        gen = getattr(self._state, "generation", 0)
        rejected = self._rejected_models.get((gen, session_id))
        if self._state._session_models.get(session_id) != use_model and (
            rejected is None or use_model not in rejected
        ):
            try:
                await self._client._set_session_model(session_id, use_model)
            except AcpModelError:
                if self._client.substrate.requires_observed_thought_readback():
                    raise
                self._rejected_models.setdefault((gen, session_id), set()).add(use_model)
                # The recorded model left the child's curated picker since it
                # was stored — the turn must not die for an unpinnable model.
                # The session keeps whatever model it already runs.
                logger.warning(
                    "Model %r rejected by session/set_config_option on follow-up; "
                    "session %s keeps its current model",
                    use_model,
                    session_id,
                )
                if self._client._lifecycle_log is not None:
                    self._client._lifecycle_log.write(
                        "session.model.set_rejected",
                        session_id=session_id,
                        model=use_model,
                    )
            except ValueError as exc:
                if (
                    getattr(self._client.substrate, "kind", None) == "agy"
                    or not self._state._model_options
                ) and "requires server-advertised configOptions" in str(exc):
                    warn_key = (gen, session_id)
                    if warn_key not in self._unadvertised_model_warned:
                        self._unadvertised_model_warned.add(warn_key)
                        logger.warning(
                            "Session %s did not advertise configOptions for model %r; "
                            "skipping model/thought re-apply on follow-up (%s)",
                            session_id,
                            use_model,
                            exc,
                        )
                else:
                    raise

        result = await self._client._prompt(
            session_id,
            prompt_text,
            soft_timeout=soft_timeout,
            timeout=timeout,
            on_chunk=on_chunk,
            on_update=on_update,
            chat_id=chat_id,
            lane_class=lane_class,
        )
        result.model = self._state._session_models.get(session_id) or use_model
        result.applied_effort = self._state._session_efforts.get(session_id)
        return result

    async def _list_models(self) -> list[str]:
        """Create a throwaway session to discover the advertised model list."""
        probe_cwd = Path(os.getcwd()) / ".acp_model_probe"
        probe_cwd.mkdir(exist_ok=True)

        session = await self._client._call(
            "session/new",
            {
                "cwd": str(probe_cwd),
                "mcpServers": self._client.substrate.mcp_delivery.new_payload([]),
            },
        )
        options = self._extract_model_options(session)
        if options:
            self._state._model_options = options
        return options

    @staticmethod
    def _extract_model_options(session_result: dict[str, Any]) -> list[str]:
        for opt in session_result.get("configOptions", []):
            if opt.get("id") == "model":
                return [o["value"] for o in opt.get("options", [])]
        return []

    @staticmethod
    def _extract_thought_options(session_result: dict[str, Any]) -> list[str]:
        for opt in session_result.get("configOptions", []):
            if opt.get("id") == "thought_level":
                return [o["value"] for o in opt.get("options", [])]
        return []

    @staticmethod
    def _extract_model_current(session_result: dict[str, Any]) -> str | None:
        """Return the session's effective model from ``configOptions``.

        ``session/new``, ``session/resume`` and ``session/load`` results
        carry a ``currentValue`` per option — after a rejected model set it
        is the model the session actually kept.
        """
        for opt in session_result.get("configOptions", []):
            if opt.get("id") == "model":
                value = opt.get("currentValue")
                return str(value) if value else None
        return None

    def _warn_if_model_unavailable(self, use_model: str) -> None:
        """Warn when the configured model is not in the ACP child's live list.

        ``devin models list`` (the account catalog) and the ``devin acp``
        accepted-model set can diverge after a silent CLI update — a dead
        name then surfaces as a ``set_config_option`` rejection or a stale
        resume hours later. ``session/new``/``session/resume`` responses
        carry the accepted values in ``configOptions``; check them at
        session start so the mismatch warns before it bites.
        """
        options = self._state._model_options
        if not options or use_model in options:
            return
        logger.warning(
            "Configured model %r is not in the ACP child's accepted model list: %s",
            use_model,
            options,
        )
        if self._client._lifecycle_log is not None:
            self._client._lifecycle_log.write(
                "session.model.unavailable",
                model=use_model,
                detail={"available": list(options)},
            )

    async def _prompt(
        self,
        session_id: str,
        text: str,
        soft_timeout: float | None = None,
        timeout: float | None = None,
        on_chunk: Callable[[str], None] | None = None,
        on_update: Callable[[dict[str, Any]], None] | None = None,
        capture_output: bool = True,
        on_wire_written: Callable[[], None] | None = None,
        chat_id: str | None = None,
        lane_class: LaneClass = LANE_UNKNOWN,
    ) -> AcpPromptResult:
        """Send `session/prompt` and return the streamed reply."""
        if session_id in self._state._active_prompts:
            raise AcpTransportError(
                "session/prompt",
                msg=f"Session {session_id} already has an active prompt",
            )
        client = self._client
        client._next_id += 1
        prompt_id = client._next_id
        prompt = _Prompt(
            session_id=session_id,
            prompt_id=prompt_id,
            text=text,
            future=self._state._loop.create_future(),
            cancel_done=self._state._loop.create_future(),
            soft_timeout=soft_timeout,
            on_chunk=on_chunk,
            on_update=on_update,
            chat_id=chat_id,
            lane_class=lane_class,
            capture_output=capture_output,
        )
        self._state._pending[prompt_id] = prompt.future
        self._state._active_prompts[session_id] = prompt
        if text.strip() != "/compact":
            for waiter in self._state._compaction_waiters.get(session_id, []):
                if not waiter.future.done():
                    waiter.overlapping_prompt = True
        with self._state._lock:
            client._last_stdout_at = time.monotonic()
            client._last_progress_at = time.monotonic()

        # If a cancel arrived before we registered the prompt, honor it now.
        if session_id in self._state._pending_cancels:
            self._state._pending_cancels.discard(session_id)
            prompt.cancelled = True
            if not prompt.cancel_done.done():
                prompt.cancel_done.set_result(None)
            self._state._loop.create_task(client._send_cancel_notification(session_id))

        timeout_task: asyncio.Task[None] | None = None
        try:
            # If the caller cancelled before we started, return inside try/finally
            # so _active_prompts and _pending are always cleaned up.
            if prompt.cancelled:
                return AcpPromptResult(
                    reply="",
                    session_id=session_id,
                    cancelled=True,
                    partial=True,
                )

            await client._transport._send(
                {
                    "jsonrpc": "2.0",
                    "id": prompt_id,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": session_id,
                        "prompt": [{"type": "text", "text": text}],
                    },
                },
                timeout=client._control_timeout,
                on_wire_written=on_wire_written,
            )

            if soft_timeout is not None and soft_timeout > 0:
                timeout_task = self._state._loop.create_task(
                    client._soft_timeout_canceller(prompt, soft_timeout)
                )

            prompt_timeout = timeout if timeout is not None else client.timeout
            start = self._state._loop.time()
            done, _pending = await asyncio.wait(
                [prompt.future, prompt.cancel_done],
                return_when=asyncio.FIRST_COMPLETED,
                timeout=prompt_timeout,
            )

            raw: dict[str, Any] | None = None
            if prompt.future in done:
                raw = prompt.future.result()
            elif prompt.cancel_done in done:
                # Cancel was requested. Give the server a short grace period to
                # finish the aborted turn and send the prompt response.
                elapsed = self._state._loop.time() - start
                if prompt_timeout is not None:
                    remaining = max(0.0, prompt_timeout - elapsed)
                    wait_for = min(5.0, remaining)
                else:
                    wait_for = 5.0
                try:
                    raw = await asyncio.wait_for(prompt.future, timeout=wait_for)
                except TimeoutError:
                    raw = None
            else:
                # Hard timeout on the prompt itself.
                logger.warning("ACP prompt hard timeout for session %s", session_id)
                try:
                    await client._send_cancel_notification(session_id)
                except Exception:
                    logger.exception("Failed to send cancel on hard timeout")
                try:
                    raw = await asyncio.wait_for(prompt.future, timeout=5.0)
                except TimeoutError:
                    raw = None

            if raw is None:
                # We never got a prompt response. Return the partial stream.
                return AcpPromptResult(
                    reply="".join(prompt.chunks),
                    session_id=session_id,
                    stop_reason="timeout",
                    cancelled=prompt.cancelled,
                    partial=True,
                    timed_out=True,
                    updates=list(prompt.updates),
                )

            if "error" in raw:
                raise _acp_error_from_response("session/prompt", raw["error"])
            result = raw.get("result", {})
            stop_reason = result.get("stopReason")
            stopped_early = stop_reason in ("cancelled", "timeout")
            cancelled = prompt.cancelled
            timed_out = prompt.timed_out or stop_reason == "timeout"
            reply = "".join(prompt.chunks)

            if stop_reason is None and not reply:
                # The server returned a prompt response with no text and no
                # stop reason. This usually means the ACP session is stale and
                # the prompt was not actually processed.
                logger.warning(
                    "ACP session %s returned an empty prompt response; treating as stale",
                    session_id,
                )
                raise AcpSessionStaleError(
                    "session/prompt",
                    {
                        "code": -32002,
                        "message": "Resource not found",
                        "data": {"uri": f"Session {session_id} returned an empty reply"},
                    },
                )

            # Mark as partial if the server stopped early (cancelled/timeout),
            # the client explicitly cancelled, or the soft/hard timeout fired.
            # A missing stopReason on a non-empty reply is a normal completion.
            partial = cancelled or stopped_early or prompt.timed_out
            return AcpPromptResult(
                reply=reply,
                session_id=session_id,
                stop_reason=stop_reason,
                usage=result.get("usage"),
                cancelled=cancelled,
                partial=partial,
                timed_out=timed_out,
                updates=list(prompt.updates),
            )
        except asyncio.CancelledError:
            if not prompt.cancelled and not prompt.timed_out:
                raise
            logger.warning("ACP prompt cancelled by watchdog/timeout")
            return AcpPromptResult(
                reply="".join(prompt.chunks),
                session_id=session_id,
                stop_reason="timeout",
                cancelled=prompt.cancelled,
                partial=True,
                timed_out=True,
                updates=list(prompt.updates),
            )
        finally:
            if timeout_task is not None and not timeout_task.done():
                timeout_task.cancel()
            self._state._active_prompts.pop(session_id, None)
            self._state._pending.pop(prompt_id, None)

    async def _compact_session(
        self,
        session_id: str,
        *,
        timeout: float | None = None,
        wait_timeout: float = 30.0,
    ) -> AcpCompactionResult:
        """Send literal ``/compact`` and classify post-invocation lifecycle evidence.

        The waiter is registered before invocation and the per-session ring is
        retained independently, so a fast terminal event cannot be missed. The
        result deliberately reports observation, not causation.
        """
        loop = self._state._loop
        if loop is None:
            raise RuntimeError("ACP transport loop is not running")
        with self._state._lock:
            transport_generation = self._state.generation
            waiter = _CompactionWaiter(
                session_id=session_id,
                transport_generation=transport_generation,
                future=loop.create_future(),
            )
            self._state._compaction_waiters.setdefault(session_id, []).append(waiter)

        def mark_wire_written() -> None:
            with self._state._lock:
                if waiter.invocation_sequence is None:
                    waiter.invocation_sequence = self._state._compaction_sequence

        try:
            invocation = await self._client._prompt(
                session_id,
                "/compact",
                timeout=timeout,
                capture_output=False,
                on_wire_written=mark_wire_written,
            )

            outcome: str
            error: str | None = None
            terminal_status: str | None = None
            if waiter.invocation_sequence is None:
                outcome = "evidence_degraded"
                error = "compaction invocation wire boundary was not observed"
            elif self._state.generation != transport_generation:
                outcome = "evidence_degraded"
                error = "ACP transport generation changed while waiting for compaction evidence"
            else:
                try:
                    terminal = await asyncio.wait_for(waiter.future, timeout=wait_timeout)
                    terminal_status = terminal.status
                except TimeoutError:
                    if self._state.generation != transport_generation:
                        outcome = "evidence_degraded"
                        error = (
                            "ACP transport generation changed while waiting for compaction evidence"
                        )
                    else:
                        outcome = "timeout_unevaluable"
                        error = (
                            "no terminal compaction lifecycle event observed before wait_timeout"
                        )
                else:
                    if terminal_status == "completed":
                        outcome = "completed"
                    elif waiter.overlapping_prompt:
                        outcome = "possible_preemption"
                    else:
                        outcome = "failed_or_canceled"

            with self._state._lock:
                events = [
                    event
                    for event in self._state._compaction_events.get(session_id, ())
                    if waiter.invocation_sequence is not None
                    and event.sequence > waiter.invocation_sequence
                ]
            return AcpCompactionResult(
                session_id=session_id,
                outcome=outcome,
                invocation_result=invocation,
                events=events,
                error=error,
            )
        finally:
            with self._state._lock:
                waiters = self._state._compaction_waiters.get(session_id)
                if waiters is not None and waiter in waiters:
                    waiters.remove(waiter)
                    if not waiters:
                        self._state._compaction_waiters.pop(session_id, None)

    async def _soft_timeout_canceller(self, prompt: _Prompt, delay: float) -> None:
        """Fire a `session/cancel` notification after `delay` seconds."""
        await asyncio.sleep(delay)
        if prompt.future.done() or prompt.cancel_done.done():
            return
        prompt.timed_out = True
        if not prompt.cancel_done.done():
            prompt.cancel_done.set_result(None)
        logger.debug("ACP soft timeout for session %s; sending cancel", prompt.session_id)
        try:
            await self._client._send_cancel_notification(prompt.session_id)
        except Exception:
            logger.exception("Failed to send soft timeout cancel for %s", prompt.session_id)
