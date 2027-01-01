"""Runtime metrics collection, health, and prometheus formatting helpers."""

from __future__ import annotations

import copy
import json
import logging
import re
import time
from collections import deque
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from diploid_agent._compat import atomic_replace
from diploid_agent.context_window import (
    CONTEXT_WINDOW_SOURCE_SERVER,
    ContextWindowResolution,
    context_usage_payload,
    resolve_context_window,
)
from diploid_agent.models import SessionRecord

if TYPE_CHECKING:
    import threading
    from collections.abc import Callable

    from diploid_agent.config import Config
    from diploid_agent.context import ContextBuilder
    from diploid_agent.engine import AgentEngine
    from diploid_agent.metrics import MetricsCollector
    from diploid_agent.models import ChatState
    from diploid_agent.plugins import PluginManager


logger = logging.getLogger(__name__)

_TURN_LEDGER_MAX_BYTES = 10 * 1024 * 1024
_DEFAULT_HEALTH_CACHE_TTL = 10.0
_HEALTH_ERROR_MAX_CHARS = 200
_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"bot\d{6,}:[A-Za-z0-9_-]{10,}"), "bot<REDACTED>"),
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-+/=]+"), r"\1<REDACTED>"),
    (
        re.compile(r"(?i)((?:api[_-]?key|token|secret|password)\s*[=:]\s*)[^\s,;]+"),
        r"\1<REDACTED>",
    ),
)


def _redact_error(value: Any, max_chars: int = _HEALTH_ERROR_MAX_CHARS) -> str:
    text = str(_strip_tracebacks(str(value)))
    text = " ".join(text.split())
    for pattern, repl in _SECRET_PATTERNS:
        text = pattern.sub(repl, text)
    if len(text) > max_chars:
        text = text[: max_chars - 3] + "..."
    return text


def _acp_error_detail(engine: Any) -> str | None:
    """Best-effort concise redacted reason why an ACP engine is unhealthy."""
    detail_fn = getattr(engine, "health_detail", None)
    if callable(detail_fn):
        try:
            raw = detail_fn()
            if raw:
                return _redact_error(raw)
        except Exception as exc:  # noqa: BLE001
            logger.debug("ACP health_detail failed: %s", exc)
    last_error = getattr(engine, "last_error", None)
    if last_error:
        return _redact_error(last_error)
    client = getattr(engine, "_client", None)
    if client is not None:
        client_error = getattr(client, "last_error", None)
        if client_error:
            return _redact_error(client_error)
        transport = getattr(client, "_transport", None)
        if transport is not None:
            if getattr(transport, "_terminated", False):
                return "transport terminated"
            proc = getattr(transport, "_proc", None)
            if proc is not None and proc.returncode is not None:
                return f"transport exited with code {proc.returncode}"
            if not getattr(transport, "_transport_healthy", True):
                return "transport marked unhealthy"
            if getattr(transport, "_initialized", False) and proc is None:
                return "transport process missing"
    return None


def _int_token(usage: dict[str, Any], *keys: str) -> int:
    for key in keys:
        value = usage.get(key)
        if value is not None:
            return int(value)
    return 0


def _strip_tracebacks(value: Any) -> Any:
    if isinstance(value, str):
        if "Traceback (most recent call last):" in value:
            lines = [line.strip() for line in value.splitlines() if line.strip()]
            return lines[-1] if lines else ""
        return value
    if isinstance(value, dict):
        return {k: _strip_tracebacks(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_strip_tracebacks(v) for v in value]
    return value


class RuntimeMetrics:
    """Owns per-chat and global metrics, health probes, and prometheus formatting."""

    def __init__(
        self,
        *,
        metrics: MetricsCollector,
        store: dict[str, ChatState],
        lock: threading.RLock,
        config: Config,
        engine_fn: Callable[[], AgentEngine],
        instance_started_at: float,
        plugins_fn: Callable[[], PluginManager],
        context_builder_fn: Callable[[], ContextBuilder],
        notifier_fn: Callable[[], Any],
        context_window_resolver: Callable[[SessionRecord], ContextWindowResolution] | None = None,
        operator_permissions_fn: Callable[[], Any | None] | None = None,
        health_cache_ttl: float = _DEFAULT_HEALTH_CACHE_TTL,
        turn_ledger_max_bytes: int = _TURN_LEDGER_MAX_BYTES,
    ) -> None:
        self.metrics = metrics
        self._store = store
        self._lock = lock
        self.config = config
        self.instance_started_at = instance_started_at
        # Late-bound: the engine can be swapped post-construction (runtime.client
        # setter), and PluginManager, ContextBuilder, and the notifier are
        # constructed after this component, so they are resolved lazily.
        self._engine_fn = engine_fn
        self._plugins_fn = plugins_fn
        self._context_builder_fn = context_builder_fn
        self._notifier_fn = notifier_fn
        self._context_window_resolver = context_window_resolver
        self._operator_permissions_fn = operator_permissions_fn
        self._health_cache_ttl = health_cache_ttl
        self._health_cache: tuple[float, tuple[int, int, int], dict[str, Any]] | None = None
        self._turn_ledger_max_bytes = turn_ledger_max_bytes
        self._per_chat_metrics: dict[str, dict[str, Any]] = {}
        self._global_metrics: dict[str, Any] = {
            "turns": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "cached_tokens": 0,
            "latency_seconds": 0.0,
        }
        self._recent_turns: deque[dict[str, Any]] = deque(
            maxlen=config.harness.metrics.max_recent_turns
        )

    @property
    def engine(self) -> Any:
        return self._engine_fn()

    @property
    def _plugins(self) -> Any:
        return self._plugins_fn()

    @property
    def context_builder(self) -> Any:
        return self._context_builder_fn()

    @property
    def notifier(self) -> Any:
        return self._notifier_fn()

    def _rehydrate_metrics(self) -> None:
        """Seed per-chat and global metrics from the on-disk session store."""
        with self._lock:
            for chat_state in self._store.values():
                record = max(
                    (r for r in chat_state.sessions.values() if r.cumulative_metrics),
                    key=lambda r: r.updated_at,
                    default=None,
                )
                if not record or not record.cumulative_metrics:
                    continue
                cumulative = record.cumulative_metrics
                self._per_chat_metrics[record.chat_id] = {
                    "turns": cumulative.get("turns", 0),
                    "input_tokens": cumulative.get("input_tokens", 0),
                    "output_tokens": cumulative.get("output_tokens", 0),
                    "total_tokens": cumulative.get("total_tokens", 0),
                    "cached_tokens": cumulative.get("cached_tokens", 0),
                    "latency_seconds": cumulative.get("latency_seconds", 0.0),
                    "cumulative": cumulative,
                    "last_turn": record.last_turn_metrics,
                }
                self._global_metrics["turns"] += cumulative.get("turns", 0)
                self._global_metrics["input_tokens"] += cumulative.get("input_tokens", 0)
                self._global_metrics["output_tokens"] += cumulative.get("output_tokens", 0)
                self._global_metrics["total_tokens"] += cumulative.get("total_tokens", 0)
                self._global_metrics["cached_tokens"] += cumulative.get("cached_tokens", 0)
                self._global_metrics["latency_seconds"] += cumulative.get("latency_seconds", 0.0)

    def _record_turn_metrics(
        self,
        chat_id: str,
        turn_number: int,
        model: str,
        usage: dict[str, Any] | None,
        latency_seconds: float,
        prompt_chars: int = 0,
        context_usage: Any = None,
        session_number: int | None = None,
        session_id: str | None = None,
        flags: list[str] | None = None,
    ) -> dict[str, Any]:
        """Record per-turn metrics and update running totals.

        Prompt-response token accounting is unchanged. Fresh server-reported
        occupancy is additive evidence under explicit ``server_context_*``
        keys, so both measurements remain available after persistence.
        """
        usage = usage or {}
        turn_metrics = {
            "chat_id": chat_id,
            "turn_number": turn_number,
            "model": model,
            "input_tokens": _int_token(usage, "inputTokens", "input_tokens"),
            "output_tokens": _int_token(usage, "outputTokens", "output_tokens"),
            "total_tokens": _int_token(usage, "totalTokens", "total_tokens"),
            "cached_tokens": _int_token(usage, "cachedReadTokens", "cached_tokens"),
            "prompt_chars": prompt_chars,
            "latency_seconds": round(latency_seconds, 3),
        }
        context_usage_payload_dict = context_usage_payload(context_usage, persisted=True)
        if context_usage_payload_dict is not None:
            turn_metrics["server_context_usage"] = context_usage_payload_dict
            if context_usage_payload_dict["freshness"] == "fresh":
                turn_metrics["server_context_used_tokens"] = context_usage_payload_dict["used"]
                turn_metrics["server_context_window_tokens"] = context_usage_payload_dict["size"]

        self._append_turn_ledger(
            turn_metrics,
            session_number=session_number,
            session_id=session_id,
            flags=flags,
        )

        with self._lock:
            per_chat = self._per_chat_metrics.setdefault(
                chat_id,
                {
                    "turns": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "cached_tokens": 0,
                    "latency_seconds": 0.0,
                    "cumulative": {},
                },
            )
            per_chat["turns"] += 1
            per_chat["input_tokens"] += turn_metrics["input_tokens"]
            per_chat["output_tokens"] += turn_metrics["output_tokens"]
            per_chat["total_tokens"] += turn_metrics["total_tokens"]
            per_chat["cached_tokens"] += turn_metrics["cached_tokens"]
            per_chat["latency_seconds"] += turn_metrics["latency_seconds"]
            per_chat["cumulative"] = {
                "turns": per_chat["turns"],
                "input_tokens": per_chat["input_tokens"],
                "output_tokens": per_chat["output_tokens"],
                "total_tokens": per_chat["total_tokens"],
                "cached_tokens": per_chat["cached_tokens"],
                "latency_seconds": round(per_chat["latency_seconds"], 3),
            }
            per_chat["last_turn"] = turn_metrics

            self._global_metrics["turns"] += 1
            self._global_metrics["input_tokens"] += turn_metrics["input_tokens"]
            self._global_metrics["output_tokens"] += turn_metrics["output_tokens"]
            self._global_metrics["total_tokens"] += turn_metrics["total_tokens"]
            self._global_metrics["cached_tokens"] += turn_metrics["cached_tokens"]
            self._global_metrics["latency_seconds"] += turn_metrics["latency_seconds"]

            self._recent_turns.append(turn_metrics)

        self.metrics.inc("turns_total")
        self.metrics.inc("tokens_total", value=turn_metrics["input_tokens"], kind="input")
        self.metrics.inc("tokens_total", value=turn_metrics["output_tokens"], kind="output")
        self.metrics.inc("tokens_total", value=turn_metrics["total_tokens"], kind="total")
        self.metrics.inc("tokens_total", value=turn_metrics["cached_tokens"], kind="cached")
        self.metrics.inc("turn_latency_seconds_total", value=turn_metrics["latency_seconds"])

        return dict(turn_metrics)

    def _append_turn_ledger(
        self,
        turn_metrics: dict[str, Any],
        *,
        session_number: int | None,
        session_id: str | None,
        flags: list[str] | None,
    ) -> None:
        """Append one durable per-turn row to ``turns.jsonl``.

        ``sessions.jsonl`` compaction rewrites one row per session record, so
        window sums and per-turn cache rates need a ledger compaction cannot
        erase. The ledger is a sidecar: a write failure must never fail the
        turn that produced the metrics.
        """
        try:
            path = Path(self.config.harness.session_store_path).expanduser().parent / "turns.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            row = {
                "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
                **turn_metrics,
                "session_number": session_number,
                "session_id": session_id,
                "flags": flags or [],
            }
            with self._lock:
                if (
                    self._turn_ledger_max_bytes > 0
                    and path.exists()
                    and path.stat().st_size >= self._turn_ledger_max_bytes
                ):
                    rotated = path.with_name(path.name + ".1")
                    atomic_replace(path, rotated)
                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, default=str) + "\n")
        except Exception:
            logger.warning("turn ledger append failed", exc_info=True)

    def _metrics_context_for_prompt(self, chat_id: str, compact: bool = False) -> str | None:
        """Return a metrics notice for injection into the LLM prompt."""
        return self.context_builder.metrics_context_for_prompt(chat_id, compact=compact)

    def get_metrics(self, chat_id: str | None = None) -> dict[str, Any]:
        """Return cumulative metrics for a chat or globally."""
        with self._lock:
            if chat_id is None:
                return {
                    "global": copy.deepcopy(self._global_metrics),
                    "recent_turns": copy.deepcopy(list(self._recent_turns)),
                }
            per_chat = self._per_chat_metrics.get(chat_id, {})
            return {
                "chat_id": chat_id,
                "cumulative": copy.deepcopy(per_chat.get("cumulative", {})),
                "last_turn": copy.deepcopy(per_chat.get("last_turn")),
            }

    def get_prometheus_metrics(self) -> str:
        """Return metrics in Prometheus exposition format."""
        return self.metrics.render()

    def _operator_permissions_component(self) -> dict[str, Any]:
        """Privacy-bounded operator-control health: booleans and counts only."""
        enabled = self.config.harness.operator_permissions.enabled
        counts = {
            "pending": 0,
            "retained_terminal": 0,
            "cancelled_generations": 0,
        }
        if not enabled:
            return {
                "enabled": False,
                "status": "disabled",
                "healthy": True,
                **counts,
            }

        healthy = False
        coordinator = (
            self._operator_permissions_fn() if self._operator_permissions_fn is not None else None
        )
        if coordinator is not None:
            snapshot_fn = getattr(coordinator, "health_snapshot", None)
            if callable(snapshot_fn):
                try:
                    snapshot = snapshot_fn()
                    for key in counts:
                        value = snapshot.get(key, 0)
                        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                            counts[key] = value
                    healthy = bool(snapshot.get("accepting")) and bool(snapshot.get("worker_alive"))
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Operator-permission health introspection failed: %s", exc)

        return {
            "enabled": True,
            "status": "ok" if healthy else "error",
            "healthy": healthy,
            **counts,
        }

    def health(self, *, refresh: bool = False) -> dict[str, Any]:
        """Return the current health of the runtime and its dependencies."""
        engine = self.engine
        plugins = self._plugins
        notifier = self.notifier
        dep_ids = (id(engine), id(plugins), id(notifier))
        now_mono = time.monotonic()

        if not refresh and self._health_cache_ttl > 0 and self._health_cache is not None:
            cached_at, cached_ids, cached_payload = self._health_cache
            if cached_ids == dep_ids and (now_mono - cached_at) < self._health_cache_ttl:
                result = copy.deepcopy(cached_payload)
                components = result["components"]
                components["operator_permissions"] = self._operator_permissions_component()
                result["status"] = (
                    "ok" if all(c["healthy"] for c in components.values()) else "degraded"
                )
                result["uptime_seconds"] = round(time.time() - self.instance_started_at, 3)
                return result

        components: dict[str, Any] = {}

        acp_healthy = False
        acp_status = "error"
        acp_error: str | None = None
        try:
            if engine.health():
                acp_healthy = True
                acp_status = "ok"
            else:
                # A lazily-started transport that has not been asked to work
                # yet is idle, not broken — don't report a fresh instance as
                # degraded for it.
                started_fn = getattr(engine, "transport_started", None)
                if callable(started_fn) and not started_fn():
                    acp_healthy = True
                    acp_status = "idle"
                else:
                    acp_error = _acp_error_detail(engine)
        except Exception as exc:  # noqa: BLE001
            logger.debug("ACP health check failed: %s", exc)
            acp_error = _redact_error(f"{type(exc).__name__}: {exc}")
        acp_component: dict[str, Any] = {
            "status": acp_status,
            "healthy": acp_healthy,
        }
        if not acp_healthy and acp_error:
            acp_component["error"] = acp_error
        components["acp"] = acp_component

        hindsight_healthy = True
        hindsight_error: str | None = None
        if self.config.harness.memory.backend == "hindsight":
            try:
                hindsight_healthy = bool(self._hindsight_health())
            except Exception as exc:  # noqa: BLE001
                logger.debug("Hindsight health check failed: %s", exc)
                hindsight_healthy = False
                hindsight_error = _redact_error(f"{type(exc).__name__}: {exc}")
        hindsight_component: dict[str, Any] = {
            "status": "ok" if hindsight_healthy else "error",
            "healthy": hindsight_healthy,
        }
        if not hindsight_healthy and hindsight_error:
            hindsight_component["error"] = hindsight_error
        components["hindsight"] = hindsight_component

        telegram_healthy = False
        try:
            telegram_healthy = bool(notifier.health())
        except Exception as exc:  # noqa: BLE001
            logger.debug("Telegram health check failed: %s", exc)
        components["telegram"] = {
            "status": "ok" if telegram_healthy else "error",
            "healthy": telegram_healthy,
        }

        try:
            plugin_health = _strip_tracebacks(plugins.plugin_health_summary())
            plugins_healthy = all(p["healthy"] for p in plugin_health)
            components["plugins"] = {
                "status": "ok" if plugins_healthy else "error",
                "healthy": plugins_healthy,
                "details": plugin_health,
            }
        except Exception as exc:  # noqa: BLE001
            logger.debug("Plugin health check failed: %s", exc)
            components["plugins"] = {
                "status": "error",
                "healthy": False,
                "error": _redact_error(f"{type(exc).__name__}: {exc}"),
                "details": [],
            }

        components["operator_permissions"] = self._operator_permissions_component()

        overall = "ok" if all(c["healthy"] for c in components.values()) else "degraded"
        payload = {
            "status": overall,
            "uptime_seconds": round(time.time() - self.instance_started_at, 3),
            "components": components,
        }
        if self._health_cache_ttl > 0:
            self._health_cache = (time.monotonic(), dep_ids, copy.deepcopy(payload))
        return payload

    def _hindsight_health(self) -> bool:
        """Probe the Hindsight backend health endpoint."""
        import urllib.parse

        base = self.config.harness.memory.hindsight.base_url
        if not base:
            return True
        url = urllib.parse.urljoin(base, "/health")
        try:
            import httpx

            resp = httpx.get(url, timeout=2.5)
            return resp.status_code == 200
        except Exception as exc:  # noqa: BLE001
            logger.debug("Hindsight health check failed: %s", exc)
            return False

    def _context_window_resolution_for_record(
        self, record: SessionRecord
    ) -> ContextWindowResolution:
        """Resolve a record's window, falling back to the legacy engine accessor."""
        if self._context_window_resolver is not None:
            try:
                return self._context_window_resolver(record)
            except Exception as exc:  # noqa: BLE001
                logger.debug(
                    "Failed to resolve unified context window for %s: %s", record.model, exc
                )

        def catalog_lookup(model: str) -> int | None:
            try:
                context_window_fn = getattr(self.engine, "model_context_window", None)
                if context_window_fn is not None:
                    return context_window_fn(model)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Failed to resolve context window for %s: %s", model, exc)
            return None

        live_usage = None
        if record.session_id:
            try:
                latest = getattr(self.engine, "latest_context_usage", None)
                if callable(latest):
                    payload = context_usage_payload(latest(record.session_id))
                    if payload is not None and payload["session_id"] == record.session_id:
                        live_usage = payload
            except Exception as exc:  # noqa: BLE001
                logger.debug("Failed to read context usage for %s: %s", record.session_id, exc)

        explicit_override = self.config.engine.context_window
        if explicit_override is None:
            explicit_override = getattr(
                getattr(self.engine, "config", None), "context_window", None
            )
        return resolve_context_window(
            model=record.model,
            session_id=record.session_id,
            explicit_override=explicit_override,
            catalog_lookup=catalog_lookup,
            live_usage=live_usage,
            persisted_usage=getattr(record, "server_context_usage", None),
        )

    def context_usage(self, record: SessionRecord) -> dict[str, Any]:
        """Return context-window and prompt-budget usage for a chat record.

        The window's provenance is explicit in the report: a number is never
        implicitly represented as catalog truth, and unknown remains unknown.
        Fresh server occupancy is additive to the prompt-response input-token
        measurement rather than replacing it.
        """
        resolution = self._context_window_resolution_for_record(record)
        context_window = resolution.tokens

        last_turn = record.last_turn_metrics or {}
        cumulative = record.cumulative_metrics or {}

        def _enrich(turn: dict[str, Any]) -> dict[str, Any]:
            enriched = dict(turn)
            prompt_input_tokens = turn.get("input_tokens", 0) or 0
            measured_server_used = turn.get("server_context_used_tokens")
            if type(measured_server_used) is not int or measured_server_used < 0:
                measured_server_used = None
            # A flattened turn measurement proves freshness only at the moment
            # it was recorded. Current occupancy may use server truth solely
            # when the live resolver has just revalidated the exact session and
            # transport generation; otherwise it must fall back to inputTokens.
            current_server_used = resolution.server_used if resolution.server_usage_fresh else None
            if current_server_used is not None:
                occupancy_tokens = current_server_used
                occupancy_source = CONTEXT_WINDOW_SOURCE_SERVER
            elif prompt_input_tokens:
                occupancy_tokens = prompt_input_tokens
                occupancy_source = "prompt_response_input_tokens"
            else:
                occupancy_tokens = 0
                occupancy_source = "unknown"
            server_used = (
                measured_server_used if measured_server_used is not None else current_server_used
            )
            enriched["server_used_tokens"] = server_used
            enriched["server_usage_fresh"] = current_server_used is not None
            enriched["prompt_input_tokens"] = prompt_input_tokens
            enriched["occupancy_tokens"] = occupancy_tokens
            enriched["occupancy_source"] = occupancy_source
            if context_window:
                total_tokens = turn.get("total_tokens", 0) or 0
                prompt_input_percent = round(prompt_input_tokens / context_window * 100, 2)
                # ``input_percent`` keeps its historical meaning: the prompt
                # response's input-token measurement. Occupancy is reported
                # separately so server truth never masquerades as that value.
                enriched["input_percent"] = prompt_input_percent
                enriched["prompt_input_percent"] = prompt_input_percent
                enriched["occupancy_percent"] = round(occupancy_tokens / context_window * 100, 2)
                if current_server_used is not None:
                    enriched["server_context_percent"] = round(
                        current_server_used / context_window * 100, 2
                    )
                enriched["total_percent"] = round(total_tokens / context_window * 100, 2)
                enriched["available_tokens"] = max(0, context_window - occupancy_tokens)
            return enriched

        return {
            "model": record.model,
            "context_window": context_window,
            "window_source": resolution.source,
            "window_divergence": resolution.divergence,
            "server_context_usage": resolution.server_usage,
            "server_usage_state": resolution.server_usage_state,
            "server_usage_fresh": resolution.server_usage_fresh,
            "server_context_used_tokens": resolution.server_used,
            "last_turn": _enrich(last_turn),
            "cumulative": cumulative,
            "memory_budgets": {
                "max_chat_memory_chars": self.config.harness.memory.max_chat_memory_chars,
                "max_persona_memory_chars": self.config.harness.memory.max_persona_memory_chars,
                "max_short_term_chars": self.config.harness.memory.max_short_term_chars,
                "max_reply_quote_chars": self.config.harness.memory.max_reply_quote_chars,
                "hindsight_max_recall_tokens": self.config.harness.memory.hindsight.max_recall_tokens,
            },
            "memory_exceeded": {
                "chat_memory_exceeded": record.chat_memory_exceeded,
                "persona_memory_exceeded": record.persona_memory_exceeded,
            },
        }
