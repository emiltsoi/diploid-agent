"""Unified context-window resolution and privacy-safe usage evidence.

The resolver centralizes the precedence rules shared by pressure decisions,
status reporting, and manual-fold budgeting: an explicit engine configuration
override wins, fresh same-session server-reported usage comes next, the
substrate catalog is the model fallback, and otherwise the window is unknown.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from diploid_agent.acp_client.types import ACP_CONTEXT_USAGE_SOURCE

CONTEXT_WINDOW_SOURCE_OVERRIDE = "engine_context_window"
CONTEXT_WINDOW_SOURCE_SERVER = ACP_CONTEXT_USAGE_SOURCE
CONTEXT_WINDOW_SOURCE_MODEL = "model"
CONTEXT_WINDOW_SOURCE_UNKNOWN = "unknown"

_CONTEXT_USAGE_KEYS = (
    "session_id",
    "size",
    "used",
    "observed_at_wall",
    "observed_at_monotonic",
    "transport_generation",
    "freshness",
    "staleness_reason",
    "source",
)


@dataclass(frozen=True)
class ContextWindowResolution:
    """Result of resolving one session/model's applicable context window.

    ``server_usage`` is the latest privacy-safe evidence known to the resolver.
    It may be historical or stale; only ``server_usage_fresh`` marks evidence
    that the live engine revalidated for the exact session and transport
    generation at read time. ``server_used`` is populated only for that fresh
    evidence and is therefore safe as an occupancy numerator.
    """

    tokens: int | None
    source: str
    model: str | None
    session_id: str | None
    server_usage: dict[str, Any] | None = None
    server_usage_state: str = "absent"
    server_usage_fresh: bool = False
    server_used: int | None = None
    override_tokens: int | None = None
    catalog_tokens: int | None = None
    divergence: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable copy of the resolution evidence."""
        return dataclasses.asdict(self)


def _number(value: Any) -> float | None:
    if type(value) not in {int, float}:
        return None
    return float(value)


def context_usage_payload(
    snapshot: Any,
    *,
    persisted: bool = False,
) -> dict[str, Any] | None:
    """Normalize an ``AcpContextUsage``-shaped object into a privacy-safe dict.

    Only the whitelisted scalar fields of the Task 1 snapshot are copied. In
    particular, even if a caller accidentally passes a raw wire update or a
    mapping containing ``_meta``/message content, those keys cannot survive
    this boundary. Malformed or foreign-source measurements are rejected.

    Process-local fields (``observed_at_monotonic`` and ``transport_generation``)
    are optional when reading legacy or persisted records and omitted when
    ``persisted=True``.
    """
    if snapshot is None:
        return None
    if isinstance(snapshot, Mapping):
        values = {key: snapshot.get(key) for key in _CONTEXT_USAGE_KEYS}
    else:
        values = {key: getattr(snapshot, key, None) for key in _CONTEXT_USAGE_KEYS}

    session_id = values["session_id"]
    size = values["size"]
    used = values["used"]
    raw_generation = values["transport_generation"]
    observed_wall = _number(values["observed_at_wall"])
    raw_monotonic = values["observed_at_monotonic"]
    freshness = values["freshness"]
    staleness_reason = values["staleness_reason"]
    source = values["source"]

    if not isinstance(session_id, str) or not session_id:
        return None
    if type(size) is not int or size <= 0:
        return None
    if type(used) is not int or used < 0:
        return None
    if observed_wall is None:
        return None
    if raw_generation is not None and (type(raw_generation) is not int or raw_generation < 0):
        return None
    observed_monotonic: float | None = None
    if raw_monotonic is not None:
        observed_monotonic = _number(raw_monotonic)
        if observed_monotonic is None:
            return None
    if not isinstance(freshness, str) or not freshness:
        return None
    if staleness_reason is not None and not isinstance(staleness_reason, str):
        return None
    if source != ACP_CONTEXT_USAGE_SOURCE:
        return None

    payload: dict[str, Any] = {
        "session_id": session_id,
        "size": size,
        "used": used,
        "observed_at_wall": observed_wall,
        "freshness": freshness,
        "staleness_reason": staleness_reason,
        "source": source,
    }
    if not persisted:
        if observed_monotonic is not None:
            payload["observed_at_monotonic"] = observed_monotonic
        if raw_generation is not None:
            payload["transport_generation"] = raw_generation
    return payload


def _exact_session_usage(
    snapshot: Any,
    session_id: str | None,
    *,
    require_live_fields: bool = False,
) -> dict[str, Any] | None:
    payload = context_usage_payload(snapshot)
    if payload is None or not session_id or payload["session_id"] != session_id:
        return None
    if require_live_fields and (
        "observed_at_monotonic" not in payload or "transport_generation" not in payload
    ):
        return None
    return payload


def _positive_int(value: Any) -> int | None:
    if type(value) is int and value > 0:
        return value
    return None


def resolve_context_window(
    *,
    model: str | None,
    session_id: str | None,
    explicit_override: int | None,
    catalog_lookup: Callable[[str], int | None] | None,
    live_usage: Any = None,
    persisted_usage: Any = None,
) -> ContextWindowResolution:
    """Resolve a context window using the mandated precedence order.

    ``live_usage`` must come from the engine's current accessor. The resolver
    deliberately does not treat persisted ``freshness`` as proof of live
    transport-generation freshness: record state is evidence across restarts,
    but only a fresh read from the live accessor may drive pressure. This is
    what prevents generation numbers reused by a new client process from
    resurrecting pre-restart measurements.
    """
    live_payload = _exact_session_usage(live_usage, session_id, require_live_fields=True)
    persisted_payload = _exact_session_usage(persisted_usage, session_id)

    if live_payload is not None:
        server_usage = live_payload
        server_usage_state = "fresh" if live_payload["freshness"] == "fresh" else "stale"
    elif persisted_payload is not None:
        server_usage = persisted_payload
        server_usage_state = "historical"
    else:
        server_usage = None
        server_usage_state = "absent"

    server_fresh = server_usage_state == "fresh"
    server_size = server_usage["size"] if server_fresh and server_usage is not None else None
    server_used = server_usage["used"] if server_fresh and server_usage is not None else None
    override_tokens = _positive_int(explicit_override)

    divergence: dict[str, Any] | None = None
    if override_tokens is not None and server_size is not None and override_tokens != server_size:
        divergence = {
            "kind": "override_server_size_mismatch",
            "override_tokens": override_tokens,
            "server_tokens": server_size,
            "delta_tokens": override_tokens - server_size,
        }

    catalog_tokens: int | None = None
    if override_tokens is not None:
        tokens = override_tokens
        source = CONTEXT_WINDOW_SOURCE_OVERRIDE
    elif server_size is not None:
        tokens = server_size
        source = CONTEXT_WINDOW_SOURCE_SERVER
    else:
        if catalog_lookup is not None and model:
            catalog_tokens = _positive_int(catalog_lookup(model))
        if catalog_tokens is not None:
            tokens = catalog_tokens
            source = CONTEXT_WINDOW_SOURCE_MODEL
        else:
            tokens = None
            source = CONTEXT_WINDOW_SOURCE_UNKNOWN

    return ContextWindowResolution(
        tokens=tokens,
        source=source,
        model=model,
        session_id=session_id,
        server_usage=server_usage,
        server_usage_state=server_usage_state,
        server_usage_fresh=server_fresh,
        server_used=server_used,
        override_tokens=override_tokens,
        catalog_tokens=catalog_tokens,
        divergence=divergence,
    )
