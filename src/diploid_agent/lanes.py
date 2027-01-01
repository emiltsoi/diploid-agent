"""Shared harness lane vocabulary for explicit turn provenance."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, cast

type LaneClass = Literal[
    "foreground_chat",
    "system_background",
    "continuation_or_resumed",
    "automation",
    "memory_background",
    "task_subagent",
    "unknown",
]

LANE_FOREGROUND_CHAT: LaneClass = "foreground_chat"
LANE_SYSTEM_BACKGROUND: LaneClass = "system_background"
LANE_CONTINUATION_OR_RESUMED: LaneClass = "continuation_or_resumed"
LANE_AUTOMATION: LaneClass = "automation"
LANE_MEMORY_BACKGROUND: LaneClass = "memory_background"
LANE_TASK_SUBAGENT: LaneClass = "task_subagent"
LANE_UNKNOWN: LaneClass = "unknown"

LANE_CLASSES = frozenset(
    {
        LANE_FOREGROUND_CHAT,
        LANE_SYSTEM_BACKGROUND,
        LANE_CONTINUATION_OR_RESUMED,
        LANE_AUTOMATION,
        LANE_MEMORY_BACKGROUND,
        LANE_TASK_SUBAGENT,
        LANE_UNKNOWN,
    }
)


def normalize_lane_class(value: object) -> LaneClass:
    """Return a known lane class, failing closed to ``unknown``."""
    if isinstance(value, str) and value in LANE_CLASSES:
        return cast(LaneClass, value)
    return LANE_UNKNOWN


def lane_for_wake(
    reason: str | None,
    payload: Mapping[str, Any] | None,
    chat_id: str,
) -> LaneClass:
    """Classify a scheduler wake from trusted harness reason/intake metadata."""
    if reason == "user_request":
        if (
            payload is not None
            and payload.get("lane_class") == LANE_FOREGROUND_CHAT
            and payload.get("chat_id") == chat_id
        ):
            return LANE_FOREGROUND_CHAT
        return LANE_UNKNOWN
    if reason in {"auto_continue", "restart_continue"}:
        return LANE_CONTINUATION_OR_RESUMED
    if reason == "dispatch" or (reason is not None and reason.startswith("cron:")):
        return LANE_AUTOMATION
    if reason in {"mesh", "mesh_digest", "mesh_dsn"}:
        return LANE_AUTOMATION
    if reason in {"session_op", "plan_task_update", "plan_completed"}:
        return LANE_SYSTEM_BACKGROUND
    if reason is not None and reason.startswith("self_wake"):
        return LANE_SYSTEM_BACKGROUND
    if reason:
        return LANE_SYSTEM_BACKGROUND
    return LANE_UNKNOWN
