"""Runtime configuration management and live override persistence."""

from __future__ import annotations

import logging
import os
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeVar

import yaml
from pydantic import BaseModel

from diploid_agent._compat import atomic_replace, fsync_dir
from diploid_agent.config import (
    ConfigPersistenceError,
    MeshConfig,
    NotificationsConfig,
    PluginConfig,
    TaskConfig,
    TelegramConfig,
    TimerConfig,
    WakerConfig,
)
from diploid_agent.models import RuntimeStatus
from diploid_agent.plan.models import PlanStatus

if TYPE_CHECKING:
    import threading

    from diploid_agent.config import Config
    from diploid_agent.context import ContextBuilder
    from diploid_agent.models import ActiveTurn
    from diploid_agent.plan.manager import PlanManager
    from diploid_agent.plugins import PluginManager
    from diploid_agent.runtime.event_bus import EventBus
    from diploid_agent.runtime.plugins import RuntimePlugins
    from diploid_agent.runtime.timer_service import TimerService
    from diploid_agent.runtime.wake_queue import WakeQueue
    from diploid_agent.task.engine import TaskEngine


logger = logging.getLogger(__name__)

_T = TypeVar("_T", bound=BaseModel)

# Credential field-name suffixes masked by ``get_config`` — a new secret field
# named ``*_token`` / ``*_api_key`` / ``*_key`` / ``*_secret`` / ``*_password``
# is redacted structurally instead of requiring a list update.
_SECRET_FIELD_SUFFIXES: tuple[str, ...] = (
    "token",
    "api_key",
    "_key",
    "secret",
    "password",
    "webhook_url",
)
_SECRET_KV_LIST_KEYS: frozenset[str] = frozenset({"env", "headers"})
_SUPPORTED_UPDATE_CONFIG_KEYS: frozenset[str] = frozenset({"telegram", "plugins"})


def _redact_kv_list(items: list[Any]) -> list[Any]:
    """Redact values in ``KEY=VALUE`` / ``Name: Value`` lists while keeping names."""
    redacted: list[Any] = []
    for item in items:
        if not isinstance(item, str):
            redacted.append(item)
            continue
        if "=" in item:
            name, _ = item.split("=", 1)
            redacted.append(f"{name}=***")
        elif ":" in item:
            name, _ = item.split(":", 1)
            redacted.append(f"{name}: ***")
        else:
            redacted.append("***")
    return redacted


def _redact_secret_fields(node: Any) -> None:
    """Mask dict values whose key names look like credential fields."""
    if isinstance(node, dict):
        for key, value in node.items():
            if not isinstance(key, str):
                _redact_secret_fields(value)
                continue
            lower_key = key.lower()
            if lower_key.endswith(_SECRET_FIELD_SUFFIXES):
                node[key] = "***"
            elif lower_key in _SECRET_KV_LIST_KEYS:
                if isinstance(value, list):
                    node[key] = _redact_kv_list(value)
                elif isinstance(value, dict):
                    node[key] = {k: "***" for k in value}
            else:
                _redact_secret_fields(value)
    elif isinstance(node, list):
        for item in node:
            _redact_secret_fields(item)


class RuntimeConfigManager:
    """Live runtime configuration loading, updating, and persistence.

    Constructed early in ``AgentRuntime.__init__`` because
    ``_load_runtime_overrides`` must run before ``PluginManager`` and the
    service components read ``config.harness.*``; service deps therefore
    arrive as late-bound ``*_fn`` callables.
    """

    def __init__(
        self,
        *,
        config: Config,
        lock: threading.RLock,
        active_turns: dict[str, ActiveTurn],
        instance_id: str,
        instance_started_at: float,
        plan_manager_fn: Callable[[], PlanManager],
        event_bus_fn: Callable[[], EventBus],
        timer_service_fn: Callable[[], TimerService],
        task_engine_fn: Callable[[], TaskEngine],
        wake_queue_fn: Callable[[], WakeQueue],
        plugins_fn: Callable[[], PluginManager],
        runtime_plugins_fn: Callable[[], RuntimePlugins],
        context_builder_fn: Callable[[], ContextBuilder],
        recreate_notifier_fn: Callable[[], None],
        save_overrides_fn: Callable[[], bool],
    ) -> None:
        self.config = config
        self._lock = lock
        self._active_turns = active_turns
        self._instance_id = instance_id
        self._instance_started_at = instance_started_at
        self._plan_manager_fn = plan_manager_fn
        self._event_bus_fn = event_bus_fn
        self._timer_service_fn = timer_service_fn
        self._task_engine_fn = task_engine_fn
        self._wake_queue_fn = wake_queue_fn
        self._plugins_fn = plugins_fn
        self._runtime_plugins_fn = runtime_plugins_fn
        self._context_builder_fn = context_builder_fn
        self._recreate_notifier_fn = recreate_notifier_fn
        # Resolves ``runtime._save_runtime_overrides`` at call time so tests
        # monkeypatching the runtime delegate still apply.
        self._save_overrides_fn = save_overrides_fn
        self._runtime_overrides_path = (
            Path(config.harness.session_store_path).expanduser().parent / "runtime-overrides.yaml"
        )
        self._loaded_overrides: dict[str, Any] | None = None
        self._plugins_overridden: bool = False
        self._mesh_overridden: bool = False

    @property
    def _plan_manager(self) -> Any:
        return self._plan_manager_fn()

    @property
    def _event_bus(self) -> Any:
        return self._event_bus_fn()

    @property
    def _timer_service(self) -> Any:
        return self._timer_service_fn()

    @property
    def _task_engine(self) -> Any:
        return self._task_engine_fn()

    @property
    def _wake_queue(self) -> Any:
        return self._wake_queue_fn()

    @property
    def _plugins(self) -> Any:
        return self._plugins_fn()

    @property
    def _runtime_plugins(self) -> Any:
        return self._runtime_plugins_fn()

    @property
    def _context_builder(self) -> Any:
        return self._context_builder_fn()

    def get_status(self) -> RuntimeStatus:
        """Return the current runtime daemon status."""
        now = time.time()
        plans = self._plan_manager.list_plans()
        active_plans = [p.name for p in plans if p.status == PlanStatus.ACTIVE]
        return RuntimeStatus(
            instance_id=self._instance_id,
            started_at=self._instance_started_at,
            uptime_seconds=now - self._instance_started_at,
            event_bus_running=self._event_bus.running,
            timer_running=self._timer_service.running,
            task_engine_active=self._task_engine.is_running(),
            plan_count=len(plans),
            pending_wake_count=self._wake_queue.due_count(now=now),
            active_chat_count=len(self._active_turns),
            plan_active=bool(active_plans),
            active_plans=active_plans,
        )

    def get_task_config(self) -> TaskConfig:
        """Return the current live task configuration."""
        return self.config.harness.task

    def _update_config_section(
        self,
        current: _T,
        new: _T,
        *,
        success: str,
        post: Callable[[], None] | None = None,
        error: str = "Config updated in memory but persistence failed",
    ) -> str:
        """Apply a partial update to a config section and persist overrides."""
        with self._lock:
            merged = current.model_dump()
            for field in new.model_fields_set:
                merged[field] = getattr(new, field)
            validated = type(current).model_validate(merged)
            previous = {field: getattr(current, field) for field in new.model_fields_set}
            for field in new.model_fields_set:
                setattr(current, field, getattr(validated, field))
            if post is not None:
                try:
                    post()
                except Exception:
                    for field, value in previous.items():
                        setattr(current, field, value)
                    raise
            if not self._save_overrides_fn():
                for field, value in previous.items():
                    setattr(current, field, value)
                if post is not None:
                    try:
                        post()
                    except Exception:
                        logger.exception("Rollback post-hook failed after persistence failure")
                raise ConfigPersistenceError(error)
            return success

    def update_task_config(self, task_config: TaskConfig) -> str:
        """Update the live task configuration, resize the worker pool, and persist.

        Only the fields that were explicitly set on ``task_config`` are mutated,
        so partial updates (e.g., just ``workers``) do not clobber other live
        settings like ``acp_model`` or ``enabled_types``. The update is applied
        in-place on the existing ``TaskConfig`` so the ``TaskEngine`` and
        ``AgentRuntime`` share the same object.

        Raises:
            ConfigPersistenceError: If the in-memory update succeeds but the
                runtime-overrides file cannot be written.
        """
        return self._update_config_section(
            self.config.harness.task,
            task_config,
            success="Task config updated",
            post=self._task_engine.reconfigure,
            error="Task config updated in memory but persistence failed",
        )

    def _load_runtime_overrides(self) -> None:
        """Load persisted runtime config overrides."""
        if not self._runtime_overrides_path.exists():
            return
        try:
            data = yaml.safe_load(self._runtime_overrides_path.read_text(encoding="utf-8")) or {}
        except (OSError, ValueError, yaml.YAMLError):
            logger.exception(
                "Failed to load runtime overrides from %s", self._runtime_overrides_path
            )
            return
        if not isinstance(data, dict):
            logger.warning(
                "Runtime overrides file %s is not a dict; skipping", self._runtime_overrides_path
            )
            return
        self._loaded_overrides = data
        self._load_override("task", TaskConfig)
        self._load_override("waker", WakerConfig)
        self._load_override("timer", TimerConfig)
        self._load_override("notifications", NotificationsConfig)
        self._load_override("telegram", TelegramConfig)
        self._load_mesh_override(data.get("mesh"))
        self._load_plugins_override(data.get("plugins"))

    def _load_mesh_override(self, section: Any) -> None:
        """Load persisted mesh routing overrides (chat_map, chat_mapping, fallback_chat_id)."""
        if section is None:
            return
        if not isinstance(section, dict):
            logger.warning("Runtime overrides 'mesh' entry is not a dict; skipping")
            return
        allowed = {"chat_map", "chat_mapping", "fallback_chat_id"}
        filtered = {k: v for k, v in section.items() if k in allowed}
        if not filtered:
            return
        try:
            existing = self.config.harness.mesh
            merged = existing.model_dump()
            if "chat_map" in filtered:
                if not isinstance(filtered["chat_map"], dict):
                    raise TypeError("mesh.chat_map override must be a dict")
                merged["chat_map"] = {**merged.get("chat_map", {}), **filtered["chat_map"]}
            if "chat_mapping" in filtered:
                merged["chat_mapping"] = filtered["chat_mapping"]
            if "fallback_chat_id" in filtered:
                merged["fallback_chat_id"] = filtered["fallback_chat_id"]
            self.config.harness.mesh = MeshConfig(**merged)
            self._mesh_overridden = True
        except (ValueError, TypeError):
            logger.exception("Invalid mesh override in %s", self._runtime_overrides_path)

    def _load_override(self, key: str, model_cls: type) -> None:
        """Load one top-level override section if it is a valid mapping."""
        data = self._loaded_overrides
        if data is None:
            return
        section = data.get(key)
        if section is None:
            return
        if not isinstance(section, dict):
            logger.warning("Runtime overrides '%s' entry is not a dict; skipping", key)
            return
        try:
            existing = getattr(self.config.harness, key)
            if isinstance(existing, model_cls):
                # Merge the override values into the existing section so fields
                # that are missing from the runtime-overrides file keep the
                # defaults from harness.yaml. Re-validate to skip malformed
                # overrides just like a fresh model construction would.
                merged = {**existing.model_dump(), **section}
                setattr(self.config.harness, key, model_cls(**merged))
            else:
                setattr(self.config.harness, key, model_cls(**section))
        except (ValueError, TypeError):
            logger.exception("Invalid %s override in %s", key, self._runtime_overrides_path)

    def _load_plugins_override(self, section: Any) -> None:
        """Load the plugins override list, distinguishing ``None`` from ``[]``."""
        if section is None:
            return
        if not isinstance(section, list):
            logger.warning("Runtime overrides 'plugins' entry is not a list; skipping")
            return
        plugins: list[PluginConfig] = []
        for item in section:
            if not isinstance(item, dict):
                logger.warning("Runtime overrides 'plugins' item is not a dict; skipping")
                continue
            try:
                plugins.append(PluginConfig(**item))
            except (ValueError, TypeError):
                logger.exception("Invalid plugin override in %s", self._runtime_overrides_path)
        if not section or plugins:
            self._warn_shadowed_plugins(plugins)
            self.config.harness.plugins = plugins
            self._plugins_overridden = True

    def _warn_shadowed_plugins(self, override_plugins: list[PluginConfig]) -> None:
        """Warn when the overrides snapshot shadows harness.yaml plugin config.

        Unlike the merge-based section overrides, the plugins list REPLACES the
        yaml list wholesale, so a stale snapshot silently drops plugins or
        mcp_server env vars that were added to harness.yaml after the snapshot
        was written (the MESH_ALLOW_LOOPBACK regression, 2026-10-27). The guard
        below then fails closed and silent. Absence must be loud.
        """
        override_by_name = {p.name: p for p in override_plugins}
        for base in self.config.harness.plugins:
            over = override_by_name.get(base.name)
            if over is None:
                logger.warning(
                    "Runtime overrides plugin list omits '%s' declared in harness.yaml; "
                    "the overlay will shadow it entirely",
                    base.name,
                )
                continue
            base_env = (base.mcp_server.env if base.mcp_server else None) or []
            over_env = (over.mcp_server.env if over.mcp_server else None) or []
            dropped = sorted(
                {e.split("=", 1)[0] for e in base_env} - {e.split("=", 1)[0] for e in over_env}
            )
            if dropped:
                logger.warning(
                    "Runtime overrides for plugin '%s' drop mcp_server env var(s) %s "
                    "declared in harness.yaml — likely a stale snapshot; re-save "
                    "overrides or edit %s",
                    base.name,
                    dropped,
                    self._runtime_overrides_path,
                )

    def _save_runtime_overrides(self) -> bool:
        """Persist runtime config overrides to disk atomically."""
        with self._lock:
            try:
                self._runtime_overrides_path.parent.mkdir(parents=True, exist_ok=True)
                overrides: dict[str, Any] = {
                    "task": self.config.harness.task.model_dump(mode="json"),
                    "waker": self.config.harness.waker.model_dump(mode="json"),
                    "timer": self.config.harness.timer.model_dump(mode="json"),
                    "notifications": self.config.harness.notifications.model_dump(mode="json"),
                    "telegram": self.config.harness.telegram.model_dump(
                        mode="json", exclude={"token", "webhook_secret"}
                    ),
                }
                if self._mesh_overridden or (
                    isinstance(self._loaded_overrides, dict) and "mesh" in self._loaded_overrides
                ):
                    mesh = self.config.harness.mesh
                    overrides["mesh"] = {
                        "chat_map": dict(mesh.chat_map),
                        "chat_mapping": mesh.chat_mapping,
                        "fallback_chat_id": mesh.fallback_chat_id,
                    }
                if self._plugins_overridden or (
                    isinstance(self._loaded_overrides, dict) and "plugins" in self._loaded_overrides
                ):
                    overrides["plugins"] = [
                        p.model_dump(exclude_none=True, mode="json")
                        for p in self.config.harness.plugins
                    ]
                fd, tmp_name = tempfile.mkstemp(
                    prefix=f".{self._runtime_overrides_path.name}.",
                    suffix=".tmp",
                    dir=self._runtime_overrides_path.parent,
                )
                tmp_path = Path(tmp_name)
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as f:
                        f.write(
                            yaml.safe_dump(overrides, sort_keys=False, default_flow_style=False)
                        )
                        f.flush()
                        os.fsync(f.fileno())
                    atomic_replace(tmp_path, self._runtime_overrides_path)
                    fsync_dir(self._runtime_overrides_path.parent)
                finally:
                    tmp_path.unlink(missing_ok=True)
                return True
            except OSError:
                logger.exception(
                    "Failed to save runtime overrides to %s", self._runtime_overrides_path
                )
                return False

    def get_notifications_config(self) -> NotificationsConfig:
        """Return the current live notifications configuration."""
        return self.config.harness.notifications

    def update_notifications_config(self, notifications_config: NotificationsConfig) -> str:
        """Update the live notifications configuration and persist.

        Only explicitly set fields are mutated, so partial updates do not
        clobber other live settings. The notifier is recreated so changes take
        effect immediately.

        Raises:
            ConfigPersistenceError: If the in-memory update succeeds but the
                runtime-overrides file cannot be written.
        """
        return self._update_config_section(
            self.config.harness.notifications,
            notifications_config,
            success="Notifications config updated",
            post=self._recreate_notifier_fn,
            error="Notifications config updated in memory but persistence failed",
        )

    def get_timer_config(self) -> TimerConfig:
        """Return the current live timer configuration."""
        return self.config.harness.timer

    def update_timer_config(self, timer_config: TimerConfig) -> str:
        """Update the live timer configuration and persist.

        Only explicitly set fields are mutated, so partial updates do not
        clobber other live settings.

        Raises:
            ConfigPersistenceError: If the in-memory update succeeds but the
                runtime-overrides file cannot be written.
        """
        return self._update_config_section(
            self.config.harness.timer,
            timer_config,
            success="Timer config updated",
            error="Timer config updated in memory but persistence failed",
        )

    def get_waker_config(self) -> WakerConfig:
        """Return the current live waker configuration."""
        return self.config.harness.waker

    def update_waker_config(self, waker_config: WakerConfig) -> str:
        """Update the live waker configuration and persist.

        Only explicitly set fields are mutated, so partial updates do not
        clobber other live settings.

        Raises:
            ConfigPersistenceError: If the in-memory update succeeds but the
                runtime-overrides file cannot be written.
        """
        return self._update_config_section(
            self.config.harness.waker,
            waker_config,
            success="Waker config updated",
            error="Waker config updated in memory but persistence failed",
        )

    def get_telegram_config(self) -> TelegramConfig:
        """Return the current live Telegram configuration."""
        return self.config.harness.telegram

    def update_telegram_config(self, telegram_config: TelegramConfig) -> str:
        """Update the live Telegram configuration and persist.

        Only explicitly set fields are mutated, so partial updates do not
        clobber other live settings. The notifier is recreated so changes to
        the token or enabled flag take effect immediately.

        Raises:
            ConfigPersistenceError: If the in-memory update succeeds but the
                runtime-overrides file cannot be written.
        """
        return self._update_config_section(
            self.config.harness.telegram,
            telegram_config,
            success="Telegram config updated",
            post=self._recreate_notifier_fn,
            error="Telegram config updated in memory but persistence failed",
        )

    def get_plugins_config(self) -> list[PluginConfig]:
        """Return the current live plugin list."""
        return list(self.config.harness.plugins)

    def update_plugins_config(self, plugins: list[PluginConfig]) -> str:
        """Update the live plugin list and persist.

        Plugins are matched by name and only fields that were explicitly set in
        the request are mutated. New plugins are appended. The PluginManager is
        reconfigured with the merged list.

        Raises:
            ConfigPersistenceError: If the in-memory update succeeds but the
                runtime-overrides file cannot be written.
        """
        with self._lock:
            by_name: dict[str, PluginConfig] = {p.name: p for p in self.config.harness.plugins}
            for plugin in plugins:
                if plugin.name in by_name:
                    existing = by_name[plugin.name]
                    for field in plugin.model_fields_set:
                        setattr(existing, field, getattr(plugin, field))
                else:
                    by_name[plugin.name] = plugin
            merged = list(by_name.values())
            self.config.harness.plugins = merged
            self._plugins_overridden = True
            self._plugins.reconfigure(merged)
            self._runtime_plugins._register_plugin_mcp_servers()
            self._context_builder.plugin_manager = self._plugins
            if not self._save_overrides_fn():
                raise ConfigPersistenceError(
                    "Plugins config updated in memory but persistence failed"
                )
            return "Plugins config updated"

    def update_mesh_chat_map(
        self,
        chat_map: dict[str, str] | None = None,
        chat_mapping: Literal["per_sender", "single", "session"] | None = None,
        fallback_chat_id: str | None = None,
    ) -> dict:
        """Update the live mesh chat mapping and persist runtime overrides."""
        with self._lock:
            mesh = self.config.harness.mesh
            if chat_map is not None:
                mesh.chat_map.update(chat_map)
            if chat_mapping is not None:
                mesh.chat_mapping = chat_mapping
            if fallback_chat_id is not None:
                mesh.fallback_chat_id = fallback_chat_id
            self._mesh_overridden = True
            if not self._save_overrides_fn():
                raise ConfigPersistenceError(
                    "Mesh chat map updated in memory but persistence failed"
                )
            return self.get_config()

    def get_config(self) -> dict[str, Any]:
        """Return the current live runtime configuration (excluding secrets)."""
        with self._lock:
            data = self.config.model_dump(mode="json", exclude={"secrets"})
            _redact_secret_fields(data)
            return data

    def update_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        """Apply a partial runtime configuration update.

        Supported top-level keys: ``telegram`` and ``plugins``. Unknown
        top-level keys raise ``ValueError``. The updated live configuration is
        returned.

        Raises:
            ValueError: If ``patch`` contains unsupported top-level keys or
                invalid section values.
            ConfigPersistenceError: If the in-memory update succeeds but the
                runtime-overrides file cannot be written.
        """
        unknown = sorted(set(patch.keys()) - _SUPPORTED_UPDATE_CONFIG_KEYS)
        if unknown:
            raise ValueError(f"Unknown config section(s): {', '.join(unknown)}")
        with self._lock:
            telegram_cfg = TelegramConfig(**patch["telegram"]) if "telegram" in patch else None
            plugins_cfg = (
                [PluginConfig(**p) for p in patch["plugins"]] if "plugins" in patch else None
            )
            if telegram_cfg is not None:
                self.update_telegram_config(telegram_cfg)
            if plugins_cfg is not None:
                self.update_plugins_config(plugins_cfg)
            return self.get_config()
