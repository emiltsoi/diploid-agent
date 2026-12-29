"""State plugin manager: load, dispatch, and lifecycle."""

from __future__ import annotations

import importlib
import importlib.util
import logging
import re
import sys
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Any

from diploid_agent.config import PluginConfig
from diploid_agent.dispatch import DispatchStore
from diploid_agent.plugins.base import StatePlugin
from diploid_agent.plugins.broken import FailedPlugin
from diploid_agent.plugins.hooks import PluginHooks
from diploid_agent.runtime.plugin_runtime import PluginRuntime

logger = logging.getLogger(__name__)


def _concise_error(error: Any, max_len: int = 240) -> str:
    """Return a single-line error summary without multi-line tracebacks."""
    text = str(error or "").strip()
    if not text:
        return ""
    if "Traceback (most recent call last):" in text:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        text = lines[-1] if lines else text
    else:
        text = " ".join(text.splitlines())
    if len(text) > max_len:
        return text[: max_len - 3] + "..."
    return text


def _sanitize_health_details(payload: dict[str, Any]) -> dict[str, Any]:
    """Copy a plugin health payload while stripping raw tracebacks."""
    cleaned: dict[str, Any] = {}
    for key, value in payload.items():
        if isinstance(value, str) and "Traceback (most recent call last):" in value:
            cleaned[key] = _concise_error(value)
        elif isinstance(value, dict):
            cleaned[key] = _sanitize_health_details(value)
        else:
            cleaned[key] = value
    return cleaned


class PluginManager:
    """Owns all enabled per-chat state plugins."""

    def __init__(
        self,
        plugins: list[PluginConfig],
        sessions_root: Path,
        instance_id: str,
        instance_started_at: float,
        dispatch_store: DispatchStore | None = None,
        runtime: PluginRuntime | None = None,
        incident_store: Any | None = None,
    ) -> None:
        self._sessions_root = sessions_root
        self._instance_id = instance_id
        self._instance_started_at = instance_started_at
        self._dispatch_store = dispatch_store
        self._runtime: PluginRuntime | None = runtime
        self._incident_store = incident_store
        self._instances: dict[str, dict[str, StatePlugin]] = defaultdict(dict)
        self._config_history: list[list[PluginConfig]] = []
        # Bumped whenever a chat's effective enabled-plugin set can change
        # (reconfigure, rollback, disable, per-chat override); PluginHooks
        # caches resolved config lists against it.
        self._generation = 0
        self._hooks = PluginHooks(self)
        self.reconfigure(plugins)

    def _record_incident(
        self,
        plugin: str,
        phase: str,
        error: str,
        action: str = "",
        chat_id: str = "",
    ) -> None:
        if self._incident_store is not None:
            self._incident_store.record(
                plugin=plugin,
                chat_id=chat_id or "",
                phase=phase,
                error=error,
                action=action,
            )

    def reconfigure(self, plugins: list[PluginConfig]) -> None:
        """Replace the active plugin list, stop all cached instances, and snapshot.

        Existing on-disk state is preserved; plugins are lazily reloaded on the
        next turn that needs them.  Every cached instance is stop()ed first —
        including still-enabled plugins, which are recycled so they pick up the
        new config — otherwise reconfigure would orphan live instances.
        """
        new_plugins = [p for p in plugins if p.name]

        # Stop every cached instance; retained plugins get a fresh instance on
        # next use, removed/disabled ones are gone for good.
        for chat_id, cache in list(self._instances.items()):
            for name in list(cache.keys()):
                plugin = cache.pop(name, None)
                if not isinstance(plugin, FailedPlugin):
                    try:
                        plugin.stop()
                    except Exception:
                        logger.exception("stop() failed for plugin %s", name)
                        self._record_incident(
                            plugin=name,
                            phase="lifecycle",
                            error=traceback.format_exc(),
                            action="failed_plugin",
                            chat_id=chat_id,
                        )

        self._plugins = sorted(new_plugins, key=lambda p: p.prompt_order)
        self._instances.clear()
        self._hooks.clear_cache()
        self._generation += 1
        self._snapshot_config(self._plugins)

    def _snapshot_config(self, plugins: list[PluginConfig]) -> None:
        """Store a deep copy of the current plugin list."""
        self._config_history.append(
            [PluginConfig(**p.model_dump(exclude_none=False)) for p in plugins]
        )
        if len(self._config_history) > 10:
            self._config_history.pop(0)

    def add_plugin(self, config: PluginConfig) -> str:
        """Append a new plugin to the live config."""
        if not config.name:
            raise ValueError("Plugin must have a name")
        if any(p.name == config.name for p in self._plugins):
            raise ValueError(f"Plugin {config.name} already exists")
        self._plugins.append(config)
        self._plugins.sort(key=lambda p: p.prompt_order)
        self._generation += 1
        self._snapshot_config(self._plugins)
        return f"Plugin {config.name} added"

    def remove_plugin(self, name: str) -> str:
        """Remove a plugin from the live config and stop all its instances."""
        cfg = next((p for p in self._plugins if p.name == name), None)
        if cfg is None:
            raise ValueError(f"Unknown plugin: {name}")
        self._plugins = [p for p in self._plugins if p.name != name]
        for chat_id, cache in list(self._instances.items()):
            plugin = cache.pop(name, None)
            if plugin is not None and not isinstance(plugin, FailedPlugin):
                try:
                    plugin.stop()
                except Exception:
                    logger.exception("stop() failed for plugin %s", name)
                    self._record_incident(
                        plugin=name,
                        phase="lifecycle",
                        error=traceback.format_exc(),
                        action="failed_plugin",
                        chat_id=chat_id,
                    )
        self._generation += 1
        self._snapshot_config(self._plugins)
        return f"Plugin {name} removed"

    def toggle_plugin(self, name: str, enabled: bool) -> str:
        """Toggle a plugin on or off globally."""
        cfg = next((p for p in self._plugins if p.name == name), None)
        if cfg is None:
            raise ValueError(f"Unknown plugin: {name}")
        cfg.enabled = enabled
        if not enabled:
            for chat_id, cache in list(self._instances.items()):
                plugin = cache.pop(name, None)
                if plugin is not None and not isinstance(plugin, FailedPlugin):
                    try:
                        plugin.stop()
                    except Exception:
                        logger.exception("stop() failed for plugin %s", name)
                        self._record_incident(
                            plugin=name,
                            phase="lifecycle",
                            error=traceback.format_exc(),
                            action="failed_plugin",
                            chat_id=chat_id,
                        )
        self._generation += 1
        self._snapshot_config(self._plugins)
        return f"Plugin {name} {'enabled' if enabled else 'disabled'}"

    def rollback(self, steps: int = 1) -> str:
        """Restore the plugin list to an earlier snapshot.

        Only the global plugin list is restored — per-chat
        ``plugin_overrides`` on SessionRecord are not part of the
        snapshots and stay untouched; overrides that still mask the
        restored state are named in the returned message.
        """
        if steps < 1:
            raise ValueError("steps must be >= 1")
        if len(self._config_history) < steps + 1:
            raise ValueError("No earlier configuration to roll back to")
        # Recycle instances for any plugin removed, disabled, or whose config changed.
        previous_by_name = {p.name: p.model_dump(exclude_none=False) for p in self._plugins}
        target = self._config_history[-(steps + 1)]
        target_by_name = {p.name: p.model_dump(exclude_none=False) for p in target}
        to_recycle = {
            name
            for name in set(previous_by_name) | set(target_by_name)
            if name not in target_by_name
            or not target_by_name[name].get("enabled", False)
            or previous_by_name.get(name) != target_by_name.get(name)
        }
        for name in to_recycle:
            for chat_id, cache in list(self._instances.items()):
                plugin = cache.pop(name, None)
                if plugin is not None and not isinstance(plugin, FailedPlugin):
                    try:
                        plugin.stop()
                    except Exception:
                        logger.exception("stop() failed during rollback for plugin %s", name)
                        self._record_incident(
                            plugin=name,
                            phase="rollback",
                            error=traceback.format_exc(),
                            action="failed_plugin",
                            chat_id=chat_id,
                        )
        self._plugins = [PluginConfig(**p.model_dump()) for p in target]
        self._generation += 1
        # Replace the history tail with the restored config so the next snapshot is clean.
        self._config_history = self._config_history[: -(steps + 1)]
        self._snapshot_config(self._plugins)
        masked = self._masking_overrides()
        suffix = f"; per-chat overrides still active: {masked}" if masked else ""
        return f"Rolled back {steps} plugin configuration(s){suffix}"

    def _masking_overrides(self) -> str:
        """Per-chat overrides whose value differs from the restored global state."""
        if self._runtime is None:
            return ""
        global_enabled = {p.name: p.enabled for p in self._plugins}
        notes: list[str] = []
        for chat_id in sorted(self._instances):
            record = self._runtime.active_record(chat_id)
            if record is None or not record.plugin_overrides:
                continue
            masked = sorted(
                name
                for name, enabled in record.plugin_overrides.items()
                if name in global_enabled and enabled != global_enabled[name]
            )
            if masked:
                notes.append(f"{chat_id} ({', '.join(masked)})")
        return ", ".join(notes)

    def stop_all(self) -> None:
        """Stop every plugin instance and release all caches."""
        for chat_id, cache in list(self._instances.items()):
            for name, plugin in list(cache.items()):
                if not isinstance(plugin, FailedPlugin):
                    try:
                        plugin.stop()
                    except Exception:
                        logger.exception("stop() failed for plugin %s", name)
                        self._record_incident(
                            plugin=name,
                            phase="lifecycle",
                            error=traceback.format_exc(),
                            action="failed_plugin",
                            chat_id=chat_id,
                        )
        self._instances.clear()
        self._hooks.clear_cache()

    def _get_or_create(self, chat_id: str, config: PluginConfig) -> StatePlugin:
        cache = self._instances[chat_id]
        if config.name not in cache:
            try:
                plugin = self._load_plugin(config, chat_id)
            except Exception:
                logger.exception("Failed to load plugin %s", config.name)
                self._record_incident(
                    plugin=config.name,
                    phase="lifecycle",
                    error=traceback.format_exc(),
                    action="failed_plugin",
                    chat_id=chat_id,
                )
                plugin = FailedPlugin(
                    config,
                    chat_id,
                    self._sessions_root,
                    runtime=self._runtime,
                    error=traceback.format_exc(),
                )
            cache[config.name] = plugin
            if not isinstance(plugin, FailedPlugin):
                try:
                    plugin.start()
                except Exception:
                    tb = traceback.format_exc()
                    logger.exception("start() failed for plugin %s", config.name)
                    self._record_incident(
                        plugin=config.name,
                        phase="lifecycle",
                        error=tb,
                        action="failed_plugin",
                        chat_id=chat_id,
                    )
                    try:
                        plugin.stop()
                    except Exception:
                        logger.exception(
                            "stop() cleanup failed after start() failure for plugin %s",
                            config.name,
                        )
                    cache[config.name] = FailedPlugin(
                        config,
                        chat_id,
                        self._sessions_root,
                        runtime=self._runtime,
                        error=tb,
                    )
        return cache[config.name]

    _MODULE_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")

    @staticmethod
    def validate_module(module: str | None) -> None:
        """Validate a plugin module name without instantiating it.

        Raises ValueError for unsafe names and ImportError if the module cannot
        be loaded or does not expose a ``Plugin`` class.
        """
        if not module:
            return
        if not PluginManager._MODULE_NAME_RE.match(module) or ".." in module:
            raise ValueError(f"Invalid or unsafe plugin module name: {module}")
        spec = importlib.util.find_spec(module)
        if spec is None or spec.origin is None or spec.origin in ("built-in", "frozen"):
            raise ImportError(f"Plugin module {module} cannot be loaded or is not a file")
        mod = importlib.import_module(module)
        if not hasattr(mod, "Plugin"):
            raise ImportError(f"Plugin module {module} must expose a 'Plugin' class")

    def validate_all(self) -> list[str]:
        """Return names of plugins whose module cannot be loaded."""
        failed: list[str] = []
        for cfg in self._plugins:
            if cfg.module:
                try:
                    self.validate_module(cfg.module)
                except Exception:
                    logger.exception("Validation failed for plugin %s", cfg.name)
                    self._record_incident(
                        plugin=cfg.name,
                        phase="startup",
                        error=traceback.format_exc(),
                        action="validation_failed",
                    )
                    failed.append(cfg.name)
        return failed

    def disable_plugins(self, names: set[str]) -> None:
        """Disable the named plugins and snapshot the new config."""
        for cfg in self._plugins:
            if cfg.name in names:
                cfg.enabled = False
        self._generation += 1
        self._snapshot_config(self._plugins)

    def plugin_health(self, chat_id: str | None = None) -> list[dict[str, Any]]:
        if chat_id is None:
            return self.plugin_health_summary()
        results = []
        for cfg in self._plugins:
            if not self._is_enabled_for(chat_id, cfg):
                continue
            plugin = self._instances.get(chat_id, {}).get(cfg.name)
            if plugin is None:
                results.append(
                    {"name": cfg.name, "healthy": True, "details": {"status": "not_started"}}
                )
                continue
            if isinstance(plugin, FailedPlugin):
                results.append(
                    {
                        "name": cfg.name,
                        "healthy": False,
                        "error": _concise_error(plugin.error),
                    }
                )
            else:
                try:
                    h = plugin.health()
                except Exception as exc:
                    logger.exception("health() failed for plugin %s", cfg.name)
                    self._record_incident(
                        plugin=cfg.name,
                        phase="health",
                        error=traceback.format_exc(),
                        action="failed_plugin",
                        chat_id=chat_id,
                    )
                    h = {"healthy": False, "error": str(exc)}
                if h is None:
                    healthy = True
                    details: dict[str, Any] | None = None
                elif not isinstance(h, dict):
                    healthy = False
                    details = {"healthy": False, "error": "invalid health payload"}
                else:
                    healthy = bool(h.get("healthy", True))
                    details = _sanitize_health_details(h)
                results.append(
                    {
                        "name": cfg.name,
                        "healthy": healthy,
                        "details": details,
                    }
                )
        return results

    def plugin_health_summary(self) -> list[dict[str, Any]]:
        """Aggregate plugin health across all active chats in ``self._instances``."""
        results: list[dict[str, Any]] = []
        for cfg in self._plugins:
            instances = [
                (cid, cache[cfg.name])
                for cid, cache in list(self._instances.items())
                if cfg.name in cache and self._is_enabled_for(cid, cfg)
            ]
            if not cfg.enabled and not instances:
                continue
            if not instances:
                results.append(
                    {
                        "name": cfg.name,
                        "healthy": True,
                        "details": {"status": "not_started", "active_chats": 0},
                    }
                )
                continue

            active_chats = len(instances)
            failed_chats = 0
            unhealthy_chats = 0
            errors: list[str] = []

            for cid, plugin in instances:
                if isinstance(plugin, FailedPlugin):
                    failed_chats += 1
                    unhealthy_chats += 1
                    err = _concise_error(plugin.error)
                    if err:
                        errors.append(err)
                    continue
                try:
                    h = plugin.health()
                except Exception as exc:
                    logger.exception("health() failed for plugin %s (chat %s)", cfg.name, cid)
                    self._record_incident(
                        plugin=cfg.name,
                        phase="health",
                        error=traceback.format_exc(),
                        action="failed_plugin",
                        chat_id=cid,
                    )
                    unhealthy_chats += 1
                    err = _concise_error(exc)
                    if err:
                        errors.append(err)
                    continue
                if h is None:
                    continue
                if not isinstance(h, dict):
                    unhealthy_chats += 1
                    errors.append("invalid health payload")
                    continue
                if not bool(h.get("healthy", True)):
                    unhealthy_chats += 1
                    err = _concise_error(h.get("error", ""))
                    if err:
                        errors.append(err)

            if unhealthy_chats > 0:
                details: dict[str, Any] = {
                    "status": "degraded",
                    "active_chats": active_chats,
                    "unhealthy_chats": unhealthy_chats,
                    "failed_chats": failed_chats,
                }
                entry: dict[str, Any] = {
                    "name": cfg.name,
                    "healthy": False,
                    "details": details,
                }
                if errors:
                    summary = "; ".join(dict.fromkeys(errors))[:300]
                    details["error"] = summary
                    entry["error"] = summary
                results.append(entry)
            else:
                results.append(
                    {
                        "name": cfg.name,
                        "healthy": True,
                        "details": {"status": "running", "active_chats": active_chats},
                    }
                )
        return results

    def validate_contract(self, module: str) -> list[str]:
        """Return contract violations for a plugin module without instantiating it."""
        try:
            mod = importlib.import_module(module)
        except Exception as exc:  # noqa: BLE001
            return [f"Failed to import {module}: {exc}"]
        if not hasattr(mod, "Plugin"):
            return [f"Module {module} must expose a 'Plugin' class"]
        return []

    def _load_plugin(self, config: PluginConfig, chat_id: str) -> StatePlugin:
        if config.module:
            self.validate_module(config.module)
            module = importlib.import_module(config.module)
            return module.Plugin(config, chat_id, self._sessions_root, self._runtime)

        from diploid_agent.plugins.json_state import JsonStatePlugin

        return JsonStatePlugin(config, chat_id, self._sessions_root, self._runtime)

    def control_plane_state_changed(self) -> None:
        """Invalidate per-chat enabled-plugin caches after control-plane inheritance changes."""
        self._generation += 1

    def _is_enabled_for(self, chat_id: str, config: PluginConfig) -> bool:
        record = None
        if self._runtime is not None:
            control_plane_record = getattr(self._runtime, "control_plane_record", None)
            if callable(control_plane_record):
                record = control_plane_record(chat_id)
            else:
                record = self._runtime.active_record(chat_id)
        if record and record.plugin_overrides and config.name in record.plugin_overrides:
            return record.plugin_overrides[config.name]
        return config.enabled

    def _plugins_for(self, chat_id: str) -> list[StatePlugin]:
        return self._hooks._plugins_for(chat_id)

    def set_plugin_enabled(self, chat_id: str, name: str, enabled: bool) -> str:
        record = self._runtime.active_record(chat_id) if self._runtime else None
        if record is None:
            return f"No active session for {chat_id}"
        if record.plugin_overrides is None:
            record.plugin_overrides = {}
        record.plugin_overrides[name] = enabled
        self._runtime.append_record(record)
        self._generation += 1
        instance = self._instances[chat_id].pop(name, None)
        if instance is not None and not isinstance(instance, FailedPlugin):
            try:
                instance.stop()
            except Exception:
                logger.exception("stop() failed for plugin %s", name)
                self._record_incident(
                    plugin=name,
                    phase="lifecycle",
                    error=traceback.format_exc(),
                    action="failed_plugin",
                    chat_id=chat_id,
                )
        return f"Plugin {name} {'enabled' if enabled else 'disabled'}"

    def list_plugin_status(self, chat_id: str) -> list[dict[str, Any]]:
        result = []
        for cfg in self._plugins:
            enabled = self._is_enabled_for(chat_id, cfg)
            instance = self._instances.get(chat_id, {}).get(cfg.name)
            failed = isinstance(instance, FailedPlugin)
            result.append(
                {
                    "name": cfg.name,
                    "enabled": enabled,
                    "module": cfg.module,
                    "prompt_slot": cfg.prompt_slot,
                    "state_file": cfg.state_file,
                    "failed": failed,
                }
            )
        return result

    def reload_plugin(self, chat_id: str, name: str) -> str:
        """Hot-swap a plugin: reload its module tree, then recycle instances.

        ``chat_id`` is accepted for call-site compatibility; a module reload
        changes the code for every chat, so instances are recycled for all
        chats. The module tree is reloaded *before* any instance is dropped,
        so a broken edit raises here and leaves the running instances
        untouched.
        """
        cfg = next((p for p in self._plugins if p.name == name), None)
        if cfg is None:
            return f"Unknown plugin: {name}"
        if cfg.module:
            reloaded = self._deep_reload(cfg.module)
            if not hasattr(reloaded, "Plugin"):
                raise ImportError(f"Plugin module {cfg.module} must expose a 'Plugin' class")
        for cid, cache in list(self._instances.items()):
            plugin = cache.pop(name, None)
            if plugin is not None and not isinstance(plugin, FailedPlugin):
                try:
                    plugin.stop()
                except Exception:
                    logger.exception("stop() failed for plugin %s during reload", name)
                    self._record_incident(
                        plugin=name,
                        phase="lifecycle",
                        error=traceback.format_exc(),
                        action="failed_plugin",
                        chat_id=cid,
                    )
        return f"Plugin {name} reloaded"

    @staticmethod
    def _deep_reload(module_name: str) -> Any:
        """Reload ``module_name`` and its already-imported submodules, deepest first.

        Plain ``importlib.reload`` on a package only re-executes ``__init__.py``;
        a ``from .impl import Plugin`` there still binds the stale submodule
        cached in ``sys.modules``. Reloading the subtree first makes the
        package rebind the fresh code. Deleted submodules are skipped, and
        ``sys.modules`` entries (plus module dicts) are restored on failure so
        partial reloads never corrupt the running plugin.
        """
        prefix = module_name + "."
        snapshot: dict[str, tuple[Any, dict[str, Any]]] = {
            mod_name: (mod, mod.__dict__.copy())
            for mod_name, mod in list(sys.modules.items())
            if (mod_name == module_name or mod_name.startswith(prefix)) and mod is not None
        }
        try:
            module = importlib.import_module(module_name)
            submodules = sorted(
                (
                    (mod_name, mod)
                    for mod_name, mod in list(sys.modules.items())
                    if mod_name.startswith(prefix)
                    and mod is not None
                    and getattr(mod, "__file__", None) is not None
                ),
                key=lambda item: item[0].count("."),
                reverse=True,
            )
            for mod_name, mod in submodules:
                mod_file = getattr(mod, "__file__", None)
                if mod_file and not Path(mod_file).exists():
                    logger.info("Skipping deleted plugin submodule during reload: %s", mod_name)
                    sys.modules.pop(mod_name, None)
                    continue
                importlib.reload(mod)
            # Drop stale non-metadata bindings before reloading the entry module
            # so a removed ``Plugin`` attribute cannot survive in ``__dict__``;
            # ``snapshot`` restores the full dict if reload fails.
            module.__dict__.pop("Plugin", None)
            reloaded = importlib.reload(module)
            if not hasattr(reloaded, "Plugin"):
                raise ImportError(f"Plugin module {module_name} must expose a 'Plugin' class")
            return reloaded
        except Exception:
            for mod_name in list(sys.modules):
                if (mod_name == module_name or mod_name.startswith(prefix)) and (
                    mod_name not in snapshot
                ):
                    sys.modules.pop(mod_name, None)
            for mod_name, (mod, saved_dict) in snapshot.items():
                mod.__dict__.clear()
                mod.__dict__.update(saved_dict)
                sys.modules[mod_name] = mod
            raise

    def load_errors(self, chat_id: str) -> list[dict[str, str]]:
        errors: list[dict[str, str]] = []
        for cfg in self._plugins:
            if cfg.name in self._instances.get(chat_id, {}):
                plugin = self._instances[chat_id][cfg.name]
                if isinstance(plugin, FailedPlugin) and plugin.error:
                    errors.append({"name": cfg.name, "error": plugin.error})
        return errors

    # ---------------------------------------------------------------- hook dispatch
    #
    # Hook fan-out and consult dispatch live in ``PluginHooks``
    # (plugins/hooks.py). Every name in ``_HOOK_DELEGATES`` forwards to the
    # same-named ``PluginHooks`` method via ``__getattr__``, so delegates
    # expose the real signatures and adding a hook is a table entry.

    _HOOK_DELEGATES: frozenset[str] = frozenset(
        {
            "on_waking",
            "fill_prompt_slots",
            "mcp_server_configs",
            "default_skill_names",
            "default_mcp_names",
            "durable_files",
            "event",
            "memory_items",
            "on_turn_end",
            "on_external_turns",
            "on_sleeping",
            "on_shutdown",
            "before_turn",
            "before_format_user_message",
            "before_build_prompt",
            "after_prompt_built",
            "before_engine_call",
            "after_engine_call",
            "before_record_turn",
            "after_turn",
            "on_turn_error",
            "on_partial",
            "on_dispatch",
            "on_event",
            "on_idle",
            "before_session_archive",
            "before_session_clear",
            "before_session_start",
            "after_session_active",
            "before_dispatch",
            "after_dispatch",
            "before_dispatch_continue",
            "after_dispatch_continue",
            "on_chat_memory_transition",
            "on_persona_memory_transition",
            "after_first_prompt_built",
            "before_skill_enabled",
            "after_skill_enabled",
            "before_skill_disabled",
            "after_skill_disabled",
            "before_mcp_enabled",
            "after_mcp_enabled",
            "before_mcp_disabled",
            "after_mcp_disabled",
            "before_retain",
            "after_retain",
            "before_promote",
            "after_promote",
        }
    )

    def __getattr__(self, name: str) -> Any:
        if name in self._HOOK_DELEGATES:
            return getattr(self._hooks, name)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")
