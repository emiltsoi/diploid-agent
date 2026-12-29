"""RuntimePlugins: plugin lifecycle, sandbox, and incident helpers."""

from __future__ import annotations

import json as _json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

from diploid_agent._compat import (
    atomic_replace,
    kill_process_tree,
    subprocess_session_kwargs,
)
from diploid_agent.config import Config, PluginConfig
from diploid_agent.locking import locked
from diploid_agent.models import ChatResult

_SANDBOX_SCRUBBED_ENV = frozenset(
    {
        "WINDSURF_API_KEY",
        "ACP_API_KEY",
        "HARNESS_API_KEY",
        "TELEGRAM_BOT_TOKEN",
        "HINDSIGHT_API_KEY",
    }
)


def _is_safe_state_filename(filename: str) -> bool:
    return bool(
        filename
        and filename != "."
        and "\x00" not in filename
        and "/" not in filename
        and "\\" not in filename
        and ".." not in filename
        and not Path(filename).is_absolute()
    )


def _atomic_copy2(src: Path, dst: Path) -> None:
    """Atomically copy ``src`` to ``dst`` while preserving metadata/mtime."""
    fd, tmp_name = tempfile.mkstemp(dir=dst.parent, prefix=f".{dst.name}.", suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        shutil.copy2(src, tmp_path)
        atomic_replace(tmp_path, dst)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


if TYPE_CHECKING:
    from collections.abc import Callable

    from diploid_agent.acp_client.lifecycle import AcpLifecycleLog
    from diploid_agent.context import ContextBuilder
    from diploid_agent.plugin_incidents import PluginIncidentStore
    from diploid_agent.plugins.manager import PluginManager
    from diploid_agent.runtime.config_manager import RuntimeConfigManager
    from diploid_agent.runtime.store import ChatSessionStore


class RuntimePlugins:
    """Plugin lifecycle, sandbox, and incident helpers for AgentRuntime."""

    def __init__(
        self,
        *,
        plugins: PluginManager,
        incidents: PluginIncidentStore,
        config_manager: RuntimeConfigManager,
        lock: threading.RLock,
        config: Config,
        chat_store: ChatSessionStore,
        lifecycle_log: AcpLifecycleLog | None,
        context_builder_fn: Callable[[], ContextBuilder],
    ) -> None:
        self._plugins = plugins
        self._incidents = incidents
        self._config_manager = config_manager
        self._lock = lock
        self.config = config
        self._chat_store = chat_store
        self._lifecycle_log = lifecycle_log
        # Late-bound: ContextBuilder is constructed after this component.
        self._context_builder_fn = context_builder_fn
        self._plugin_mcp_server_names: set[str] = set()

    @property
    def context_builder(self) -> ContextBuilder:
        return self._context_builder_fn()

    _BODY_STATE_FILES = ("chat_body_state.json", "body_state.json", "body.json")

    @locked
    def _snapshot_plugin_states(self, chat_id: str) -> None:
        """Snapshot durable plugin and body state files before a transport restart."""
        chat_dir = self._chat_store.chat_dir(chat_id)
        snapshot_dir = chat_dir / ".snapshots"
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        resolved_chat = chat_dir.resolve()
        resolved_snap = snapshot_dir.resolve()

        files = set(self._plugins.durable_files())
        files.update(self._BODY_STATE_FILES)

        for filename in files:
            if not _is_safe_state_filename(filename):
                continue
            src = chat_dir / filename
            if not src.resolve().is_relative_to(resolved_chat):
                continue
            if src.exists():
                dst = snapshot_dir / f"{filename}.snapshot"
                if not dst.resolve().is_relative_to(resolved_snap):
                    continue
                _atomic_copy2(src, dst)

    @locked
    def _restore_plugin_states(self, chat_id: str) -> None:
        """Restore durable plugin and body state files after a transport wake.

        Snapshots are only a crash guard: they are taken on restart-first paths
        but restore used to run on every wake, so a stale snapshot could silently
        roll back newer live writes (observed in production:
        ``chat_working_memory.json`` edits reverted by a ~5h-old snapshot).
        ``copy2`` preserves the *source* mtime, so comparing snapshot vs live
        mtime tells us which copy holds newer content:

        - live file missing            -> restore (state would otherwise be lost)
        - snapshot newer than live     -> restore (live lost post-snapshot writes)
        - live as new or newer         -> keep live (it has post-snapshot writes)
        - file not in the durable set  -> skip (frozen snapshot of a retired file)
        """
        chat_dir = self._chat_store.chat_dir(chat_id)
        snapshot_dir = chat_dir / ".snapshots"
        if not snapshot_dir.exists():
            return
        resolved_chat = chat_dir.resolve()
        resolved_snap = snapshot_dir.resolve()

        durable = set(self._plugins.durable_files())
        durable.update(self._BODY_STATE_FILES)

        applied: list[str] = []
        skipped: dict[str, str] = {}
        for snapshot in snapshot_dir.glob("*.snapshot"):
            filename = snapshot.stem
            if not _is_safe_state_filename(filename):
                skipped[filename] = "unsafe_path"
                continue
            if filename not in durable:
                skipped[filename] = "not_durable"
                continue
            if not snapshot.resolve().is_relative_to(resolved_snap):
                skipped[filename] = "unsafe_path"
                continue
            original = chat_dir / filename
            if not original.resolve().is_relative_to(resolved_chat):
                skipped[filename] = "unsafe_path"
                continue
            if original.exists():
                live_mtime = original.stat().st_mtime
                snap_mtime = snapshot.stat().st_mtime
                if live_mtime >= snap_mtime:
                    skipped[filename] = "live_newer"
                    continue
            _atomic_copy2(snapshot, original)
            applied.append(filename)

        if self._lifecycle_log is not None and (applied or skipped):
            self._lifecycle_log.write(
                "plugins.state_restore",
                chat_id=chat_id,
                detail={"applied": applied, "skipped": skipped},
            )

    def _register_plugin_mcp_servers(self) -> None:
        """Append plugin MCP server configs to the harness config before McpManager sees it."""
        active_plugin_servers = self._plugins.mcp_server_configs()
        active_names = {s.name for s in active_plugin_servers}
        stale = self._plugin_mcp_server_names - active_names

        kept: list[Any] = []
        replaced: set[str] = set()
        for server in self.config.harness.mcp.servers:
            if server.name in stale:
                # This server was provided by a plugin that is now disabled or removed.
                continue
            if server.name in active_names:
                # Replace in place so updates to args/env are picked up.
                for ps in active_plugin_servers:
                    if ps.name == server.name:
                        kept.append(ps)
                        replaced.add(ps.name)
                        break
                else:
                    kept.append(server)
            else:
                # Static or otherwise non-plugin server; preserve it.
                kept.append(server)

        # Append any brand-new plugin servers.
        for ps in active_plugin_servers:
            if ps.name not in replaced:
                kept.append(ps)

        self.config.harness.mcp.servers = kept
        self._plugin_mcp_server_names = active_names

    @locked
    def plugin_event(
        self,
        chat_id: str,
        plugin: str,
        *,
        event: str | None = None,
        raw_args: str | None = None,
        **params: Any,
    ) -> ChatResult:
        """Dispatch an event to a state plugin and wrap the reply in a ChatResult."""
        reply = self._plugins.event(chat_id, plugin, event=event, raw_args=raw_args, **params)
        return ChatResult(reply=reply)

    @locked
    def plugin_list(self, chat_id: str) -> list[dict[str, Any]]:
        return self._plugins.list_plugin_status(chat_id)

    @locked
    def plugin_set_enabled(self, chat_id: str, name: str, enabled: bool) -> ChatResult:
        return ChatResult(reply=self._plugins.set_plugin_enabled(chat_id, name, enabled))

    @locked
    def plugin_reload(self, chat_id: str, name: str) -> ChatResult:
        return ChatResult(reply=self._plugins.reload_plugin(chat_id, name))

    @locked
    def plugin_add(self, config: PluginConfig) -> ChatResult:
        result = self._plugins.add_plugin(config)
        self.config.harness.plugins = self._plugins._plugins
        self._config_manager._plugins_overridden = True
        self._register_plugin_mcp_servers()
        self.context_builder.plugin_manager = self._plugins
        self._config_manager._save_runtime_overrides()
        return ChatResult(reply=result)

    @locked
    def plugin_remove(self, name: str) -> ChatResult:
        result = self._plugins.remove_plugin(name)
        self.config.harness.plugins = self._plugins._plugins
        self._config_manager._plugins_overridden = True
        self._register_plugin_mcp_servers()
        self.context_builder.plugin_manager = self._plugins
        self._config_manager._save_runtime_overrides()
        return ChatResult(reply=result)

    @locked
    def plugin_toggle(self, name: str, enabled: bool, chat_id: str | None = None) -> ChatResult:
        if chat_id is not None:
            result = self._plugins.set_plugin_enabled(chat_id, name, enabled)
        else:
            result = self._plugins.toggle_plugin(name, enabled)
            self.config.harness.plugins = self._plugins._plugins
            self._config_manager._plugins_overridden = True
            self._register_plugin_mcp_servers()
            self.context_builder.plugin_manager = self._plugins
            self._config_manager._save_runtime_overrides()
        return ChatResult(reply=result)

    @locked
    def plugin_rollback(self, steps: int = 1) -> ChatResult:
        result = self._plugins.rollback(steps)
        self.config.harness.plugins = self._plugins._plugins
        self._config_manager._plugins_overridden = True
        self._register_plugin_mcp_servers()
        self.context_builder.plugin_manager = self._plugins
        self._config_manager._save_runtime_overrides()
        return ChatResult(reply=result)

    def plugin_sandbox(self, module: str, plugin: dict[str, Any] | None = None) -> dict[str, Any]:
        """Run a candidate plugin module through start/stop in a subprocess.

        Deliberately runs the subprocess outside ``self._lock`` so a slow or
        hung candidate plugin never freezes the harness.
        """
        data: dict[str, Any] = {"name": "sandbox", "module": module, **(plugin or {})}
        cfg = PluginConfig(**data)
        with self._lock:
            plugin_paths = [Path(p) for p in self.config.harness.plugin_paths]

        cmd = [
            sys.executable,
            "-m",
            "diploid_agent.plugin_sandbox",
            "--module",
            module,
            "--name",
            cfg.name,
            "--chat-id",
            "0",
            "--prompt-slot",
            cfg.prompt_slot,
        ]
        if cfg.state_file:
            cmd.extend(["--state-file", cfg.state_file])
        if cfg.config:
            cmd.extend(["--config-json", _json.dumps(cfg.config, ensure_ascii=False)])
        for p in plugin_paths:
            if p.exists():
                cmd.extend(["--plugin-path", str(p)])

        env = {k: v for k, v in os.environ.items() if k not in _SANDBOX_SCRUBBED_ENV}
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            **subprocess_session_kwargs(),
        )
        try:
            stdout, stderr = proc.communicate(timeout=30.0)
        except subprocess.TimeoutExpired:
            kill_process_tree(proc.pid)
            proc.communicate()
            output: dict[str, Any] = {"ok": False, "error": "Sandbox timed out after 30.0s"}
            returncode = -1
        else:
            returncode = proc.returncode
            try:
                output = _json.loads(stdout.splitlines()[-1])
            except (IndexError, _json.JSONDecodeError) as exc:
                err_tail = (stderr or "").strip()
                detail = f" ({err_tail})" if err_tail else ""
                output = {
                    "ok": False,
                    "error": f"Invalid sandbox output: {stdout!r}{detail} ({exc})",
                }
        if returncode != 0 and output.get("ok"):
            output["ok"] = False
            output.setdefault("error", f"Sandbox exited with status {returncode}")
        if not output.get("ok") and self._incidents is not None:
            self._incidents.record(
                plugin=cfg.name,
                phase="sandbox",
                error=output.get("error", "unknown"),
                action="rejected",
            )
        return output

    @locked
    def plugin_create(
        self,
        name: str,
        module: str | None = None,
        prompt_slot: str = "self_state",
        state_file: str | None = None,
        mcp_server: dict[str, Any] | None = None,
        config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Scaffold a new plugin module on disk, sandbox it, and return a ready config."""
        if not name.isidentifier():
            raise ValueError(f"Unsafe plugin name: {name}")
        target_module = module or name
        if not target_module.isidentifier():
            raise ValueError(f"Unsafe plugin module name: {target_module}")
        if not self.config.harness.plugin_paths:
            raise ValueError("No plugin_paths configured")

        plugin_root = self.config.harness.plugin_paths[0].expanduser()
        plugin_root.mkdir(parents=True, exist_ok=True)
        if str(plugin_root) not in sys.path:
            sys.path.append(str(plugin_root))

        plugin_dir = plugin_root / target_module
        if plugin_dir.exists():
            raise ValueError(f"Plugin directory already exists: {plugin_dir}")
        plugin_dir.mkdir(parents=True)

        init_path = plugin_dir / "__init__.py"
        init_path.write_text(
            f'"""{target_module} plugin for diploid-agent.\n\n'
            f"Keep module-level code side-effect free: /plugin reload re-executes it.\n"
            f'Do work in start(), release it in stop().\n"""\n\n'
            f"from __future__ import annotations\n\n"
            f"from typing import Any\n\n"
            f"from diploid_agent.config import PluginConfig\n"
            f"from diploid_agent.plugins.base import StatePlugin\n\n\n"
            f"class Plugin(StatePlugin):\n"
            f'    """A minimal state plugin."""\n\n'
            f"    def __init__(\n"
            f"        self,\n"
            f"        config: PluginConfig,\n"
            f"        chat_id: str,\n"
            f"        sessions_root: Any,\n"
            f"        runtime: Any = None,\n"
            f"    ) -> None:\n"
            f"        super().__init__(config, chat_id, sessions_root, runtime=runtime)\n\n"
            f"    def prompt_block(self, max_chars: int | None = None, compact: bool = False) -> str | None:\n"
            f"        return None\n",
            encoding="utf-8",
        )

        plugin_config: dict[str, Any] = {
            "name": name,
            "enabled": True,
            "module": target_module,
            "prompt_slot": prompt_slot,
            "prompt_order": 100,
            "max_prompt_chars": 0,
        }
        if state_file:
            plugin_config["state_file"] = state_file
        if mcp_server:
            plugin_config["mcp_server"] = mcp_server
        if config:
            plugin_config["config"] = config

        sandbox_result = self.plugin_sandbox(target_module, plugin_config)
        if not sandbox_result.get("ok"):
            # Don't leave a broken scaffold behind.
            try:
                shutil.rmtree(plugin_dir)
            except OSError:
                pass
            error = sandbox_result.get("error", "unknown")
            raise ValueError(f"Sandbox failed for {target_module}: {error}")

        return plugin_config

    def incidents(self) -> list[dict[str, Any]]:
        return self._incidents.recent()

    def incidents_for_plugin(self, name: str) -> list[dict[str, Any]]:
        return self._incidents.for_plugin(name)

    @locked
    def record_incident(
        self,
        plugin: str,
        phase: str,
        error: str,
        action: str = "",
        chat_id: str = "",
    ) -> ChatResult:
        self._incidents.record(
            plugin=plugin,
            phase=phase,
            error=error,
            action=action,
            chat_id=chat_id,
        )
        return ChatResult(reply="incident recorded")
