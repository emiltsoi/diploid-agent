"""No-code state plugin that renders a prompt from a JSON file template."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from diploid_agent.config import PluginConfig
from diploid_agent.plugins.base import StatePlugin
from diploid_agent.runtime.plugin_runtime import PluginRuntime
from diploid_agent.text import trim_to_boundary

# Match only escaped braces or simple flat identifier placeholders so templates
# can never trigger attribute/index traversal (e.g. ``{x.__class__}``).
_TEMPLATE_TOKEN_RE = re.compile(r"\{\{|\}\}|\{([A-Za-z_][A-Za-z0-9_]*)\}")


class JsonStatePlugin(StatePlugin):
    """A plugin that loads `state_file` as JSON and renders `prompt_template`."""

    def __init__(
        self,
        config: PluginConfig,
        chat_id: str,
        sessions_root: Path,
        runtime: PluginRuntime | None = None,
    ) -> None:
        super().__init__(config, chat_id, sessions_root, runtime=runtime)

    def _load_state(self) -> dict[str, Any]:
        path = self.state_path()
        if path is None or not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError, ValueError):
            return {}
        if not isinstance(data, dict):
            return {}
        return data

    def _state_mtime(self) -> float | None:
        path = self.state_path()
        if path is None or not path.exists():
            return None
        try:
            return path.stat().st_mtime
        except OSError:
            return None

    def prompt_block_changed(self, since: float | None = None) -> bool | None:
        mtime = self._state_mtime()
        if mtime is None:
            # No state file yet; let the harness decide by calling prompt_block.
            return None
        if since is None:
            return True
        return mtime > since

    def prompt_block(self, max_chars: int | None = None, compact: bool = False) -> str | None:
        template = self.config.prompt_template
        if not template:
            return None
        state = self._load_state()
        if not isinstance(state, dict):
            return None
        missing = False

        def _replace(match: re.Match[str]) -> str:
            nonlocal missing
            token = match.group(0)
            if token == "{{":
                return "{"
            if token == "}}":
                return "}"
            key = match.group(1)
            if key not in state:
                missing = True
                return ""
            return str(state[key])

        block = _TEMPLATE_TOKEN_RE.sub(_replace, template)
        if missing:
            return None
        if max_chars is not None and len(block) > max_chars:
            block = trim_to_boundary(block, max_chars)
        return block or None
