"""Telegram command handler mixin for the long-polling transport.

This mixin holds the ``_harness_*`` command handler methods used by
``TelegramPoller``. It is not intended to be used on its own; it expects the
host class to provide attributes such as ``command_handler``, ``client``,
``_send_text``, ``_send_result``, ``_typing_context``, ``runtime``,
``_api_key``, ``_worker_lock``, and ``_active_workers``.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, NamedTuple

import httpx

from diploid_agent.config import (
    ConfigPersistenceError,
    NotificationsConfig,
    TaskConfig,
    TelegramConfig,
    TimerConfig,
    WakerConfig,
)
from diploid_agent.models import ChatResult
from diploid_agent.transport.command_handler import _coerce_chat_result
from diploid_agent.transport.telegram.formatting import (
    _TELEGRAM_HELP,
    _error_reply,
    _format_subagent_time,
)
from diploid_agent.transport.telegram.models import ChatInput
from diploid_agent.transport.telegram.workers import TurnWorker

logger = logging.getLogger("telegram_poll")

# Commands whose whole handling is ``reply = self._harness_*(chat_id)`` followed
# by a plain ``_send_text`` reply. ``_handle_command`` dispatches these through
# this table before falling into the if/elif chain.
_SIMPLE_COMMANDS: dict[str, str] = {
    "/status": "_harness_status",
    "/metrics": "_harness_metrics",
    "/memory": "_harness_memory",
    "/sessions": "_harness_sessions",
    "/subagents": "_harness_subagent_status",
    "/models": "_harness_models",
    "/help": "_harness_help",
}

_CONFIG_USAGE = (
    "Usage: /config <section> <key>=<value> [key=value...]\n"
    "Sections: task, waker, timer, notifications, telegram"
)


class _ArgCommand(NamedTuple):
    usage: str
    handler: str
    arg_kind: str = "text"  # "text": non-empty arg; "int": digits; "none": no arg
    reply_kind: str = "text"  # "text": str reply; "result": ChatResult


_ARG_COMMANDS: dict[str, _ArgCommand] = {
    "/recall": _ArgCommand("Usage: /recall <query>", "_harness_recall"),
    "/promote": _ArgCommand("Usage: /promote <fact>", "_harness_promote", reply_kind="result"),
    "/subagent": _ArgCommand("Usage: /subagent <prompt>", "_harness_subagent", reply_kind="result"),
    "/resume": _ArgCommand(
        "Usage: /resume <number>", "_harness_resume", arg_kind="int", reply_kind="result"
    ),
    "/branch": _ArgCommand(
        "Usage: /branch <number>", "_harness_branch", arg_kind="int", reply_kind="result"
    ),
    "/summarize": _ArgCommand("", "_harness_summarize", arg_kind="none", reply_kind="result"),
    "/new": _ArgCommand("", "_harness_new", arg_kind="none", reply_kind="result"),
    "/config": _ArgCommand(_CONFIG_USAGE, "_harness_config"),
}

# command -> (usage, sub -> (handler, required-args, trailing-const-args, whole-rest))
_SUB_COMMANDS: dict[str, tuple[str, dict[str, tuple[str, int, tuple[Any, ...], bool]]]] = {
    "/mcp": (
        "Usage: /mcp list | /mcp enable <name> | /mcp disable <name>",
        {
            "": ("_harness_mcp_list", 0, (), False),
            "list": ("_harness_mcp_list", 0, (), False),
            "enable": ("_harness_mcp_enable", 1, (), True),
            "disable": ("_harness_mcp_disable", 1, (), True),
        },
    ),
    "/skill": (
        "Usage: /skill list | /skill enable <name> | /skill disable <name> | /skill create <name> <markdown>",
        {
            "": ("_harness_skill_list", 0, (), False),
            "list": ("_harness_skill_list", 0, (), False),
            "enable": ("_harness_skill_enable", 1, (), False),
            "disable": ("_harness_skill_disable", 1, (), False),
            "create": ("_harness_skill_create", 2, (), False),
        },
    ),
    "/plugin": (
        "Usage: /plugin list | /plugin enable <name> | /plugin disable <name> | /plugin reload <name>",
        {
            "": ("_harness_plugin_list", 0, (), False),
            "list": ("_harness_plugin_list", 0, (), False),
            "enable": ("_harness_plugin_enable", 1, (True,), False),
            "disable": ("_harness_plugin_enable", 1, (False,), False),
            "reload": ("_harness_plugin_reload", 1, (), False),
        },
    ),
}

# Bot-command menu pushed to Telegram via ``setMyCommands`` at poller start —
# one entry per handled command. Telegram menu names allow only lowercase
# letters, digits and underscores (≤32 chars); the filter below drops anything
# else so a future command with an illegal name fails safe instead of
# rejecting the whole sync.
_BOT_COMMAND_RE = re.compile(r"[a-z0-9_]{1,32}")

# Smart-typography dashes that mobile clients substitute for ASCII hyphens —
# e.g. ``/model —in-place swe-2-max`` (em dash) where the user typed ``--``.
# Only a leading run of each whitespace-token is remapped so prose dashes in
# free-text args (``/state`` event payloads, config values) survive intact.
# All leading typo-dashes map to ``--``: this surface has no single-dash
# flags, so a dashed token is always a mistyped long flag.
_TYPO_DASHES = "–—‑−"
_TYPO_DASH_MAP = str.maketrans({c: "--" for c in _TYPO_DASHES})


def _normalize_flag_dashes(arg: str) -> str:
    tokens = arg.split(" ")
    for i, token in enumerate(tokens):
        lead = 0
        while lead < len(token) and token[lead] in _TYPO_DASHES:
            lead += 1
        if lead:
            tokens[i] = token[:lead].translate(_TYPO_DASH_MAP) + token[lead:]
    return " ".join(tokens)


_BOT_MENU: tuple[tuple[str, str], ...] = (
    ("status", "model, session, cwd, context usage"),
    ("metrics", "token usage and latency"),
    ("memory", "per-chat memory"),
    ("sessions", "list numbered sessions"),
    ("subagents", "background subagent status"),
    ("models", "list ACP models"),
    ("model", "switch model [--in-place] [--effort <level>] <name>"),
    ("new", "fresh session, keep chat memory"),
    ("fold", "manual fold seam [status|cancel|recover]"),
    ("stop", "cancel the current turn"),
    ("continue", "resume after a partial reply or timeout"),
    ("restart", "restart the ACP transport"),
    ("graceful_restart", "graceful service restart [name]"),
    ("resume", "resume session <n>"),
    ("branch", "branch session <n>"),
    ("summarize", "file-backed summarization"),
    ("recall", "search memory <query>"),
    ("promote", "promote a fact to persona memory"),
    ("subagent", "start a background subagent <prompt>"),
    ("mcp", "manage MCP servers"),
    ("skill", "manage skills"),
    ("plugin", "manage state plugins"),
    ("state", "dispatch a plugin state event"),
    ("stream_thoughts", "toggle thought stream on|off"),
    ("config", "update live runtime config"),
    ("help", "show the command list"),
)


class TelegramCommandMixin:
    def _harness_reply(self, chat_id: int, message: str) -> dict[str, Any]:
        try:
            with self._typing_context(chat_id):
                resp = self.client.post(
                    f"{self.harness_url}/chat",
                    json={"chat_id": str(chat_id), "message": message},
                    headers=self._harness_headers(),
                    timeout=self.reply_timeout,
                )
                resp.raise_for_status()
                return resp.json()
        except Exception as exc:
            logger.exception("Harness /chat failed")
            return {
                "reply": _error_reply("Sorry, the harness is having trouble.", exc),
                "notice": None,
            }

    def _harness_call_reply(self, *, sorry: str, **kwargs: Any) -> str:
        """Call ``command_handler`` and collapse the result to a reply string."""
        raw = self.command_handler.call(**kwargs)
        if isinstance(raw, str):
            return raw
        if raw is None or (isinstance(raw, dict) and "error" in raw):
            return sorry
        return _coerce_chat_result(raw).reply

    def _harness_call_result(self, *, sorry: str, **kwargs: Any) -> dict[str, Any]:
        """Call ``command_handler`` and collapse the result to a ChatResult dict."""
        raw = self.command_handler.call(**kwargs)
        if isinstance(raw, dict) and "error" in raw:
            return {"reply": sorry, "notice": None}
        return _coerce_chat_result(raw).to_dict()

    def _harness_metrics(self, chat_id: int) -> str:
        raw = self.command_handler.call(
            method="get_metrics",
            chat_id=chat_id,
            http_path="/metrics/{chat_id}",
            http_method="GET",
        )
        if not isinstance(raw, dict) or "error" in raw:
            return "Sorry, I could not fetch your chat metrics."

        data = raw
        cumulative = data.get("cumulative") or {}
        last_turn = data.get("last_turn")
        if not cumulative:
            return "No metrics for this chat yet."
        lines = [
            f"Turns: {cumulative.get('turns', 0)}",
            (
                f"Tokens: {cumulative.get('total_tokens', 0)} total "
                f"({cumulative.get('input_tokens', 0)} in / {cumulative.get('output_tokens', 0)} out)"
            ),
        ]
        if cumulative.get("cached_tokens"):
            lines.append(f"Cached tokens: {cumulative['cached_tokens']}")
        lines.append(f"Latency: {cumulative.get('latency_seconds', 0.0):.2f}s")
        if last_turn:
            lines.append(
                f"Last turn: #{last_turn.get('turn_number', '?')} "
                f"({last_turn.get('model', '?')}) — "
                f"{last_turn.get('total_tokens', 0)} tokens in "
                f"{last_turn.get('latency_seconds', 0.0):.2f}s"
            )
        return "\n".join(lines)

    def _harness_config(self, chat_id: int, arg: str) -> str:
        """Handle /config <section> <key>=<value> [...]."""
        parts = arg.split(None, 1)
        if len(parts) < 2:
            return (
                "Usage: /config <section> <key>=<value> [key=value...]\n"
                "Sections: task, waker, timer, notifications, telegram"
            )

        section, rest = parts
        section = section.lower()
        section_map: dict[str, tuple[type, str]] = {
            "task": (TaskConfig, "update_task_config"),
            "waker": (WakerConfig, "update_waker_config"),
            "timer": (TimerConfig, "update_timer_config"),
            "notifications": (NotificationsConfig, "update_notifications_config"),
            "telegram": (TelegramConfig, "update_telegram_config"),
        }

        if section not in section_map:
            return (
                f"Unknown config section: {section}. Use task|waker|timer|notifications|telegram."
            )

        model_cls, update_method = section_map[section]

        fields: dict[str, Any] = {}
        for pair in rest.split():
            if "=" not in pair:
                return f"Invalid pair (expected key=value): {pair}"
            key, value = pair.split("=", 1)
            fields[key] = self._parse_config_value(value)

        try:
            cfg = model_cls(**fields)
        except (ValueError, TypeError) as exc:
            return f"Invalid {section} config: {exc}"

        if self.runtime is not None:
            try:
                updater = getattr(self.runtime, update_method)
                updater(cfg)
                getter = getattr(self.runtime, f"get_{section}_config")
                current = getter()
                return json.dumps(current.model_dump(), indent=2, default=str)
            except ConfigPersistenceError as exc:
                return f"Updated in memory, but could not persist: {exc}"
            except (AttributeError, ValueError, TypeError) as exc:
                logger.exception("Runtime config update failed")
                return f"Sorry, I could not update {section} config: {exc}"

        if self.harness_url is None:
            return "No runtime or harness URL configured."

        headers = {}
        if self._api_key:
            headers["X-API-Key"] = self._api_key

        try:
            if section == "telegram":
                # There is no dedicated /telegram/config route; PATCH /config
                # takes a section-scoped payload.
                resp = self.client.patch(
                    f"{self.harness_url}/config",
                    json={section: fields},
                    headers=headers,
                    timeout=30.0,
                )
            else:
                resp = self.client.post(
                    f"{self.harness_url}/{section}/config",
                    json=fields,
                    headers=headers,
                    timeout=30.0,
                )
            resp.raise_for_status()
            body = json.dumps(resp.json(), indent=2, sort_keys=False)
            if section == "telegram":
                body += (
                    "\n\nNote: telegram settings are applied by the poller "
                    "process — restart it to pick these up."
                )
            return body
        except httpx.HTTPStatusError as exc:
            return f"Harness returned {exc.response.status_code}: {exc.response.text}"
        except (httpx.HTTPError, OSError):
            logger.exception("Harness /%s/config failed", section)
            return f"Sorry, I could not update {section} config via the harness."

    def _harness_mcp_list(self, chat_id: int) -> str:
        return self._harness_call_reply(
            sorry="Sorry, I could not fetch the MCP server list.",
            method="mcp_list",
            chat_id=chat_id,
            http_path="/mcp/{chat_id}",
            http_method="GET",
        )

    def _harness_mcp_enable(self, chat_id: int, name: str) -> str:
        return self._harness_call_reply(
            sorry=f"Sorry, I could not enable {name}.",
            method="mcp_enable",
            chat_id=chat_id,
            http_path="/mcp",
            name=name,
            http_body={"command": "enable", "name": name},
        )

    def _harness_mcp_disable(self, chat_id: int, name: str) -> str:
        return self._harness_call_reply(
            sorry=f"Sorry, I could not disable {name}.",
            method="mcp_disable",
            chat_id=chat_id,
            http_path="/mcp",
            name=name,
            http_body={"command": "disable", "name": name},
        )

    def _harness_skill_list(self, chat_id: int) -> str:
        return self._harness_call_reply(
            sorry="Sorry, I could not fetch the skill list.",
            method="skill_list",
            chat_id=chat_id,
            http_path="/skill/{chat_id}",
            http_method="GET",
        )

    def _harness_skill_enable(self, chat_id: int, name: str) -> str:
        return self._harness_call_reply(
            sorry=f"Sorry, I could not enable {name}.",
            method="skill_enable",
            chat_id=chat_id,
            http_path="/skill",
            name=name,
            http_body={"command": "enable", "name": name},
        )

    def _harness_skill_disable(self, chat_id: int, name: str) -> str:
        return self._harness_call_reply(
            sorry=f"Sorry, I could not disable {name}.",
            method="skill_disable",
            chat_id=chat_id,
            http_path="/skill",
            name=name,
            http_body={"command": "disable", "name": name},
        )

    def _harness_skill_create(self, chat_id: int, name: str, content: str) -> str:
        return self._harness_call_reply(
            sorry=f"Sorry, I could not create {name}.",
            method="skill_create",
            chat_id=chat_id,
            http_path="/skill",
            name=name,
            content=content,
            http_body={"command": "create", "name": name, "content": content},
        )

    def _harness_plugin_list(self, chat_id: int) -> str:
        raw = self.command_handler.call(
            method="plugin_list",
            chat_id=chat_id,
            http_path="/plugins/{chat_id}",
            http_method="GET",
        )
        if isinstance(raw, dict) and "error" in raw:
            return "Sorry, I could not fetch the plugin list."
        if isinstance(raw, list):
            plugins = raw
        else:
            plugins = raw.get("plugins", []) if isinstance(raw, dict) else []
        return json.dumps(plugins, default=str, indent=2)

    def _harness_plugin_enable(self, chat_id: int, name: str, enabled: bool) -> str:
        return self._harness_call_reply(
            sorry=f"Sorry, I could not {'enable' if enabled else 'disable'} {name}.",
            method="plugin_set_enabled",
            chat_id=chat_id,
            http_path="/plugin/enable",
            name=name,
            enabled=enabled,
        )

    def _harness_plugin_reload(self, chat_id: int, name: str) -> str:
        return self._harness_call_reply(
            sorry=f"Sorry, I could not reload {name}.",
            method="plugin_reload",
            chat_id=chat_id,
            http_path="/plugin/reload",
            name=name,
        )

    def _harness_status(self, chat_id: int) -> str:
        raw = self.command_handler.call(
            method="status",
            chat_id=chat_id,
            http_path="/status/{chat_id}",
            http_method="GET",
        )
        if not isinstance(raw, dict) or "error" in raw:
            return "Sorry, I could not fetch your chat status."

        data = raw
        if not data.get("active"):
            return "No active session for this chat yet."
        cont = data.get("continuity") or {}
        state = cont.get("state", "unknown")
        state_reason = cont.get("state_reason")
        state_line = f"Continuity: {state}"
        if state_reason:
            state_line += f" ({state_reason})"
        lines = [
            f"Persona: {data.get('persona')}",
            f"Model: {data.get('model')}",
            f"Session: {data.get('session_id')}",
            f"Working directory: {data.get('cwd')}",
            state_line,
            f"Resume enabled: {cont.get('resume_enabled', False)}",
        ]
        if cont.get("last_restart_at"):
            lines.append(f"Last ACP restart: {cont['last_restart_at']}")
            if cont.get("last_restart_reason"):
                lines.append(f"Restart reason: {cont['last_restart_reason']}")
            lines.append(f"Restarts in backoff window: {cont.get('restart_count_in_window', 0)}")
        resume_metrics = cont.get("resume_metrics") or {}
        counts = resume_metrics.get("counts") or {}
        if counts:
            lines.append(
                "Resume counts: "
                + ", ".join(f"{k.replace('_', ' ')}: {v}" for k, v in sorted(counts.items()))
            )
        last_wake = cont.get("last_wake_event")
        if isinstance(last_wake, dict):
            wake_line = f"Last wake: {last_wake.get('event', 'unknown')}"
            if last_wake.get("timestamp"):
                wake_line += f" at {last_wake['timestamp']}"
            if last_wake.get("reason"):
                wake_line += f" ({last_wake['reason']})"
            if last_wake.get("session_id"):
                wake_line += f" [{last_wake['session_id']}]"
            lines.append(wake_line)
        active_turn = data.get("active_turn") or {}
        if active_turn.get("status") == "running":
            elapsed = active_turn.get("elapsed_seconds", 0)
            user_message = active_turn.get("user_message", "")
            lines.append(f'Turn: running for {elapsed}s on "{user_message}"')
        else:
            lines.append("Turn: idle")

        ctx = data.get("context_usage") or {}
        context_window = ctx.get("context_window")
        window_source = ctx.get("window_source") or "unknown"
        if context_window:
            lines.append(f"Context window: {context_window} tokens (source: {window_source})")
        else:
            lines.append("Context window: unknown")
        if context_window:
            last_turn = ctx.get("last_turn") or {}
            if last_turn.get("input_percent") is not None:
                stop_reason = last_turn.get("stop_reason")
                stop_note = f" (stopped: {stop_reason})" if stop_reason else ""
                occupancy_percent = last_turn.get(
                    "occupancy_percent", last_turn.get("input_percent", 0)
                )
                occupancy_source = last_turn.get("occupancy_source") or "unknown"
                lines.append(
                    f"Last turn: {last_turn['input_percent']}% input, "
                    f"{occupancy_percent}% occupied ({occupancy_source}), "
                    f"{last_turn.get('total_percent', 0)}% total "
                    f"({last_turn.get('available_tokens', 0)} available){stop_note}"
                )
            cumulative = ctx.get("cumulative") or {}
            if cumulative.get("turns") is not None:
                lines.append(
                    f"Cumulative: {cumulative.get('turns', 0)} turns, "
                    f"{cumulative.get('total_tokens', 0)} tokens"
                )
        return "\n".join(lines)

    def _harness_memory(self, chat_id: int) -> str:
        raw = self.command_handler.call(
            method="memory",
            chat_id=chat_id,
            http_path="/memory/{chat_id}",
            http_method="GET",
        )
        if isinstance(raw, str):
            return raw or ""
        if not isinstance(raw, dict) or "error" in raw:
            return "Sorry, I could not fetch your chat memory."

        return raw.get("memory", "") or ""

    def _harness_summarize(self, chat_id: int) -> dict[str, Any]:
        return self._harness_call_result(
            sorry="Sorry, I could not summarize the conversation.",
            method="summarize",
            chat_id=chat_id,
            http_path="/summarize/{chat_id}",
        )

    def _harness_recall(self, chat_id: int, query: str, tags: list[str] | None = None) -> str:
        return self._harness_call_reply(
            sorry="Sorry, I could not recall anything.",
            method="recall",
            chat_id=chat_id,
            http_path="/recall",
            query=query,
            tags=tags or [],
        )

    def _harness_promote(self, chat_id: int, fact: str) -> dict[str, Any]:
        return self._harness_call_result(
            sorry="Sorry, I could not promote that to persona memory.",
            method="promote",
            chat_id=chat_id,
            http_path="/promote",
            fact=fact,
            http_body={"message": fact},
        )

    def _harness_models(self, chat_id: int) -> str:
        raw = self.command_handler.call(
            method="list_models",
            http_path="/models",
            http_method="GET",
            requires_chat_id=False,
        )
        if not isinstance(raw, (dict, list)) or (isinstance(raw, dict) and "error" in raw):
            return "Sorry, I could not fetch the model list."

        if isinstance(raw, dict):
            models = raw.get("models", [])
        else:
            models = raw
        # Telegram message limit is 4096 chars; truncate list if needed.
        text = ", ".join(models)
        if len(text) > 4000:
            text = text[:3997] + "..."
        return f"Available models:\n{text}"

    def _harness_switch_model(
        self, chat_id: int, model: str, *, in_place: bool = False, effort: str | None = None
    ) -> dict[str, Any]:
        # Pass optional flags only when set: older switch_model signatures on
        # the runtime/HTTP side lack the kwargs.
        extra: dict[str, Any] = {}
        if in_place:
            extra["in_place"] = True
        if effort is not None:
            extra["effort"] = effort
        return self._harness_call_result(
            sorry=f"Sorry, I could not switch to model `{model}`.",
            method="switch_model",
            chat_id=chat_id,
            http_path="/switch-model",
            model=model,
            http_body={"model": model, **extra},
            **extra,
        )

    def _harness_new(self, chat_id: int) -> dict[str, Any]:
        return self._harness_call_result(
            sorry="Sorry, I could not start a new session.",
            method="new_session",
            chat_id=chat_id,
            http_path="/new/{chat_id}",
        )

    def _harness_fold(self, chat_id: int, action: str = "fold") -> dict[str, Any]:
        return self._harness_call_result(
            sorry="Sorry, I could not run the manual fold command.",
            method="manual_fold",
            chat_id=chat_id,
            http_path="/fold",
            action=action,
        )

    def _harness_stop(self, chat_id: int) -> dict[str, Any]:
        return self._harness_call_result(
            sorry="Sorry, I could not stop the current turn.",
            method="stop",
            chat_id=chat_id,
            http_path="/stop",
        )

    def _harness_restart(self, chat_id: int) -> dict[str, Any]:
        return self._harness_call_result(
            sorry="Sorry, I could not restart the ACP transport.",
            method="restart",
            chat_id=chat_id,
            http_path="/restart",
        )

    def _harness_graceful_restart(
        self,
        chat_id: int,
        service: str | None,
    ) -> dict[str, Any]:
        return self._harness_call_result(
            sorry="Sorry, I could not schedule a graceful restart.",
            method="graceful_service_restart",
            chat_id=chat_id,
            http_path="/graceful-restart",
            service=service,
            reason="telegram command",
        )

    def _harness_state_event(
        self,
        chat_id: int,
        plugin: str,
        event: str,
        raw_args: str | None,
    ) -> str:
        http_body = {"plugin": plugin, "event": event}
        if raw_args:
            http_body["params"] = {"raw_args": raw_args}
        return self._harness_call_reply(
            sorry="Sorry, I could not dispatch that state event.",
            method="plugin_event",
            chat_id=chat_id,
            http_path="/state",
            plugin=plugin,
            event=event,
            raw_args=raw_args,
            http_body=http_body,
        )

    def _harness_sessions(self, chat_id: int) -> str:
        raw = self.command_handler.call(
            method="list_sessions",
            chat_id=chat_id,
            http_path="/sessions/{chat_id}",
            http_method="GET",
        )
        if not isinstance(raw, dict) or "error" in raw:
            return "Sorry, I could not list sessions."

        data = raw
        lines: list[str] = []
        for session in data.get("sessions", []):
            prefix = "* " if session.get("is_active") else "  "
            lines.append(
                f"{prefix}{session['number']}. {session.get('label') or 'session'} "
                f"({session['model']})"
            )
        return "Sessions:\n" + "\n".join(lines)

    def _harness_resume(self, chat_id: int, session_number: int) -> dict[str, Any]:
        return self._harness_call_result(
            sorry="Sorry, I could not resume that session.",
            method="resume_session",
            chat_id=chat_id,
            http_path="/resume",
            session_number=session_number,
        )

    def _harness_branch(self, chat_id: int, session_number: int) -> dict[str, Any]:
        return self._harness_call_result(
            sorry="Sorry, I could not branch that session.",
            method="branch_session",
            chat_id=chat_id,
            http_path="/branch",
            session_number=session_number,
        )

    def _harness_subagent(self, chat_id: int, prompt: str) -> ChatResult:
        return self.command_handler.handle("/subagent", chat_id=chat_id, arg=prompt)

    def _harness_subagent_status(self, chat_id: int) -> str:
        raw = self.command_handler.call(
            method="subagent_status",
            chat_id=chat_id,
            http_path="/subagents/{chat_id}",
            http_method="GET",
        )
        if not isinstance(raw, dict) or "error" in raw:
            return "Sorry, I could not fetch subagent status."

        subagents = raw.get("subagents", [])
        if not subagents:
            return "No background subagents for this chat."

        lines: list[str] = []
        for sa in subagents:
            status = sa.get("status", "unknown")
            dispatch_id = sa.get("dispatch_id") or sa.get("task_id") or "?"
            summary = sa.get("summary")
            started_at = sa.get("started_at")
            finished_at = sa.get("finished_at")

            parts = [f"{status}: {dispatch_id}"]
            if summary:
                parts.append(f"— {summary}")

            started = _format_subagent_time(started_at)
            finished = _format_subagent_time(finished_at)
            if started_at is not None and finished_at is not None:
                parts.append(f"(started {started}, finished {finished})")
            elif started_at is not None:
                parts.append(f"(started {started})")
            else:
                parts.append("(not started)")

            lines.append(" ".join(parts))
        return "\n".join(lines)

    def _harness_help(self, chat_id: int) -> str:
        return _TELEGRAM_HELP

    def _sync_bot_menu(self) -> None:
        """Push the bot-command menu to Telegram (``setMyCommands``).

        Called once at poller start; ``setMyCommands`` overwrites the whole
        menu so each boot self-heals drift. Best-effort — a Telegram failure
        logs a warning and never blocks the poller.
        """
        if not self._live_telegram_config.bot_menu:
            return
        commands = [
            {"command": name, "description": desc}
            for name, desc in _BOT_MENU
            if _BOT_COMMAND_RE.fullmatch(name)
        ]
        try:
            self._api("setMyCommands", commands=json.dumps(commands), throttle=False)
        except Exception:
            logger.warning("setMyCommands sync failed", exc_info=True)

    def _handle_command(self, chat_input: ChatInput, command: str, arg: str) -> bool:
        """Dispatch a ``/`` command. Returns True when the input was a command."""
        arg = _normalize_flag_dashes(arg)
        chat_id = chat_input.chat_id
        if command in _SIMPLE_COMMANDS:
            reply = getattr(self, _SIMPLE_COMMANDS[command])(chat_id)
            self._send_text(chat_id, reply, reply_to_message_id=chat_input.message_id)
            return True
        spec = _ARG_COMMANDS.get(command)
        if spec is not None:
            if spec.arg_kind == "int":
                valid, value = arg.isdigit(), int(arg) if arg.isdigit() else 0
            elif spec.arg_kind == "none":
                valid, value = True, None
            else:
                valid, value = bool(arg), arg
            if not valid:
                self._send_text(chat_id, spec.usage, reply_to_message_id=chat_input.message_id)
            else:
                result = (
                    getattr(self, spec.handler)(chat_id)
                    if spec.arg_kind == "none"
                    else getattr(self, spec.handler)(chat_id, value)
                )
                if spec.reply_kind == "result":
                    self._send_result(chat_id, result, reply_to_message_id=chat_input.message_id)
                else:
                    self._send_text(chat_id, result, reply_to_message_id=chat_input.message_id)
            return True
        spec = _SUB_COMMANDS.get(command)
        if spec is not None:
            usage, subs = spec
            parts = arg.split(None, 1) if arg else []
            sub, rest = (parts + ["", ""])[:2]
            row = subs.get(sub)
            reply = usage
            if row is not None:
                handler, nargs, extra, whole = row
                if whole:
                    values = [rest] if rest else []
                else:
                    values = rest.split(None, 1)[:nargs]
                if len(values) == nargs and (nargs > 0 or not rest):
                    reply = getattr(self, handler)(chat_id, *values, *extra)
            self._send_text(chat_id, reply, reply_to_message_id=chat_input.message_id)
            return True
        if command == "/fold":
            action = arg.strip().lower() or "fold"
            if action not in {"fold", "status", "cancel", "recover"}:
                self._send_text(
                    chat_id,
                    "Usage: /fold [status|cancel|recover]",
                    reply_to_message_id=chat_input.message_id,
                )
            else:
                result = self._harness_fold(chat_id, action)
                self._send_result(chat_id, result, reply_to_message_id=chat_input.message_id)
        elif command == "/state":
            if not arg:
                reply = "Usage: /state <plugin> <event> [args...]"
            else:
                parts = arg.split(None, 2)
                plugin = parts[0]
                event = parts[1] if len(parts) > 1 else ""
                raw_args = parts[2] if len(parts) > 2 else None
                reply = self._harness_state_event(chat_id, plugin, event, raw_args)
            self._send_text(chat_id, reply, reply_to_message_id=chat_input.message_id)
        elif command == "/model":
            model_args = arg.split()
            in_place = "--in-place" in model_args
            model_args = [a for a in model_args if a != "--in-place"]
            effort: str | None = None
            bad_effort = False
            if "--effort" in model_args:
                i = model_args.index("--effort")
                if i + 1 < len(model_args) and not model_args[i + 1].startswith("--"):
                    effort = model_args[i + 1]
                    del model_args[i : i + 2]
                else:
                    bad_effort = True
            if bad_effort or not model_args or any(a.startswith("--") for a in model_args):
                reply = "Usage: /model [--in-place] [--effort <level>] <name>"
                self._send_text(chat_id, reply, reply_to_message_id=chat_input.message_id)
            else:
                result = self._harness_switch_model(
                    chat_id, " ".join(model_args), in_place=in_place, effort=effort
                )
                self._send_result(chat_id, result, reply_to_message_id=chat_input.message_id)
        elif command == "/stop":
            with self._worker_lock:
                worker = self._active_workers.get(chat_id)
            if worker and worker.is_alive():
                worker.stop()
                # Final partial result is sent by the worker.
                return True
            result = self._harness_stop(chat_id)
            self._send_result(chat_id, result, reply_to_message_id=chat_input.message_id)
        elif command == "/restart":
            with self._worker_lock:
                worker = self._active_workers.get(chat_id)
            if worker and worker.is_alive():
                worker.stop()
                # The worker will finish its final partial; the restart confirmation is sent below.
            result = self._harness_restart(chat_id)
            self._send_result(chat_id, result, reply_to_message_id=chat_input.message_id)
        elif command == "/graceful_restart":
            if arg:
                service = arg
            elif self.runtime is not None:
                service = f"{self.runtime.config.persona.name}.service"
            else:
                # The poller runs in its own process without a runtime; let the
                # harness resolve its own persona unit instead of guessing a
                # name that may not exist.
                service = None
            result = self._harness_graceful_restart(chat_id, service)
            self._send_result(chat_id, result, reply_to_message_id=chat_input.message_id)
        elif command == "/stream_thoughts":
            if arg.lower() not in ("on", "off"):
                self._send_text(
                    chat_id,
                    "Usage: /stream_thoughts on|off",
                    reply_to_message_id=chat_input.message_id,
                )
            else:
                enabled = arg.lower() == "on"
                self._stream_thoughts[chat_id] = enabled
                state = "enabled" if enabled else "disabled"
                self._send_text(
                    chat_id,
                    f"Thought streaming {state}.",
                    reply_to_message_id=chat_input.message_id,
                )
        elif command == "/continue":
            continue_input = ChatInput(
                chat_id=chat_id,
                message_id=chat_input.message_id,
                text="continue",
                reply_to=chat_input.reply_to,
                reply_to_is_bot=chat_input.reply_to_is_bot,
                reply_to_message_id=chat_input.reply_to_message_id,
            )
            logger.info("Message from chat %s: /continue", chat_id)
            with self._worker_lock:
                worker = self._active_workers.get(chat_id)
            if worker is not None and worker.is_alive() and worker._running.is_set():
                worker.steer(continue_input)
            else:
                worker = TurnWorker(self, continue_input)
                with self._worker_lock:
                    self._active_workers[chat_id] = worker
                worker.start()
        else:
            return False
        return True
