"""MCP server configuration manager."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from diploid_agent._compat import safe_dir_name
from diploid_agent.config import AGY_HARNESS_BROKER_TOKEN_ENV, Config, McpServerConfig


@dataclass
class _PlaceholderFormatter:
    """Format placeholders like {chat_id}, {sessions_root}, {harness_url}."""

    chat_id: str
    sessions_root: Path
    harness_url: str = ""

    def _safe_chat_dir(self) -> str:
        return str(self.sessions_root / safe_dir_name(self.chat_id))

    def format(self, text: str) -> str:
        out: list[str] = []
        i = 0
        n = len(text)
        while i < n:
            if text[i] == "{" and i + 1 < n and text[i + 1] == "{":
                out.append("{")
                i += 2
                continue
            if text[i] == "}" and i + 1 < n and text[i + 1] == "}":
                out.append("}")
                i += 2
                continue
            if text[i] == "{":
                end = text.find("}", i + 1)
                if end == -1:
                    out.append(text[i])
                    i += 1
                    continue
                key = text[i + 1 : end]
                if key == "chat_id":
                    out.append(self.chat_id)
                elif key == "sessions_root":
                    out.append(str(self.sessions_root))
                elif key == "chat_dir":
                    out.append(self._safe_chat_dir())
                elif key == "harness_url":
                    out.append(self.harness_url)
                else:
                    out.append(text[i : end + 1])
                i = end + 1
                continue
            out.append(text[i])
            i += 1
        return "".join(out)


@dataclass
class McpManager:
    """Resolve configured MCP servers per chat."""

    config: Config
    broker_issuer: object | None = None
    _chat_enabled: dict[str, set[str]] = field(default_factory=dict)

    def _credential_scope_for(self, server_name: str) -> str | None:
        policy = self.config.engine.substrate.mcp_policy
        if policy is None:
            return None
        for grant in policy.grants:
            if grant.name == server_name and grant.transport == "stdio":
                if grant.harness_credential_scopes:
                    return str(grant.harness_credential_scopes[0])
                return None
        return None

    def _server_by_name(self, name: str) -> McpServerConfig | None:
        for server in self.config.harness.mcp.servers:
            if server.name == name:
                return server
        return None

    @property
    def _sessions_root(self) -> Path:
        return Path(self.config.harness.sessions_root).expanduser().resolve()

    @property
    def _harness_url(self) -> str:
        raw_host = (self.config.harness.listen_host or "").strip()
        bare_host = raw_host.strip("[]")
        host = "localhost" if bare_host in {"", "0.0.0.0", "::", "127.0.0.1", "::1"} else raw_host
        return f"http://{host}:{self.config.harness.listen_port}"

    def _render_server(
        self,
        server: McpServerConfig,
        chat_id: str,
    ) -> dict[str, Any]:
        fmt = _PlaceholderFormatter(
            chat_id=chat_id,
            sessions_root=self._sessions_root,
            harness_url=self._harness_url,
        )
        if server.type == "http":
            headers: list[dict[str, str]] = []
            for raw_header in server.headers:
                rendered = fmt.format(raw_header)
                if "=" not in rendered:
                    raise ValueError(f"http MCP server {server.name!r} header must use Name=Value")
                name, value = rendered.split("=", 1)
                headers.append({"name": name, "value": value})
            return {
                "type": "http",
                "name": server.name,
                "url": fmt.format(server.url or ""),
                "headers": headers,
            }
        env = [fmt.format(e) for e in server.env]
        # Pass the harness URL and API key to subprocess MCP processes so they can
        # call back even if the server config omits the --harness-url CLI arg.
        if not any(e.startswith("HARNESS_URL=") for e in env):
            env.append(f"HARNESS_URL={self._harness_url}")
        harness_api_key = self.config.secrets.harness_api_key if self.config.secrets else None
        if harness_api_key and not any(e.startswith("HARNESS_API_KEY=") for e in env):
            env.append(f"HARNESS_API_KEY={harness_api_key}")
        # Scoped broker credentials are harness-issued ephemeral values. Never
        # trust a static operator/server-supplied value; replace it with the
        # exact per-(server, chat, scope) credential when a grant declares one.
        env = [e for e in env if not e.startswith(f"{AGY_HARNESS_BROKER_TOKEN_ENV}=")]
        scope = self._credential_scope_for(server.name)
        if scope and self.broker_issuer is not None:
            sender = None
            if scope == "mesh-runtime":
                sender = self.config.harness.mesh.agent_name
                if not sender:
                    raise ValueError(
                        "mesh-runtime broker credential requires harness.mesh.agent_name"
                    )
            token = self.broker_issuer.issue(  # type: ignore[attr-defined]
                server_name=server.name,
                chat_id=chat_id,
                scope=scope,
                sender=sender,
            )
            env.append(f"{AGY_HARNESS_BROKER_TOKEN_ENV}={token}")
        # receipt/1: the diploid-mesh stdio subprocess builds its own
        # MeshConfig from env — propagate harness mesh.receipt so the
        # send-side block and receipt dir match the YAML config exactly.
        if server.name == "diploid-mesh":
            rc = self.config.harness.mesh.receipt
            receipt_env = {
                "MESH_RECEIPT_ENABLED": "1" if rc.enabled else "0",
                "MESH_RECEIPTS_DIR": str(
                    rc.receipts_dir or (Path(self._sessions_root).parent / "mesh-receipts")
                ),
                "MESH_RECEIPT_BLOCK_MAX_AGE_S": str(rc.predecessor_block_max_age_s),
                "MESH_RECEIPT_QUERY_TIMEOUT_S": str(rc.query_timeout_s),
                "MESH_RECEIPT_RATE_LIMIT_PER_MIN": str(rc.rate_limit_per_minute),
            }
            for key, value in receipt_env.items():
                if not any(e.startswith(f"{key}=") for e in env):
                    env.append(f"{key}={value}")
        return {
            "name": server.name,
            "command": fmt.format(server.command),
            "args": [fmt.format(a) for a in server.args],
            "env": env,
        }

    def default_enabled_names(self) -> set[str]:
        return set(self.config.harness.mcp.default_enabled or [])

    def enabled_servers(
        self,
        chat_id: str,
        enabled_names: set[str] | list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Return the ACP `mcpServers` list for this chat."""
        if enabled_names is None:
            enabled_names = self._chat_enabled.get(chat_id, self.default_enabled_names())
        names = set(enabled_names)

        out: list[dict[str, Any]] = []
        for server in self.config.harness.mcp.servers:
            if server.disabled and server.name in names:
                continue
            if server.name not in names:
                continue
            if server.name == "test-stdio":
                continue
            out.append(self._render_server(server, chat_id))
        return out

    def list_servers(self) -> list[dict[str, Any]]:
        return [
            {
                "name": s.name,
                "command": s.command,
                "args": s.args,
                "env": s.env,
                "disabled": s.disabled,
            }
            for s in self.config.harness.mcp.servers
        ]

    def set_chat_enabled(self, chat_id: str, names: set[str] | list[str]) -> None:
        self._chat_enabled[chat_id] = set(names)
