"""Substrate profile seam for ACP-compatible agent binaries.

The profile owns behavior that differs between ACP substrates (Devin, agy,
future compatible binaries) while the transport/session machinery remains
generic.  WO-20261218-6 intentionally implements only the Devin-preserving
half: behavior is extracted behind the seam, not changed.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import os
import re
import subprocess
import tomllib
from pathlib import Path
from typing import Any, Literal, Protocol
from urllib.parse import urlsplit

from diploid_agent._compat import subprocess_hidden_kwargs
from diploid_agent.acp_client.mcp_bridge import McpHttpBridgeManager, stdio_spec_from_server
from diploid_agent.acp_client.substrate_home import (
    AgyStateLayout,
    AgyWritableRoot,
    SubstrateHome,
)
from diploid_agent.acp_client.utils import (
    _devin_credentials_paths,
    _devin_default_start_args,
    _extract_windsurf_key,
    _load_windsurf_api_key,
    _normalize_model,
    _resolve_agent_bin,
)

logger = logging.getLogger(__name__)


class McpDeliveryStrategy(Protocol):
    """How a substrate expects MCP server definitions to be delivered."""

    restart_on_drift: bool

    def normalize(self, sandbox: Any, servers: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
        """Return the substrate-normalized server list."""

    def prepare_transport(self, sandbox: Any, servers: list[dict[str, Any]]) -> None:
        """Prepare substrate state before the transport starts."""

    def rewrite_before_session(self, sandbox: Any, servers: list[dict[str, Any]] | None) -> None:
        """Refresh any substrate state needed before session establishment."""

    def new_payload(self, servers: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Return the ``mcpServers`` payload for ``session/new``."""

    def resume_payload(self, servers: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Return the ``mcpServers`` payload for resume/load."""


class ConfigFileMcpDelivery:
    """Devin's file-based MCP delivery behavior, extracted unchanged."""

    restart_on_drift = True

    def normalize(self, sandbox: Any, servers: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
        return sandbox.normalize_mcp_servers(servers)

    def prepare_transport(self, sandbox: Any, servers: list[dict[str, Any]]) -> None:
        sandbox.prepare(servers)

    def rewrite_before_session(self, sandbox: Any, servers: list[dict[str, Any]] | None) -> None:
        sandbox.write_mcp_configs(servers)

    def new_payload(self, servers: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return []

    def resume_payload(self, servers: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return []


_HTTP_HEADER_NAME_RE = re.compile(r"^[!#$%&'*+.^_`|~0-9A-Za-z-]+$")


class AgyHttpMcpDelivery:
    """HTTP-only MCP delivery for agy, with client-supervised stdio bridging.

    B2 evidence showed that inline stdio definitions are accepted but not
    started, while explicit HTTP MCP servers are initialized and callable.  This
    delivery therefore sends only HTTP entries on the wire.  Existing stdio
    definitions are hosted by the harness through a loopback bridge; direct
    remote/plaintext HTTP endpoints are rejected unless they are loopback.
    """

    restart_on_drift = False

    def __init__(self, home_preparer: Any | None = None, bridge_manager: Any | None = None) -> None:
        self._home_preparer = home_preparer
        self._bridge_manager = bridge_manager or McpHttpBridgeManager()

    def normalize(self, sandbox: Any, servers: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        names: set[str] = set()
        for server in sandbox.normalize_mcp_servers(servers):
            if not isinstance(server, dict):
                raise TypeError("agy MCP server entries must be objects")
            if server.get("disabled"):
                continue
            name = str(server.get("name", ""))
            if not name:
                raise RuntimeError("agy MCP server entries require a nonempty name")
            if name in names:
                raise RuntimeError("duplicate agy MCP server names are not supported")
            names.add(name)
            if server.get("type") == "http" and isinstance(server.get("_diploid_bridge"), dict):
                # Normalization must be idempotent: transport state stores the
                # internal bridged shape, while future ensure/resume paths pass
                # that state back through normalize. Reconstruct rather than
                # trusting the old URL because the bridge listener may have a
                # new ephemeral port after close/restart.
                spec = dict(server["_diploid_bridge"])
                spec["name"] = name
                out.append(self._normalize_bridged_stdio(spec))
                continue
            kind = server.get("type") or "stdio"
            if kind == "http":
                out.append(self._normalize_direct_http(server))
            elif kind == "stdio":
                out.append(self._normalize_bridged_stdio(server))
            else:
                raise RuntimeError("agy MCP delivery supports only HTTP MCP or bridged stdio MCP")
        return out

    def _normalize_direct_http(self, server: dict[str, Any]) -> dict[str, Any]:
        allowed = {"type", "name", "url", "headers", "disabled"}
        unknown = sorted(set(server) - allowed)
        if unknown:
            raise RuntimeError("agy HTTP MCP server contains unsupported fields")
        if server.get("type") != "http":
            raise RuntimeError("agy HTTP MCP servers require explicit type='http'")
        url = str(server.get("url", ""))
        self._validate_http_url(url)
        return {
            "type": "http",
            "name": str(server["name"]),
            "url": url,
            "headers": self._normalize_headers(server.get("headers")),
        }

    def _normalize_bridged_stdio(self, server: dict[str, Any]) -> dict[str, Any]:
        allowed = {"type", "name", "command", "args", "env", "cwd", "disabled"}
        unknown = sorted(set(server) - allowed)
        if unknown:
            raise RuntimeError("agy bridged stdio MCP server contains unsupported fields")
        if not str(server.get("command", "")):
            raise RuntimeError("agy bridged stdio MCP server requires a command")
        args = server.get("args", [])
        if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
            raise RuntimeError("agy bridged stdio MCP args must be a list of strings")
        name = str(server["name"])
        spec = stdio_spec_from_server(server)
        return {
            "type": "http",
            "name": name,
            "url": self._bridge_manager.endpoint(name),
            "headers": [self._bridge_manager.auth_header],
            "_diploid_bridge": spec,
        }

    @staticmethod
    def _validate_http_url(url: str) -> None:
        try:
            parts = urlsplit(url)
        except ValueError as exc:
            raise RuntimeError("agy HTTP MCP URL is invalid") from exc
        if parts.scheme not in {"http", "https"} or not parts.hostname:
            raise RuntimeError("agy HTTP MCP URL must use http or https with a hostname")
        if parts.username or parts.password or parts.query or parts.fragment:
            raise RuntimeError("agy HTTP MCP URL must not contain credentials, query, or fragment")
        if parts.scheme == "http" and not AgyHttpMcpDelivery._is_loopback_hostname(parts.hostname):
            raise RuntimeError("agy HTTP MCP allows plaintext http only for loopback endpoints")

    @staticmethod
    def _is_loopback_hostname(hostname: str) -> bool:
        host = hostname.rstrip(".").lower()
        if host == "localhost":
            return True
        try:
            return ipaddress.ip_address(host).is_loopback
        except ValueError:
            return False

    @staticmethod
    def _normalize_headers(headers: Any) -> list[dict[str, str]]:
        if headers is None:
            return []
        items: list[tuple[Any, Any]] = []
        if isinstance(headers, dict):
            items = list(headers.items())
        elif isinstance(headers, list):
            for entry in headers:
                if not isinstance(entry, dict) or "name" not in entry or "value" not in entry:
                    raise RuntimeError("agy HTTP MCP headers must be name/value objects")
                items.append((entry["name"], entry["value"]))
        else:
            raise TypeError("agy HTTP MCP headers must be a mapping or list of objects")
        out: list[dict[str, str]] = []
        seen: set[str] = set()
        for raw_name, raw_value in items:
            name = str(raw_name)
            value = str(raw_value)
            if not name or not _HTTP_HEADER_NAME_RE.fullmatch(name):
                raise RuntimeError("agy HTTP MCP header name is invalid")
            if "\r" in value or "\n" in value:
                raise RuntimeError("agy HTTP MCP header values must not contain newlines")
            folded = name.lower()
            if folded in seen:
                raise RuntimeError("duplicate agy HTTP MCP header names are not supported")
            seen.add(folded)
            out.append({"name": name, "value": value})
        return out

    def prepare_transport(self, sandbox: Any, servers: list[dict[str, Any]]) -> None:
        if self._home_preparer is not None:
            self._home_preparer(sandbox)
        else:
            sandbox.prepare_isolated_home()
        self._reconcile_bridges(servers)

    def rewrite_before_session(self, sandbox: Any, servers: list[dict[str, Any]] | None) -> None:
        if servers is not None:
            self._reconcile_bridges(servers)

    def _reconcile_bridges(self, servers: list[dict[str, Any]]) -> None:
        specs = {
            str(server["name"]): dict(server["_diploid_bridge"])
            for server in servers
            if isinstance(server, dict) and isinstance(server.get("_diploid_bridge"), dict)
        }
        self._bridge_manager.reconcile(specs)

    @staticmethod
    def _public_entries(servers: list[dict[str, Any]]) -> list[dict[str, Any]]:
        payload: list[dict[str, Any]] = []
        for server in servers:
            if server.get("disabled"):
                continue
            if server.get("type") != "http" or not server.get("url"):
                raise RuntimeError("agy MCP wire payload may contain only normalized HTTP entries")
            payload.append(
                {
                    "type": "http",
                    "name": str(server["name"]),
                    "url": str(server["url"]),
                    "headers": [dict(h) for h in server.get("headers", [])],
                }
            )
        return payload

    def new_payload(self, servers: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return self._public_entries(servers)

    def resume_payload(self, servers: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return self._public_entries(servers)

    def close(self) -> None:
        self._bridge_manager.stop_all()


class SubstrateProfile(Protocol):
    """Provider-specific ACP behavior behind the substrate seam."""

    name: str
    default_agent_bin: str
    mcp_delivery: McpDeliveryStrategy

    def resolve_agent_bin(self, agent_bin: str | Path) -> Path:
        """Resolve the configured substrate binary."""

    def default_start_args(self, model: str) -> list[str]:
        """Return default subprocess arguments for the substrate."""

    def normalize_model(self, model: str) -> str:
        """Normalize an operator-facing model id for this substrate."""

    def load_api_key(self) -> str | None:
        """Load the client credential, if one is required."""

    def load_engine_api_key(self) -> str | None:
        """Load the engine credential using legacy engine precedence."""

    def auth_environment(self, api_key: str | None) -> dict[str, str]:
        """Return auth environment variables for the child process."""

    def requires_api_key(self) -> bool:
        """Whether client construction must fail without an API key."""

    def load_model_context_windows(self, agent_bin: str | Path) -> dict[str, int | None]:
        """Return the substrate model-id to context-window map."""

    def session_mode(self, permission_mode: str) -> str:
        """Map diploid permission mode to this substrate's session mode."""

    def scrub_environment(self, env: dict[str, str]) -> dict[str, str]:
        """Remove provider-conflicting ambient environment before child spawn."""

    def expose_control_channel(self) -> bool:
        """Whether the child may receive harness control-socket credentials."""

    def isolate_data_home(self) -> bool:
        """Whether XDG data/cache state must stay inside the isolated home."""

    def validate_start_args(self, start_args: list[str]) -> None:
        """Validate substrate launch arguments before engine construction."""

    def validate_agent_info(self, agent_info: dict[str, Any]) -> None:
        """Validate the initialized subprocess identity for this substrate."""

    def validate_thought_level(
        self, thought_level: str, advertised_thoughts: list[str] | None = None
    ) -> None:
        """Validate an explicit thought level against server truth."""

    def requires_observed_thought_readback(self) -> bool:
        """Whether a thought-level mutation must be observed in server readback."""

    def decompose_model_thought(
        self,
        model: str,
        advertised_models: list[str] | None = None,
        advertised_thoughts: list[str] | None = None,
    ) -> tuple[str, str | None]:
        """Conservatively split a model choice into base model and thought level."""


class DevinSubstrateProfile:
    """Devin ACP behavior extracted unchanged behind the substrate seam."""

    name = "devin"
    default_agent_bin = "~/.local/bin/devin"

    def __init__(self) -> None:
        self.mcp_delivery = ConfigFileMcpDelivery()

    def resolve_agent_bin(self, agent_bin: str | Path) -> Path:
        return _resolve_agent_bin(agent_bin)

    def default_start_args(self, model: str) -> list[str]:
        # The engine historically dashed dotted aliases before constructing
        # start args, while the client normalized before calling the same
        # helper. Preserving the dash conversion here keeps both call paths
        # byte-compatible.
        return _devin_default_start_args(model.replace(".", "-"))

    def normalize_model(self, model: str) -> str:
        return _normalize_model(model)

    def load_api_key(self) -> str | None:
        return _load_windsurf_api_key() or os.environ.get("ACP_API_KEY")

    def load_engine_api_key(self) -> str | None:
        """Preserve the engine's legacy credentials-before-environment order."""
        for creds_path in _devin_credentials_paths():
            if creds_path.exists():
                try:
                    data = tomllib.loads(creds_path.read_text())
                except (OSError, tomllib.TOMLDecodeError) as exc:
                    logger.warning("Failed to read credentials from %s: %s", creds_path, exc)
                    continue
                if key := _extract_windsurf_key(data):
                    return key
        return os.environ.get("WINDSURF_API_KEY") or os.environ.get("ACP_API_KEY")

    def auth_environment(self, api_key: str | None) -> dict[str, str]:
        if not api_key:
            return {}
        return {"WINDSURF_API_KEY": api_key, "ACP_API_KEY": api_key}

    def requires_api_key(self) -> bool:
        return True

    def session_mode(self, permission_mode: str) -> str:
        return {
            "auto": "smart",
            "normal": "accept-edits",
            "accept-edits": "accept-edits",
            "smart": "smart",
            "dangerous": "bypass",
            "bypass": "bypass",
        }.get(permission_mode, "bypass")

    def scrub_environment(self, env: dict[str, str]) -> dict[str, str]:
        return env

    def expose_control_channel(self) -> bool:
        return True

    def isolate_data_home(self) -> bool:
        return False

    def validate_start_args(self, start_args: list[str]) -> None:
        return None

    def validate_agent_info(self, agent_info: dict[str, Any]) -> None:
        return None

    def validate_thought_level(
        self, thought_level: str, advertised_thoughts: list[str] | None = None
    ) -> None:
        return None

    def requires_observed_thought_readback(self) -> bool:
        return False

    def decompose_model_thought(
        self,
        model: str,
        advertised_models: list[str] | None = None,
        advertised_thoughts: list[str] | None = None,
    ) -> tuple[str, str | None]:
        return model, None

    def load_model_context_windows(self, agent_bin: str | Path) -> dict[str, int | None]:
        """Parse Devin ``models list --format json`` into a uid -> token map."""
        cache: dict[str, int | None] = {}
        bin_path = Path(agent_bin).expanduser()
        if not bin_path.exists():
            return cache
        try:
            proc = subprocess.run(
                [str(bin_path), "models", "list", "--format", "json"],
                capture_output=True,
                text=True,
                timeout=30.0,
                check=False,
                **subprocess_hidden_kwargs(),
            )
            if proc.returncode != 0:
                logger.debug("Failed to list models: %s", proc.stderr)
                return cache
            data = json.loads(proc.stdout)
            for family in data.get("families", []):
                for variant in family.get("variants", []):
                    uid = variant.get("model_uid")
                    tokens = variant.get("max_context_tokens")
                    if uid and isinstance(tokens, int):
                        cache[uid] = tokens
            dotted_cache = {uid.replace("-", "."): tokens for uid, tokens in cache.items() if uid}
            cache.update(dotted_cache)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Could not load model context windows: %s", exc)
        return cache


class AgySubstrateProfile:
    """Fail-closed agy substrate profile with explicit state-layout policy."""

    name = "agy"
    default_agent_bin = "~/.local/bin/agy"

    def __init__(
        self,
        *,
        seat_root: str | Path | None = None,
        home_root: str | Path | None = None,
        state_layout: AgyStateLayout | None = None,
        containment: Literal["sandbox-exec", "none"] = "sandbox-exec",
        writable_roots: list[AgyWritableRoot] | tuple[AgyWritableRoot, ...] | None = None,
        auth_method: str | None = None,
    ) -> None:
        if state_layout is None:
            raise ValueError("agy state_layout is required; there is no implicit default")
        if seat_root is not None and home_root is not None:
            seat_path = Path(seat_root).expanduser()
            legacy_path = Path(home_root).expanduser()
            if seat_path != legacy_path:
                raise ValueError("agy seat_root and legacy home_root disagree")
        effective_root = seat_root if seat_root is not None else home_root
        if effective_root is None:
            raise ValueError("agy seat_root is required for the selected state layout")
        expected_auth = "operator-existing" if state_layout == "shared-operator" else "unmanaged"
        if auth_method is None:
            auth_method = expected_auth
        if auth_method != expected_auth:
            raise ValueError(f"agy auth_method for {state_layout} must be {expected_auth!r}")
        self.auth_method = auth_method
        self.substrate_home = SubstrateHome(
            effective_root,
            state_layout=state_layout,
            containment=containment,
            writable_roots=writable_roots,
        )
        self.mcp_delivery = AgyHttpMcpDelivery(self.prepare_substrate_home)

    def prepare_substrate_home(self, sandbox: Any) -> None:
        """Prepare the explicitly configured durable agy seat layout."""
        sandbox.use_substrate_home(self.substrate_home)

    def home_environment(self) -> dict[str, str]:
        """Return the exact child environment allowlist for the selected layout."""
        return self.substrate_home.environment()

    def default_session_cwd(self) -> Path:
        """Return the durable per-seat workspace cwd."""
        return self.substrate_home.workspace_dir

    def wrap_launch_argv(self, argv: list[str]) -> list[str]:
        """Apply configured external process containment around the agy front process."""
        return self.substrate_home.wrap_launch_argv(argv)

    def resolve_agent_bin(self, agent_bin: str | Path) -> Path:
        return _resolve_agent_bin(agent_bin)

    def default_start_args(self, model: str) -> list[str]:
        return [
            "acp",
            "--process-per-session",
            "--sandbox",
            "--disable-telemetry",
            "--include-default-customizations=false",
        ]

    def normalize_model(self, model: str) -> str:
        return model.strip()

    def load_api_key(self) -> str | None:
        return None

    def load_engine_api_key(self) -> str | None:
        return None

    def auth_environment(self, api_key: str | None) -> dict[str, str]:
        return {}

    def requires_api_key(self) -> bool:
        return False

    def load_model_context_windows(self, agent_bin: str | Path) -> dict[str, int | None]:
        return {}

    def scrub_environment(self, env: dict[str, str]) -> dict[str, str]:
        blocked_exact = {
            "WINDSURF_API_KEY",
            "ACP_API_KEY",
            "DEVIN_API_KEY",
            "ANTHROPIC_API_KEY",
            "OPENAI_API_KEY",
            "OPENROUTER_API_KEY",
            "XAI_API_KEY",
        }
        blocked_prefixes = (
            "GEMINI_",
            "GOOGLE_",
            "GCLOUD_",
            "GOOGLE_APPLICATION_CREDENTIALS",
            "DIPLOID_",
        )
        return {
            key: value
            for key, value in env.items()
            if key not in blocked_exact and not key.startswith(blocked_prefixes)
        }

    def expose_control_channel(self) -> bool:
        return False

    def isolate_data_home(self) -> bool:
        return True

    def validate_start_args(self, start_args: list[str]) -> None:
        """Fail closed on anything beyond the proven early-pilot launch shape."""
        if not start_args or start_args[0] != "acp":
            raise ValueError("agy start_args must begin with the acp subcommand")

        required_true = {"--process-per-session", "--sandbox", "--disable-telemetry"}
        allowed_true = {*required_true, "--stdio"}
        customization = "--include-default-customizations"
        seen: set[str] = set()
        for arg in start_args[1:]:
            if not arg.startswith("--"):
                raise ValueError(f"agy start_args contain unexpected positional argument: {arg}")
            flag, separator, raw_value = arg.partition("=")
            if flag in seen:
                raise ValueError(f"agy start_args duplicate protected flag: {flag}")
            if flag != customization and flag not in allowed_true:
                raise ValueError(f"agy start_args contain unapproved early-pilot flag: {flag}")
            seen.add(flag)
            if separator:
                if raw_value not in {"true", "false"}:
                    raise ValueError(f"agy boolean flag {flag} has invalid value {raw_value!r}")
                effective = raw_value == "true"
            else:
                effective = True
            if flag == customization:
                if not separator or effective:
                    raise ValueError("agy default customizations must remain disabled")
            elif not effective:
                raise ValueError(f"agy safety flag {flag} must not be disabled")

        missing = sorted(required_true.difference(seen))
        if customization not in seen:
            missing.append(f"{customization}=false")
        if missing:
            raise ValueError(f"agy start_args missing required safety flags: {', '.join(missing)}")

    def validate_agent_info(self, agent_info: dict[str, Any]) -> None:
        identity = " ".join(str(agent_info.get(key, "")) for key in ("name", "title")).lower()
        if "antigravity" not in identity and "agy" not in identity:
            raise ValueError(f"agy substrate initialized unexpected agent identity: {agent_info!r}")

    def validate_thought_level(
        self, thought_level: str, advertised_thoughts: list[str] | None = None
    ) -> None:
        thoughts = set(advertised_thoughts or [])
        if not thoughts:
            raise ValueError("agy thought_level selection requires server-advertised configOptions")
        if thought_level not in thoughts:
            raise ValueError(f"agy thought_level {thought_level!r} is not server-advertised")

    def requires_observed_thought_readback(self) -> bool:
        return True

    def session_mode(self, permission_mode: str) -> str:
        """Map explicitly supported modes without implying filesystem containment.

        No observed agy mode is a filesystem containment boundary: ``write_file``
        bypasses client permission mediation in ``default``, ``accept-edits``, and
        ``plan``. External per-seat home/workspace/OS confinement must supply the boundary.
        """
        modes = {
            "default": "default",
            "normal": "default",
            "accept-edits": "accept-edits",
        }
        if permission_mode not in modes:
            raise ValueError(
                f"unsupported agy permission_mode {permission_mode!r}; auto and plan are evidence-blocked, use default, normal, or accept-edits"
            )
        return modes[permission_mode]

    def decompose_model_thought(
        self,
        model: str,
        advertised_models: list[str] | None = None,
        advertised_thoughts: list[str] | None = None,
    ) -> tuple[str, str | None]:
        """Split only when the base is explicitly advertised by server truth."""
        candidate = model.strip()
        advertised = set(advertised_models or [])
        if not advertised:
            raise ValueError("agy model selection requires server-advertised configOptions")
        for thought in ("xhigh", "medium", "high", "low"):
            suffix = f"-{thought}"
            if candidate.endswith(suffix):
                base = candidate[: -len(suffix)]
                thoughts = set(advertised_thoughts or [])
                if base in advertised and thought in thoughts:
                    return base, thought
                raise ValueError(
                    f"agy model/thought combination {candidate!r} is not server-advertised"
                )
        if candidate not in advertised:
            raise ValueError(f"agy model {candidate!r} is not server-advertised")
        return candidate, None


def default_substrate_profile() -> DevinSubstrateProfile:
    """Return the legacy default substrate profile."""

    return DevinSubstrateProfile()
