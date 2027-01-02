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
import stat
import subprocess
import threading
import tomllib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol
from urllib.parse import urlsplit

from diploid_agent._compat import subprocess_hidden_kwargs
from diploid_agent.acp_client.agy_child_containment import AgyMcpChildContainmentBuilder
from diploid_agent.acp_client.mcp_bridge import (
    BridgeServerPolicy,
    McpHttpBridgeManager,
    _env_list_to_map,
    stdio_spec_from_server,
)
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
from diploid_agent.config import (
    AgyMcpPolicyConfig,
    AgyMcpServerGrantConfig,
    AgySettingsConfig,
    _path_within,
    _paths_may_alias,
    _permission_path_comparison_key,
    agy_mcp_grant_expired,
    assert_agy_mcp_policy_not_expired,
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

    def update_policy(self, policy: Any) -> None:
        raise RuntimeError(
            "MCP containment policy updates are supported only for the agy substrate"
        )


_HTTP_HEADER_NAME_RE = re.compile(r"^[!#$%&'*+.^_`|~0-9A-Za-z-]+$")
_REJECT_OPTION_ID_RE = re.compile(
    r"^(?:reject|deny)(?:[_-]?(?:once|always|all))?$",
    re.IGNORECASE,
)
_ALLOW_ONCE_OPTION_ID_RE = re.compile(r"^allow[_-]?once$", re.IGNORECASE)
_READ_FILE_RAW_INPUT_KEYS = ("file_path", "path", "absolute_path", "Path")
_READ_FILE_TOOL_NAMES = {"read", "read_file", "view_file"}
_WRITE_FILE_TOOL_NAMES = {"write_file", "edit_file", "multi_edit", "patch_file"}
_EXECUTE_TOOL_NAMES = {"run_command"}

PermissionAssessmentClassification = Literal[
    "static_allow",
    "dynamic_candidate",
    "static_deny",
    "invalid_or_ambiguous",
    "protected_deny",
]


@dataclass(frozen=True, slots=True)
class AgyPermissionAssessment:
    """Structured, fail-closed classification of one agy permission request."""

    classification: PermissionAssessmentClassification
    decision: dict[str, Any]
    reason: str
    requested_path: str | None = None
    canonical_path: Path | None = None
    allow_once_option_id: str | None = None
    reject_once_option_id: str | None = None


_PROTECTED_KEY_EXTENSIONS = frozenset({".pem", ".key", ".p12", ".pfx", ".kdbx", ".asc"})
_PROTECTED_EXACT_BASENAMES = frozenset(
    {
        ".env",
        ".git-credentials",
        ".netrc",
        ".npmrc",
        "secrets.env",
        "auth.json",
        "cookies",
        "credentials.toml",
        "login data",
        "token.json",
        "tokens.json",
        "web data",
    }
)
_PROTECTED_CREDENTIAL_NAME_MARKERS = ("auth", "credential", "secret", "token")


def _permission_name_key(value: str) -> str:
    return _permission_path_comparison_key(Path(value))


def _operator_home_for_protected_paths() -> Path | None:
    try:
        return Path.home().expanduser().resolve(strict=False)
    except (OSError, RuntimeError):
        return None


def _baseline_protected_permission_path(path: Path) -> bool:
    """Conservatively recognize credential-like paths that no button may release."""
    name_key = _permission_name_key(path.name)
    suffix_key = path.suffix.casefold()
    if name_key in _PROTECTED_EXACT_BASENAMES:
        return True
    if name_key.startswith(".env."):
        return True
    if name_key.startswith("secrets-") and name_key.endswith(".env"):
        return True
    if suffix_key in _PROTECTED_KEY_EXTENSIONS or suffix_key in {
        ".keychain",
        ".keychain-db",
    }:
        return True

    home = _operator_home_for_protected_paths()
    if home is None:
        # Without a trustworthy home boundary the protected-set evidence is
        # incomplete; dynamic approval must fail closed rather than guess.
        return True

    protected_roots = [
        home / ".ssh",
        home / ".gnupg",
        home / ".aws",
        home / ".azure",
        home / ".config" / "gcloud",
        home / ".config" / "google",
        home / ".config" / "gh",
        home / ".docker",
        home / ".kube",
        home / "Library" / "Keychains",
    ]
    if any(_path_within(path, root) for root in protected_roots):
        return True
    if _paths_may_alias(path, home / ".claude.json"):
        return True

    credential_store_roots = [
        home / ".devin",
        home / ".hermes",
        home / ".claude",
        home / ".codeium",
        home / ".windsurf",
        home / ".agy",
        home / ".antigravity",
    ]
    if any(_path_within(path, root) for root in credential_store_roots):
        if any(marker in name_key for marker in _PROTECTED_CREDENTIAL_NAME_MARKERS):
            return True
        if name_key in {"config.json", "config.yaml", "config.yml", "hosts.yml"}:
            return True
    return False


def _protected_permission_path(path: Path, configured_paths: Iterable[str | Path]) -> bool:
    if _baseline_protected_permission_path(path):
        return True
    for raw in configured_paths:
        try:
            protected = Path(raw).expanduser().resolve(strict=False)
        except (OSError, RuntimeError, TypeError, ValueError):
            # A malformed protected-set entry is uncertainty in the security
            # boundary itself. Treat the target as protected rather than dropping it.
            return True
        if _paths_may_alias(path, protected) or _path_within(path, protected):
            return True
    return False


class AgyHttpMcpDelivery:
    """HTTP-only MCP delivery for agy, with client-supervised stdio bridging.

    B2 evidence showed that inline stdio definitions are accepted but not
    started, while explicit HTTP MCP servers are initialized and callable.  This
    delivery therefore sends only HTTP entries on the wire.  Existing stdio
    definitions are hosted by the harness through a loopback bridge.  Every
    enabled entry requires an exact agy MCP policy grant; the empty default
    policy admits an empty server list and denies every server. Admission
    covers the production normalize/prepare/payload paths; private raw ACP
    call seams remain same-trust harness/probe surfaces outside this boundary.
    """

    restart_on_drift = False

    def __init__(
        self,
        home_preparer: Any | None = None,
        bridge_manager: Any | None = None,
        *,
        mcp_policy: AgyMcpPolicyConfig | dict[str, Any] | None = None,
        child_containment_builder: AgyMcpChildContainmentBuilder | None = None,
        harness_api_key: str | None = None,
    ) -> None:
        self._home_preparer = home_preparer
        self._bridge_manager = bridge_manager or McpHttpBridgeManager()
        self._child_containment_builder = child_containment_builder
        self._harness_api_key = harness_api_key
        self._policy_lock = threading.RLock()
        self._policy = self._coerce_policy(mcp_policy)

    @staticmethod
    def _coerce_policy(
        policy: AgyMcpPolicyConfig | dict[str, Any] | None,
    ) -> AgyMcpPolicyConfig:
        if policy is None:
            return AgyMcpPolicyConfig()
        if isinstance(policy, AgyMcpPolicyConfig):
            copied = policy.model_copy(deep=True)
        elif isinstance(policy, dict):
            copied = AgyMcpPolicyConfig.model_validate(policy)
        else:
            raise TypeError("agy MCP policy must be an AgyMcpPolicyConfig")
        # Object inputs bypass Pydantic re-validation through model_copy. Expiry
        # is therefore re-checked at every external delivery boundary, whether
        # the caller supplied a mapping or a previously constructed object.
        assert_agy_mcp_policy_not_expired(copied)
        return copied

    def _policy_snapshot(self) -> AgyMcpPolicyConfig:
        with self._policy_lock:
            return self._policy.model_copy(deep=True)

    @property
    def policy(self) -> AgyMcpPolicyConfig:
        """Return a defensive copy of the active agy MCP policy."""
        return self._policy_snapshot()

    @staticmethod
    def _grant_for(
        policy: AgyMcpPolicyConfig, name: str, transport: str
    ) -> AgyMcpServerGrantConfig | None:
        for grant in policy.grants:
            if grant.name == name and grant.transport == transport:
                # A policy object may age in memory after construction. Expired
                # grants are uniformly treated as ungranted at delivery edges.
                if agy_mcp_grant_expired(grant):
                    return None
                return grant
        return None

    @staticmethod
    def _runtime_policy(
        policy: AgyMcpPolicyConfig, grant: AgyMcpServerGrantConfig
    ) -> BridgeServerPolicy:
        return BridgeServerPolicy.exact(
            methods=grant.methods,
            tools=grant.tools,
            request_timeout_s=(
                grant.request_timeout_s
                if grant.request_timeout_s is not None
                else policy.default_request_timeout_s
            ),
            tool_timeouts=grant.tool_timeouts,
            expires_at_epoch=grant.expires_at.timestamp() if grant.expires_at else None,
        )

    def normalize(self, sandbox: Any, servers: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
        policy = self._policy_snapshot()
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

            bridged = isinstance(server.get("_diploid_bridge"), dict)
            kind = "stdio" if bridged else str(server.get("type") or "stdio")
            if kind not in {"stdio", "http"}:
                raise RuntimeError("agy MCP delivery supports only HTTP MCP or bridged stdio MCP")
            grant = self._grant_for(policy, name, kind)
            if grant is None:
                self._bridge_manager.revoke_child(name)
                raise RuntimeError(
                    "agy MCP server is not granted by active policy for its transport"
                )
            try:
                if kind == "http":
                    out.append(self._normalize_direct_http(server, grant))
                else:
                    source = dict(server["_diploid_bridge"]) if bridged else dict(server)
                    source["name"] = name
                    out.append(self._normalize_bridged_stdio(source, grant))
            except Exception:
                # Admission is fail-closed for live state as well as future
                # wire state: a rejected same-named entry must not leave an
                # older bridged child reachable behind the listener.
                self._bridge_manager.revoke_child(name)
                raise
        return out

    def _normalize_direct_http(
        self, server: dict[str, Any], grant: AgyMcpServerGrantConfig
    ) -> dict[str, Any]:
        allowed = {"type", "name", "url", "headers", "disabled"}
        unknown = sorted(set(server) - allowed)
        if unknown:
            raise RuntimeError("agy HTTP MCP server contains unsupported fields")
        if server.get("type") != "http":
            raise RuntimeError("agy HTTP MCP servers require explicit type='http'")
        if not grant.allow_unfiltered_http:
            raise RuntimeError("agy direct HTTP MCP requires allow_unfiltered_http")
        url = str(server.get("url", ""))
        self._validate_http_url(url)
        parts = urlsplit(url)
        if (
            parts.hostname
            and not self._is_loopback_hostname(parts.hostname)
            and not grant.allow_remote_http
        ):
            raise RuntimeError("agy remote HTTP MCP requires allow_remote_http")
        # A same-named stdio bridge cannot coexist with a direct transport
        # admission. Removing it here keeps transport replacement fail-closed
        # even before the next bridge reconcile pass.
        self._bridge_manager.revoke_child(str(server["name"]))
        return {
            "type": "http",
            "name": str(server["name"]),
            "url": url,
            "headers": self._normalize_headers(server.get("headers")),
        }

    @staticmethod
    def _validate_stdio_shape(server: dict[str, Any]) -> None:
        if not str(server.get("command", "")):
            raise RuntimeError("agy bridged stdio MCP server requires a command")
        args = server.get("args", [])
        if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
            raise RuntimeError("agy bridged stdio MCP args must be a list of strings")

    @staticmethod
    def _validate_stdio_pins(server: dict[str, Any], grant: AgyMcpServerGrantConfig) -> None:
        if grant.command_pin is not None and str(server.get("command", "")) != grant.command_pin:
            raise RuntimeError("agy MCP stdio command does not match the grant launch pin")
        if grant.args_pin is not None and list(server.get("args", [])) != grant.args_pin:
            raise RuntimeError("agy MCP stdio args do not match the grant launch pin")
        cwd = server.get("cwd")
        actual_cwd = str(cwd) if cwd else None
        if grant.cwd_pin is not None and actual_cwd != grant.cwd_pin:
            raise RuntimeError("agy MCP stdio cwd does not match the grant launch pin")

    def _sanitize_stdio_env(self, env: Any, grant: AgyMcpServerGrantConfig) -> dict[str, str]:
        raw = _env_list_to_map(env)
        sanitized = {key: raw[key] for key in grant.env_allowlist if key in raw}
        if grant.allow_harness_url and "HARNESS_URL" in raw:
            sanitized["HARNESS_URL"] = raw["HARNESS_URL"]
        if grant.harness_credential_scopes and "DIPLOID_HARNESS_BROKER_TOKEN" in raw:
            sanitized["DIPLOID_HARNESS_BROKER_TOKEN"] = raw["DIPLOID_HARNESS_BROKER_TOKEN"]
        if grant.allow_harness_api_key and "HARNESS_API_KEY" in raw:
            sanitized["HARNESS_API_KEY"] = raw["HARNESS_API_KEY"]
        elif (
            grant.allow_harness_api_key
            and self._harness_api_key is not None
            and "HARNESS_API_KEY" not in sanitized
        ):
            sanitized["HARNESS_API_KEY"] = self._harness_api_key
        return sanitized

    def _stdio_spec_from_server(
        self, server: dict[str, Any], grant: AgyMcpServerGrantConfig
    ) -> dict[str, Any]:
        self._validate_stdio_shape(server)
        self._validate_stdio_pins(server, grant)
        spec_source = dict(server)
        env = self._sanitize_stdio_env(server.get("env"), grant)
        spec_source["env"] = env
        spec = stdio_spec_from_server(spec_source)
        containment = grant.child_containment
        if containment.backend == "seatbelt":
            if self._child_containment_builder is None:
                raise RuntimeError(
                    "seatbelt-contained agy MCP children require a containment builder"
                )
            rendered = self._child_containment_builder.render(
                server_name=str(server.get("name", grant.name)),
                command=str(spec.get("command", "")),
                args=[str(a) for a in spec.get("args", [])],
                env=env,
                config=containment,
            )
            spec["env"] = rendered.env
            spec["containment"] = rendered.spec_entry
        else:
            spec["containment"] = {"backend": "none"}
        return spec

    def _normalize_bridged_stdio(
        self, server: dict[str, Any], grant: AgyMcpServerGrantConfig
    ) -> dict[str, Any]:
        allowed = {"type", "name", "command", "args", "env", "cwd", "disabled", "containment"}
        unknown = sorted(set(server) - allowed)
        if unknown:
            raise RuntimeError("agy bridged stdio MCP server contains unsupported fields")
        name = str(server["name"])
        spec = self._stdio_spec_from_server(server, grant)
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
        # Policy snapshots and bridge reconciliation use the same serialization
        # domain as explicit policy replacement. This avoids a stale snapshot
        # re-applying an older bridge policy after a newer update has already
        # been reconciled.
        with self._policy_lock:
            policy = self._policy_snapshot()
            specs: dict[str, dict[str, Any]] = {}
            policies: dict[str, BridgeServerPolicy] = {}
            for server in servers:
                if not isinstance(server, dict) or not isinstance(
                    server.get("_diploid_bridge"), dict
                ):
                    continue
                name = str(server.get("name", ""))
                grant = self._grant_for(policy, name, "stdio")
                if grant is None:
                    continue
                try:
                    spec = self._stdio_spec_from_server(dict(server["_diploid_bridge"]), grant)
                except (RuntimeError, ValueError, OSError) as exc:
                    logger.warning("Failed to reconcile bridged MCP server %s: %s", name, exc)
                    continue
                specs[name] = spec
                policies[name] = self._runtime_policy(policy, grant)
            self._bridge_manager.reconcile(specs, policies)
            if self._child_containment_builder is not None:
                self._child_containment_builder.prune_inactive_servers(set(specs))

    def _public_entries(self, servers: list[dict[str, Any]]) -> list[dict[str, Any]]:
        policy = self._policy_snapshot()
        payload: list[dict[str, Any]] = []
        for server in servers:
            if server.get("disabled"):
                continue
            if server.get("type") != "http" or not server.get("url"):
                raise RuntimeError("agy MCP wire payload may contain only normalized HTTP entries")
            name = str(server["name"])
            expected_transport = (
                "stdio" if isinstance(server.get("_diploid_bridge"), dict) else "http"
            )
            if self._grant_for(policy, name, expected_transport) is None:
                raise RuntimeError("agy MCP wire payload entry is not granted by active policy")
            payload.append(
                {
                    "type": "http",
                    "name": name,
                    "url": str(server["url"]),
                    "headers": [dict(h) for h in server.get("headers", [])],
                }
            )
        return payload

    def new_payload(self, servers: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return self._public_entries(servers)

    def resume_payload(self, servers: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return self._public_entries(servers)

    def update_policy(self, policy: AgyMcpPolicyConfig | dict[str, Any] | None) -> None:
        """Replace policy and synchronously re-evaluate live bridged children.

        Method/tool/timeout-only changes update the bridge policy map without
        restarting unchanged children. Re-sanitized environment or launch-spec
        changes still restart through the bridge's spec-key mechanism. Direct
        HTTP entries are outside this boundary: once exposed to agy they cannot
        be actively revoked by the bridge, so this method deliberately does not
        pretend to retract them.
        """
        new_policy = self._coerce_policy(policy)
        # Hold the policy lock across both the swap and the bridge reconcile.
        # Otherwise two concurrent replacements can interleave as policy A/B
        # but bridge-map B/A, leaving the live bridge policy behind the active
        # delivery policy. This serializes policy application; it does not make
        # independently issued MCP requests atomic with the replacement.
        with self._policy_lock:
            self._policy = new_policy
            active_policy = new_policy.model_copy(deep=True)
            specs: dict[str, dict[str, Any]] = {}
            policies: dict[str, BridgeServerPolicy] = {}
            for name, current_spec in self._bridge_manager.child_specs().items():
                grant = self._grant_for(active_policy, name, "stdio")
                if grant is None:
                    continue
                try:
                    spec = self._stdio_spec_from_server(current_spec, grant)
                except (RuntimeError, ValueError, OSError) as exc:
                    logger.warning("Failed to reconcile bridged MCP server %s: %s", name, exc)
                    continue
                specs[name] = spec
                policies[name] = self._runtime_policy(active_policy, grant)
            self._bridge_manager.reconcile(specs, policies)
            if self._child_containment_builder is not None:
                self._child_containment_builder.prune_inactive_servers(set(specs))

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

    def pre_subcommand_args(self) -> list[str]:
        """Return arguments rendered before the ``acp`` subcommand, if any."""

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

    def permission_decision(self, params: dict[str, Any]) -> dict[str, Any]:
        """Return the ACP response for a ``session/request_permission`` call."""


class DevinSubstrateProfile:
    """Devin ACP behavior extracted unchanged behind the substrate seam."""

    name = "devin"
    default_agent_bin = "~/.local/bin/devin"

    def __init__(self) -> None:
        self.mcp_delivery = ConfigFileMcpDelivery()

    def update_mcp_policy(self, policy: Any) -> None:
        raise RuntimeError(
            "MCP containment policy updates are supported only for the agy substrate"
        )

    def resolve_agent_bin(self, agent_bin: str | Path) -> Path:
        return _resolve_agent_bin(agent_bin)

    def default_start_args(self, model: str) -> list[str]:
        # The engine historically dashed dotted aliases before constructing
        # start args, while the client normalized before calling the same
        # helper. Preserving the dash conversion here keeps both call paths
        # byte-compatible.
        return _devin_default_start_args(model.replace(".", "-"))

    def pre_subcommand_args(self) -> list[str]:
        return []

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

    def permission_decision(self, params: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(params, dict):
            return {"outcome": {"outcome": "cancelled"}}
        options = params.get("options")
        if options is None or options == []:
            return {"outcome": {"outcome": "selected", "optionId": "allow"}}
        if isinstance(options, list):
            first = options[0]
            if isinstance(first, dict):
                opt_id = first.get("optionId")
                if isinstance(opt_id, str) and opt_id:
                    return {"outcome": {"outcome": "selected", "optionId": opt_id}}
        return {"outcome": {"outcome": "cancelled"}}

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
        mcp_policy: AgyMcpPolicyConfig | dict[str, Any] | None = None,
        read_file_allowlist: list[str | Path] | tuple[str | Path, ...] | None = None,
        write_file_allowlist: list[str | Path] | tuple[str | Path, ...] | None = None,
        harness_api_key: str | None = None,
        agy_terminal_sandbox: bool = True,
        agy_settings: AgySettingsConfig | dict[str, Any] | None = None,
    ) -> None:
        self.terminal_sandbox = bool(agy_terminal_sandbox)
        if agy_settings is None or isinstance(agy_settings, AgySettingsConfig):
            self.agy_settings = agy_settings
        else:
            self.agy_settings = AgySettingsConfig.model_validate(agy_settings)
        native_sandbox = self.agy_settings.enableTerminalSandbox if self.agy_settings else None
        if self.terminal_sandbox:
            if native_sandbox is False:
                raise ValueError(
                    "agy_terminal_sandbox=true conflicts with "
                    "agy_settings.enableTerminalSandbox=false; --sandbox/settings "
                    "precedence is unpinned, keep them consistent"
                )
        elif native_sandbox is not False:
            raise ValueError(
                "agy_terminal_sandbox=false requires agy_settings.enableTerminalSandbox=false"
            )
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
        resolved_write_paths: list[Path] = []
        for raw_path in write_file_allowlist or []:
            candidate = Path(raw_path).expanduser()
            if not candidate.is_absolute():
                raise ValueError("agy write_file_allowlist paths must be absolute")
            if candidate.is_symlink():
                raise ValueError("agy write_file_allowlist paths must not be symlinks")
            resolved_write_paths.append(candidate.resolve())
        if len(set(resolved_write_paths)) != len(resolved_write_paths):
            raise ValueError("agy write_file_allowlist paths must resolve distinctly")
        self.substrate_home = SubstrateHome(
            effective_root,
            state_layout=state_layout,
            containment=containment,
            writable_roots=writable_roots,
            extra_writable_paths=resolved_write_paths,
        )
        self.mcp_delivery = AgyHttpMcpDelivery(
            self.prepare_substrate_home,
            mcp_policy=mcp_policy,
            child_containment_builder=AgyMcpChildContainmentBuilder(
                seat_root=self.substrate_home.root
            ),
            harness_api_key=harness_api_key,
        )
        resolved_read_paths: list[Path] = []
        for raw_path in read_file_allowlist or []:
            candidate = Path(raw_path).expanduser()
            if not candidate.is_absolute():
                raise ValueError("agy read_file_allowlist paths must be absolute")
            resolved_read_paths.append(candidate.resolve())
        if len(set(resolved_read_paths)) != len(resolved_read_paths):
            raise ValueError("agy read_file_allowlist paths must resolve distinctly")
        # Each entry covers itself and its descendants, even if it doesn't exist yet.
        self.read_file_allowlist = frozenset(resolved_read_paths)
        # Write allowlist entries carry the same subtree semantics and are also
        # rendered into the seatbelt profile via extra_writable_paths so the
        # permission grant and the OS sandbox stay consistent.
        self.write_file_allowlist = frozenset(resolved_write_paths)

    def prepare_substrate_home(self, sandbox: Any) -> None:
        """Prepare the explicitly configured durable agy seat layout."""
        sandbox.use_substrate_home(self.substrate_home)

    def update_mcp_policy(self, policy: AgyMcpPolicyConfig | dict[str, Any] | None) -> None:
        """Synchronously apply a replacement agy MCP containment policy."""
        self.mcp_delivery.update_policy(policy)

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
        args = ["acp", "--process-per-session"]
        if getattr(self, "terminal_sandbox", True):
            args.append("--sandbox")
        args += ["--disable-telemetry", "--include-default-customizations=false"]
        return args

    def pre_subcommand_args(self) -> list[str]:
        settings = getattr(self, "agy_settings", None)
        if settings is None:
            return []
        return [f"--settings={settings.canonical_json()}"]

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
        """Fail closed on anything beyond the proven launch shape."""
        if not start_args or start_args[0] != "acp":
            raise ValueError("agy start_args must begin with the acp subcommand")

        terminal_sandbox = getattr(self, "terminal_sandbox", True)
        required_true = {"--process-per-session", "--disable-telemetry"}
        if terminal_sandbox:
            required_true.add("--sandbox")
        allowed_true = {*required_true, "--stdio"}
        customization = "--include-default-customizations"
        seen: set[str] = set()
        for arg in start_args[1:]:
            if not arg.startswith("--"):
                raise ValueError(f"agy start_args contain unexpected positional argument: {arg}")
            flag, separator, raw_value = arg.partition("=")
            if flag == "--settings":
                raise ValueError(
                    "raw --settings in agy start_args is rejected; "
                    "substrate.agy_settings is the only --settings path"
                )
            if flag == "--sandbox" and not terminal_sandbox:
                raise ValueError(
                    "agy start_args must not carry --sandbox when agy_terminal_sandbox is false"
                )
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

        No observed agy mode is a filesystem containment boundary. Permission
        mediation can fail closed or statically scope compliant requests, but it
        remains mediation rather than hard confinement. External per-seat
        home/workspace/OS confinement must supply the boundary.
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

    @staticmethod
    def _decoded_permission_path_text(value: Any) -> str | None:
        if not isinstance(value, str) or not value.strip():
            return None
        text = value.strip()
        if len(text) >= 2 and text.startswith('"') and text.endswith('"'):
            try:
                decoded = json.loads(text)
            except json.JSONDecodeError:
                decoded = None
            if isinstance(decoded, str):
                text = decoded.strip()
        return text

    @classmethod
    def _canonical_permission_path(cls, value: Any) -> Path | None:
        text = cls._decoded_permission_path_text(value)
        if text is None:
            return None
        candidate = Path(text).expanduser()
        if not candidate.is_absolute():
            return None
        try:
            return candidate.resolve()
        except (OSError, RuntimeError):
            return None

    @staticmethod
    def _exact_permission_path_text(value: Any) -> str | None:
        """Return the wire spelling unchanged when it can name a filesystem path."""
        if not isinstance(value, str) or value == "":
            return None
        if "\x00" in value:
            return None
        return value

    @staticmethod
    def _canonical_exact_permission_path(text: str) -> Path | None:
        """Canonicalize the exact wire spelling without strip/decode/home expansion."""
        try:
            candidate = Path(text)
        except ValueError:
            return None
        if not candidate.is_absolute():
            return None
        try:
            return candidate.resolve()
        except (OSError, RuntimeError, ValueError):
            return None

    @classmethod
    def _read_permission_path(cls, tool_call: dict[str, Any]) -> Path | None:
        paths: set[Path] = set()
        raw_input = tool_call.get("rawInput")
        if isinstance(raw_input, dict):
            for key in _READ_FILE_RAW_INPUT_KEYS:
                path = cls._canonical_permission_path(raw_input.get(key))
                if path is not None:
                    paths.add(path)
        locations = tool_call.get("locations")
        if isinstance(locations, list):
            for location in locations:
                if not isinstance(location, dict):
                    continue
                path = cls._canonical_permission_path(location.get("path"))
                if path is not None:
                    paths.add(path)
        if len(paths) != 1:
            return None
        return next(iter(paths))

    @classmethod
    def _read_permission_path_evidence(
        cls, tool_call: dict[str, Any]
    ) -> tuple[str | None, Path | None, str | None]:
        """Strictly reconcile every supported path spelling for dynamic assessment."""
        entries: list[tuple[str, Path]] = []

        def add_evidence(value: Any) -> bool:
            text = cls._exact_permission_path_text(value)
            path = cls._canonical_exact_permission_path(text) if text is not None else None
            if text is None or path is None:
                return False
            entries.append((text, path))
            return True

        if "rawInput" in tool_call:
            raw_input = tool_call.get("rawInput")
            if not isinstance(raw_input, dict):
                return None, None, "malformed_raw_input"
            for key in _READ_FILE_RAW_INPUT_KEYS:
                if key in raw_input and not add_evidence(raw_input.get(key)):
                    return None, None, "malformed_path_evidence"

        if "locations" in tool_call:
            locations = tool_call.get("locations")
            if not isinstance(locations, list):
                return None, None, "malformed_locations"
            for location in locations:
                if not isinstance(location, dict) or "path" not in location:
                    return None, None, "malformed_location"
                if not add_evidence(location.get("path")):
                    return None, None, "malformed_path_evidence"

        if not entries:
            return None, None, "missing_path_evidence"
        canonical_paths = {path for _text, path in entries}
        if len(canonical_paths) != 1:
            return None, None, "conflicting_path_evidence"
        return entries[0][0], next(iter(canonical_paths)), None

    @staticmethod
    def _literal_allow_once_option_id(options: Any) -> str | None:
        if not isinstance(options, list):
            return None
        for opt in options:
            if not isinstance(opt, dict):
                continue
            opt_id = opt.get("optionId")
            if isinstance(opt_id, str) and opt_id and opt.get("kind") == "allow_once":
                return opt_id
        return None

    @staticmethod
    def _strict_reject_once_option_id(options: Any) -> str | None:
        if not isinstance(options, list):
            return None
        for opt in options:
            if not isinstance(opt, dict):
                continue
            opt_id = opt.get("optionId")
            if isinstance(opt_id, str) and opt_id and opt.get("kind") == "reject_once":
                return opt_id
        return None

    @classmethod
    def _allow_once_option_id(cls, options: Any) -> str | None:
        literal_allow = cls._literal_allow_once_option_id(options)
        if literal_allow is not None:
            return literal_allow
        if not isinstance(options, list):
            return None
        fallback_allow: str | None = None
        for opt in options:
            if not isinstance(opt, dict):
                continue
            opt_id = opt.get("optionId")
            if not isinstance(opt_id, str) or not opt_id:
                continue
            if fallback_allow is None and _ALLOW_ONCE_OPTION_ID_RE.match(opt_id):
                fallback_allow = opt_id
        return fallback_allow

    def _scoped_read_permission_path(self, params: dict[str, Any]) -> Path | None:
        if not self.read_file_allowlist or not isinstance(params, dict):
            return None
        tool_call = params.get("toolCall")
        if not isinstance(tool_call, dict):
            return None
        tool_name = tool_call.get("name")
        if tool_name is not None and tool_name not in _READ_FILE_TOOL_NAMES:
            return None
        if tool_call.get("kind") != "read":
            return None
        return self._read_permission_path(tool_call)

    def _read_path_is_statically_allowlisted(self, path: Path) -> bool:
        return path in self.read_file_allowlist or any(
            parent in self.read_file_allowlist for parent in path.parents
        )

    def dynamic_permission_prefilter(self, params: dict[str, Any]) -> bool:
        """Cheap read-shape gate; it performs no canonicalization or filesystem I/O."""
        if not isinstance(params, dict):
            return False
        tool_call = params.get("toolCall")
        if not isinstance(tool_call, dict):
            return False
        if tool_call.get("kind") != "read":
            return False
        if tool_call.get("name") not in _READ_FILE_TOOL_NAMES:
            return False
        if self._literal_allow_once_option_id(params.get("options")) is None:
            return False

        saw_absolute_path = False

        def plausible(value: Any) -> bool:
            text = self._exact_permission_path_text(value)
            return text is not None and Path(text).is_absolute()

        if "rawInput" in tool_call:
            raw_input = tool_call.get("rawInput")
            if not isinstance(raw_input, dict):
                return False
            for key in _READ_FILE_RAW_INPUT_KEYS:
                if key not in raw_input:
                    continue
                if not plausible(raw_input.get(key)):
                    return False
                saw_absolute_path = True
        if "locations" in tool_call:
            locations = tool_call.get("locations")
            if not isinstance(locations, list):
                return False
            for location in locations:
                if not isinstance(location, dict) or "path" not in location:
                    return False
                if not plausible(location.get("path")):
                    return False
                saw_absolute_path = True
        return saw_absolute_path

    def assess_permission(
        self,
        params: dict[str, Any],
        *,
        protected_paths: Iterable[str | Path] = (),
    ) -> AgyPermissionAssessment:
        """Classify one request while preserving the existing static decision outcome."""
        options = params.get("options") if isinstance(params, dict) else None
        static_decision = self.permission_decision(params)
        static_allow_id = self._allow_once_option_id(options)
        literal_allow_id = self._literal_allow_once_option_id(options)
        strict_reject_id = self._strict_reject_once_option_id(options)

        selected_allow = False
        outcome = static_decision.get("outcome") if isinstance(static_decision, dict) else None
        if isinstance(outcome, dict) and outcome.get("outcome") == "selected":
            selected_allow = (
                static_allow_id is not None and outcome.get("optionId") == static_allow_id
            )
        # A malformed object must never ride the legacy static fallback into an
        # approval. Non-allow static outcomes are already fail-closed and remain exact.
        fail_closed_decision = (
            {"outcome": {"outcome": "cancelled"}} if selected_allow else static_decision
        )

        def assessed(
            classification: PermissionAssessmentClassification,
            reason: str,
            *,
            requested_path: str | None = None,
            canonical_path: Path | None = None,
            decision: dict[str, Any] | None = None,
        ) -> AgyPermissionAssessment:
            return AgyPermissionAssessment(
                classification=classification,
                decision=fail_closed_decision if decision is None else decision,
                reason=reason,
                requested_path=requested_path,
                canonical_path=canonical_path,
                allow_once_option_id=literal_allow_id,
                reject_once_option_id=strict_reject_id,
            )

        tool_call = params.get("toolCall") if isinstance(params, dict) else None
        if not isinstance(tool_call, dict):
            return assessed("invalid_or_ambiguous", "missing_tool_call")
        if tool_call.get("kind") != "read":
            return assessed("static_deny", "unsupported_tool_kind")

        requested_path, canonical_path, evidence_error = self._read_permission_path_evidence(
            tool_call
        )
        if evidence_error is not None or requested_path is None or canonical_path is None:
            return assessed(
                "invalid_or_ambiguous",
                evidence_error or "missing_path_evidence",
                requested_path=requested_path,
                canonical_path=canonical_path,
            )

        if self._read_path_is_statically_allowlisted(canonical_path):
            if selected_allow:
                static_reason = (
                    "exact_static_allowlist"
                    if canonical_path in self.read_file_allowlist
                    else "subtree_static_allowlist"
                )
                return assessed(
                    "static_allow",
                    static_reason,
                    requested_path=requested_path,
                    canonical_path=canonical_path,
                    decision=static_decision,
                )
            return assessed(
                "invalid_or_ambiguous",
                "missing_allow_once_option",
                requested_path=requested_path,
                canonical_path=canonical_path,
            )

        if _protected_permission_path(canonical_path, protected_paths):
            return assessed(
                "protected_deny",
                "protected_path",
                requested_path=requested_path,
                canonical_path=canonical_path,
            )

        tool_name = tool_call.get("name")
        if not isinstance(tool_name, str) or tool_name not in _READ_FILE_TOOL_NAMES:
            return assessed(
                "invalid_or_ambiguous",
                "unrecognized_read_tool",
                requested_path=requested_path,
                canonical_path=canonical_path,
            )
        if literal_allow_id is None:
            return assessed(
                "invalid_or_ambiguous",
                "missing_literal_allow_once",
                requested_path=requested_path,
                canonical_path=canonical_path,
            )

        try:
            metadata = canonical_path.stat()
        except FileNotFoundError:
            # Certain absence is not uncertain type/link metadata: there is no
            # existing inode whose protected-content alias evidence could be
            # inspected. Replacement after approval is the documented
            # time-of-check/time-of-use edge.
            metadata = None
        except OSError:
            return assessed(
                "static_deny",
                "target_metadata_unavailable",
                requested_path=requested_path,
                canonical_path=canonical_path,
            )
        if metadata is not None:
            mode = getattr(metadata, "st_mode", None)
            if isinstance(mode, bool) or not isinstance(mode, int):
                return assessed(
                    "static_deny",
                    "target_metadata_unavailable",
                    requested_path=requested_path,
                    canonical_path=canonical_path,
                )
            if not stat.S_ISREG(mode):
                return assessed(
                    "static_deny",
                    "target_not_regular_file",
                    requested_path=requested_path,
                    canonical_path=canonical_path,
                )
            link_count = getattr(metadata, "st_nlink", None)
            if isinstance(link_count, bool) or not isinstance(link_count, int) or link_count < 1:
                return assessed(
                    "static_deny",
                    "target_link_count_unavailable",
                    requested_path=requested_path,
                    canonical_path=canonical_path,
                )
            if link_count != 1:
                return assessed(
                    "static_deny",
                    "target_multiple_hardlinks",
                    requested_path=requested_path,
                    canonical_path=canonical_path,
                )

        return assessed(
            "dynamic_candidate",
            "exact_read_file",
            requested_path=requested_path,
            canonical_path=canonical_path,
        )

    @staticmethod
    def _log_scoped_permission_request(params: dict[str, Any]) -> None:
        tool_call = params.get("toolCall") if isinstance(params, dict) else None
        if not isinstance(tool_call, dict):
            logger.warning("agy permission request malformed_toolCall=true")
            return
        locations = tool_call.get("locations")
        logger.warning(
            "agy permission request kind=%r name=%r rawInput=%s locations=%s",
            tool_call.get("kind"),
            tool_call.get("name"),
            "present" if "rawInput" in tool_call else "absent",
            len(locations) if isinstance(locations, list) else "absent",
        )

    @staticmethod
    def _mcp_tool_call_target(tool_call: Any) -> tuple[str | None, str | None]:
        """Extract the (server, tool) target of an MCP-mediated call, if any."""
        if not isinstance(tool_call, dict):
            return None, None
        name = tool_call.get("name")
        if name == "call_mcp_tool":
            raw = tool_call.get("rawInput")
            if not isinstance(raw, dict):
                return None, None
            lowered = {str(key).lower().replace("-", "_"): value for key, value in raw.items()}
            for server_key, tool_key in (
                ("servername", "toolname"),
                ("server_name", "tool_name"),
                ("server", "tool"),
            ):
                server, tool = lowered.get(server_key), lowered.get(tool_key)
                if isinstance(server, str) and server and isinstance(tool, str) and tool:
                    return server, tool
            return None, None
        if isinstance(name, str) and name.startswith("mcp(") and name.endswith(")"):
            server, sep, tool = name[4:-1].partition("/")
            if sep and server and tool:
                return server, tool
        return None, None

    def _mcp_permission_target(self, params: dict[str, Any]) -> tuple[str | None, str | None]:
        if not isinstance(params, dict):
            return None, None
        tool_call = params.get("toolCall")
        server, tool = self._mcp_tool_call_target(tool_call)
        if server is None and isinstance(tool_call, dict):
            name = tool_call.get("name")
            if name == "call_mcp_tool" or (isinstance(name, str) and name.startswith("mcp(")):
                raw = tool_call.get("rawInput")
                raw_keys = sorted(raw) if isinstance(raw, dict) else None
                logger.warning(
                    "agy permission unparseable MCP call name=%r rawInput_keys=%r",
                    name,
                    raw_keys,
                )
        return server, tool

    def _scoped_write_permission_path(self, params: dict[str, Any]) -> Path | None:
        """Return the scoped write path from an edit-kind permission request."""
        if not self.write_file_allowlist or not isinstance(params, dict):
            return None
        tool_call = params.get("toolCall")
        if not isinstance(tool_call, dict):
            return None
        tool_name = tool_call.get("name")
        if tool_name is not None and tool_name not in _WRITE_FILE_TOOL_NAMES:
            return None
        if tool_call.get("kind") != "edit":
            return None
        return self._read_permission_path(tool_call)

    def _execute_command_statically_allowed(self, params: dict[str, Any]) -> bool:
        """Whether an execute-kind request may approve under an exact ``command(*)`` grant."""
        settings = getattr(self, "agy_settings", None)
        permissions = getattr(settings, "permissions", None)
        allow = getattr(permissions, "allow", None) or []
        if "command(*)" not in allow:
            return False
        ask = getattr(permissions, "ask", None) or []
        deny = getattr(permissions, "deny", None) or []
        # No command-pattern matching in this lane: any command( ask/deny
        # carveout is unresolvable against the broad grant, so fail closed.
        for rule in (*ask, *deny):
            if isinstance(rule, str) and rule.startswith("command("):
                return False
        tool_call = params.get("toolCall") if isinstance(params, dict) else None
        if not isinstance(tool_call, dict):
            return False
        if tool_call.get("kind") != "execute":
            return False
        tool_name = tool_call.get("name")
        return isinstance(tool_name, str) and tool_name in _EXECUTE_TOOL_NAMES

    def permission_decision(self, params: dict[str, Any]) -> dict[str, Any]:
        """Allow only reads/writes at or below an allowlisted path; otherwise fail closed."""
        options = params.get("options") if isinstance(params, dict) else None
        if self.read_file_allowlist or self.write_file_allowlist:
            self._log_scoped_permission_request(params)
        server, tool = self._mcp_permission_target(params)
        if server is not None:
            allow_id = self._allow_once_option_id(options)
            policy = self.mcp_delivery.policy
            granted = any(
                grant.name == server and not agy_mcp_grant_expired(grant) and tool in grant.tools
                for grant in policy.grants
            )
            if granted and allow_id is not None:
                logger.warning("agy permission allow_once MCP call server=%r tool=%r", server, tool)
                return {"outcome": {"outcome": "selected", "optionId": allow_id}}
            logger.warning(
                "agy permission denied ungranted MCP call server=%r tool=%r", server, tool
            )
        read_path = self._scoped_read_permission_path(params)
        if read_path is not None:
            if self._read_path_is_statically_allowlisted(read_path):
                allow_id = self._allow_once_option_id(options)
                if allow_id is not None:
                    logger.warning("agy permission allow_once read_file path=%s", read_path)
                    return {"outcome": {"outcome": "selected", "optionId": allow_id}}
                logger.warning(
                    "agy permission cancelled scoped read_file without allow_once path=%s",
                    read_path,
                )
                return {"outcome": {"outcome": "cancelled"}}
            logger.warning(
                "agy permission denied read_file outside scoped allowlist path=%s", read_path
            )

        write_path = self._scoped_write_permission_path(params)
        if write_path is not None:
            if write_path in self.write_file_allowlist or any(
                parent in self.write_file_allowlist for parent in write_path.parents
            ):
                allow_id = self._allow_once_option_id(options)
                if allow_id is not None:
                    logger.warning("agy permission allow_once write_file path=%s", write_path)
                    return {"outcome": {"outcome": "selected", "optionId": allow_id}}
                logger.warning(
                    "agy permission cancelled scoped write_file without allow_once path=%s",
                    write_path,
                )
                return {"outcome": {"outcome": "cancelled"}}
            logger.warning(
                "agy permission denied write_file outside scoped allowlist path=%s", write_path
            )

        # AGY 1.6.7 treats ACP --settings as inert: agy_settings here is
        # diploid-side policy input, not evidence AGY enforces native allow/deny.
        if self._execute_command_statically_allowed(params):
            allow_id = self._literal_allow_once_option_id(options)
            if allow_id is not None:
                logger.warning("agy permission allow_once run_command via command(*) grant")
                return {"outcome": {"outcome": "selected", "optionId": allow_id}}
            logger.warning("agy permission denied run_command: no allow-shaped option offered")

        if isinstance(options, list):
            fallback_reject: str | None = None
            for opt in options:
                if not isinstance(opt, dict):
                    continue
                opt_id = opt.get("optionId")
                if not isinstance(opt_id, str) or not opt_id:
                    continue
                kind = opt.get("kind")
                if kind == "reject_once":
                    return {"outcome": {"outcome": "selected", "optionId": opt_id}}
                if fallback_reject is None and (
                    kind == "reject_always" or _REJECT_OPTION_ID_RE.match(opt_id)
                ):
                    fallback_reject = opt_id
            if fallback_reject is not None:
                return {"outcome": {"outcome": "selected", "optionId": fallback_reject}}
        return {"outcome": {"outcome": "cancelled"}}


def default_substrate_profile() -> DevinSubstrateProfile:
    """Return the legacy default substrate profile."""

    return DevinSubstrateProfile()
