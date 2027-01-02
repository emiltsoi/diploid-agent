"""Configuration and secret loading for diploid-agent."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import tempfile
import unicodedata
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

from diploid_agent.plan.models import TaskType


class Secrets(BaseModel):
    windsurf_api_key: str | None = Field(None, alias="WINDSURF_API_KEY", repr=False)
    harness_api_key: str | None = Field(None, alias="HARNESS_API_KEY", repr=False)
    acp_api_key: str | None = Field(None, alias="ACP_API_KEY", repr=False)

    @field_validator("windsurf_api_key", "harness_api_key", "acp_api_key", mode="before")
    @classmethod
    def strip_secret(cls, v: object) -> str | None:
        if v is None:
            return None
        if not isinstance(v, str):
            raise TypeError("secret values must be strings")
        return v.strip()


_AGY_MCP_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
AGY_HARNESS_BROKER_TOKEN_ENV = "DIPLOID_HARNESS_BROKER_TOKEN"
_AGY_MCP_HARNESS_ENV_KEYS = {"HARNESS_URL", "HARNESS_API_KEY", AGY_HARNESS_BROKER_TOKEN_ENV}
_AGY_MESH_RUNTIME_TOOLS = frozenset({"mesh_send", "mesh_status", "mesh_list", "mesh_thread"})

AgyMcpTrustClass = Literal[
    "t0-ephemeral",
    "t1-persistent-provisional",
    "t2-trusted-persistent",
    "t3-high-trust-persistent",
]
AgyHarnessCredentialScope = Literal["memory", "mesh-runtime"]

AgyMcpCapabilityClass = Literal[
    "local-read",
    "local-write",
    "memory-read",
    "memory-write",
    "mesh",
    "body",
    "identity",
    "self-management",
    "harness-control",
    "curriculum",
    "external-remote",
]

_AGY_MCP_T2_CAPABILITIES = {"local-read", "local-write", "memory-read"}
_AGY_MCP_HIGH_IMPACT_LOCAL_CAPABILITIES = {
    "body",
    "identity",
    "self-management",
    "harness-control",
    "curriculum",
}
_AGY_MCP_MEMORY_CAPABILITIES = {"memory-read", "memory-write"}
_AGY_MCP_HTTP_CAPABILITY_CEILING = {"local-read", "external-remote"}


def _canonical_sha256(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _positive_finite_timeout(value: float, field_name: str) -> float:
    if value <= 0 or not math.isfinite(value):
        raise ValueError(f"{field_name} must be a positive finite number of seconds")
    return value


def _agy_mcp_now() -> datetime:
    """Return the lifecycle evaluation clock as an aware UTC datetime."""
    return datetime.now(UTC)


def _validate_aware_datetime(value: datetime | None, field_name: str) -> datetime | None:
    if value is not None and (value.tzinfo is None or value.utcoffset() is None):
        raise ValueError(f"agy MCP {field_name} must be timezone-aware")
    return value


def agy_mcp_grant_expired(grant: Any, now: datetime | None = None) -> bool:
    """Return whether one grant is expired at the evaluation clock."""
    if grant.expires_at is None:
        return False
    evaluated = now or _agy_mcp_now()
    return evaluated >= grant.expires_at


def agy_mcp_grant_review_due(grant: Any, now: datetime | None = None) -> bool:
    """Return whether one grant is due for non-denying operator review."""
    if grant.review_after is None:
        return False
    evaluated = now or _agy_mcp_now()
    return evaluated >= grant.review_after


def assert_agy_mcp_policy_not_expired(policy: Any, now: datetime | None = None) -> None:
    """Fail closed if any grant in a policy is expired at an external boundary."""
    evaluated = now or _agy_mcp_now()
    expired = [grant.name for grant in policy.grants if agy_mcp_grant_expired(grant, evaluated)]
    if expired:
        names = ", ".join(sorted(repr(name) for name in expired))
        raise ValueError(f"agy MCP policy contains expired grant(s): {names}")


class AgyMcpChildContainmentConfig(BaseModel):
    """Per-grant OS containment policy for one bridged stdio MCP child.

    ``backend='seatbelt'`` is the contained default. ``backend='none'`` is an
    exact operator escape hatch and is valid only together with the grant-level
    ``accept_unsandboxed_child=true`` acknowledgement. Network/filesystem
    fields are exact additive classes; they never imply method, tool, memory,
    mesh, or other capability permission. strict-v1 accepts literal
    ``localhost:port`` endpoint entries exactly. ``localhost`` is the dual-stack
    loopback host name, not a single numeric IP. ``peer_endpoints`` accepts
    literal IPv4 host:port entries, but the macOS endpoint grammar cannot pin
    the remote host: the rendered seatbelt boundary is only the declared port.
    """

    model_config = ConfigDict(extra="forbid")

    backend: Literal["seatbelt", "none"] = "seatbelt"
    profile: Literal["strict-v1"] = "strict-v1"
    network: Literal["none", "harness", "endpoints", "https-outbound"] = "none"
    endpoints: list[str] = Field(default_factory=list)
    peer_endpoints: list[str] = Field(default_factory=list)
    read_roots: list[Path] = Field(default_factory=list)
    write_roots: list[Path] = Field(default_factory=list)
    python_runtime: bool = False
    additional_executables: list[Path] = Field(default_factory=list)

    @field_validator("endpoints", "peer_endpoints")
    @classmethod
    def _validate_endpoints(cls, v: list[str]) -> list[str]:
        if len(set(v)) != len(v):
            raise ValueError("agy MCP child containment endpoints must not contain duplicates")
        for endpoint in v:
            if not endpoint.strip() or any(ch.isspace() for ch in endpoint):
                raise ValueError("agy MCP child containment endpoints must be exact host:port text")
        return v

    @field_validator("read_roots", "write_roots", "additional_executables")
    @classmethod
    def _validate_path_lists(cls, v: list[Path]) -> list[Path]:
        expanded = [path.expanduser() for path in v]
        if len(set(expanded)) != len(expanded):
            raise ValueError("agy MCP child containment paths must not contain duplicates")
        for path in expanded:
            if not path.is_absolute():
                raise ValueError("agy MCP child containment paths must be absolute")
        return expanded

    @model_validator(mode="after")
    def _peer_endpoints_require_endpoints_network(self) -> AgyMcpChildContainmentConfig:
        if self.peer_endpoints and self.network != "endpoints":
            raise ValueError("agy MCP child peer_endpoints require network=endpoints")
        return self


class AgyMcpServerGrantConfig(BaseModel):
    """One explicit operator grant for an agy MCP server.

    ``methods`` names exact JSON-RPC request methods and exact non-lifecycle
    notification methods. For direct HTTP transports, method/tool/env/timeout
    fields are inert because the bridge cannot mediate that traffic; the
    required ``allow_unfiltered_http`` flag is the explicit acceptance of that
    weaker boundary.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    purpose: str
    transport: Literal["stdio", "http"] = "stdio"
    capability_classes: list[AgyMcpCapabilityClass]
    grant_ref: str | None = None
    profile_label: str | None = None
    granted_at: datetime | None = None
    review_after: datetime | None = None
    expires_at: datetime | None = None
    renewal_of: str | None = None
    accept_provider_data_exposure: bool = False
    accept_memory_write_risk: bool = False
    accept_external_side_effects: bool = False
    accept_high_impact_local_mutation: bool = False
    accept_external_data_egress: bool = False
    accept_exceptional_external: bool = False
    command_pin: str | None = None
    args_pin: list[str] | None = None
    cwd_pin: str | None = None
    methods: list[str] = Field(default_factory=lambda: ["tools/list", "tools/call"])
    tools: list[str] = Field(default_factory=list)
    env_allowlist: list[str] = Field(default_factory=list)
    allow_harness_url: bool = False
    allow_harness_api_key: bool = False
    harness_credential_scopes: list[AgyHarnessCredentialScope] = Field(default_factory=list)
    accept_unsandboxed_child: bool = False
    child_containment: AgyMcpChildContainmentConfig = Field(
        default_factory=AgyMcpChildContainmentConfig
    )
    allow_child_https_outbound: bool = False
    allow_unfiltered_http: bool = False
    allow_remote_http: bool = False
    request_timeout_s: float | None = None
    tool_timeouts: dict[str, float] = Field(default_factory=dict)

    @field_validator("name", "purpose")
    @classmethod
    def _nonempty_text(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("agy MCP grant name and purpose must be nonempty")
        return v

    @field_validator("capability_classes")
    @classmethod
    def _validate_capability_classes(
        cls, v: list[AgyMcpCapabilityClass]
    ) -> list[AgyMcpCapabilityClass]:
        if not v:
            raise ValueError("agy MCP grant capability_classes must be nonempty and explicit")
        if len(set(v)) != len(v):
            raise ValueError("agy MCP grant capability_classes must not contain duplicates")
        return v

    @field_validator("grant_ref", "profile_label", "renewal_of")
    @classmethod
    def _optional_nonempty_text(cls, v: str | None) -> str | None:
        if v is not None and not v.strip():
            raise ValueError(
                "agy MCP grant_ref, profile_label, and renewal_of must be nonempty when present"
            )
        return v

    @field_validator("granted_at", "review_after", "expires_at")
    @classmethod
    def _validate_lifecycle_datetimes(cls, v: datetime | None, info: Any) -> datetime | None:
        return _validate_aware_datetime(v, f"{info.field_name}")

    @field_validator("methods")
    @classmethod
    def _validate_methods(cls, v: list[str]) -> list[str]:
        if len(set(v)) != len(v):
            raise ValueError("agy MCP grant methods must not contain duplicates")
        for method in v:
            if not method.strip():
                raise ValueError("agy MCP grant methods must be nonempty exact names")
            if method == "*":
                raise ValueError("agy MCP grant methods must be exact names, not wildcards")
        return v

    @field_validator("tools")
    @classmethod
    def _validate_tools(cls, v: list[str]) -> list[str]:
        if len(set(v)) != len(v):
            raise ValueError("agy MCP grant tools must not contain duplicates")
        for tool in v:
            if not tool.strip():
                raise ValueError("agy MCP grant tools must be nonempty exact names")
        if "*" in v and len(v) != 1:
            raise ValueError("agy MCP wildcard tool grant cannot mix with exact tool names")
        return v

    @field_validator("env_allowlist")
    @classmethod
    def _validate_env_allowlist(cls, v: list[str]) -> list[str]:
        if len(set(v)) != len(v):
            raise ValueError("agy MCP env_allowlist must not contain duplicates")
        for key in v:
            if not _AGY_MCP_ENV_KEY_RE.fullmatch(key):
                raise ValueError("agy MCP env_allowlist keys must be shell-style identifiers")
            if key in _AGY_MCP_HARNESS_ENV_KEYS:
                raise ValueError("agy MCP harness env keys require their explicit boolean grants")
        return v

    @field_validator("harness_credential_scopes")
    @classmethod
    def _validate_harness_credential_scopes(
        cls, v: list[AgyHarnessCredentialScope]
    ) -> list[AgyHarnessCredentialScope]:
        if len(set(v)) != len(v):
            raise ValueError("agy MCP harness_credential_scopes must not contain duplicates")
        if len(v) > 1:
            raise ValueError("agy MCP v1 grants may carry at most one harness credential scope")
        return v

    @field_validator("request_timeout_s")
    @classmethod
    def _validate_request_timeout(cls, v: float | None) -> float | None:
        if v is not None:
            _positive_finite_timeout(v, "agy MCP request_timeout_s")
        return v

    @field_validator("tool_timeouts")
    @classmethod
    def _validate_tool_timeouts(cls, v: dict[str, float]) -> dict[str, float]:
        for tool, timeout in v.items():
            if not tool.strip() or tool == "*":
                raise ValueError("agy MCP tool_timeouts keys must be nonempty exact tool names")
            _positive_finite_timeout(timeout, "agy MCP tool_timeouts")
        return v

    @model_validator(mode="after")
    def transport_acceptances_are_explicit(self) -> AgyMcpServerGrantConfig:
        lifecycle_present = any(
            value is not None
            for value in (self.granted_at, self.review_after, self.expires_at, self.renewal_of)
        )
        if lifecycle_present and self.granted_at is None:
            raise ValueError("agy MCP lifecycle metadata requires granted_at")
        if self.expires_at is not None and self.transport == "http":
            raise ValueError("http agy MCP grants cannot carry enforceable expires_at")
        if self.granted_at is not None:
            if self.review_after is not None and self.review_after < self.granted_at:
                raise ValueError("agy MCP review_after must not precede granted_at")
            if self.expires_at is not None and self.expires_at < self.granted_at:
                raise ValueError("agy MCP expires_at must not precede granted_at")
        if (
            self.review_after is not None
            and self.expires_at is not None
            and self.expires_at < self.review_after
        ):
            raise ValueError("agy MCP expires_at must not precede review_after")

        containment_explicit = "child_containment" in self.model_fields_set
        containment = self.child_containment
        capabilities = set(self.capability_classes)

        if self.harness_credential_scopes:
            if self.transport != "stdio" or self.child_containment.backend != "seatbelt":
                raise ValueError(
                    "agy MCP harness credential scopes require seatbelt-backed stdio containment"
                )
            if self.harness_credential_scopes[0] == "mesh-runtime" and (
                not self.tools or any(tool not in _AGY_MESH_RUNTIME_TOOLS for tool in self.tools)
            ):
                raise ValueError(
                    "mesh-runtime credential grants allow only mesh_send, mesh_status, mesh_list, and mesh_thread"
                )

        if "*" in self.tools:
            raise ValueError(
                "agy MCP trust/capability grants require exact tool names, not wildcard tools"
            )
        if self.transport == "stdio" and (self.command_pin is None or self.args_pin is None):
            raise ValueError(
                "stdio agy MCP trust/capability grants require exact command_pin and args_pin"
            )
        if self.transport == "http" and not capabilities.issubset(_AGY_MCP_HTTP_CAPABILITY_CEILING):
            raise ValueError(
                "http agy MCP grants may declare only local-read or external-remote capabilities"
            )
        if (
            self.transport == "http"
            and self.allow_remote_http
            and "external-remote" not in capabilities
        ):
            raise ValueError(
                "remote HTTP agy MCP grants require declared external-remote capability"
            )

        acknowledgement_requirements = (
            (
                "accept_provider_data_exposure",
                bool(capabilities & _AGY_MCP_MEMORY_CAPABILITIES),
                self.accept_provider_data_exposure,
            ),
            (
                "accept_memory_write_risk",
                "memory-write" in capabilities,
                self.accept_memory_write_risk,
            ),
            (
                "accept_external_side_effects",
                "mesh" in capabilities,
                self.accept_external_side_effects,
            ),
            (
                "accept_high_impact_local_mutation",
                bool(capabilities & _AGY_MCP_HIGH_IMPACT_LOCAL_CAPABILITIES),
                self.accept_high_impact_local_mutation,
            ),
            (
                "accept_external_data_egress",
                "external-remote" in capabilities,
                self.accept_external_data_egress,
            ),
            (
                "accept_exceptional_external",
                "external-remote" in capabilities,
                self.accept_exceptional_external,
            ),
        )
        for field_name, required, present in acknowledgement_requirements:
            if required and not present:
                raise ValueError(f"agy MCP grant capability requires {field_name}=true")
            if present and not required:
                raise ValueError(f"agy MCP grant has inert {field_name}=true")

        mediated_capabilities = capabilities - {"local-read"}
        if (
            self.transport == "stdio"
            and mediated_capabilities
            and containment.backend != "seatbelt"
        ):
            raise ValueError(
                "mutating, memory, mesh, control, or external agy MCP capabilities require seatbelt child containment"
            )
        if self.transport == "stdio" and "external-remote" in capabilities:
            if containment.network != "https-outbound":
                raise ValueError(
                    "stdio external-remote agy MCP grants require child network=https-outbound"
                )
            if not self.allow_child_https_outbound:
                raise ValueError(
                    "stdio external-remote agy MCP grants require allow_child_https_outbound=true"
                )
        if self.transport == "stdio":
            if self.accept_unsandboxed_child and not containment_explicit:
                raise ValueError(
                    "legacy stdio agy MCP grants with bare accept_unsandboxed_child=true "
                    "must explicitly choose child_containment.backend='none' or remove the "
                    "acceptance and use contained defaults"
                )
            if containment.backend == "seatbelt" and self.accept_unsandboxed_child:
                raise ValueError(
                    "seatbelt-contained stdio agy MCP grants cannot also accept an unsandboxed child"
                )
            if containment.backend == "none" and not self.accept_unsandboxed_child:
                raise ValueError(
                    "child_containment.backend='none' requires accept_unsandboxed_child=true"
                )
            if containment.backend == "none":
                nondefault = (
                    containment.network != "none"
                    or bool(containment.endpoints)
                    or bool(containment.peer_endpoints)
                    or bool(containment.read_roots)
                    or bool(containment.write_roots)
                    or containment.python_runtime
                    or bool(containment.additional_executables)
                )
                if nondefault:
                    raise ValueError(
                        "child_containment.backend='none' cannot carry containment restrictions"
                    )
            if containment.network == "https-outbound" and not self.allow_child_https_outbound:
                raise ValueError(
                    "child network=https-outbound requires grant-level "
                    "allow_child_https_outbound=true"
                )
            if self.allow_child_https_outbound and containment.network != "https-outbound":
                raise ValueError(
                    "allow_child_https_outbound is meaningful only with network=https-outbound"
                )
            if containment.write_roots and "local-write" not in capabilities:
                raise ValueError(
                    "stdio agy MCP child write_roots require declared local-write capability"
                )
            if containment.network == "https-outbound" and "external-remote" not in capabilities:
                raise ValueError(
                    "stdio agy MCP child https-outbound network requires declared external-remote capability"
                )
            if self.allow_unfiltered_http or self.allow_remote_http:
                raise ValueError("stdio agy MCP grants cannot use HTTP-only allowance flags")
        else:
            if not self.allow_unfiltered_http:
                raise ValueError("http agy MCP grants require allow_unfiltered_http=true")
            if self.accept_unsandboxed_child:
                raise ValueError("http agy MCP grants cannot accept an unsandboxed stdio child")
            if containment_explicit or self.allow_child_https_outbound:
                raise ValueError("http agy MCP grants cannot use stdio child containment")
            if (
                self.command_pin is not None
                or self.args_pin is not None
                or self.cwd_pin is not None
            ):
                raise ValueError("http agy MCP grants cannot use stdio launch pins")
        return self


class AgyMcpPolicyConfig(BaseModel):
    """Default-deny MCP policy for the agy substrate."""

    model_config = ConfigDict(extra="forbid")

    trust_class: AgyMcpTrustClass = "t0-ephemeral"
    default_request_timeout_s: float = 30.0
    grants: list[AgyMcpServerGrantConfig] = Field(default_factory=list)

    @field_validator("default_request_timeout_s")
    @classmethod
    def _validate_default_timeout(cls, v: float) -> float:
        return _positive_finite_timeout(v, "agy MCP default_request_timeout_s")

    @model_validator(mode="after")
    def grant_names_are_unique(self) -> AgyMcpPolicyConfig:
        names = [grant.name for grant in self.grants]
        if len(set(names)) != len(names):
            raise ValueError("agy MCP policy grant names must not contain duplicates")
        if self.grants and self.trust_class == "t0-ephemeral":
            raise ValueError("t0-ephemeral agy MCP trust policy cannot carry grants")
        ceilings = {
            "t1-persistent-provisional": {"local-read"},
            "t2-trusted-persistent": _AGY_MCP_T2_CAPABILITIES,
            "t3-high-trust-persistent": {
                "local-read",
                "local-write",
                "memory-read",
                "memory-write",
                "mesh",
                "body",
                "identity",
                "self-management",
                "harness-control",
                "curriculum",
                "external-remote",
            },
        }
        ceiling = ceilings.get(self.trust_class, set())
        for grant in self.grants:
            capabilities = set(grant.capability_classes)
            if not capabilities.issubset(ceiling):
                raise ValueError(
                    f"agy MCP grant {grant.name!r} exceeds {self.trust_class} capability ceiling"
                )
            if self.trust_class == "t1-persistent-provisional":
                containment = grant.child_containment
                if (
                    grant.transport != "stdio"
                    or containment.backend != "seatbelt"
                    or containment.network not in {"none", "harness"}
                    or containment.endpoints
                    or containment.peer_endpoints
                    or containment.write_roots
                    or grant.allow_child_https_outbound
                    or grant.allow_harness_api_key
                ):
                    raise ValueError(
                        "t1 agy MCP grants must be seatbelt-contained stdio local-read grants "
                        "without write roots, extra endpoints, outbound network, or harness API-key injection"
                    )
        assert_agy_mcp_policy_not_expired(self)
        return self

    def policy_digest(self) -> str:
        """Return the canonical sha256 digest of the complete policy model."""
        return _canonical_sha256(self.model_dump(mode="json", exclude_none=True))

    def evidence_summary(self, now: datetime | None = None) -> dict[str, Any]:
        """Return privacy-minimized shape evidence for operator audit artifacts.

        Grant names are deliberate external-evidence-visible audit join keys;
        operators must not encode private information in them. Purpose text,
        grant references, profile labels, env keys, exact tools, launch pins,
        and filesystem paths are represented only by counts, presence booleans,
        or digests.
        """
        evaluated_at = now or _agy_mcp_now()
        grants: list[dict[str, Any]] = []
        for grant in self.grants:
            acknowledgements = [
                field
                for field in (
                    "accept_provider_data_exposure",
                    "accept_memory_write_risk",
                    "accept_external_side_effects",
                    "accept_high_impact_local_mutation",
                    "accept_external_data_egress",
                    "accept_exceptional_external",
                )
                if getattr(grant, field)
            ]
            containment = grant.child_containment
            grants.append(
                {
                    "name": grant.name,
                    "transport": grant.transport,
                    "capability_classes": sorted(grant.capability_classes),
                    "capability_enforcement": (
                        "stdio-tool-mediated"
                        if grant.transport == "stdio"
                        else "http-declared-only"
                    ),
                    "lifecycle": {
                        "granted_at": grant.granted_at.isoformat() if grant.granted_at else None,
                        "review_after": grant.review_after.isoformat()
                        if grant.review_after
                        else None,
                        "expires_at": grant.expires_at.isoformat() if grant.expires_at else None,
                        "renewal_of_present": grant.renewal_of is not None,
                        "review_due": agy_mcp_grant_review_due(grant, evaluated_at),
                        "expired": agy_mcp_grant_expired(grant, evaluated_at),
                        "expiry_enforcement": (
                            "mediated-stdio"
                            if grant.transport == "stdio" and grant.expires_at is not None
                            else "not-present"
                        ),
                    },
                    "purpose_sha256": hashlib.sha256(grant.purpose.encode()).hexdigest(),
                    "grant_ref_present": grant.grant_ref is not None,
                    "profile_label_present": grant.profile_label is not None,
                    "methods_count": len(grant.methods),
                    "methods_sha256": _canonical_sha256(sorted(grant.methods)),
                    "tools_count": len(grant.tools),
                    "tools_sha256": _canonical_sha256(sorted(grant.tools)),
                    "env_allowlist_count": len(grant.env_allowlist),
                    "env_allowlist_sha256": _canonical_sha256(sorted(grant.env_allowlist)),
                    "allow_harness_url": grant.allow_harness_url,
                    "allow_harness_api_key": grant.allow_harness_api_key,
                    "harness_credential_scopes": list(grant.harness_credential_scopes),
                    "request_timeout_present": grant.request_timeout_s is not None,
                    "tool_timeouts_count": len(grant.tool_timeouts),
                    "launch_pins": {
                        "command": grant.command_pin is not None,
                        "args": grant.args_pin is not None,
                        "cwd": grant.cwd_pin is not None,
                    },
                    "acknowledgements": acknowledgements,
                    "child_containment": {
                        "backend": containment.backend
                        if grant.transport == "stdio"
                        else "not-applicable",
                        "network": containment.network
                        if grant.transport == "stdio"
                        else "not-applicable",
                        "endpoint_count": len(containment.endpoints),
                        "peer_endpoint_count": len(containment.peer_endpoints),
                        "read_root_count": len(containment.read_roots),
                        "write_root_count": len(containment.write_roots),
                        "python_runtime": containment.python_runtime,
                        "additional_executable_count": len(containment.additional_executables),
                    },
                }
            )
        return {
            "schema": "agy-mcp-policy-evidence/v2",
            "trust_class": self.trust_class,
            "policy_sha256": self.policy_digest(),
            "lifecycle_evaluated_at": evaluated_at.isoformat(),
            "grant_count": len(self.grants),
            "grants": grants,
        }


_AGY_PERMISSION_RULE_RE = re.compile(r"^([a-z][a-z0-9_]*)\(([^\x00-\x1f\x7f]{1,240})\)$")
_AGY_PERMISSION_RULE_MAX_LEN = 240
_AGY_PERMISSION_LIST_MAX = 64
_AGY_SETTINGS_SECRET_RE = re.compile(
    r"(AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,}"
    r"|xox[baprs]-[A-Za-z0-9-]{10,}|-----BEGIN [A-Z ]{0,30}PRIVATE KEY-----"
    r"|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.)"
)


def _validate_agy_permission_rule(rule: str, field: str) -> str:
    prefix = f"substrate.agy_settings.permissions.{field}"
    if len(rule) > _AGY_PERMISSION_RULE_MAX_LEN:
        raise ValueError(f"{prefix} rule exceeds {_AGY_PERMISSION_RULE_MAX_LEN} characters")
    match = _AGY_PERMISSION_RULE_RE.match(rule)
    if match is None or not match.group(2).strip():
        raise ValueError(f"{prefix} malformed rule: {rule!r}")
    if _AGY_SETTINGS_SECRET_RE.search(rule):
        raise ValueError(f"{prefix} rule carries a secret-looking value")
    return rule


class AgyPermissionRulesConfig(BaseModel):
    """Native agy permission rule lists; unknown keys fail closed."""

    model_config = ConfigDict(extra="forbid")

    allow: list[str] = Field(default_factory=list)
    ask: list[str] = Field(default_factory=list)
    deny: list[str] = Field(default_factory=list)

    @field_validator("allow", "ask", "deny")
    @classmethod
    def validate_rule_list(cls, v: list[str], info: ValidationInfo) -> list[str]:
        field = info.field_name
        if len(v) > _AGY_PERMISSION_LIST_MAX:
            raise ValueError(
                f"substrate.agy_settings.permissions.{field} exceeds "
                f"{_AGY_PERMISSION_LIST_MAX} rules"
            )
        if len(set(v)) != len(v):
            raise ValueError(f"substrate.agy_settings.permissions.{field} contains duplicate rules")
        return [_validate_agy_permission_rule(rule, field) for rule in v]

    @model_validator(mode="after")
    def rules_do_not_overlap(self) -> AgyPermissionRulesConfig:
        overlap = (
            set(self.allow) & set(self.ask)
            | set(self.allow) & set(self.deny)
            | set(self.ask) & set(self.deny)
        )
        if overlap:
            raise ValueError(
                f"substrate.agy_settings.permissions has a rule in multiple lists: {min(overlap)!r}"
            )
        return self


class AgySettingsConfig(BaseModel):
    """Structured non-secret per-seat agy ``--settings`` payload.

    Only documented non-secret keys are admitted. Credential-capable and
    helper-command keys (``sandboxProxy``, ``statusLine``, hooks-like surfaces,
    model/provider/account settings) fail closed as unknown keys. ``auto`` and
    ``plan`` agent modes stay evidence-blocked.
    """

    model_config = ConfigDict(extra="forbid")

    agentMode: Literal["default", "accept-edits"] | None = None
    toolPermission: Literal["request-review", "proceed-in-sandbox", "always-proceed"] | None = None
    enableTerminalSandbox: bool | None = None
    allowNonWorkspaceAccess: bool | None = None
    permissions: AgyPermissionRulesConfig | None = None

    def canonical_json(self) -> str:
        """Deterministic compact JSON for the single inline ``--settings`` arg."""
        return json.dumps(
            self.model_dump(mode="json", exclude_none=True),
            separators=(",", ":"),
            sort_keys=True,
        )


class SubstrateConfig(BaseModel):
    """ACP substrate selection and explicit agy state-layout plumbing."""

    kind: Literal["devin", "agy"] = "devin"
    seat_root: Path | None = None
    home_root: Path | None = None  # deprecated alias for seat_root
    state_layout: Literal["isolated-seat", "shared-operator"] | None = None
    containment: Literal["sandbox-exec", "none"] = "sandbox-exec"
    writable_roots: list[Literal["seat", "operator-gemini"]] | None = None
    auth_method: Literal["operator-existing", "unmanaged"] | None = None
    mcp_policy: AgyMcpPolicyConfig | None = None
    agy_terminal_sandbox: bool = True
    agy_settings: AgySettingsConfig | None = None
    read_file_allowlist: list[Path] = Field(default_factory=list)
    write_file_allowlist: list[Path] = Field(default_factory=list)

    @field_validator("seat_root", "home_root")
    @classmethod
    def expand_seat_root(cls, v: Path | None) -> Path | None:
        return v.expanduser() if v is not None else None

    @field_validator("read_file_allowlist", "write_file_allowlist")
    @classmethod
    def validate_file_allowlists(cls, v: list[Path], info: ValidationInfo) -> list[Path]:
        field = info.field_name
        expanded = [path.expanduser() for path in v]
        if len(set(expanded)) != len(expanded):
            raise ValueError(f"substrate.{field} must not contain duplicates")
        for path in expanded:
            if not path.is_absolute():
                raise ValueError(f"substrate.{field} paths must be absolute")
        return expanded

    @model_validator(mode="after")
    def agy_fields_are_explicit_and_consistent(self) -> SubstrateConfig:
        if self.home_root is not None:
            if self.seat_root is not None and self.seat_root != self.home_root:
                raise ValueError("substrate seat_root and legacy home_root disagree")
            self.seat_root = self.home_root

        agy_fields = {
            "seat_root",
            "home_root",
            "state_layout",
            "containment",
            "writable_roots",
            "auth_method",
            "mcp_policy",
            "agy_terminal_sandbox",
            "agy_settings",
            "read_file_allowlist",
            "write_file_allowlist",
        }.intersection(self.model_fields_set)
        if self.kind != "agy" and agy_fields:
            raise ValueError(
                "substrate agy state/auth/containment fields require substrate.kind='agy'"
            )
        if self.kind != "agy":
            return self

        if self.mcp_policy is None:
            self.mcp_policy = AgyMcpPolicyConfig()
        if self.state_layout is None:
            raise ValueError(
                "substrate.state_layout is required for agy; there is no implicit default"
            )
        if self.seat_root is None:
            raise ValueError("substrate.seat_root is required for agy state layout")
        expected_auth = (
            "operator-existing" if self.state_layout == "shared-operator" else "unmanaged"
        )
        if self.auth_method is None:
            self.auth_method = expected_auth
        elif self.auth_method != expected_auth:
            raise ValueError(
                f"substrate.auth_method for {self.state_layout} must be {expected_auth!r}"
            )
        if self.writable_roots is not None:
            if len(set(self.writable_roots)) != len(self.writable_roots):
                raise ValueError("substrate.writable_roots must not contain duplicates")
            required = (
                {"seat", "operator-gemini"} if self.state_layout == "shared-operator" else {"seat"}
            )
            if set(self.writable_roots) != required:
                required_text = ", ".join(sorted(required))
                raise ValueError(
                    f"substrate.writable_roots for {self.state_layout} must be exactly: {required_text}"
                )
        native_sandbox = (
            self.agy_settings.enableTerminalSandbox if self.agy_settings is not None else None
        )
        if self.agy_terminal_sandbox:
            if native_sandbox is False:
                raise ValueError(
                    "substrate.agy_terminal_sandbox=true conflicts with "
                    "agy_settings.enableTerminalSandbox=false; --sandbox/settings "
                    "precedence is unpinned, keep them consistent"
                )
        elif native_sandbox is not False:
            raise ValueError(
                "substrate.agy_terminal_sandbox=false requires "
                "agy_settings.enableTerminalSandbox=false"
            )
        return self


class EngineConfig(BaseModel):
    """Engine configuration."""

    provider: str = "diploid"
    substrate: SubstrateConfig = Field(default_factory=SubstrateConfig)
    bin: str = "~/.local/bin/devin"
    start_args: list[str] | None = None
    model: str = "swe-1-7"
    thought_level: str | None = None
    context_window: int | None = None
    permission_mode: str = "dangerous"
    timeout: float | None = 900.0  # hard prompt deadline; None waits until /stop or completion
    soft_timeout: float | None = 600.0  # seconds before auto-cancel + partial reply; None disables
    acp_startup_timeout: float = 30.0  # seconds to wait for `devin acp` initialize handshake
    acp_watchdog_interval: float = 10.0  # seconds between ACP transport watchdog checks
    acp_watchdog_timeout: float = (
        120.0  # seconds without a control-call response before the transport is reset
    )
    acp_control_timeout: float = (
        120.0  # seconds without a control-call response before the transport is reset
    )
    acp_max_restarts: int = 3  # transport-error restarts allowed in the backoff window
    acp_restart_backoff_window: float = 300.0  # seconds for the transport-error budget
    acp_max_mcp_restarts: int = 5  # MCP-change restarts allowed in the backoff window
    acp_max_user_restarts: int = 5  # user-requested restarts allowed in the backoff window
    acp_resume_enabled: bool = (
        True  # use ACP session/resume (or load) instead of prompt rehydration
    )
    acp_resume_max_retries: int = 1  # retries per resume method (resume or load)
    acp_resume_retry_base_seconds: float = 0.5
    acp_resume_retry_max_seconds: float = 5.0
    acp_resume_timeout: float = (
        120.0  # total budget for ACP session resume/load incl. config re-apply
    )
    acp_resume_after_restart_timeout: float = (
        15.0  # resume budget when the transport was just restarted (session/load from disk)
    )
    acp_ephemeral_data_home: bool = (
        False  # isolate XDG data/cache inside the ACP home for one-shot untrusted children
    )
    acp_silence_warn_after: float = (
        600.0  # seconds of in-flight-prompt stdout silence before a lifecycle warning
    )
    acp_timeout_auto_resend: bool = (
        False  # if True, automatically resend a hard-timeout turn; if False, ask first
    )
    continuation_triggers: list[str] = Field(
        default_factory=lambda: ["continue", "go on", "proceed", "resume"]
    )

    @field_validator("bin")
    @classmethod
    def expand_bin(cls, v: str) -> str:
        return os.path.expanduser(v)

    @model_validator(mode="after")
    def validate_timeout_ordering(self) -> EngineConfig:
        if (
            self.timeout is not None
            and self.soft_timeout is not None
            and self.soft_timeout >= self.timeout
            and "soft_timeout" in self.model_fields_set
        ):
            raise ValueError("soft_timeout must be strictly less than timeout")
        return self


DiploidConfig = EngineConfig  # backward-compatible alias


class PersonaConfig(BaseModel):
    name: str
    profile_root: Path
    fleet_root: Path | None = None
    identity_class: str = "worker"  # worker | graduating | family
    memory_filename: str = "MEMORY.md"
    knowledge_ids: list[str] = Field(default_factory=list)

    @field_validator("profile_root", "fleet_root")
    @classmethod
    def expand_paths(cls, v: Path | None) -> Path | None:
        return v.expanduser() if v is not None else None

    @field_validator("memory_filename")
    @classmethod
    def _validate_memory_filename(cls, v: str) -> str:
        if (
            not v
            or "\x00" in v
            or "/" in v
            or "\\" in v
            or ".." in v
            or v in (".", "..")
            or Path(v).is_absolute()
            or Path(v).name != v
        ):
            raise ValueError(f"PersonaConfig.memory_filename must be a bare filename: {v!r}")
        return v


class AuthorshipConfig(BaseModel):
    """Per-plugin toggles for self-wake, self-inference, felt authorship, cron.

    The master on/off switch is the plugin's own ``enabled`` flag.  These
    settings live inside ``PluginConfig.config`` so the contract is owned by
    the authorship plugin, not the runtime.
    """

    self_wake_enabled: bool = False
    self_inference_enabled: bool = False
    felt_authorship_enabled: bool = False
    cron_enabled: bool = False
    restart_enabled: bool = False
    user_override: list[str] = Field(default_factory=list)

    @field_validator("user_override", mode="before")
    @classmethod
    def _ensure_list(cls, v: Any) -> list[str]:
        return v if isinstance(v, list) else []


class TelegramConfig(BaseModel):
    enabled: bool = False
    token: str | None = Field(default=None, repr=False)
    webhook_secret: str | None = Field(default=None, repr=False)
    stream_thoughts: bool = False
    stream_chunk_interval: float = 2.0
    intermediate_messages: bool = True
    intermediate_idle: float = 3.0
    intermediate_min_chars: int = 20
    min_telegram_interval: float = 1.0
    min_edit_message_interval: float = 2.0
    task_board: bool = True
    wake_stream: bool = True
    bot_menu: bool = True
    tool_progress: bool = True
    message_format: Literal["plain", "markdown_v2"] = "plain"
    code_style: Literal["inline", "box"] = "inline"
    attachments_enabled: bool = True
    attachments_max_bytes: int = 20_000_000
    attachments_dirname: str = "inbox"
    stt_provider: Literal["none", "faster-whisper", "command"] = "none"
    stt_model: str = "small"
    stt_command: str = ""
    tts_provider: Literal["none", "piper", "command"] = "none"
    tts_model_path: str = ""
    tts_command: str = ""
    tts_max_chars: int = 800
    # Empty = open (any chat that finds the bot). Non-empty = only these
    # Telegram chat_ids get turns; other updates are consumed and dropped.
    allowed_chats: list[int] = Field(default_factory=list)


class MetricsConfig(BaseModel):
    expose_in_prompt: bool = False
    max_recent_turns: int = 100


class McpServerConfig(BaseModel):
    """One MCP server definition.

    stdio entries are subprocess-shaped. HTTP entries are endpoint-shaped and
    use ``headers`` as ``Name=Value`` strings; only agy currently consumes the
    HTTP shape directly.
    """

    name: str
    type: Literal["stdio", "http"] = "stdio"
    command: str = ""
    args: list[str] = Field(default_factory=list)
    env: list[str] = Field(default_factory=list)
    url: str | None = None
    headers: list[str] = Field(default_factory=list)
    disabled: bool = False

    @field_validator("args", "env", "headers", mode="before")
    @classmethod
    def _ensure_list(cls, v: Any) -> list[str]:
        return v if isinstance(v, list) else []

    @model_validator(mode="after")
    def transport_shape_consistent(self) -> McpServerConfig:
        if self.type == "stdio":
            if not self.command:
                raise ValueError("stdio MCP server requires command")
            if self.url or self.headers:
                raise ValueError("stdio MCP server cannot define url/headers")
        else:
            if not self.url:
                raise ValueError("http MCP server requires url")
            if self.command or self.args or self.env:
                raise ValueError("http MCP server cannot define command/args/env")
        return self


class McpConfig(BaseModel):
    """MCP defaults for the harness."""

    servers: list[McpServerConfig] = Field(default_factory=list)
    default_enabled: list[str] = Field(default_factory=list)


class SkillsConfig(BaseModel):
    """Skill discovery defaults."""

    shared_root: Path = Path("personas/shared")
    default_enabled: list[str] = Field(default_factory=list)
    default_lazy: bool = False  # if True, no skill is active until triggered or enabled
    allow_chat_creation: bool = True

    @field_validator("shared_root")
    @classmethod
    def expand_shared_root(cls, v: Path) -> Path:
        return v.expanduser()


class HindsightConfig(BaseModel):
    base_url: str = "http://localhost:8888"
    bank: str | None = None
    api_key: str | None = Field(default=None, repr=False)
    timeout: float = 120.0
    max_recall_tokens: int = 1500
    recall_min_scores: dict[str, float] = Field(
        default_factory=lambda: {"semantic": 0.25, "reranker": 0.5}
    )
    prefer_observations: bool = True
    async_writes: bool = True
    fallback_to_file: bool = True
    spool_path: Path | None = None
    # Consolidation scope sent as each retain item's observation_scopes.
    # "" = server default ("combined": every distinct tag set becomes its own
    # scope, so volatile session:N tags fragment observations per session).
    # "chat" = one scope per chat ([["chat:<chat_id>"]]) — dedups across
    # sessions while keeping observations visible to the chat-scoped recall
    # filter. "shared" = single global untagged scope (breaks tag-filtered
    # recall of observations — only use with unfiltered recall).
    observation_scope: str = ""


class MemoryConfig(BaseModel):
    backend: str = "file"  # file | hindsight
    summary_timeout: float | None = Field(
        default=600.0,
        gt=0,
        le=86400,
        description="Hard ACP timeout for memory summarization calls.",
    )
    summary_soft_timeout: float | None = Field(
        default=30.0,
        gt=0,
        le=86400,
        description="Soft ACP timeout before cancel for memory summarization calls.",
    )
    n_turns_summarization: int | None = None
    max_chat_memory_chars: int = 8192
    max_recall_chars: int | None = None  # extra client-side cap on recall results
    max_persona_memory_chars: int = 16384
    max_reply_quote_chars: int = 2048
    max_bot_reply_quote_chars: int = 240
    short_term_turns: int = 10
    short_term_strategy: str = "smart"  # raw | smart
    min_short_term_turns: int = 2
    max_short_term_chars: int = 6144
    include_short_term: bool = True
    short_term_summary_cache_days: int = 7
    precompute_short_term_summary: bool = True
    precompute_short_term_summary_min_turns: int = 5
    recall_on_follow_up: bool = False  # whether to run long-term recall on follow-ups
    fresh_recall_triggers: list[str] = Field(
        default_factory=lambda: [
            "do you remember",
            "what did we",
            "where did we",
            "what were we",
            "where were we",
            "did we discuss",
            "did we agree",
            "did we decide",
            "remind me",
            "where did we leave off",
            "what just happened",
            "where are we",
            "as we discussed",
            "as i said",
            "last time",
            "earlier",
            "continue from",
            "pick up where",
            "recall",
            "what did i say",
            "what did we say",
        ]
    )
    fresh_recall_max_chars: int = 1024
    fresh_recall_max_results: int = 3
    fresh_auto_recall_max_chars: int = 512
    fresh_auto_recall_max_results: int = 1
    # Bounds for recall under "small" soul mode (mid-pressure follow-ups).
    # When recall would still run (recall_on_follow_up), cap the recalled text
    # to this many chars; None keeps the unbounded full-recall behavior.
    recall_small_mode_chars: int | None = None
    # When recall would NOT run (recall_on_follow_up off), run a bounded recall
    # of this size instead, mirroring the fresh-mode auto-recall path;
    # 0 keeps the current no-recall behavior.
    recall_floor_chars: int = 0
    max_compact_promoted_chars: int = 512
    auto_promote_enabled: bool = True
    auto_promote_tags: list[str] = Field(
        default_factory=lambda: [
            "preference",
            "plan",
            "watchpoint",
            "decision",
            "agreement",
            "fact",
        ]
    )
    auto_promote_triggers: list[str] = Field(
        default_factory=lambda: [
            "i prefer",
            "we agreed",
            "we decided",
            "watchpoint",
            "this matters",
            "remember that i",
        ]
    )
    max_promoted_lines: int = 20
    max_compact_chat_memory_chars: int = 256
    max_compact_persona_memory_chars: int = 512
    max_compact_short_term_chars: int = 512
    # Retain pipeline: slice working narration off turn pairs and bundle
    # several turns per retained document for better extraction signal.
    retain_final_segment: bool = False  # retain only the post-last-tool reply segment
    retain_min_final_chars: int = 200  # fall back to the full reply when the segment is shorter
    retain_bundle_turns: int = 1  # turn pairs bundled per retained document (1 = per-turn retain)
    # Speaker labels and context passed to the long-term memory backend.
    # Hindsight uses these to attribute facts to the right person.
    retain_user_prefix: str = "User"
    retain_assistant_prefix: str = "Assistant"
    retain_context: str = ""
    # Cap for the "Recent turns" tail carried into a *new* ACP session prompt
    # (fresh/compact session-boundary builds). The new session starts with an
    # empty context window, so this can be much larger than the compact caps —
    # it is what preserves the thread of the previous session.
    new_session_tail_max_chars: int = 4096
    hindsight: HindsightConfig = Field(default_factory=HindsightConfig)


class PluginConfig(BaseModel):
    """One per-chat state plugin."""

    name: str
    enabled: bool = True
    module: str | None = None
    state_file: str | None = None
    mcp_server: McpServerConfig | None = None
    skill: str | None = None
    skill_path: Path | None = None
    prompt_slot: str = "self_state"
    first_prompt_only: bool = False
    prompt_order: int = 100
    max_prompt_chars: int = 1024
    prompt_template: str | None = None
    config: dict[str, Any] = Field(default_factory=dict)

    @field_validator("skill_path")
    @classmethod
    def _expand_skill_path(cls, v: Path | None) -> Path | None:
        return v.expanduser() if v is not None else None

    @field_validator("state_file")
    @classmethod
    def _validate_state_file(cls, v: str | None) -> str | None:
        if v is None:
            return None
        if (
            not v
            or "\x00" in v
            or "/" in v
            or "\\" in v
            or ".." in v
            or v in (".", "..")
            or Path(v).is_absolute()
            or Path(v).name != v
        ):
            raise ValueError(f"PluginConfig.state_file must be a bare filename: {v!r}")
        return v


class ConfigPersistenceError(RuntimeError):
    """Raised when a live config update is applied in memory but cannot be persisted."""


class NotificationsConfig(BaseModel):
    """Outbound notification configuration."""

    model_config = ConfigDict(validate_assignment=True)

    enabled: bool = True
    webhook_url: str | None = Field(default=None, min_length=1)
    outbox_delivery: bool = False
    mesh_telegram_float: bool = False
    # Telegram chat_id that receives labeled mirrors of activity on
    # non-Telegram chats (mesh:*, api steers). None = no mirroring.
    mirror_chat_id: int | None = None

    @field_validator("webhook_url", mode="before")
    @classmethod
    def _normalize_webhook_url(cls, v: str | None) -> str | None:
        if v is None:
            return v
        v = v.strip()
        return v if v else None


class WakerConfig(BaseModel):
    """Wake/dispatch retry configuration."""

    model_config = ConfigDict(validate_assignment=True)

    enabled: bool = False
    interval_seconds: float = Field(default=5.0, gt=0, le=86400)
    # Retries allowed before a wake event dead-letters to quarantine.
    # None = unbounded (legacy behavior); 0 = quarantine on first failure.
    max_retries: int | None = Field(default=8, ge=0, le=100)
    retry_after: float = Field(default=30.0, gt=0, le=86400)
    lease_seconds: float = Field(default=300.0, gt=0, le=86400)


class PlanConfig(BaseModel):
    """Plan persistence and layout configuration."""

    root: Path = Path("plans")
    store_filename: str = "plans.jsonl"

    @field_validator("root")
    @classmethod
    def expand_root(cls, v: Path) -> Path:
        return v.expanduser()


class TaskConfig(BaseModel):
    """Background task worker configuration."""

    model_config = ConfigDict(validate_assignment=True)

    workers: int = Field(default=4, ge=1, le=64)
    shell_timeout: float = Field(default=60.0, gt=0, le=86400)
    enabled_types: list[str] = Field(default_factory=lambda: ["shell", "noop", "acp", "subagent"])
    acp_timeout: float | None = Field(default=None, gt=0, le=86400)
    acp_model: str | None = Field(default=None, min_length=1)

    @field_validator("enabled_types")
    @classmethod
    def _check_enabled_types(cls, v: list[str]) -> list[str]:
        valid = {t.value for t in TaskType}
        invalid = [t for t in v if t not in valid]
        if invalid:
            raise ValueError(f"invalid task types: {invalid}; must be one of {sorted(valid)}")
        return v

    @field_validator("acp_model")
    @classmethod
    def _strip_acp_model(cls, v: str | None) -> str | None:
        if v is None:
            return v
        v = v.strip()
        if not v:
            raise ValueError("acp_model cannot be empty or whitespace-only")
        return v


class TimerConfig(BaseModel):
    """Background wake queue polling configuration."""

    model_config = ConfigDict(validate_assignment=True)

    enabled: bool = True
    interval_seconds: float = Field(default=5.0, gt=0, le=86400)
    lease_seconds: float = Field(default=300.0, gt=0, le=86400)
    # Retries allowed before a wake event dead-letters to quarantine.
    # None = unbounded (legacy behavior); 0 = quarantine on first failure.
    max_retries: int | None = Field(default=8, ge=0, le=100)
    retry_after_seconds: float = Field(default=30.0, gt=0, le=86400)
    # Agent-initiated self-wakes (reason=self_wake) are rate-limited so an
    # agent cannot loop or spam itself: at most ``self_wake_max_pending``
    # queued per chat, no faster than one enqueue per
    # ``self_wake_min_interval_seconds``, and no farther out than
    # ``self_wake_max_delay_seconds``.
    self_wake_max_pending: int = Field(default=3, ge=0, le=100)
    self_wake_min_interval_seconds: float = Field(default=300.0, ge=0, le=86400)
    self_wake_max_delay_seconds: float = Field(default=604800.0, gt=0, le=31536000)


_CRON_JOB_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


class CronScheduleSpec(BaseModel):
    """When a cron job fires. Exactly one field must be set."""

    cron: str | None = None  # 5-field cron expression (croniter)
    every_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    at_daily: str | None = None  # "HH:MM" local wall-clock

    @field_validator("at_daily")
    @classmethod
    def _check_at_daily(cls, v: str | None) -> str | None:
        if v is None:
            return v
        if not re.fullmatch(r"[0-2]\d:[0-5]\d", v):
            raise ValueError("at_daily must be 'HH:MM' (local wall-clock)")
        hour = int(v.split(":")[0])
        if hour > 23:
            raise ValueError("at_daily hour must be 00-23")
        return v

    @model_validator(mode="after")
    def _exactly_one(self) -> CronScheduleSpec:
        set_fields = [
            name
            for name in ("cron", "every_seconds", "at_daily")
            if getattr(self, name) is not None
        ]
        if len(set_fields) != 1:
            raise ValueError("schedule requires exactly one of cron / every_seconds / at_daily")
        return self


class CronTriggerSpec(BaseModel):
    """An event condition that fires a job instead of a schedule.

    ``file`` watches a path's mtime — the path must resolve under the
    persona dir or the owning chat's session dir (``session:<rel>``
    selects the session dir explicitly; operator-global files may also
    reach under ``$HOME``). ``body`` edge-fires when a field in the owning
    chat's ``chat_body_state.json`` crosses ``op``/``value``.

    ``cooldown_seconds`` bounds refires (default: ``min_interval_seconds``).
    """

    type: Literal["file", "body"]
    path: str | None = None  # file: path under an allowed root
    field: str | None = None  # body: chat_body_state.json key
    op: Literal[">", ">=", "<", "<=", "==", "!="] | None = None  # body
    value: float | str | bool | None = None  # body
    cooldown_seconds: float | None = Field(default=None, gt=0, le=86400)

    @model_validator(mode="after")
    def _fields_for_type(self) -> CronTriggerSpec:
        if self.type == "file":
            if not (self.path or "").strip():
                raise ValueError("file trigger requires path")
            if self.field is not None or self.op is not None or self.value is not None:
                raise ValueError("file trigger takes only path (+ cooldown_seconds)")
        else:
            if not (self.field or "").strip():
                raise ValueError("body trigger requires field")
            if self.op is None or self.value is None:
                raise ValueError("body trigger requires op and value")
            if self.path is not None:
                raise ValueError("body trigger takes only field/op/value (+ cooldown_seconds)")
        return self


class CronCallSpec(BaseModel):
    """What a cron job runs: a subprocess script or a phantom LLM turn."""

    type: Literal["script", "llm"]
    command: str | None = None  # script
    cwd: str | None = None  # default: persona dir
    persona: str | None = None  # llm — default: this service's persona
    prompt: str | None = None  # llm
    model: str | None = None  # llm model override
    timeout_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _required_fields(self) -> CronCallSpec:
        if self.type == "script" and not (self.command or "").strip():
            raise ValueError("script call requires command")
        if self.type == "llm" and not (self.prompt or "").strip():
            raise ValueError("llm call requires prompt")
        return self


class CronJobSpec(BaseModel):
    """One declarative scheduled job from a crons.yaml file."""

    id: str
    enabled: bool = True
    schedule: CronScheduleSpec | None = None
    trigger: CronTriggerSpec | None = None
    call: CronCallSpec
    delivery: Literal["silent", "digest", "turn"] = "silent"
    chat_id: str | None = None  # owning chat; persona jobs default to theirs
    overlap: Literal["skip", "queue"] = "skip"
    catchup: Literal["once", "skip"] = "once"
    max_consecutive_failures: int = Field(default=3, ge=1, le=100)

    @field_validator("id")
    @classmethod
    def _check_id(cls, v: str) -> str:
        if not _CRON_JOB_ID_RE.fullmatch(v):
            raise ValueError("job id must be a slug: [a-z0-9][a-z0-9_-]*")
        return v

    @model_validator(mode="after")
    def _exactly_one_driver(self) -> CronJobSpec:
        if (self.schedule is None) == (self.trigger is None):
            raise ValueError("job requires exactly one of schedule / trigger")
        return self


class CronFileSpec(BaseModel):
    """Parsed contents of one crons.yaml file."""

    jobs: list[CronJobSpec] = Field(default_factory=list)


class CronConfig(BaseModel):
    """Declarative cron scheduler configuration (``harness.cron.*``)."""

    enabled: bool = True
    tick_seconds: float = Field(default=5.0, gt=0, le=3600)
    global_file: Path | None = Path("config/crons.yaml")
    persona_filename: str = "crons.yaml"
    state_path: Path | None = None  # default: next to wake_store_path
    max_jobs_per_persona: int = Field(default=8, ge=0, le=100)
    max_jobs_global: int = Field(default=16, ge=0, le=500)
    min_interval_seconds: float = Field(default=300.0, ge=0, le=86400)
    max_llm_timeout_seconds: float = Field(default=600.0, gt=0, le=86400)
    max_script_timeout_seconds: float = Field(default=300.0, gt=0, le=86400)
    turn_delivery_max_per_day: int = Field(default=4, ge=0, le=100)
    results_dirname: str = "cron"  # sessions/<chat>/cron/
    digest_max_jobs: int = Field(default=8, ge=1, le=100)
    phantom_persona_max_chars: int = Field(default=6000, ge=0)
    phantom_memory_max_chars: int = Field(default=4000, ge=0)
    phantom_promoted_max_chars: int = Field(default=1500, ge=0)
    # Extra filesystem roots a file trigger may watch, for persona AND global
    # jobs — the operator's door for shared spaces outside the persona/session
    # confinement (e.g. a common-room directory on a shared mount).
    trigger_allowed_roots: list[Path] = Field(default_factory=list)

    @field_validator("global_file", "state_path")
    @classmethod
    def _expand_cron_paths(cls, v: Path | None) -> Path | None:
        return v.expanduser() if v is not None else None

    @field_validator("trigger_allowed_roots")
    @classmethod
    def _expand_trigger_roots(cls, v: list[Path]) -> list[Path]:
        return [p.expanduser() for p in v]


class ConversationBudget(BaseModel):
    """Per-conversation token budget."""

    enabled: bool = False
    max_total_tokens: int = 100_000
    warning_threshold: float = Field(default=0.8, ge=0.0, le=1.0)


class RoutingConfig(BaseModel):
    """Lane-based model routing and conversation budget."""

    enabled: bool = False
    fallback_model: str | None = None
    lanes: dict[str, str] = Field(default_factory=dict)
    lane_keywords: dict[str, list[str]] = Field(default_factory=dict)
    budget: ConversationBudget = Field(default_factory=ConversationBudget)


class MeshCoalesceConfig(BaseModel):
    """Inbound mesh coalescing — fold ``action=info`` + ``reply=no`` arrivals
    into one digest turn per peer instead of one turn per envelope.

    Opt-in (default off): when disabled every delivery wakes immediately as
    before. See ``commonplace/diploid-mesh-coalesce-plan.md``.
    """

    enabled: bool = False
    window_seconds: float = 600.0
    max_items: int = Field(default=25, ge=1)


class MeshReceiptConfig(BaseModel):
    """receipt/1 — mesh delivery receipt protocol (SPEC Part A).

    The store lives in the harness process (ingress + turn lifecycle write
    it); the diploid-mesh MCP subprocess receives these values via
    ``MESH_RECEIPT_*`` env entries injected at MCP server render time so the
    send-side block sees the same configuration.
    """

    enabled: bool = True
    receipts_dir: Path | None = None
    predecessor_block_max_age_s: int = Field(default=900, ge=60)
    query_timeout_s: float = 1.5
    rate_limit_per_minute: int = 60


class MeshConfig(BaseModel):
    """Mesh peer configuration."""

    enabled: bool = False
    agent_name: str | None = None
    private_key_path: Path | None = None
    vault_path: Path | None = None
    registry_url: str | None = None
    registry_pin: str | None = None
    allow_insecure_registry: bool = False
    route: str = "receive"
    sign_timestamp: bool = True
    allow_loopback: bool = False
    chat_mapping: Literal["per_sender", "single", "session"] = "per_sender"
    fallback_chat_id: str = "mesh:inbox"
    chat_map: dict[str, str] = Field(default_factory=dict)
    auto_join: bool = False
    ingress_module: str = "diploid_mesh.ingress"
    mcp_enabled: bool = True
    replay_window_ttl: float = 300.0
    replay_window_size: int = 10000
    rate_limit_per_minute: int = 0
    outbox_enabled: bool = False
    outbox_dir: Path | None = None
    delivery_retries: int = 3
    delivery_backoff: float = 1.0
    delivery_timeout: float = 10.0
    max_sends_per_turn: int = Field(default=3, ge=0)
    max_message_in_turn_suggestion: int = Field(default=2, ge=0)
    coalesce: MeshCoalesceConfig = Field(default_factory=MeshCoalesceConfig)
    receipt: MeshReceiptConfig = Field(default_factory=MeshReceiptConfig)

    @field_validator("private_key_path", "vault_path", "outbox_dir")
    @classmethod
    def _expand_path(cls, v: Path | None) -> Path | None:
        return v.expanduser() if v is not None else None

    @field_validator("registry_url")
    @classmethod
    def _strip_registry_url(cls, v: str | None) -> str | None:
        return v.rstrip("/") if v else None


class PromptBlocksConfig(BaseModel):
    """Per-persona prompt slot allowlist/denylist and caps."""

    allow: list[str] = Field(default_factory=list)
    deny: list[str] = Field(default_factory=list)
    caps: dict[str, int] = Field(default_factory=dict)


class ManualFoldConfig(BaseModel):
    """Configurable implementation/test defaults for manual-fold seam budgets."""

    target_ratio: float = Field(default=0.05, gt=0, le=1)
    hard_max_ratio: float = Field(default=0.10, gt=0, le=1)
    nominal_window_tokens: int = Field(default=262_144, gt=0)
    output_reserve_tokens: int = Field(default=1024, ge=0)
    headroom_factor: float = Field(default=0.8, gt=0, le=1)

    @model_validator(mode="after")
    def _ratios_ordered(self) -> ManualFoldConfig:
        if self.hard_max_ratio < self.target_ratio:
            raise ValueError("manual_fold hard_max_ratio must be >= target_ratio")
        return self


class OperatorPermissionsConfig(BaseModel):
    """Operator approval control-plane configuration.

    ``Config.load(...).harness.operator_permissions`` is the single merged-config
    source for the operator identity. The runtime owns enforcement; the Telegram
    poller already loads the same merged ``Config`` object and must not grow a
    divergent poller-only identity source.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    backend: Literal["telegram"] = "telegram"
    request_ttl_seconds: float = Field(default=180.0, gt=0, le=3600.0, allow_inf_nan=False)
    max_pending_per_chat: int = Field(default=1, ge=1, le=1)
    repeat_suppression_seconds: float = Field(default=600.0, gt=0, le=86400.0, allow_inf_nan=False)
    dynamic_read_file: bool = False
    operator_chat_id: int = 0
    operator_user_id: int = 0
    protected_paths: list[str] = Field(default_factory=list)
    audit_path: Path | None = None

    @field_validator("audit_path")
    @classmethod
    def _expand_audit_path(cls, v: Path | None) -> Path | None:
        return v.expanduser() if v is not None else None

    @model_validator(mode="after")
    def _validate_enabled_shape(self) -> OperatorPermissionsConfig:
        if not self.enabled:
            return self
        if self.operator_chat_id == 0:
            raise ValueError(
                "harness.operator_permissions.operator_chat_id must be nonzero when enabled"
            )
        if self.operator_user_id == 0:
            raise ValueError(
                "harness.operator_permissions.operator_user_id must be nonzero when enabled"
            )
        if self.backend != "telegram":
            raise ValueError("harness.operator_permissions backend must be 'telegram'")

        normalized: list[str] = []
        for raw in self.protected_paths:
            if not raw or "\x00" in raw:
                raise ValueError(
                    "harness.operator_permissions.protected_paths entries must be valid paths"
                )
            candidate = Path(raw).expanduser()
            if not candidate.is_absolute():
                raise ValueError(
                    "harness.operator_permissions.protected_paths entries must be absolute"
                )
            try:
                resolved = candidate.resolve(strict=False)
            except (OSError, RuntimeError) as exc:
                raise ValueError(
                    "harness.operator_permissions.protected_paths entries must resolve cleanly"
                ) from exc
            normalized.append(str(resolved))
        for index, first in enumerate(normalized):
            for second in normalized[index + 1 :]:
                if _paths_may_alias(Path(first), Path(second)):
                    raise ValueError(
                        "harness.operator_permissions.protected_paths must resolve distinctly"
                    )
        self.protected_paths = normalized
        return self


def _permission_path_comparison_key(path: Path) -> str:
    """Return a conservative filesystem-insensitive key for security comparisons.

    POSIX ``Path.resolve()`` is lexical about case spelling: on the primary
    macOS deployment platform, differently cased spellings can name the same
    file while remaining distinct strings. This key deliberately errs toward
    treating Unicode/case variants as aliases. The false-positive direction is
    a hard deny/rejected config, never a grant.
    """
    return unicodedata.normalize("NFD", os.fspath(path)).casefold()


def _lexical_path_within(path: Path, root: Path) -> bool:
    path_key = _permission_path_comparison_key(path)
    root_key = _permission_path_comparison_key(root)
    try:
        return os.path.commonpath((path_key, root_key)) == root_key
    except ValueError:
        return False


def _normalized_path_parts(parts: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(
        unicodedata.normalize("NFD", part).casefold() for part in parts if part not in ("", os.sep)
    )


def _nearest_existing_path_anchor(path: Path) -> tuple[Path, tuple[str, ...]]:
    """Return the nearest existing ancestor and the nonexistent suffix below it."""
    for anchor in (path, *path.parents):
        try:
            anchor.stat()
        except OSError:
            continue
        return anchor, tuple(path.relative_to(anchor).parts)
    # Absolute POSIX paths always reach ``/``; this fallback is defensive for
    # unusual Path implementations or transient root stat failures.
    return Path(path.anchor), tuple(part for part in path.parts if part != path.anchor)


def _existing_path_suffix_within(descendant: Path, ancestor_object: Path) -> tuple[str, ...] | None:
    """Return descendant's suffix below an object-identical existing ancestor.

    ``Path`` spelling cannot express firmlinks/bind aliases directly. Walk the
    descendant's lexical ancestors and use ``samefile`` object identity instead.
    """
    for ancestor in (descendant, *descendant.parents):
        try:
            if os.path.samefile(ancestor, ancestor_object):
                return tuple(descendant.relative_to(ancestor).parts)
        except (OSError, ValueError):
            continue
    return None


def _object_relative_suffixes(
    first: Path, second: Path
) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
    """Express two paths as suffixes beneath one object-identical existing anchor.

    Nonexistent leaves cannot be compared with ``samefile`` directly. Compare
    their nearest existing anchors instead, then reconcile the relative suffixes
    beneath the deeper/shallower anchor when those anchors are object-identical
    or one is physically inside the other. If the existing anchors are unrelated
    filesystem objects, descendants that do not exist yet cannot be proven to
    alias through this evidence and the caller must not treat them as equal.
    """
    first_anchor, first_tail = _nearest_existing_path_anchor(first)
    second_anchor, second_tail = _nearest_existing_path_anchor(second)

    first_within_second = _existing_path_suffix_within(first_anchor, second_anchor)
    if first_within_second is not None:
        return (
            _normalized_path_parts(first_within_second + first_tail),
            _normalized_path_parts(second_tail),
        )

    second_within_first = _existing_path_suffix_within(second_anchor, first_anchor)
    if second_within_first is not None:
        return (
            _normalized_path_parts(first_tail),
            _normalized_path_parts(second_within_first + second_tail),
        )
    return None


def _paths_may_alias(first: Path, second: Path) -> bool:
    if _permission_path_comparison_key(first) == _permission_path_comparison_key(second):
        return True
    try:
        if os.path.samefile(first, second):
            return True
    except (OSError, ValueError):
        pass
    suffixes = _object_relative_suffixes(first, second)
    return suffixes is not None and suffixes[0] == suffixes[1]


def _path_within(path: Path, root: Path) -> bool:
    if _lexical_path_within(path, root):
        return True
    suffixes = _object_relative_suffixes(path, root)
    if suffixes is None:
        return False
    path_parts, root_parts = suffixes
    return len(path_parts) >= len(root_parts) and path_parts[: len(root_parts)] == root_parts


def _passwd_operator_home() -> Path | None:
    """Return the passwd-account home when the platform exposes it."""
    if not hasattr(os, "getuid"):
        return None
    try:
        import pwd

        return Path(pwd.getpwuid(os.getuid()).pw_dir).resolve()
    except (ImportError, KeyError, OSError):
        return None


def _agent_writable_roots(config: Config) -> list[Path]:
    """Best-effort writable-root evidence available from the current config.

    This is deliberately limited to roots the config can name. It is not a claim
    that OS containment is a complete same-user security boundary.
    """
    substrate = config.engine.substrate
    if substrate.kind != "agy" or substrate.seat_root is None:
        return []
    try:
        seat_root = substrate.seat_root.expanduser().resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        raise ValueError(
            "operator permissions audit safety cannot resolve substrate.seat_root"
        ) from exc

    # ``writable_roots=['seat']`` is conservative evidence even though the
    # current Seatbelt renderer decomposes it into workspace/tmp/home subpaths.
    roots = [seat_root]
    if substrate.state_layout == "shared-operator":
        operator_home = _passwd_operator_home()
        if operator_home is None:
            raise ValueError(
                "operator permissions audit safety requires a passwd-resolved operator home"
            )
        roots.append(operator_home / ".gemini")
    for write_path in substrate.write_file_allowlist:
        try:
            roots.append(write_path.expanduser().resolve(strict=False))
        except (OSError, RuntimeError) as exc:
            raise ValueError(
                "operator permissions audit safety cannot resolve a substrate write_file_allowlist path"
            ) from exc
    if substrate.mcp_policy is not None:
        stdio_grants = [
            grant for grant in substrate.mcp_policy.grants if grant.transport == "stdio"
        ]
        if stdio_grants:
            # Every seatbelted stdio child receives a writable harness-generated
            # runtime home/tmp. That base is deliberately disjoint from the seat,
            # so include it as audit-writability evidence in addition to explicit
            # write_roots. Lazy import avoids a config <-> containment module cycle.
            from diploid_agent.acp_client.agy_child_containment import (
                default_child_containment_base,
            )

            try:
                roots.append(default_child_containment_base().expanduser().resolve(strict=False))
            except (OSError, RuntimeError) as exc:
                raise ValueError(
                    "operator permissions audit safety cannot resolve the agy MCP child runtime root"
                ) from exc
        for grant in substrate.mcp_policy.grants:
            for write_root in grant.child_containment.write_roots:
                try:
                    roots.append(write_root.expanduser().resolve(strict=False))
                except (OSError, RuntimeError) as exc:
                    raise ValueError(
                        "operator permissions audit safety cannot resolve an agy MCP write root"
                    ) from exc
    return roots


def _validate_operator_audit_path(config: Config) -> None:
    operator_permissions = config.harness.operator_permissions
    audit_path_value = operator_permissions.audit_path
    if audit_path_value is None:
        raise ValueError("harness.operator_permissions.audit_path is required when enabled")
    if "\x00" in os.fspath(audit_path_value):
        raise ValueError("harness.operator_permissions.audit_path must be a valid path")
    try:
        audit_path = audit_path_value.expanduser().resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        raise ValueError("harness.operator_permissions.audit_path must resolve cleanly") from exc
    if not audit_path.is_absolute():
        raise ValueError("harness.operator_permissions.audit_path must resolve absolute")

    for root in _agent_writable_roots(config):
        if _path_within(audit_path, root):
            raise ValueError(
                "harness.operator_permissions.audit_path must be outside agent-writable roots"
            )

    parent = audit_path.parent
    try:
        parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ValueError(
            "harness.operator_permissions.audit_path parent cannot be created/used"
        ) from exc

    try:
        parent_stat = os.lstat(parent)
    except OSError as exc:
        raise ValueError(
            "harness.operator_permissions.audit_path parent cannot be created/used"
        ) from exc
    if stat.S_ISLNK(parent_stat.st_mode) or not stat.S_ISDIR(parent_stat.st_mode):
        raise ValueError("harness.operator_permissions.audit_path parent must be a real directory")
    if hasattr(os, "getuid") and parent_stat.st_uid != os.getuid():
        raise ValueError(
            "harness.operator_permissions.audit_path parent must be owned by the harness user"
        )
    if stat.S_IMODE(parent_stat.st_mode) & 0o022:
        raise ValueError(
            "harness.operator_permissions.audit_path parent must not be group/world writable"
        )

    try:
        with tempfile.TemporaryFile(dir=parent):
            pass
    except OSError as exc:
        raise ValueError(
            "harness.operator_permissions.audit_path parent cannot be created/used"
        ) from exc

    try:
        file_stat = os.lstat(audit_path)
    except FileNotFoundError:
        file_stat = None
    except OSError as exc:
        raise ValueError("harness.operator_permissions.audit_path cannot be inspected") from exc
    if file_stat is not None:
        if stat.S_ISLNK(file_stat.st_mode) or not stat.S_ISREG(file_stat.st_mode):
            raise ValueError("harness.operator_permissions.audit_path must be a regular file")
        if hasattr(os, "getuid") and file_stat.st_uid != os.getuid():
            raise ValueError(
                "harness.operator_permissions.audit_path must be owned by the harness user"
            )
        if stat.S_IMODE(file_stat.st_mode) & 0o022:
            raise ValueError(
                "harness.operator_permissions.audit_path must not be group/world writable"
            )
        if file_stat.st_nlink != 1:
            raise ValueError("harness.operator_permissions.audit_path must not be hard-linked")
        try:
            with open(audit_path, "a", encoding="utf-8"):
                pass
        except OSError as exc:
            raise ValueError("harness.operator_permissions.audit_path must be appendable") from exc

    operator_permissions.audit_path = audit_path


def _validate_enabled_operator_permissions(config: Config) -> None:
    operator_permissions = config.harness.operator_permissions
    if not operator_permissions.enabled:
        return
    if operator_permissions.operator_chat_id == 0:
        raise ValueError(
            "harness.operator_permissions.operator_chat_id must be nonzero when enabled"
        )
    if operator_permissions.operator_user_id == 0:
        raise ValueError(
            "harness.operator_permissions.operator_user_id must be nonzero when enabled"
        )
    if operator_permissions.backend != "telegram":
        raise ValueError("harness.operator_permissions backend must be 'telegram'")
    harness_api_key = config.secrets.harness_api_key if config.secrets is not None else None
    if not harness_api_key:
        raise ValueError(
            "harness.operator_permissions requires a non-empty HARNESS_API_KEY when enabled"
        )
    substrate = config.engine.substrate
    if substrate.kind != "agy" or substrate.containment != "sandbox-exec":
        raise ValueError(
            "harness.operator_permissions requires substrate.kind='agy' with "
            "substrate.containment='sandbox-exec' when enabled"
        )
    if substrate.mcp_policy is not None:
        for grant in substrate.mcp_policy.grants:
            if grant.transport != "stdio":
                raise ValueError(
                    "harness.operator_permissions supports only seatbelted stdio agy MCP "
                    "grants when enabled; direct HTTP MCP trust cannot supply audit-writability evidence"
                )
            if grant.child_containment.backend != "seatbelt":
                raise ValueError(
                    "harness.operator_permissions requires every stdio agy MCP grant "
                    "to use seatbelt child containment when enabled"
                )
            if grant.allow_harness_api_key:
                raise ValueError(
                    "harness.operator_permissions forbids HARNESS_API_KEY injection "
                    "into stdio agy MCP children when enabled"
                )
    _validate_operator_audit_path(config)


def _validate_scoped_broker_loopback(config: Config) -> None:
    """Scoped broker bearer routes must never be exposed off-loopback."""
    substrate = config.engine.substrate
    policy = substrate.mcp_policy
    if policy is None or not any(grant.harness_credential_scopes for grant in policy.grants):
        return
    listen_host = (config.harness.listen_host or "").strip().strip("[]")
    if listen_host not in {"127.0.0.1", "::1", "localhost"}:
        raise ValueError("agy MCP scoped broker credentials require loopback listen_host")


class HarnessConfig(BaseModel):
    sessions_root: Path = Path("sessions")
    session_store_path: Path = Path("sessions.jsonl")
    dispatch_store_path: Path | None = None
    wake_store_path: Path | None = None
    instance_ttl_seconds: float = Field(default=60.0, gt=0, allow_inf_nan=False)
    listen_host: str = "127.0.0.1"
    listen_port: int = Field(default=4003, ge=1, le=65535)
    # Soul re-injection thresholds.  When the context window is under pressure,
    # the harness re-injects cheap identity slots; at high pressure it also
    # re-injects memory and may start a fresh ACP session.
    reinject_soul_threshold: float = 0.7  # cumulative context pressure
    reinject_soul_input_threshold: float = 0.6  # last-turn input pressure
    reinject_soul_full_threshold: float = 0.9  # force full soul + fresh session
    reinject_soul_turns: int = 20  # fallback turn budget when window is unknown
    proactive_new_session_threshold: float = (
        0.85  # estimated prompt ratio that forces a fresh session
    )
    pressure_handoff_enabled: bool = (
        True  # grant one bounded turn to author a handoff before a pressure rebuild
    )
    pressure_handoff_stub_enabled: bool = (
        True  # harness writes a ## next-self floor stub if the turn never authored one
    )
    proactive_input_buffer_factor: float = 1.2  # multiplier for last-turn tokens when estimating
    proactive_soul_token_budget: int = 500  # cheap fresh-soul token budget for proactive sizing
    wake_context_token_budget: int = 0  # 0 = disabled; soft cap for first-turn compact prompts
    proactive_calibration_enabled: bool = True  # live-calibrate chars/token from last-turn metrics
    proactive_calibration_min_prompt_chars: int = 100  # minimum prompt length to trust calibration
    compact_plugin_max_chars: int = 200  # cap for plugin prompt blocks in compact/fresh mode
    interrupted_turn_message_cap: int = (
        2048  # cap for the partial message in an interrupted-turn anchor
    )
    interrupted_turn_thought_cap: int = (
        512  # cap for the partial thought in an interrupted-turn anchor
    )
    session_prune_enabled: bool = True
    session_prune_days: int = 14
    plugin_paths: list[Path] = Field(default_factory=lambda: [Path("~/.devin/plugins")])
    plugins: list[PluginConfig] = Field(default_factory=list)
    telegram: TelegramConfig = Field(default_factory=TelegramConfig)
    operator_permissions: OperatorPermissionsConfig = Field(
        default_factory=OperatorPermissionsConfig
    )
    notifications: NotificationsConfig = Field(default_factory=NotificationsConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    metrics: MetricsConfig = Field(default_factory=MetricsConfig)
    mcp: McpConfig = Field(default_factory=McpConfig)
    skills: SkillsConfig = Field(default_factory=SkillsConfig)
    plan: PlanConfig = Field(default_factory=PlanConfig)
    task: TaskConfig = Field(default_factory=TaskConfig)
    waker: WakerConfig = Field(default_factory=WakerConfig)
    timer: TimerConfig = Field(default_factory=TimerConfig)
    cron: CronConfig = Field(default_factory=CronConfig)
    manual_fold: ManualFoldConfig = Field(default_factory=ManualFoldConfig)
    # Units an agent-initiated restart may name (the authorship
    # ``restart_enabled`` toggle still gates it). Empty means "own unit
    # only" — the persona's ``<name>.service``.
    restart_allowed_units: list[str] = Field(default_factory=list)
    # Logical unit name -> platform service target, for non-systemd service
    # managers. Keys are the names in ``restart_allowed_units``. On launchd an
    # unmapped ``x.service`` falls back to ``local.devin.agent.x``; on Windows
    # to the bare service name ``x``; systemd uses the name as given.
    restart_unit_map: dict[str, str] = Field(default_factory=dict)
    # Restart-continuation expiry is harness policy, never caller input. The
    # optional default probe set is the operator-configured policy-default
    # intent for agent-door restarts that omit structured intent.
    restart_continuation_expiry_seconds: float = Field(default=7200.0, gt=0, le=86400)
    restart_continuation_default_probes: list[str] = Field(default_factory=list)
    routing: RoutingConfig = Field(default_factory=RoutingConfig)
    mesh: MeshConfig = Field(default_factory=MeshConfig)
    prompt_blocks: PromptBlocksConfig = Field(default_factory=PromptBlocksConfig)
    # Per-slot prompt size budget (slot name -> max chars) applied by
    # ContextBuilder._apply_prompt_blocks after allow/deny/caps.  An empty map
    # keeps current behavior; unknown slot names are ignored (forward-compat).
    # Per-plugin ``max_prompt_chars`` is still the tighter cap where both apply.
    prompt_budget: dict[str, int] = Field(default_factory=dict)
    # Compact skills-index bounds.  ``skills_index_desc_chars`` caps each
    # entry's description (0 restores the names-only one-liner);
    # ``skills_index_max_chars`` caps the whole rendered block including the
    # header and tail (0 = uncapped).  Keep ``prompt_budget["skills"]`` at or
    # above ``skills_index_max_chars`` — the budget is the shed cap applied to
    # the whole slot after this shapes the content.
    skills_index_desc_chars: int = Field(default=60, ge=0)
    skills_index_max_chars: int = Field(default=1400, ge=0)

    @model_validator(mode="after")
    def _set_store_paths(self) -> HarnessConfig:
        if self.dispatch_store_path is None:
            self.dispatch_store_path = self.session_store_path.parent / "dispatch_store.jsonl"
        if self.wake_store_path is None:
            self.wake_store_path = self.session_store_path.parent / "wake_queue.jsonl"
        if self.cron.state_path is None:
            self.cron.state_path = self.session_store_path.parent / "cron_state.jsonl"
        if self.operator_permissions.audit_path is None:
            self.operator_permissions.audit_path = (
                self.session_store_path.expanduser().parent / "permission-events.jsonl"
            )
        return self

    @field_validator("plugin_paths")
    @classmethod
    def _expand_plugin_paths(cls, v: list[Path]) -> list[Path]:
        return [p.expanduser() for p in v]

    @model_validator(mode="before")
    @classmethod
    def _reject_legacy_body(cls, data: Any) -> Any:
        if isinstance(data, dict) and data.get("body") is not None:
            raise ValueError(
                "the legacy body field is no longer supported. "
                "Move that configuration to harness.plugins (or remove it to use the defaults)."
            )
        return data


class Config(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    engine: EngineConfig = Field(
        default_factory=EngineConfig,
        alias="diploid",
        serialization_alias="engine",
    )
    persona: PersonaConfig
    harness: HarnessConfig = Field(default_factory=HarnessConfig)
    secrets: Secrets | None = None

    @model_validator(mode="after")
    def _validate_operator_permissions_when_enabled(self) -> Config:
        _validate_scoped_broker_loopback(self)
        _validate_enabled_operator_permissions(self)
        return self

    @classmethod
    def load(
        cls,
        config_path: Path,
        secrets_path: Path | None = None,
    ) -> Config:
        with open(config_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        if secrets_path is None:
            secrets_path = config_path.parent / "secrets.env"
        secrets_data = _load_dotenv(secrets_path)

        # TELEGRAM_BOT_TOKEN can live in the environment, the config, or secrets.env.
        # Precedence: environment > config > secrets.env.
        raw_harness = data.get("harness")
        if raw_harness is not None and not isinstance(raw_harness, dict):
            raise ValueError(
                f"Config 'harness' section must be a mapping, got {type(raw_harness).__name__}"
            )
        harness_data = raw_harness or {}
        raw_telegram = harness_data.get("telegram")
        if raw_telegram is not None and not isinstance(raw_telegram, dict):
            raise ValueError(
                f"Config 'harness.telegram' section must be a mapping, "
                f"got {type(raw_telegram).__name__}"
            )
        telegram_data = raw_telegram or {}
        if data.get("harness") is None and "harness" in data:
            data["harness"] = harness_data
        if harness_data.get("telegram") is None and "telegram" in harness_data:
            data["harness"] = {**harness_data, "telegram": telegram_data}
        telegram_token = (
            os.environ.get("TELEGRAM_BOT_TOKEN")
            or telegram_data.get("token")
            or secrets_data.pop("TELEGRAM_BOT_TOKEN", None)
        )
        if telegram_token:
            data["harness"] = {
                **harness_data,
                "telegram": {
                    **telegram_data,
                    "token": telegram_token,
                },
            }

        # Per-persona environment overrides shared secrets.env.
        windsurf_api_key = os.environ.get("WINDSURF_API_KEY") or secrets_data.pop(
            "WINDSURF_API_KEY", None
        )
        harness_api_key = os.environ.get("HARNESS_API_KEY") or secrets_data.pop(
            "HARNESS_API_KEY", None
        )
        acp_api_key = os.environ.get("ACP_API_KEY") or secrets_data.pop("ACP_API_KEY", None)

        raw_config_secrets = data.get("secrets") or {}
        if not isinstance(raw_config_secrets, dict):
            raise TypeError(
                f"Config 'secrets' section must be a mapping, got {type(raw_config_secrets).__name__}"
            )
        secrets: dict[str, Any] = {}
        for key, value in raw_config_secrets.items():
            if not isinstance(key, str):
                raise TypeError("Config secrets keys must be strings")
            if value is not None and not isinstance(value, str):
                raise TypeError(f"Config secret {key} must be a string")
            secrets[key] = value
        if windsurf_api_key:
            secrets["WINDSURF_API_KEY"] = windsurf_api_key
        if harness_api_key:
            secrets["HARNESS_API_KEY"] = harness_api_key
        if acp_api_key:
            secrets["ACP_API_KEY"] = acp_api_key
        if secrets:
            # Keep validation-error input representations secret-safe: a raw
            # secrets mapping would echo values if a later model validator fails.
            data["secrets"] = Secrets(**secrets)

        config = cls(**data)
        if os.environ.get("DIPLOID_PRIVATE_IDENTITY_PATHS") == "1":
            _validate_private_identity_paths(config)
        return config


def _validate_private_identity_paths(config: Config) -> None:
    """Validate deployment-private identity paths when explicitly enabled."""
    identity_paths = {
        "persona.profile_root": config.persona.profile_root,
        "persona.fleet_root": config.persona.fleet_root,
        "harness.skills.shared_root": config.harness.skills.shared_root,
    }
    realpaths: dict[str, Path] = {}
    for name, path in identity_paths.items():
        if path is None:
            raise ValueError(f"{name} must be configured when private identity paths are enforced")
        if not path.is_absolute():
            raise ValueError(f"{name} must be absolute when private identity paths are enforced")
        realpaths[name] = Path(os.path.realpath(path))

    product_root_env = os.environ.get("DIPLOID_PRODUCT_ROOT")
    if not product_root_env:
        return
    product_root = Path(os.path.realpath(os.path.expanduser(product_root_env)))
    if not (product_root / ".git").exists():
        return
    for name, path in realpaths.items():
        if os.path.commonpath((str(path), str(product_root))) == str(product_root):
            raise ValueError(f"{name} must not resolve inside the product checkout")


def _load_dotenv(path: Path) -> dict[str, str]:
    """Minimal .env parser (no external dependencies)."""
    result: dict[str, str] = {}
    if not path.exists():
        return result
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export") and key[6:7].isspace():
            key = key[6:].strip()
        if not key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
            value = value[1:-1]
        result[key] = value
    return result
