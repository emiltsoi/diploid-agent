"""Harness-owned OS containment rendering for agy-bridged stdio MCP children.

This module implements the strict-v1 Seatbelt risk-reduction boundary approved
for offline machinery. It deliberately fails closed when launch shape, path
canonicalization, or network policy cannot be represented exactly. The profile
is not a hard same-user security boundary: the macOS compatibility baseline
retains Mach/XPC and metadata residuals documented in the design artifact.

strict-v1 loopback endpoints are deliberately narrow: literal
``localhost:port`` is representable honestly by the platform grammar and denotes
the dual-stack loopback host rather than one numeric IP. ``peer_endpoints`` may
name literal IPv4 peers for operator evidence, but the platform grammar cannot
pin that remote host; only the declared port is enforced in the rendered
seatbelt profile.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import stat
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from diploid_agent.config import AgyMcpChildContainmentConfig

logger = logging.getLogger(__name__)

PROFILE_BUILDER_VERSION = 1
SANDBOX_EXEC_PATH = "/usr/bin/sandbox-exec"
_SAFE_POSIX_PATH = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
_SAFE_SERVER_CHARS = re.compile(r"[^A-Za-z0-9._-]+")


def _seatbelt_string(value: str) -> str:
    return json.dumps(value)


def _is_within(path: Path, ancestor: Path) -> bool:
    try:
        path.relative_to(ancestor)
        return True
    except ValueError:
        return False


def _operator_home() -> Path:
    try:
        import pwd

        return Path(pwd.getpwuid(os.getuid()).pw_dir).resolve()
    except (ImportError, KeyError, OSError) as exc:
        raise ValueError(
            "agy MCP child containment requires passwd-resolved operator home"
        ) from exc


def default_child_containment_base() -> Path:
    """Return the harness cache base for child containment state."""
    override = os.environ.get("DIPLOID_AGY_MCP_CHILD_ROOT")
    if override:
        return Path(override).expanduser()
    root = (
        Path(os.environ["XDG_CACHE_HOME"]).expanduser()
        if os.environ.get("XDG_CACHE_HOME")
        else Path.home() / ".cache"
    )
    return root / "diploid-agent" / "agy-mcp-children"


def _canonical_existing_dir(path: Path, label: str) -> Path:
    raw = Path(path).expanduser()
    if not raw.is_absolute():
        raise ValueError(f"{label} must be an absolute path")
    if raw.is_symlink():
        raise ValueError(f"{label} must not be a symlink")
    resolved = raw.resolve()
    if resolved == Path(resolved.anchor):
        raise ValueError(f"{label} must not be a filesystem root")
    return resolved


def _canonical_declared_root(path: Path, label: str, operator_home: Path) -> Path:
    resolved = _canonical_existing_dir(path, label)
    if not resolved.exists() or not resolved.is_dir():
        raise ValueError(f"{label} must be an existing directory")
    if resolved == operator_home or resolved in operator_home.parents:
        raise ValueError(f"{label} must not be the operator home or its ancestor")
    if resolved == Path("/Users") or resolved == Path("/Users").parent:
        raise ValueError(f"{label} is too broad for agy MCP child containment")
    return resolved


def _server_key(name: str) -> str:
    digest = hashlib.sha256(name.encode()).hexdigest()[:12]
    slug = _SAFE_SERVER_CHARS.sub("-", name).strip(".-_")[:32] or "server"
    return f"{slug}-{digest}"


def _parse_loopback_endpoint(value: str, label: str) -> str:
    host, sep, port_text = value.rpartition(":")
    if not sep or not host or not port_text:
        raise ValueError(f"{label} must be exact host:port entries")
    if host != "localhost":
        raise ValueError(
            f"{label} currently supports only literal localhost:port entries; numeric or "
            "hostname endpoints cannot be represented exactly by this macOS sandbox-exec "
            "endpoint grammar"
        )
    try:
        port = int(port_text)
    except ValueError as exc:
        raise ValueError(f"{label} port must be numeric") from exc
    if not 1 <= port <= 65535:
        raise ValueError(f"{label} port must be in 1..65535")
    return f"localhost:{port}"


def _parse_ipv4_endpoint(value: str, label: str) -> str:
    host, sep, port_text = value.rpartition(":")
    if not sep or not host or not port_text:
        raise ValueError(f"{label} must be exact host:port entries")
    octets = host.split(".")
    if len(octets) != 4:
        raise ValueError(
            f"{label} supports only literal IPv4 host:port entries; hostnames "
            "cannot be represented by this macOS sandbox-exec endpoint grammar"
        )
    for octet in octets:
        if not octet.isdigit() or not 0 <= int(octet) <= 255 or str(int(octet)) != octet:
            raise ValueError(f"{label} host must be a literal IPv4 address")
    try:
        port = int(port_text)
    except ValueError as exc:
        raise ValueError(f"{label} port must be numeric") from exc
    if not 1 <= port <= 65535:
        raise ValueError(f"{label} port must be in 1..65535")
    # sandbox-exec remote tcp admits only '*' or 'localhost' as host, so the
    # effective boundary is the pinned port; the declared IPv4 documents intent.
    return f"*:{port}"


def _endpoint_from_url(url: str) -> str:
    try:
        parts = urlsplit(url)
    except ValueError as exc:
        raise ValueError("HARNESS_URL is invalid for agy MCP child containment") from exc
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise ValueError("HARNESS_URL must use http/https and a hostname")
    if (
        parts.username
        or parts.password
        or parts.query
        or parts.fragment
        or parts.path not in {"", "/"}
    ):
        raise ValueError(
            "HARNESS_URL must be an origin without credentials, path, query, or fragment"
        )
    if parts.hostname != "localhost":
        raise ValueError(
            "strict-v1 currently supports only HARNESS_URL host exactly 'localhost'; numeric "
            "IP and other hostname endpoints cannot be represented exactly by this macOS "
            "sandbox-exec endpoint grammar"
        )
    try:
        port = parts.port or (443 if parts.scheme == "https" else 80)
    except ValueError as exc:
        raise ValueError("HARNESS_URL port is invalid") from exc
    return f"localhost:{port}"


def _resolve_launch_command(command: str) -> tuple[Path, Path]:
    if not command or "\x00" in command:
        raise ValueError("contained agy MCP child command is invalid")
    expanded = Path(command).expanduser() if os.sep in command else None
    if expanded is not None:
        launch = expanded
    else:
        resolved = shutil.which(command, path=_SAFE_POSIX_PATH)
        if resolved is None:
            raise ValueError("contained agy MCP child command is not on the controlled PATH")
        launch = Path(resolved)
    if not launch.is_absolute():
        raise ValueError("contained agy MCP child command must resolve absolutely")
    if not launch.exists() or not launch.is_file():
        raise ValueError("contained agy MCP child command must be an existing file")
    if not os.access(launch, os.X_OK):
        raise ValueError("contained agy MCP child command must be executable")
    try:
        with launch.open("rb") as handle:
            if handle.read(2) == b"#!":
                raise ValueError("script/shebang launchers are unsupported by strict-v1")
    except OSError as exc:
        raise ValueError("contained agy MCP child command is not readable") from exc
    return launch, launch.resolve()


@dataclass(frozen=True)
class RenderedChildContainment:
    backend: str
    command: str
    env: dict[str, str]
    spec_entry: dict[str, Any]


class AgyMcpChildContainmentBuilder:
    """Render strict-v1 child containment state under a harness-owned root."""

    def __init__(
        self, base_root: str | Path | None = None, seat_root: str | Path | None = None
    ) -> None:
        if seat_root is None:
            raise ValueError("agy MCP child containment requires the canonical seat root")
        self.operator_home = _operator_home()
        self.seat_root = _canonical_existing_dir(Path(seat_root), "agy seat root")
        base = (
            Path(base_root).expanduser()
            if base_root is not None
            else default_child_containment_base()
        )
        if not base.is_absolute():
            raise ValueError("agy MCP child containment base must be absolute")
        if base.is_symlink():
            raise ValueError("agy MCP child containment base must not be a symlink")
        resolved_base = base.resolve()
        if _is_within(resolved_base, self.seat_root) or _is_within(self.seat_root, resolved_base):
            raise ValueError(
                "agy MCP child containment state must be disjoint from the agy seat root"
            )
        self.base_root = resolved_base

    def _runtime_root(self, server_name: str) -> Path:
        seat_key = hashlib.sha256(str(self.seat_root).encode()).hexdigest()[:16]
        return self.base_root / seat_key / _server_key(server_name)

    @staticmethod
    def _ensure_dir(path: Path) -> None:
        if path.is_symlink():
            raise ValueError(f"agy MCP child containment path is not a real directory: {path}")
        existed = path.exists()
        if existed and not path.is_dir():
            raise ValueError(f"agy MCP child containment path is not a real directory: {path}")
        if not existed:
            path.mkdir(parents=True, mode=0o700)
        st = os.lstat(path)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            raise ValueError(f"agy MCP child containment path is not a real directory: {path}")
        if hasattr(os, "getuid") and st.st_uid != os.getuid():
            raise ValueError(
                f"agy MCP child containment directory {path} must be owned by current user"
            )
        mode = stat.S_IMODE(st.st_mode)
        if mode != 0o700:
            if existed:
                raise ValueError(f"agy MCP child containment directory {path} must have mode 0700")
            os.chmod(path, 0o700)

    @staticmethod
    def _atomic_write_profile(path: Path, text: str) -> None:
        if path.is_symlink():
            raise ValueError("agy MCP child containment profile must not be a symlink")
        fd, tmp_name = tempfile.mkstemp(prefix=".profile.", dir=path.parent)
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "w") as handle:
                handle.write(text)
            os.chmod(tmp, 0o600)
            os.replace(tmp, path)
        finally:
            try:
                tmp.unlink()
            except FileNotFoundError:
                pass
        mode = stat.S_IMODE(path.stat().st_mode)
        if mode != 0o600:
            raise ValueError("agy MCP child containment profile must have mode 0600")

    def cleanup_server(self, server_name: str) -> bool:
        """Remove exactly one harness-generated server runtime, if present.

        The path is derived from the canonical seat key and safe server key; no
        operator-declared read/write root is ever targeted here. Symlink or
        non-directory substitution fails closed rather than being followed.
        """
        runtime = self._runtime_root(server_name)
        if runtime.is_symlink():
            raise ValueError("refusing to clean substituted agy MCP child runtime")
        if not runtime.exists():
            return False
        if not runtime.is_dir():
            raise ValueError("refusing to clean substituted agy MCP child runtime")
        expected_parent = self.base_root / runtime.parent.name
        if runtime.parent != expected_parent or runtime.name != _server_key(server_name):
            raise ValueError("refusing to clean unexpected agy MCP child runtime path")
        shutil.rmtree(runtime)
        return True

    def prune_inactive_servers(self, active_server_names: set[str]) -> None:
        """Remove harness-generated runtimes for servers no longer desired."""
        seat_dir = self.base_root / hashlib.sha256(str(self.seat_root).encode()).hexdigest()[:16]
        if not seat_dir.exists():
            return
        if seat_dir.is_symlink() or not seat_dir.is_dir():
            raise ValueError("agy MCP child containment seat state is invalid")
        active_keys = {_server_key(name) for name in active_server_names}
        for child in seat_dir.iterdir():
            if child.name not in active_keys:
                try:
                    if child.is_symlink() or not child.is_dir():
                        raise ValueError("refusing to prune substituted agy MCP child runtime")
                    shutil.rmtree(child)
                except (OSError, ValueError) as exc:
                    logger.warning(
                        "Failed to prune inactive agy MCP child runtime %s: %s",
                        child.name,
                        exc,
                    )

    def render(
        self,
        *,
        server_name: str,
        command: str,
        args: list[str],
        env: dict[str, str],
        config: AgyMcpChildContainmentConfig,
    ) -> RenderedChildContainment:
        if config.backend != "seatbelt":
            return RenderedChildContainment(
                backend="none", command=command, env=dict(env), spec_entry={"backend": "none"}
            )
        if sys.platform != "darwin":
            raise ValueError("seatbelt agy MCP child containment is macOS-only")
        if not Path(SANDBOX_EXEC_PATH).exists():
            raise ValueError("seatbelt agy MCP child containment requires /usr/bin/sandbox-exec")
        if config.profile != "strict-v1":
            raise ValueError("unsupported agy MCP child containment profile")

        for key in ("HOME", "TMPDIR", "TMP", "TEMP"):
            if key in env:
                raise ValueError(f"contained agy MCP child env may not override {key}")
        harness_env_present = "HARNESS_URL" in env or "HARNESS_API_KEY" in env
        if config.network == "harness" and "HARNESS_URL" not in env:
            raise ValueError("child network=harness requires sanitized HARNESS_URL")
        if config.network != "endpoints" and config.endpoints:
            raise ValueError("child containment endpoints require network=endpoints")

        endpoints: list[str] = []
        if config.network == "harness":
            endpoints = [_endpoint_from_url(env["HARNESS_URL"])]
        elif config.network == "endpoints":
            endpoints = [
                _parse_loopback_endpoint(value, "child containment endpoints")
                for value in config.endpoints
            ] + [
                _parse_ipv4_endpoint(value, "child containment peer endpoints")
                for value in config.peer_endpoints
            ]
            if "HARNESS_URL" in env:
                harness_endpoint = _endpoint_from_url(env["HARNESS_URL"])
                if harness_endpoint not in endpoints:
                    raise ValueError(
                        "HARNESS_URL endpoint is not declared in child containment endpoints"
                    )
        elif config.network == "https-outbound":
            if harness_env_present:
                raise ValueError(
                    "HARNESS_URL/HARNESS_API_KEY require child network=harness or endpoints"
                )
            endpoints = ["*:443"]
        elif harness_env_present:
            raise ValueError(
                "HARNESS_URL/HARNESS_API_KEY require child network=harness or endpoints"
            )

        launch_path, launch_realpath = _resolve_launch_command(command)
        runtime_roots: set[Path] = set()
        runtime_literals: set[Path] = set()
        if config.python_runtime:
            harness_real = Path(sys.executable).expanduser().resolve()
            if launch_realpath != harness_real:
                raise ValueError(
                    "python_runtime child containment requires the pinned harness Python runtime"
                )
            runtime_roots.add(Path(sys.base_prefix).resolve())
            runtime_roots.add(Path(sys.prefix).resolve())
            import diploid_agent

            runtime_roots.add(Path(diploid_agent.__file__).resolve().parent.parent)
        for arg in args:
            candidate = Path(arg).expanduser()
            if not candidate.is_absolute():
                continue
            if candidate.is_symlink():
                if not candidate.is_dir():
                    raise ValueError("contained agy MCP child file argument must not be a symlink")
                continue
            if candidate.exists() and candidate.is_file():
                runtime_literals.add(candidate.resolve())

        read_roots = [
            _canonical_declared_root(path, "child containment read_roots", self.operator_home)
            for path in config.read_roots
        ]
        write_roots = [
            _canonical_declared_root(path, "child containment write_roots", self.operator_home)
            for path in config.write_roots
        ]
        additional_executables: list[tuple[Path, Path]] = [
            _resolve_launch_command(str(path)) for path in config.additional_executables
        ]

        runtime = self._runtime_root(server_name)
        home = runtime / "home"
        tmp = runtime / "tmp"
        for path in (self.base_root, self.base_root / runtime.parent.name, runtime, home, tmp):
            self._ensure_dir(path)
        profile_path = runtime / "profile.sb"

        runtime_ancestors: set[Path] = set()
        for rt_path in runtime_roots:
            if _is_within(rt_path, self.operator_home) and rt_path != self.operator_home:
                current = rt_path.parent
                while _is_within(current, self.operator_home):
                    runtime_ancestors.add(current)
                    if current == self.operator_home:
                        break
                    current = current.parent

        executable_literals = {launch_path.resolve(), launch_realpath}
        executable_literals.update(path for pair in additional_executables for path in pair)
        runtime_rules = sorted({str(path) for path in runtime_roots})
        read_rules = sorted({str(path) for path in read_roots})
        ancestor_rules = sorted({str(path) for path in runtime_ancestors})
        write_rules = sorted({str(path) for path in [home, tmp, *write_roots]})
        literal_rules = sorted({str(path) for path in runtime_literals})
        executable_rules = sorted({str(path) for path in executable_literals})

        lines = [
            "(version 1)",
            "(deny default)",
            '(import "bsd.sb")',
            "",
            "(deny file-read*",
            f"  (subpath {_seatbelt_string(str(self.operator_home))}))",
        ]
        if ancestor_rules:
            lines.append("(allow file-read-metadata")
            lines.extend(f"  (literal {_seatbelt_string(path)})" for path in ancestor_rules)
            lines.append(")")
        if runtime_rules:
            lines.append("(allow file-read* file-test-existence file-map-executable")
            lines.extend(f"  (subpath {_seatbelt_string(path)})" for path in runtime_rules)
            lines.append(")")
        if read_rules:
            lines.append("(allow file-read* file-test-existence")
            lines.extend(f"  (subpath {_seatbelt_string(path)})" for path in read_rules)
            lines.append(")")
        if literal_rules:
            lines.append("(allow file-read* file-test-existence")
            lines.extend(f"  (literal {_seatbelt_string(path)})" for path in literal_rules)
            lines.append(")")
        lines.append("(allow file-read* file-test-existence file-write*")
        lines.extend(f"  (subpath {_seatbelt_string(path)})" for path in write_rules)
        lines.append(")")
        lines.append('(allow file-write* (literal "/dev/null"))')
        lines.append("(allow process-exec")
        lines.extend(f"  (literal {_seatbelt_string(path)})" for path in executable_rules)
        lines.append(")")
        if additional_executables:
            lines.append("(allow process-fork)")
        if endpoints:
            lines.append("(allow network-outbound")
            lines.extend(
                f"  (remote tcp {_seatbelt_string(endpoint)})"
                for endpoint in sorted(set(endpoints))
            )
            lines.append(")")
            mdns_socket = Path("/var/run/mDNSResponder").resolve()
            lines.append(
                "(allow network-outbound"
                f" (remote unix-socket (path-literal {_seatbelt_string(str(mdns_socket))})))"
            )
        profile_text = "\n".join(lines) + "\n"
        self._atomic_write_profile(profile_path, profile_text)
        digest = profile_digest(profile_text)

        child_env = dict(env)
        child_env["HOME"] = str(home)
        child_env["TMPDIR"] = str(tmp)
        child_env["PATH"] = env.get("PATH", _SAFE_POSIX_PATH)
        child_env.pop("TMP", None)
        child_env.pop("TEMP", None)
        entry = {
            "backend": "seatbelt",
            "profile": "strict-v1",
            "builder_version": PROFILE_BUILDER_VERSION,
            "profile_path": str(profile_path),
            "profile_sha256": digest,
            "network": config.network,
            "home": str(home),
            "tmp": str(tmp),
            "read_root_count": len(read_roots),
            "write_root_count": len(write_roots),
            "additional_executable_count": len(additional_executables),
        }
        return RenderedChildContainment(
            backend="seatbelt", command=command, env=child_env, spec_entry=entry
        )


def profile_digest(profile_text: str, builder_version: int = PROFILE_BUILDER_VERSION) -> str:
    """Return the spec-key digest for rendered profile bytes."""
    return hashlib.sha256(
        json.dumps(
            {"builder_version": builder_version, "profile": profile_text},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


def wrap_contained_argv(command: str, args: list[str], containment: dict[str, Any]) -> list[str]:
    """Return launch argv for a child spec containment entry."""
    if containment.get("backend") != "seatbelt":
        return [command, *args]
    profile = str(containment.get("profile_path") or "")
    if not profile:
        raise RuntimeError("seatbelt-contained stdio MCP child is missing profile_path")
    path = Path(profile)
    try:
        st = os.lstat(path)
    except OSError as exc:
        raise RuntimeError("seatbelt containment profile is missing or invalid") from exc
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise RuntimeError("seatbelt containment profile is missing or invalid")
    if hasattr(os, "getuid") and st.st_uid != os.getuid():
        raise RuntimeError("seatbelt containment profile must be owned by current user")
    mode = stat.S_IMODE(st.st_mode)
    if mode != 0o600:
        raise RuntimeError("seatbelt containment profile must have mode 0600")
    expected_digest = str(containment.get("profile_sha256") or "")
    builder_version = int(containment.get("builder_version") or 0)
    if not expected_digest or not builder_version:
        raise RuntimeError("seatbelt containment profile digest metadata is missing")
    actual_digest = profile_digest(path.read_text(), builder_version)
    if actual_digest != expected_digest:
        raise RuntimeError("seatbelt containment profile digest mismatch")
    return [SANDBOX_EXEC_PATH, "-f", profile, command, *args]
