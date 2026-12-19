"""Durable per-seat substrate home and local containment plumbing.

This module implements the C1 evidence-backed agy layout only. It does not
claim that OS containment is a credential boundary against an in-seat agent;
it prevents accidental cross-seat/operator-home writes and keeps substrate
state outside ephemeral ACP-home sweeps.
"""

from __future__ import annotations

import json
import os
import stat
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

_SAFE_POSIX_PATH = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"


def _seatbelt_string(value: str) -> str:
    """Quote a path for the small Seatbelt profile fragment we generate."""
    return json.dumps(value)


def _operator_home() -> Path:
    """Return the account home without trusting a child-process HOME override."""
    try:
        import pwd

        return Path(pwd.getpwuid(os.getuid()).pw_dir).resolve()
    except (ImportError, KeyError, OSError):
        return Path.home().resolve()


@dataclass(frozen=True)
class SubstrateHome:
    """Canonical durable per-seat substrate state root.

    Layout::

        <root>/home/       durable child HOME (including .gemini for agy)
        <root>/workspace/  default session cwd
        <root>/tmp/        child TMPDIR
        <root>/profile.sb  generated macOS sandbox-exec profile

    The root is canonicalized with ``Path.resolve()``. The generated profile
    must use that canonical path because Seatbelt does not resolve aliases
    such as ``/var`` to ``/private/var`` for us. Operator-home depth
    validation is a footgun heuristic only; it is not deployment-root or
    seat-identity attestation.
    """

    root: str | Path
    containment: Literal["sandbox-exec", "none"] = "sandbox-exec"
    path_env: str = _SAFE_POSIX_PATH

    def __post_init__(self) -> None:
        raw = Path(self.root).expanduser()
        if not raw.is_absolute():
            raise ValueError("substrate home root must be an absolute path")
        if raw.exists() and raw.is_symlink():
            raise ValueError("substrate home root must not be a symlink")
        resolved = raw.resolve()
        if resolved == Path(resolved.anchor):
            raise ValueError("substrate home root must not be a filesystem root")
        operator_home = _operator_home()
        if resolved == operator_home or resolved in operator_home.parents:
            raise ValueError("substrate home root must not be the operator home or its ancestor")
        if operator_home in resolved.parents:
            relative_depth = len(resolved.relative_to(operator_home).parts)
            if relative_depth < 3:
                raise ValueError(
                    "substrate home root inside the operator home must be at least three levels deep"
                )
        object.__setattr__(self, "root", resolved)
        if self.containment not in {"sandbox-exec", "none"}:
            raise ValueError(f"unsupported substrate containment backend: {self.containment}")
        if self.containment == "sandbox-exec" and sys.platform != "darwin":
            raise ValueError("sandbox-exec substrate containment is macOS-only")
        if not self.path_env or "\x00" in self.path_env:
            raise ValueError("substrate home PATH allowlist value is invalid")

    @property
    def home_dir(self) -> Path:
        return self.root / "home"

    @property
    def workspace_dir(self) -> Path:
        return self.root / "workspace"

    @property
    def tmp_dir(self) -> Path:
        return self.root / "tmp"

    @property
    def profile_path(self) -> Path:
        return self.root / "profile.sb"

    def environment(self) -> dict[str, str]:
        """Return the exact evidence-backed child environment allowlist."""
        return {
            "HOME": str(self.home_dir),
            "PATH": self.path_env,
            "TMPDIR": str(self.tmp_dir),
        }

    def profile_text(self) -> str:
        """Render the macOS Seatbelt profile for the canonical seat root."""
        root = _seatbelt_string(str(self.root))
        return (
            "(version 1)\n"
            "(allow default)\n"
            "(deny file-write*)\n"
            "(allow file-write*\n"
            f"  (subpath {root})\n"
            '  (literal "/dev/null")\n'
            ")\n"
        )

    def wrap_launch_argv(self, argv: list[str]) -> list[str]:
        """Prefix argv with the configured local containment backend."""
        if self.containment == "none":
            return list(argv)
        if not self.profile_path.exists():
            self.ensure()
        return ["/usr/bin/sandbox-exec", "-f", str(self.profile_path), *argv]

    def ensure(self) -> None:
        """Create/validate the durable layout and generated containment profile.

        Creation is permitted for first use; incorrect pre-existing modes are
        fail-closed rather than silently repaired. No token or secret material
        is inspected here.
        """
        paths = [self.root, self.home_dir, self.workspace_dir, self.tmp_dir]
        for path in paths:
            existed = path.exists()
            if existed and (path.is_symlink() or not path.is_dir()):
                raise ValueError(f"substrate home path is not a real directory: {path}")
            if not existed:
                path.mkdir(parents=True, mode=0o700)
            mode = stat.S_IMODE(path.stat().st_mode)
            if mode != 0o700:
                if existed:
                    raise ValueError(f"substrate home directory {path} must have mode 0700")
                os.chmod(path, 0o700)
                mode = stat.S_IMODE(path.stat().st_mode)
                if mode != 0o700:
                    raise ValueError(f"could not enforce mode 0700 on substrate home {path}")

        if self.containment == "sandbox-exec":
            if self.profile_path.is_symlink():
                raise ValueError("substrate containment profile must not be a symlink")
            rendered = self.profile_text()
            if not self.profile_path.exists() or self.profile_path.read_text() != rendered:
                self.profile_path.write_text(rendered)
            os.chmod(self.profile_path, 0o600)
