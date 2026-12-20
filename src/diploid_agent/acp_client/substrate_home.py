"""Seat-local agy operational layout and local containment plumbing.

The layout separates concepts that were originally bundled together:

* the seat root owns workspace/tmp/profile artifacts;
* the process-home policy chooses seat-isolated or operator-shared ``HOME``;
* the agy state root follows that process-home policy;
* containment writable roots are a closed, explicit vocabulary.

OS containment is accident protection only. It is not a credential, read,
network, or same-user execution boundary.
"""

from __future__ import annotations

import json
import os
import stat
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

_SAFE_POSIX_PATH = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"

AgyStateLayout = Literal["isolated-seat", "shared-operator"]
AgyWritableRoot = Literal["seat", "operator-gemini"]
_WRITABLE_ROOT_ORDER: tuple[AgyWritableRoot, ...] = ("seat", "operator-gemini")


def _supports_sandbox_exec() -> bool:
    return sys.platform == "darwin"


def _seatbelt_string(value: str) -> str:
    """Quote a path for the small Seatbelt profile fragment we generate."""
    return json.dumps(value)


def _operator_home() -> Path:
    """Return the passwd-account home without trusting ambient ``HOME``."""
    try:
        import pwd

        return Path(pwd.getpwuid(os.getuid()).pw_dir).resolve()
    except (ImportError, KeyError, OSError) as exc:
        raise ValueError(
            "agy operator home must be passwd-resolved; ambient HOME is not trusted"
        ) from exc


@dataclass(frozen=True)
class SubstrateHome:
    """Canonical agy seat layout.

    Layout::

        <root>/workspace/  default session cwd
        <root>/tmp/        child TMPDIR
        <root>/profile.sb  generated macOS sandbox-exec profile

    ``state_layout='isolated-seat'`` additionally uses ``<root>/home/`` as the
    child ``HOME``. ``state_layout='shared-operator'`` uses the passwd-resolved
    operator home as the child ``HOME`` and does not create or chmod a per-seat
    home. In the shared layout the default agy state tree is the operator
    ``~/.gemini`` tree; this implementation never inspects credential contents.

    The root is canonicalized with ``Path.resolve()``. The generated profile
    must use canonical paths because Seatbelt does not resolve aliases such as
    ``/var`` to ``/private/var`` for us. Operator-home depth validation is a
    footgun heuristic only; it is not deployment-root or seat-identity
    attestation.
    """

    root: str | Path
    state_layout: AgyStateLayout
    containment: Literal["sandbox-exec", "none"] = "sandbox-exec"
    writable_roots: tuple[AgyWritableRoot, ...] | list[AgyWritableRoot] | None = None
    path_env: str = _SAFE_POSIX_PATH
    operator_home_dir: Path = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.state_layout not in {"isolated-seat", "shared-operator"}:
            raise ValueError(f"unsupported agy state layout: {self.state_layout}")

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
        object.__setattr__(self, "operator_home_dir", operator_home)

        if self.containment not in {"sandbox-exec", "none"}:
            raise ValueError(f"unsupported substrate containment backend: {self.containment}")
        if not self.path_env or "\x00" in self.path_env:
            raise ValueError("substrate home PATH allowlist value is invalid")

        object.__setattr__(self, "writable_roots", self._validate_writable_roots())

    def _validate_writable_roots(self) -> tuple[AgyWritableRoot, ...]:
        required: tuple[AgyWritableRoot, ...] = (
            ("seat", "operator-gemini") if self.state_layout == "shared-operator" else ("seat",)
        )
        if self.writable_roots is None:
            return required

        values = tuple(self.writable_roots)
        invalid = [value for value in values if value not in _WRITABLE_ROOT_ORDER]
        if invalid:
            raise ValueError(
                "agy containment writable_roots may contain only 'seat' and 'operator-gemini'"
            )
        if len(set(values)) != len(values):
            raise ValueError("agy containment writable_roots must not contain duplicates")
        if set(values) != set(required):
            required_text = ", ".join(required)
            raise ValueError(
                f"agy {self.state_layout} containment requires exactly: {required_text}"
            )
        return tuple(value for value in _WRITABLE_ROOT_ORDER if value in values)

    @property
    def home_dir(self) -> Path:
        """Return the process-home directory presented to the child as ``HOME``."""
        if self.state_layout == "shared-operator":
            return self.operator_home_dir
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

    @property
    def operator_gemini_dir(self) -> Path:
        return self.operator_home_dir / ".gemini"

    @property
    def agy_state_dir(self) -> Path:
        """Return the default agy state dir implied by the process-home policy."""
        return self.home_dir / ".gemini"

    def environment(self) -> dict[str, str]:
        """Return the exact evidence-backed child environment allowlist."""
        return {
            "HOME": str(self.home_dir),
            "PATH": self.path_env,
            "TMPDIR": str(self.tmp_dir),
        }

    def _writable_root_path(self, root: AgyWritableRoot) -> Path:
        if root == "seat":
            return self.root
        if root == "operator-gemini":
            return self.operator_gemini_dir
        raise ValueError(f"unsupported agy writable root: {root}")

    def profile_text(self) -> str:
        """Render the macOS Seatbelt profile for the declared writable roots."""
        allowed = "\n".join(
            f"  (subpath {_seatbelt_string(str(self._writable_root_path(root)))})"
            for root in self.writable_roots
        )
        return (
            "(version 1)\n"
            "(allow default)\n"
            "(deny file-write*)\n"
            "(allow file-write*\n"
            f"{allowed}\n"
            '  (literal "/dev/null")\n'
            ")\n"
        )

    def wrap_launch_argv(self, argv: list[str]) -> list[str]:
        """Prefix argv with the configured local containment backend."""
        if self.containment == "none":
            return list(argv)
        if not _supports_sandbox_exec():
            raise ValueError("sandbox-exec substrate containment is macOS-only")
        if not self.profile_path.exists():
            self.ensure()
        return ["/usr/bin/sandbox-exec", "-f", str(self.profile_path), *argv]

    def ensure(self) -> None:
        """Create/validate the seat layout and generated containment profile.

        Creation is permitted for first use; incorrect pre-existing modes are
        fail-closed rather than silently repaired. In shared-operator mode the
        operator home is validated as a directory but never created, chmodded,
        or inspected for credential contents. No token or secret material is
        inspected here.
        """
        paths = [self.root, self.workspace_dir, self.tmp_dir]
        if self.state_layout == "isolated-seat":
            paths.insert(1, self.home_dir)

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

        if self.state_layout == "shared-operator" and not self.operator_home_dir.is_dir():
            raise ValueError("passwd-resolved operator home must exist as a directory")

        if self.containment == "sandbox-exec":
            if self.profile_path.is_symlink():
                raise ValueError("substrate containment profile must not be a symlink")
            rendered = self.profile_text()
            if not self.profile_path.exists() or self.profile_path.read_text() != rendered:
                self.profile_path.write_text(rendered)
            os.chmod(self.profile_path, 0o600)
