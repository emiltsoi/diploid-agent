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

import hashlib
import json
import os
import stat
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

SANDBOX_EXEC_PATH = "/usr/bin/sandbox-exec"
_SAFE_POSIX_PATH = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"

AgyStateLayout = Literal["isolated-seat", "shared-operator"]
AgyWritableRoot = Literal["seat", "operator-gemini"]
_WRITABLE_ROOT_ORDER: tuple[AgyWritableRoot, ...] = ("seat", "operator-gemini")


def _supports_sandbox_exec() -> bool:
    return sys.platform == "darwin"


def _sandbox_exec_exists() -> bool:
    return Path(SANDBOX_EXEC_PATH).exists()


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
    extra_writable_paths: tuple[Path, ...] | list[str | Path] | None = None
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
        object.__setattr__(self, "extra_writable_paths", self._validate_extra_writable_paths())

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

    def _validate_extra_writable_paths(self) -> tuple[Path, ...]:
        resolved_paths: list[Path] = []
        for raw_path in self.extra_writable_paths or []:
            candidate = Path(raw_path).expanduser()
            if not candidate.is_absolute():
                raise ValueError("agy extra writable paths must be absolute")
            if candidate.is_symlink():
                raise ValueError("agy extra writable paths must not be symlinks")
            resolved = candidate.resolve()
            if resolved in resolved_paths:
                raise ValueError("agy extra writable paths must resolve distinctly")
            resolved_paths.append(resolved)
        return tuple(resolved_paths)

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

    def _writable_root_paths(self, root: AgyWritableRoot) -> tuple[Path, ...]:
        if root == "seat":
            if self.state_layout == "isolated-seat":
                return (self.home_dir, self.workspace_dir, self.tmp_dir)
            return (self.workspace_dir, self.tmp_dir)
        if root == "operator-gemini":
            return (self.operator_gemini_dir,)
        raise ValueError(f"unsupported agy writable root: {root}")

    def _validate_operator_gemini_dir(self) -> None:
        if "operator-gemini" in self.writable_roots and self.operator_gemini_dir.is_symlink():
            raise ValueError("operator .gemini directory must not be a symlink")

    def _layout_dirs(self) -> list[Path]:
        paths = [self.root, self.workspace_dir, self.tmp_dir]
        if self.state_layout == "isolated-seat":
            paths.insert(1, self.home_dir)
        return paths

    def _validate_dirs(self) -> None:
        for path in self._layout_dirs():
            if path.is_symlink() or not path.exists() or not path.is_dir():
                raise ValueError(f"substrate home path is not a real directory: {path}")
            st = os.lstat(path)
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
                raise ValueError(f"substrate home path is not a real directory: {path}")
            if hasattr(os, "getuid") and st.st_uid != os.getuid():
                raise ValueError(f"substrate home directory {path} must be owned by current user")
            if stat.S_IMODE(st.st_mode) != 0o700:
                raise ValueError(f"substrate home directory {path} must have mode 0700")
        if self.state_layout == "shared-operator" and not self.operator_home_dir.is_dir():
            raise ValueError("passwd-resolved operator home must exist as a directory")

    def _verify_profile(self) -> None:
        try:
            st = os.lstat(self.profile_path)
        except OSError as exc:
            raise ValueError("substrate containment profile is missing or invalid") from exc
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            raise ValueError("substrate containment profile must not be a symlink")
        if hasattr(os, "getuid") and st.st_uid != os.getuid():
            raise ValueError("substrate containment profile must be owned by current user")
        if stat.S_IMODE(st.st_mode) != 0o600:
            raise ValueError("substrate containment profile must have mode 0600")
        expected_digest = hashlib.sha256(self.profile_text().encode("utf-8")).hexdigest()
        actual_digest = hashlib.sha256(self.profile_path.read_bytes()).hexdigest()
        if actual_digest != expected_digest:
            raise ValueError("substrate containment profile digest mismatch")

    def profile_text(self) -> str:
        """Render the macOS Seatbelt profile for the declared writable roots."""
        self._validate_operator_gemini_dir()
        writable_paths: list[Path] = []
        for root in self.writable_roots:
            writable_paths.extend(self._writable_root_paths(root))
        writable_paths.extend(self.extra_writable_paths)
        allowed = "\n".join(f"  (subpath {_seatbelt_string(str(path))})" for path in writable_paths)
        return (
            "(version 1)\n"
            "(allow default)\n"
            "(deny file-write*)\n"
            "(allow file-write*\n"
            f"{allowed}\n"
            '  (literal "/dev/null")\n'
            ")\n"
            f"(deny file-write* (literal {_seatbelt_string(str(self.profile_path))}))\n"
        )

    def wrap_launch_argv(self, argv: list[str]) -> list[str]:
        """Prefix argv with the configured local containment backend."""
        if self.containment == "none":
            return list(argv)
        if not _supports_sandbox_exec():
            raise ValueError("sandbox-exec substrate containment is macOS-only")
        if not _sandbox_exec_exists():
            raise ValueError(f"sandbox-exec substrate containment requires {SANDBOX_EXEC_PATH}")
        if not self.profile_path.exists() and not self.profile_path.is_symlink():
            self.ensure()
        else:
            self._validate_dirs()
            self._validate_operator_gemini_dir()
        self._verify_profile()
        return [SANDBOX_EXEC_PATH, "-f", str(self.profile_path), *argv]

    def ensure(self) -> None:
        """Create/validate the seat layout and generated containment profile.

        Creation is permitted for first use; incorrect pre-existing modes are
        fail-closed rather than silently repaired. In shared-operator mode the
        operator home is validated as a directory but never created, chmodded,
        or inspected for credential contents. No token or secret material is
        inspected here.
        """
        for path in self._layout_dirs():
            if path.is_symlink():
                raise ValueError(f"substrate home path is not a real directory: {path}")
            existed = path.exists()
            if existed and not path.is_dir():
                raise ValueError(f"substrate home path is not a real directory: {path}")
            if not existed:
                path.mkdir(parents=True, mode=0o700)
            st = os.lstat(path)
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
                raise ValueError(f"substrate home path is not a real directory: {path}")
            if hasattr(os, "getuid") and st.st_uid != os.getuid():
                raise ValueError(f"substrate home directory {path} must be owned by current user")
            mode = stat.S_IMODE(st.st_mode)
            if mode != 0o700:
                if existed:
                    raise ValueError(f"substrate home directory {path} must have mode 0700")
                os.chmod(path, 0o700)
                mode = stat.S_IMODE(os.lstat(path).st_mode)
                if mode != 0o700:
                    raise ValueError(f"could not enforce mode 0700 on substrate home {path}")

        if self.state_layout == "shared-operator" and not self.operator_home_dir.is_dir():
            raise ValueError("passwd-resolved operator home must exist as a directory")

        self._validate_operator_gemini_dir()

        if self.containment == "sandbox-exec":
            if self.profile_path.is_symlink():
                raise ValueError("substrate containment profile must not be a symlink")
            if self.profile_path.exists():
                profile_st = os.lstat(self.profile_path)
                if stat.S_ISLNK(profile_st.st_mode) or not stat.S_ISREG(profile_st.st_mode):
                    raise ValueError("substrate containment profile must not be a symlink")
                if hasattr(os, "getuid") and profile_st.st_uid != os.getuid():
                    raise ValueError("substrate containment profile must be owned by current user")
            rendered = self.profile_text()
            if not self.profile_path.exists() or self.profile_path.read_text() != rendered:
                import tempfile

                fd, tmp_name = tempfile.mkstemp(prefix=".profile.", dir=self.root)
                tmp_path = Path(tmp_name)
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as handle:
                        handle.write(rendered)
                    os.chmod(tmp_path, 0o600)
                    os.replace(tmp_path, self.profile_path)
                finally:
                    try:
                        tmp_path.unlink()
                    except FileNotFoundError:
                        pass
            os.chmod(self.profile_path, 0o600)
