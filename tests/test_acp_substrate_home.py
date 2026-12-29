"""Offline tests for explicit agy seat state layouts and containment."""

from __future__ import annotations

import asyncio
import os
import stat
from pathlib import Path
from typing import Any

import pytest

from diploid_agent.acp_client import AcpClient, AcpPromptResult
from diploid_agent.acp_client.sandbox import AcpSandbox
from diploid_agent.acp_client.substrate import AgySubstrateProfile
from diploid_agent.acp_client.substrate_home import SubstrateHome, _operator_home
from diploid_agent.config import EngineConfig
from diploid_agent.engine.acp import AcpEngine


def _isolated_home(root: Path, **kwargs: Any) -> SubstrateHome:
    return SubstrateHome(root, state_layout="isolated-seat", **kwargs)


def _isolated_profile(root: Path, **kwargs: Any) -> AgySubstrateProfile:
    return AgySubstrateProfile(seat_root=root, state_layout="isolated-seat", **kwargs)


def test_substrate_home_layout_environment_profile_and_wrapper(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        "diploid_agent.acp_client.substrate_home._supports_sandbox_exec", lambda: True
    )
    monkeypatch.setattr(
        "diploid_agent.acp_client.substrate_home._sandbox_exec_exists", lambda: True
    )
    root = tmp_path / "seat"
    home = _isolated_home(root)

    home.ensure()

    assert home.home_dir == root.resolve() / "home"
    assert home.workspace_dir == root.resolve() / "workspace"
    assert home.tmp_dir == root.resolve() / "tmp"
    for path in (home.root, home.home_dir, home.workspace_dir, home.tmp_dir):
        assert path.is_dir()
        assert stat.S_IMODE(path.stat().st_mode) == 0o700
    assert stat.S_IMODE(home.profile_path.stat().st_mode) == 0o600

    assert home.environment() == {
        "HOME": str(home.home_dir),
        "PATH": home.path_env,
        "TMPDIR": str(home.tmp_dir),
    }
    assert set(home.environment()) == {"HOME", "PATH", "TMPDIR"}

    profile = home.profile_path.read_text()
    assert f'(subpath "{home.root}")' not in profile
    assert f'(subpath "{home.home_dir}")' in profile
    assert f'(subpath "{home.workspace_dir}")' in profile
    assert f'(subpath "{home.tmp_dir}")' in profile
    assert f'(deny file-write* (literal "{home.profile_path}"))' in profile
    assert '(literal "/dev/null")' in profile
    assert "(deny file-write*)" in profile
    assert ".gemini" not in profile

    wrapped = home.wrap_launch_argv(["/bin/agy", "acp", "--sandbox"])
    assert wrapped == [
        "/usr/bin/sandbox-exec",
        "-f",
        str(home.profile_path),
        "/bin/agy",
        "acp",
        "--sandbox",
    ]


def test_shared_operator_layout_environment_profile_and_no_seat_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    operator_home = tmp_path / "operator-home"
    operator_home.mkdir()
    monkeypatch.setattr(
        "diploid_agent.acp_client.substrate_home._operator_home",
        lambda: operator_home.resolve(),
    )
    root = tmp_path / "seat"

    home = SubstrateHome(root, state_layout="shared-operator")
    home.ensure()

    assert home.home_dir == operator_home.resolve()
    assert home.agy_state_dir == operator_home.resolve() / ".gemini"
    assert home.environment() == {
        "HOME": str(operator_home.resolve()),
        "PATH": home.path_env,
        "TMPDIR": str(root.resolve() / "tmp"),
    }
    assert not (root.resolve() / "home").exists()
    assert not home.operator_gemini_dir.exists()
    assert home.workspace_dir.is_dir()
    assert home.tmp_dir.is_dir()

    profile = home.profile_path.read_text()
    assert f'(subpath "{root.resolve()}")' not in profile
    assert f'(subpath "{home.workspace_dir}")' in profile
    assert f'(subpath "{home.tmp_dir}")' in profile
    assert f'(subpath "{operator_home.resolve() / ".gemini"}")' in profile
    assert profile.count("(subpath ") == 3
    assert f'(deny file-write* (literal "{home.profile_path}"))' in profile

    sandbox = AcpSandbox()
    sandbox.use_substrate_home(home)
    sandbox.mark_child_pid(12345)
    assert not (operator_home / ".acp-child-pid").exists()
    with pytest.raises(RuntimeError, match="durable substrate"):
        sandbox.write_mcp_configs([])
    assert list(operator_home.iterdir()) == []


def test_operator_home_resolution_does_not_trust_ambient_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    poisoned = tmp_path / "poisoned-home"
    monkeypatch.setenv("HOME", str(poisoned))

    assert _operator_home() != poisoned.resolve()


def test_writable_roots_are_closed_and_layout_exact(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="requires exactly"):
        SubstrateHome(
            tmp_path / "shared-seat",
            state_layout="shared-operator",
            writable_roots=["seat"],
        )

    with pytest.raises(ValueError, match="may contain only"):
        SubstrateHome(
            tmp_path / "broad-seat",
            state_layout="shared-operator",
            writable_roots=["seat", "operator-gemini", "/tmp"],  # type: ignore[list-item]
        )

    with pytest.raises(ValueError, match="duplicates"):
        SubstrateHome(
            tmp_path / "duplicate-seat",
            state_layout="shared-operator",
            writable_roots=["seat", "operator-gemini", "seat"],
        )

    with pytest.raises(ValueError, match="requires exactly"):
        SubstrateHome(
            tmp_path / "isolated-seat",
            state_layout="isolated-seat",
            writable_roots=["seat", "operator-gemini"],
        )


def test_substrate_home_rejects_operator_home_and_shallow_operator_paths() -> None:
    operator_home = _operator_home()

    for candidate in (operator_home, *operator_home.parents):
        with pytest.raises(ValueError, match="operator home|filesystem root"):
            _isolated_home(candidate)

    if len(operator_home.parts) > 1:
        shallow = operator_home / "seat"
        with pytest.raises(ValueError, match="at least three levels deep"):
            _isolated_home(shallow)


def test_substrate_home_none_backend_does_not_wrap(tmp_path: Path) -> None:
    home = _isolated_home(tmp_path / "seat", containment="none")
    home.ensure()

    assert home.wrap_launch_argv(["agy", "acp"]) == ["agy", "acp"]
    assert not home.profile_path.exists()


def test_sandbox_exec_fails_closed_at_launch_off_macos(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        "diploid_agent.acp_client.substrate_home._supports_sandbox_exec", lambda: False
    )
    home = _isolated_home(tmp_path / "seat")

    with pytest.raises(ValueError, match="macOS-only"):
        home.wrap_launch_argv(["agy", "acp"])


def test_substrate_home_fail_closed_validation(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="absolute path"):
        _isolated_home(Path("relative-seat"))

    symlink_root = tmp_path / "symlink-seat"
    target = tmp_path / "target"
    target.mkdir()
    symlink_root.symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError, match="must not be a symlink"):
        _isolated_home(symlink_root)

    bad = _isolated_home(tmp_path / "bad-seat")
    bad.ensure()
    os.chmod(bad.workspace_dir, 0o755)
    with pytest.raises(ValueError, match="mode 0700"):
        bad.ensure()

    profile_link = _isolated_home(tmp_path / "profile-link-seat")
    profile_link.ensure()
    profile_link.profile_path.unlink()
    profile_link.profile_path.symlink_to(tmp_path / "elsewhere")
    with pytest.raises(ValueError, match="profile must not be a symlink"):
        profile_link.ensure()


def test_agy_config_requires_explicit_state_layout_and_seat_root(tmp_path: Path) -> None:
    agent_bin = tmp_path / "agy"
    agent_bin.write_text("#!/bin/sh\n")
    agent_bin.chmod(0o755)
    base = {
        "kind": "acp",
        "bin": str(agent_bin),
        "model": "gemini-4-neon",
        "permission_mode": "default",
    }

    with pytest.raises(ValueError, match="state_layout is required"):
        EngineConfig(
            **base,
            substrate={"kind": "agy", "seat_root": tmp_path / "seat"},
        )

    with pytest.raises(ValueError, match="seat_root is required"):
        EngineConfig(
            **base,
            substrate={"kind": "agy", "state_layout": "isolated-seat"},
        )


def test_agy_config_rejects_inconsistent_writable_roots(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="must be exactly"):
        EngineConfig(
            kind="acp",
            substrate={
                "kind": "agy",
                "seat_root": tmp_path / "seat",
                "state_layout": "shared-operator",
                "writable_roots": ["seat"],
            },
        )


def test_agy_engine_propagates_durable_substrate_home_config(tmp_path: Path) -> None:
    agent_bin = tmp_path / "agy"
    agent_bin.write_text("#!/bin/sh\n")
    agent_bin.chmod(0o755)
    root = tmp_path / "seat"
    config = EngineConfig(
        kind="acp",
        bin=str(agent_bin),
        model="gemini-4-neon",
        permission_mode="default",
        substrate={
            "kind": "agy",
            "seat_root": root,
            "state_layout": "isolated-seat",
            "containment": "sandbox-exec",
        },
    )

    engine = AcpEngine(config)

    assert isinstance(engine.substrate, AgySubstrateProfile)
    assert engine.substrate.auth_method == "unmanaged"
    assert engine.substrate.substrate_home.root == root.resolve()
    assert engine.substrate.substrate_home.state_layout == "isolated-seat"
    assert engine.substrate.home_environment() is not None
    assert engine.substrate.default_session_cwd() == root.resolve() / "workspace"


def test_agy_engine_accepts_legacy_home_root_alias(tmp_path: Path) -> None:
    agent_bin = tmp_path / "agy"
    agent_bin.write_text("#!/bin/sh\n")
    agent_bin.chmod(0o755)
    root = tmp_path / "seat"

    engine = AcpEngine(
        EngineConfig(
            kind="acp",
            bin=str(agent_bin),
            model="gemini-4-neon",
            permission_mode="default",
            substrate={
                "kind": "agy",
                "home_root": root,
                "state_layout": "isolated-seat",
            },
        )
    )

    assert engine.substrate.substrate_home.root == root.resolve()


def test_agy_engine_propagates_shared_operator_layout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    operator_home = tmp_path / "operator-home"
    operator_home.mkdir()
    monkeypatch.setattr(
        "diploid_agent.acp_client.substrate_home._operator_home",
        lambda: operator_home.resolve(),
    )
    agent_bin = tmp_path / "agy"
    agent_bin.write_text("#!/bin/sh\n")
    agent_bin.chmod(0o755)
    root = tmp_path / "seat"

    engine = AcpEngine(
        EngineConfig(
            kind="acp",
            bin=str(agent_bin),
            model="gemini-4-neon",
            permission_mode="default",
            substrate={
                "kind": "agy",
                "seat_root": root,
                "state_layout": "shared-operator",
                "writable_roots": ["seat", "operator-gemini"],
            },
        )
    )

    layout = engine.substrate.substrate_home
    assert layout.state_layout == "shared-operator"
    assert engine.substrate.auth_method == "operator-existing"
    assert engine.substrate.home_environment()["HOME"] == str(operator_home.resolve())
    assert layout.writable_roots == ("seat", "operator-gemini")


def test_agy_auth_method_must_match_state_layout(tmp_path: Path) -> None:
    base = {
        "kind": "acp",
        "model": "gemini-4-neon",
        "permission_mode": "default",
    }

    with pytest.raises(ValueError, match="auth_method.*unmanaged"):
        EngineConfig(
            **base,
            substrate={
                "kind": "agy",
                "seat_root": tmp_path / "isolated-seat",
                "state_layout": "isolated-seat",
                "auth_method": "operator-existing",
            },
        )

    with pytest.raises(ValueError, match="auth_method.*operator-existing"):
        EngineConfig(
            **base,
            substrate={
                "kind": "agy",
                "seat_root": tmp_path / "shared-seat",
                "state_layout": "shared-operator",
                "auth_method": "unmanaged",
            },
        )


def test_durable_home_prepares_and_cleanup_preserves_it(tmp_path: Path) -> None:
    home = _isolated_home(tmp_path / "seat")
    sandbox = AcpSandbox()

    _isolated_profile(home.root).mcp_delivery.prepare_transport(sandbox, [])

    assert sandbox.devin_home == home.home_dir
    assert home.home_dir.is_dir()
    assert home.profile_path.is_file()

    sandbox.cleanup()

    assert home.home_dir.is_dir()
    assert home.profile_path.is_file()


def test_agy_default_session_new_uses_durable_workspace(monkeypatch, tmp_path: Path) -> None:
    agent_bin = tmp_path / "agy"
    agent_bin.write_text("#!/bin/sh\n")
    agent_bin.chmod(0o755)
    seat_root = tmp_path / "seat"
    client = AcpClient(
        agent_bin=agent_bin,
        model="gemini-4-neon",
        permission_mode="default",
        substrate=_isolated_profile(seat_root),
    )
    client._loop = asyncio.new_event_loop()
    calls: list[tuple[str, Any]] = []

    async def fake_call(method: str, params: Any, timeout: float | None = None) -> Any:
        calls.append((method, params))
        if method == "session/new":
            return {"sessionId": "s-1", "configOptions": []}
        return {}

    async def fake_apply(*args: Any, **kwargs: Any) -> tuple[str, str | None]:
        return "gemini-4-neon", None

    async def fake_prompt(*args: Any, **kwargs: Any) -> AcpPromptResult:
        return AcpPromptResult(reply="ok")

    monkeypatch.setattr(client, "_call", fake_call)
    monkeypatch.setattr(client, "_apply_session_config", fake_apply)
    monkeypatch.setattr(client, "_prompt", fake_prompt)

    result = client._loop.run_until_complete(client._create_session("hi"))

    assert result.reply == "ok"
    assert calls[0][0] == "session/new"
    assert calls[0][1]["cwd"] == str(seat_root.resolve() / "workspace")
    assert calls[0][1]["mcpServers"] == []


def test_substrate_home_fields_rejected_for_devin_kind(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="require substrate.kind='agy'"):
        EngineConfig(
            kind="acp",
            substrate={"kind": "devin", "seat_root": tmp_path / "seat"},
        )

    with pytest.raises(ValueError, match="require substrate.kind='agy'"):
        EngineConfig(
            kind="acp",
            substrate={"kind": "devin", "containment": "none"},
        )


def test_wrap_launch_argv_rejects_tampered_mode_digest_and_symlink_profile(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        "diploid_agent.acp_client.substrate_home._supports_sandbox_exec", lambda: True
    )
    monkeypatch.setattr(
        "diploid_agent.acp_client.substrate_home._sandbox_exec_exists", lambda: True
    )
    home = _isolated_home(tmp_path / "seat")
    home.ensure()

    home.profile_path.write_text(home.profile_path.read_text() + "\n;; tampered\n")
    os.chmod(home.profile_path, 0o600)
    with pytest.raises(ValueError, match="digest mismatch"):
        home.wrap_launch_argv(["/bin/agy", "acp"])

    home.profile_path.write_text(home.profile_text())
    os.chmod(home.profile_path, 0o644)
    with pytest.raises(ValueError, match="mode 0600"):
        home.wrap_launch_argv(["/bin/agy", "acp"])

    home.profile_path.unlink()
    home.profile_path.symlink_to(tmp_path / "elsewhere")
    with pytest.raises(ValueError, match="must not be a symlink"):
        home.wrap_launch_argv(["/bin/agy", "acp"])


def test_wrap_launch_argv_fails_when_sandbox_exec_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        "diploid_agent.acp_client.substrate_home._supports_sandbox_exec", lambda: True
    )
    monkeypatch.setattr(
        "diploid_agent.acp_client.substrate_home._sandbox_exec_exists", lambda: False
    )
    home = _isolated_home(tmp_path / "seat")
    with pytest.raises(ValueError, match="requires /usr/bin/sandbox-exec"):
        home.wrap_launch_argv(["/bin/agy", "acp"])


def test_operator_gemini_symlink_rejected_in_shared_layout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    operator_home = tmp_path / "operator-home"
    operator_home.mkdir()
    target = tmp_path / "other-dir"
    target.mkdir()
    (operator_home / ".gemini").symlink_to(target, target_is_directory=True)
    monkeypatch.setattr(
        "diploid_agent.acp_client.substrate_home._operator_home",
        lambda: operator_home.resolve(),
    )
    home = SubstrateHome(tmp_path / "seat", state_layout="shared-operator")
    with pytest.raises(ValueError, match=r"\.gemini directory must not be a symlink"):
        home.ensure()


def test_substrate_home_rejects_wrong_uid_on_posix(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    if not hasattr(os, "getuid"):
        pytest.skip("POSIX getuid unavailable")
    monkeypatch.setattr(
        "diploid_agent.acp_client.substrate_home._supports_sandbox_exec", lambda: True
    )
    monkeypatch.setattr(
        "diploid_agent.acp_client.substrate_home._sandbox_exec_exists", lambda: True
    )
    home = _isolated_home(tmp_path / "seat")
    home.ensure()

    real_lstat = os.lstat

    def fake_lstat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        st = real_lstat(path, *args, **kwargs)
        if not kwargs.get("dir_fd") and Path(path) == home.profile_path:
            values = list(st)
            values[4] = os.getuid() + 1
            return os.stat_result(values)
        return st

    monkeypatch.setattr("diploid_agent.acp_client.substrate_home.os.lstat", fake_lstat)
    with pytest.raises(ValueError, match="owned by current user"):
        home.wrap_launch_argv(["/bin/agy", "acp"])
