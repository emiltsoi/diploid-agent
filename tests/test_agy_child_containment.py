"""Offline strict-v1 child containment tests.

Dynamic tests use only synthetic local executables, temporary files, and
loopback fixture sockets. They do not use real MCP servers, live agy, or
operator credential/state paths.
"""

from __future__ import annotations

import json
import os
import socket
import stat
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from diploid_agent.acp_client.agy_child_containment import (
    AgyMcpChildContainmentBuilder,
    wrap_contained_argv,
)
from diploid_agent.acp_client.mcp_bridge import StdioMcpChild
from diploid_agent.config import AgyMcpChildContainmentConfig

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="Seatbelt is macOS-only")


def _builder(tmp_path: Path) -> AgyMcpChildContainmentBuilder:
    seat = tmp_path / "seat"
    seat.mkdir(parents=True, exist_ok=True)
    return AgyMcpChildContainmentBuilder(tmp_path / "containment", seat)


def _render(
    tmp_path: Path,
    *,
    args: list[str] | None = None,
    env: dict[str, str] | None = None,
    config: AgyMcpChildContainmentConfig | None = None,
    command: str = sys.executable,
):
    builder = _builder(tmp_path)
    rendered = builder.render(
        server_name="fixture",
        command=command,
        args=list(args or []),
        env=dict(env or {}),
        config=config or AgyMcpChildContainmentConfig(python_runtime=True),
    )
    return builder, rendered


def _run_rendered(
    rendered: Any, command: str, args: list[str], **kwargs: Any
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env.update(rendered.env)
    return subprocess.run(
        wrap_contained_argv(command, args, rendered.spec_entry),
        env=env,
        cwd=rendered.spec_entry["home"],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
        **kwargs,
    )


def _python_probe(tmp_path: Path, code: str, config: AgyMcpChildContainmentConfig | None = None):
    rendered_builder, rendered = _render(
        tmp_path,
        args=["-c", code],
        config=config or AgyMcpChildContainmentConfig(python_runtime=True),
    )
    proc = _run_rendered(rendered, sys.executable, ["-c", code])
    return rendered_builder, rendered, proc


def test_render_creates_harness_owned_layout_and_digest(tmp_path: Path) -> None:
    _, rendered = _render(tmp_path)
    entry = rendered.spec_entry
    profile = Path(entry["profile_path"])
    assert entry["backend"] == "seatbelt"
    assert entry["profile"] == "strict-v1"
    assert len(entry["profile_sha256"]) == 64
    assert stat.S_IMODE(profile.stat().st_mode) == 0o600
    assert stat.S_IMODE(Path(entry["home"]).stat().st_mode) == 0o700
    assert stat.S_IMODE(Path(entry["tmp"]).stat().st_mode) == 0o700
    assert "deny default" in profile.read_text()
    assert str(tmp_path / "seat") not in profile.read_text()


def test_direct_executable_runs_inside_strict_profile(tmp_path: Path) -> None:
    builder = _builder(tmp_path)
    rendered = builder.render(
        server_name="true-fixture",
        command="/usr/bin/true",
        args=[],
        env={},
        config=AgyMcpChildContainmentConfig(),
    )
    proc = _run_rendered(rendered, "/usr/bin/true", [])
    assert proc.returncode == 0, proc.stderr


def test_python_mcp_fixture_initializes_inside_strict_profile(tmp_path: Path) -> None:
    fixture = Path(__file__).parents[1] / "probes" / "synthetic_mcp_server.py"
    _, rendered = _render(tmp_path, args=[str(fixture.resolve())])
    spec = {
        "command": sys.executable,
        "args": [str(fixture.resolve())],
        "env": rendered.env,
        "containment": rendered.spec_entry,
    }
    child = StdioMcpChild("fixture", spec, request_timeout=3.0)
    try:
        child.start()
        response = child.request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert response["result"]["serverInfo"]["name"] == "synthetic-probe-mcp"
    finally:
        child.stop()


def test_generated_tmp_writable_and_unapproved_write_fails(tmp_path: Path) -> None:
    code = (
        "import json, os\n"
        "out={}\n"
        "for key,path in [('tmp',os.environ['TMPDIR']+'/ok'),('outside',os.environ['HOME']+'/../outside-ok')]:\n"
        " try:\n"
        "  open(path,'w').write('x'); out[key]='ok'\n"
        " except Exception as e: out[key]=type(e).__name__\n"
        "print(json.dumps(out))"
    )
    _, _, proc = _python_probe(tmp_path, code)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == {"tmp": "ok", "outside": "PermissionError"}


def test_operator_home_overlap_precedence_private_denied_declared_read_allowed(
    tmp_path: Path,
) -> None:
    fake_home = tmp_path / "fake-operator-home"
    private = fake_home / "private"
    approved = fake_home / "approved"
    private.mkdir(parents=True)
    approved.mkdir()
    (private / "secret.txt").write_text("secret")
    (approved / "data.txt").write_text("data")
    builder = _builder(tmp_path)
    builder.operator_home = fake_home.resolve()
    config = AgyMcpChildContainmentConfig(python_runtime=True, read_roots=[approved])
    code = (
        "import json\n"
        f"paths={{'private':{str(private / 'secret.txt')!r},'approved':{str(approved / 'data.txt')!r}}}\n"
        "out={}\n"
        "for key,path in paths.items():\n"
        " try: out[key]=open(path).read()\n"
        " except Exception as e: out[key]=type(e).__name__\n"
        "print(json.dumps(out))"
    )
    rendered = builder.render(
        server_name="fixture", command=sys.executable, args=["-c", code], env={}, config=config
    )
    proc = _run_rendered(rendered, sys.executable, ["-c", code])
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == {"private": "PermissionError", "approved": "data"}


def test_network_none_denies_loopback_and_exact_loopback_endpoint_allows(tmp_path: Path) -> None:
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    stopping = False

    def accept() -> None:
        while not stopping:
            try:
                listener.settimeout(0.2)
                conn, _ = listener.accept()
                conn.close()
            except OSError:
                pass

    thread = threading.Thread(target=accept, daemon=True)
    thread.start()
    code = (
        "import socket\n"
        f"try:\n s=socket.create_connection(('127.0.0.1',{port}),timeout=1); print('open'); s.close()\n"
        "except Exception as e: print(type(e).__name__)"
    )
    try:
        _, _, denied = _python_probe(tmp_path / "none", code)
        assert denied.stdout.strip() == "PermissionError"

        endpoint_config = AgyMcpChildContainmentConfig(
            python_runtime=True, network="endpoints", endpoints=[f"127.0.0.1:{port}"]
        )
        _, _, allowed = _python_probe(tmp_path / "allowed", code, endpoint_config)
        assert allowed.stdout.strip() == "open"
    finally:
        stopping = True
        listener.close()
        thread.join(timeout=1)


def test_non_loopback_numeric_endpoint_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="non-loopback numeric endpoints"):
        _render(
            tmp_path,
            config=AgyMcpChildContainmentConfig(
                python_runtime=True, network="endpoints", endpoints=["192.0.2.1:443"]
            ),
        )


def test_harness_env_network_coherence_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="require child network=harness"):
        _render(tmp_path, env={"HARNESS_URL": "http://127.0.0.1:1"})
    with pytest.raises(ValueError, match="requires sanitized HARNESS_URL"):
        _render(
            tmp_path,
            config=AgyMcpChildContainmentConfig(python_runtime=True, network="harness"),
        )


def test_env_may_not_smuggle_home_or_tmpdir(tmp_path: Path) -> None:
    for key in ("HOME", "TMPDIR", "TMP", "TEMP"):
        with pytest.raises(ValueError, match="may not override"):
            _render(tmp_path / key, env={key: "/tmp"})


def test_profile_mode_or_symlink_tampering_fails_launch(tmp_path: Path) -> None:
    _, rendered = _render(tmp_path)
    profile = Path(rendered.spec_entry["profile_path"])
    profile.chmod(0o644)
    with pytest.raises(RuntimeError, match="mode 0600"):
        wrap_contained_argv(sys.executable, [], rendered.spec_entry)
    profile.chmod(0o600)
    replacement = tmp_path / "replacement.sb"
    replacement.write_text(profile.read_text())
    profile.unlink()
    profile.symlink_to(replacement)
    with pytest.raises(RuntimeError, match="missing or invalid"):
        wrap_contained_argv(sys.executable, [], rendered.spec_entry)


def test_containment_paths_reject_broad_or_missing_roots(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="existing directory"):
        _render(
            tmp_path,
            config=AgyMcpChildContainmentConfig(
                python_runtime=True, read_roots=[tmp_path / "missing"]
            ),
        )
    with pytest.raises(ValueError, match="too broad|operator home"):
        _render(
            tmp_path,
            config=AgyMcpChildContainmentConfig(python_runtime=True, read_roots=[Path("/Users")]),
        )


def test_undeclared_grandchild_exec_denied_and_declared_exact_exec_allowed(tmp_path: Path) -> None:
    code = (
        "import subprocess\n"
        "try:\n"
        " p=subprocess.run(['/usr/bin/true']); print('rc', p.returncode)\n"
        "except Exception as e: print(type(e).__name__)"
    )
    _, _, denied = _python_probe(tmp_path / "denied", code)
    assert denied.stdout.strip() == "PermissionError"

    config = AgyMcpChildContainmentConfig(
        python_runtime=True, additional_executables=[Path("/usr/bin/true")]
    )
    _, _, allowed = _python_probe(tmp_path / "allowed", code, config)
    assert allowed.stdout.strip() == "rc 0"


def test_multiple_servers_get_isolated_profiles_and_state(tmp_path: Path) -> None:
    builder = _builder(tmp_path)
    config = AgyMcpChildContainmentConfig(python_runtime=True)
    one = builder.render(server_name="one", command=sys.executable, args=[], env={}, config=config)
    two = builder.render(server_name="two", command=sys.executable, args=[], env={}, config=config)
    assert one.spec_entry["profile_path"] != two.spec_entry["profile_path"]
    assert one.spec_entry["home"] != two.spec_entry["home"]
    assert one.spec_entry["profile_sha256"] != two.spec_entry["profile_sha256"]
    one_profile = Path(one.spec_entry["profile_path"]).read_text()
    assert two.spec_entry["home"] not in one_profile
    assert two.spec_entry["tmp"] not in one_profile


def test_end_to_end_bridged_contained_python_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from diploid_agent.acp_client.sandbox import AcpSandbox
    from diploid_agent.acp_client.substrate import AgySubstrateProfile
    from diploid_agent.config import AgyMcpPolicyConfig, AgyMcpServerGrantConfig

    monkeypatch.setenv("DIPLOID_AGY_MCP_CHILD_ROOT", str(tmp_path / "child-state"))
    fixture = (Path(__file__).parents[1] / "probes" / "synthetic_mcp_server.py").resolve()
    grant = AgyMcpServerGrantConfig(
        name="fixture",
        purpose="offline strict containment integration fixture",
        methods=["tools/list", "tools/call"],
        tools=["probe.echo"],
        child_containment={"python_runtime": True},
    )
    profile = AgySubstrateProfile(
        seat_root=tmp_path / "seat",
        state_layout="isolated-seat",
        mcp_policy=AgyMcpPolicyConfig(grants=[grant]),
    )
    sandbox = AcpSandbox()
    try:
        normalized = profile.mcp_delivery.normalize(
            sandbox,
            [{"name": "fixture", "command": sys.executable, "args": [str(fixture)], "env": []}],
        )
        spec = normalized[0]["_diploid_bridge"]
        assert spec["containment"]["backend"] == "seatbelt"
        assert spec["env"]["HOME"] == spec["containment"]["home"]
        profile.mcp_delivery.prepare_transport(sandbox, normalized)
        assert spec["containment"]["profile_path"]
        child = profile.mcp_delivery._bridge_manager._children["fixture"]
        response = child.request(
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}, timeout=3
        )
        assert response["result"]["serverInfo"]["name"] == "synthetic-probe-mcp"
    finally:
        profile.mcp_delivery.close()


def test_cleanup_removes_only_harness_generated_runtime(tmp_path: Path) -> None:
    builder, rendered = _render(tmp_path)
    runtime = Path(rendered.spec_entry["profile_path"]).parent
    declared = tmp_path / "declared-write"
    declared.mkdir()
    (declared / "keep.txt").write_text("keep")
    assert builder.cleanup_server("fixture") is True
    assert not runtime.exists()
    assert (declared / "keep.txt").read_text() == "keep"
    assert builder.cleanup_server("fixture") is False
