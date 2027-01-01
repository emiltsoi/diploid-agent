"""Offline strict-v1 child containment tests.

Dynamic tests use only synthetic local executables, temporary files, and
loopback fixture sockets. They do not use real MCP servers, live agy, or
operator credential/state paths.
"""

from __future__ import annotations

import ipaddress
import json
import os
import shutil
import socket
import stat
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

import diploid_agent.acp_client.agy_child_containment as child_containment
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


def _python_probe(
    tmp_path: Path,
    code: str,
    config: AgyMcpChildContainmentConfig | None = None,
    env: dict[str, str] | None = None,
):
    rendered_builder, rendered = _render(
        tmp_path,
        args=["-c", code],
        config=config or AgyMcpChildContainmentConfig(python_runtime=True),
        env=env,
    )
    proc = _run_rendered(rendered, sys.executable, ["-c", code])
    return rendered_builder, rendered, proc


def _non_loopback_local_ipv4() -> str | None:
    """Discover a bindable local non-loopback IPv4 address without emitting traffic."""
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect(("192.0.2.1", 80))  # documentation prefix; UDP connect only selects a route
        host = probe.getsockname()[0]
    except OSError:
        return None
    finally:
        probe.close()
    try:
        if ipaddress.ip_address(host).is_loopback:
            return None
    except ValueError:
        return None
    binder = socket.socket()
    try:
        binder.bind((host, 0))
    except OSError:
        return None
    finally:
        binder.close()
    return host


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
        listed = child.request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        assert any(tool["name"] == "probe.echo" for tool in listed["result"]["tools"])
        called = child.request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "probe.echo", "arguments": {"text": "contained"}},
            }
        )
        assert called["result"]["content"][0]["text"] == "contained"
    finally:
        child.stop()


def test_generated_tmp_writable_and_unapproved_write_fails(tmp_path: Path) -> None:
    code = (
        "import json, os\n"
        "out={}\n"
        "for key,path in [('tmp',os.environ['TMPDIR']+'/ok'),('home',os.environ['HOME']+'/ok'),('outside',os.environ['HOME']+'/../outside-ok')]:\n"
        " try:\n"
        "  open(path,'w').write('x'); out[key]=open(path).read()\n"
        " except Exception as e: out[key]=type(e).__name__\n"
        "print(json.dumps(out))"
    )
    _, _, proc = _python_probe(tmp_path, code)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == {"tmp": "x", "home": "x", "outside": "PermissionError"}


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


def test_network_none_denies_loopback_and_literal_localhost_endpoint_allows(tmp_path: Path) -> None:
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
            python_runtime=True, network="endpoints", endpoints=[f"localhost:{port}"]
        )
        _, _, allowed = _python_probe(tmp_path / "allowed", code, endpoint_config)
        assert allowed.stdout.strip() == "open"
    finally:
        stopping = True
        listener.close()
        thread.join(timeout=1)


def test_localhost_hostname_resolution_inside_strict_profile(tmp_path: Path) -> None:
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
        f"try:\n s=socket.create_connection(('localhost',{port}),timeout=2); print('open'); s.close()\n"
        "except Exception as e: print(type(e).__name__)"
    )
    try:
        endpoint_config = AgyMcpChildContainmentConfig(
            python_runtime=True, network="endpoints", endpoints=[f"localhost:{port}"]
        )
        _, _, resolved = _python_probe(tmp_path / "resolved", code, endpoint_config)
        assert resolved.stdout.strip() == "open"
    finally:
        stopping = True
        listener.close()
        thread.join(timeout=1)


def test_numeric_and_non_loopback_endpoints_fail_closed(tmp_path: Path) -> None:
    for endpoint in ("127.0.0.1:443", "192.0.2.1:443", "example.test:443"):
        with pytest.raises(ValueError, match="only literal localhost"):
            _render(
                tmp_path / endpoint.replace(":", "-").replace(".", "-"),
                config=AgyMcpChildContainmentConfig(
                    python_runtime=True, network="endpoints", endpoints=[endpoint]
                ),
            )


@pytest.mark.parametrize("key", ["HARNESS_URL", "HARNESS_API_KEY"])
def test_https_outbound_rejects_harness_env(tmp_path: Path, key: str) -> None:
    with pytest.raises(ValueError, match="require child network=harness or endpoints"):
        _render(
            tmp_path / key.lower(),
            env={key: "fixture"},
            config=AgyMcpChildContainmentConfig(
                python_runtime=True,
                network="https-outbound",
            ),
        )


def test_https_outbound_emits_remote_tcp_443(tmp_path: Path) -> None:
    _, rendered = _render(
        tmp_path / "https-outbound",
        config=AgyMcpChildContainmentConfig(
            python_runtime=True,
            network="https-outbound",
        ),
    )

    profile_text = Path(rendered.spec_entry["profile_path"]).read_text()
    assert '(remote tcp "*:443")' in profile_text


def test_peer_endpoints_accept_literal_ipv4_and_emit_remote_tcp(tmp_path: Path) -> None:
    _, rendered = _render(
        tmp_path / "peer-ok",
        config=AgyMcpChildContainmentConfig(
            python_runtime=True,
            network="endpoints",
            endpoints=["localhost:8646"],
            peer_endpoints=["192.0.2.10:4003"],
        ),
    )

    profile_text = Path(rendered.spec_entry["profile_path"]).read_text()
    assert '(remote tcp "localhost:8646")' in profile_text
    assert '(remote tcp "*:4003")' in profile_text


def test_peer_endpoints_reject_hostnames_and_non_endpoints_network(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="literal IPv4"):
        _render(
            tmp_path / "peer-hostname",
            config=AgyMcpChildContainmentConfig(
                python_runtime=True,
                network="endpoints",
                peer_endpoints=["peer.local:4003"],
            ),
        )
    with pytest.raises(ValueError, match="peer_endpoints require network=endpoints"):
        AgyMcpChildContainmentConfig(
            python_runtime=True,
            network="harness",
            peer_endpoints=["192.0.2.10:4003"],
        )


def test_harness_env_allowed_under_endpoints_when_endpoint_declared(
    tmp_path: Path,
) -> None:
    _, rendered = _render(
        tmp_path / "harness-ok",
        env={
            "HARNESS_URL": "http://localhost:4005",
            "HARNESS_API_KEY": "key",
        },
        config=AgyMcpChildContainmentConfig(
            python_runtime=True,
            network="endpoints",
            endpoints=["localhost:4005", "localhost:8646"],
        ),
    )
    assert rendered.env["HARNESS_API_KEY"] == "key"

    with pytest.raises(ValueError, match="not declared in child containment"):
        _render(
            tmp_path / "harness-undeclared",
            env={"HARNESS_URL": "http://localhost:9999"},
            config=AgyMcpChildContainmentConfig(
                python_runtime=True,
                network="endpoints",
                endpoints=["localhost:4005"],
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
    with pytest.raises(ValueError, match="host exactly 'localhost'"):
        _render(
            tmp_path / "numeric-harness",
            env={"HARNESS_URL": "http://127.0.0.1:1"},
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


def test_dangling_symlink_substitution_fails_closed(tmp_path: Path) -> None:
    seat = tmp_path / "seat"
    seat.mkdir()
    missing_target = tmp_path / "missing-target"
    base_link = tmp_path / "base-link"
    base_link.symlink_to(missing_target)
    with pytest.raises(ValueError, match="base must not be a symlink"):
        AgyMcpChildContainmentBuilder(base_link, seat)

    builder, rendered = _render(tmp_path / "valid")
    profile = Path(rendered.spec_entry["profile_path"])
    profile.unlink()
    profile.symlink_to(missing_target)
    with pytest.raises(ValueError, match="profile must not be a symlink"):
        builder.render(
            server_name="fixture",
            command=sys.executable,
            args=[],
            env={},
            config=AgyMcpChildContainmentConfig(python_runtime=True),
        )

    runtime = profile.parent
    profile.unlink()
    shutil.rmtree(runtime)
    runtime.symlink_to(missing_target)
    with pytest.raises(ValueError, match="refusing to clean substituted"):
        builder.cleanup_server("fixture")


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
        capability_classes=["local-read"],
        command_pin=sys.executable,
        args_pin=[str(fixture)],
        methods=["tools/list", "tools/call"],
        tools=["probe.echo"],
        child_containment={"python_runtime": True},
    )
    profile = AgySubstrateProfile(
        seat_root=tmp_path / "seat",
        state_layout="isolated-seat",
        mcp_policy=AgyMcpPolicyConfig(trust_class="t2-trusted-persistent", grants=[grant]),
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
    declared = tmp_path / "declared-write"
    declared.mkdir()
    (declared / "keep.txt").write_text("keep")
    builder, rendered = _render(
        tmp_path,
        config=AgyMcpChildContainmentConfig(python_runtime=True, write_roots=[declared]),
    )
    runtime = Path(rendered.spec_entry["profile_path"]).parent
    assert builder.cleanup_server("fixture") is True
    assert not runtime.exists()
    assert (declared / "keep.txt").read_text() == "keep"
    assert builder.cleanup_server("fixture") is False


def test_profile_digest_tampering_fails_launch(tmp_path: Path) -> None:
    _, rendered = _render(tmp_path)
    profile = Path(rendered.spec_entry["profile_path"])
    profile.write_text(profile.read_text() + "\n;; tampered\n")
    profile.chmod(0o600)
    with pytest.raises(RuntimeError, match="digest mismatch"):
        wrap_contained_argv(sys.executable, [], rendered.spec_entry)


def test_child_cannot_write_profile_bytes(tmp_path: Path) -> None:
    _, rendered = _render(tmp_path)
    profile = rendered.spec_entry["profile_path"]
    code = (
        "import json\n"
        f"path={profile!r}\n"
        "try:\n open(path,'a').write('tamper'); print('ok')\n"
        "except Exception as e: print(type(e).__name__)"
    )
    proc = _run_rendered(rendered, sys.executable, ["-c", code])
    assert proc.stdout.strip() == "PermissionError"
    assert Path(profile).read_text().endswith(")\n")


def test_var_alias_write_maps_to_canonical_private_var_path(tmp_path: Path) -> None:
    _, rendered = _render(tmp_path)
    tmpdir = rendered.env["TMPDIR"]
    if not tmpdir.startswith("/private/var/"):
        pytest.skip("host temporary directory is not under /private/var")
    alias = tmpdir.replace("/private/var/", "/var/", 1)
    code = (
        "import os\n"
        f"path={alias + '/alias-ok'!r}\n"
        "try:\n open(path,'w').write('x'); print('ok')\n"
        "except Exception as e: print(type(e).__name__)"
    )
    proc = _run_rendered(rendered, sys.executable, ["-c", code])
    assert proc.stdout.strip() == "ok"
    assert (Path(tmpdir) / "alias-ok").read_text() == "x"


def test_stdio_child_does_not_inherit_unrelated_open_file_descriptor(tmp_path: Path) -> None:
    _, rendered = _render(tmp_path)
    secret = tmp_path / "fd-secret"
    secret.write_text("secret")
    fd = os.open(secret, os.O_RDONLY)
    result_path = Path(rendered.env["TMPDIR"]) / "fd-result"
    code = (
        "import os\n"
        f"fd={fd}\n"
        f"out={str(result_path)!r}\n"
        "try:\n os.read(fd,1); result='inherited'\n"
        "except OSError: result='closed'\n"
        "open(out,'w').write(result)\n"
    )
    spec = {
        "command": sys.executable,
        "args": ["-c", code],
        "env": rendered.env,
        "containment": rendered.spec_entry,
    }
    child = StdioMcpChild("fd-fixture", spec, request_timeout=1.0)
    try:
        child.start()
        assert child._proc is not None
        child._proc.wait(timeout=3)
    finally:
        child.stop()
        os.close(fd)
    assert result_path.read_text() == "closed"


def test_signal_self_allowed_and_cross_process_signal_denied(tmp_path: Path) -> None:
    target = subprocess.Popen(["/bin/sleep", "30"])
    code = (
        "import json, os\n"
        "out={}\n"
        f"for key,pid in [('self',os.getpid()),('other',{target.pid})]:\n"
        " try:\n  os.kill(pid,0); out[key]='ok'\n"
        " except Exception as e: out[key]=type(e).__name__\n"
        "print(json.dumps(out))"
    )
    try:
        _, _, proc = _python_probe(tmp_path, code)
        assert proc.returncode == 0, proc.stderr
        assert json.loads(proc.stdout) == {"self": "ok", "other": "PermissionError"}
    finally:
        target.terminate()
        target.wait(timeout=2)


def test_shebang_launcher_is_rejected_before_render(tmp_path: Path) -> None:
    script = tmp_path / "script-server"
    script.write_text("#!/bin/sh\nexit 0\n")
    script.chmod(0o755)
    with pytest.raises(ValueError, match="script/shebang"):
        _render(tmp_path / "render", command=str(script), config=AgyMcpChildContainmentConfig())


def test_missing_sandbox_exec_and_non_darwin_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        child_containment, "SANDBOX_EXEC_PATH", str(tmp_path / "missing-sandbox-exec")
    )
    with pytest.raises(ValueError, match="requires /usr/bin/sandbox-exec"):
        _render(tmp_path / "missing")
    monkeypatch.setattr(child_containment, "SANDBOX_EXEC_PATH", "/usr/bin/sandbox-exec")
    monkeypatch.setattr(sys, "platform", "linux")
    with pytest.raises(ValueError, match="macOS-only"):
        _render(tmp_path / "platform")


def test_prune_inactive_servers_removes_only_inactive_runtime(tmp_path: Path) -> None:
    builder = _builder(tmp_path)
    config = AgyMcpChildContainmentConfig(python_runtime=True)
    one = builder.render(server_name="one", command=sys.executable, args=[], env={}, config=config)
    two = builder.render(server_name="two", command=sys.executable, args=[], env={}, config=config)
    builder.prune_inactive_servers({"one"})
    assert Path(one.spec_entry["profile_path"]).exists()
    assert not Path(two.spec_entry["profile_path"]).parent.exists()


def test_harness_loopback_positive_and_cross_port_negative(tmp_path: Path) -> None:
    listeners: list[socket.socket] = []
    threads: list[threading.Thread] = []
    stopping = False

    def listen() -> int:
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listeners.append(listener)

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
        threads.append(thread)
        return int(listener.getsockname()[1])

    allowed_port = listen()
    other_port = listen()
    harness_url = f"http://localhost:{allowed_port}"
    code = (
        "import json, socket\n"
        "out={}\n"
        f"for key,port in [('allowed',{allowed_port}),('other',{other_port})]:\n"
        " try:\n  s=socket.create_connection(('127.0.0.1',port),timeout=1); out[key]='open'; s.close()\n"
        " except Exception as e: out[key]=type(e).__name__\n"
        "print(json.dumps(out))"
    )
    config = AgyMcpChildContainmentConfig(python_runtime=True, network="harness")
    try:
        _, _, proc = _python_probe(tmp_path, code, config=config, env={"HARNESS_URL": harness_url})
        assert proc.returncode == 0, proc.stderr
        assert json.loads(proc.stdout) == {"allowed": "open", "other": "PermissionError"}
    finally:
        stopping = True
        for listener in listeners:
            listener.close()
        for thread in threads:
            thread.join(timeout=1)


def test_containment_policy_tightening_restart_and_invalid_replacement_stops_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from diploid_agent.acp_client.sandbox import AcpSandbox
    from diploid_agent.acp_client.substrate import AgySubstrateProfile
    from diploid_agent.config import AgyMcpPolicyConfig, AgyMcpServerGrantConfig

    monkeypatch.setenv("DIPLOID_AGY_MCP_CHILD_ROOT", str(tmp_path / "child-state"))
    fixture = (Path(__file__).parents[1] / "probes" / "synthetic_mcp_server.py").resolve()
    write_root = tmp_path / "declared-write"
    write_root.mkdir()

    def policy(*, roots: list[Path] | None = None) -> AgyMcpPolicyConfig:
        containment: dict[str, Any] = {"python_runtime": True}
        if roots is not None:
            containment["write_roots"] = roots
        return AgyMcpPolicyConfig(
            trust_class="t2-trusted-persistent",
            grants=[
                AgyMcpServerGrantConfig(
                    name="fixture",
                    purpose="offline containment restart fixture",
                    capability_classes=["local-read", "local-write"],
                    command_pin=sys.executable,
                    args_pin=[str(fixture)],
                    methods=["tools/list", "tools/call"],
                    tools=["probe.echo"],
                    child_containment=containment,
                )
            ],
        )

    profile = AgySubstrateProfile(
        seat_root=tmp_path / "seat",
        state_layout="isolated-seat",
        mcp_policy=policy(),
    )
    sandbox = AcpSandbox()
    try:
        normalized = profile.mcp_delivery.normalize(
            sandbox,
            [{"name": "fixture", "command": sys.executable, "args": [str(fixture)], "env": []}],
        )
        profile.mcp_delivery.prepare_transport(sandbox, normalized)
        first = profile.mcp_delivery._bridge_manager._children["fixture"]
        assert first._proc is not None
        first_pid = first._proc.pid

        profile.mcp_delivery.update_policy(policy(roots=[write_root]))
        second = profile.mcp_delivery._bridge_manager._children["fixture"]
        assert second._proc is not None
        assert second._proc.pid != first_pid

        profile.mcp_delivery.update_policy(policy(roots=[tmp_path / "missing-write-root"]))
        assert "fixture" not in profile.mcp_delivery._bridge_manager._children
    finally:
        profile.mcp_delivery.close()


def test_declared_root_var_alias_is_canonicalized_in_profile(tmp_path: Path) -> None:
    if not Path("/var/tmp").exists():
        pytest.skip("/var/tmp is unavailable")
    _, rendered = _render(
        tmp_path,
        config=AgyMcpChildContainmentConfig(python_runtime=True, read_roots=[Path("/var/tmp")]),
    )
    profile = Path(rendered.spec_entry["profile_path"]).read_text()
    assert '(subpath "/private/var/tmp")' in profile
    assert '(subpath "/var/tmp")' not in profile


def test_grandchild_inherits_filesystem_restrictions(tmp_path: Path) -> None:
    outside = tmp_path / "grandchild-outside-write"
    nested_code = (
        "try:\n"
        f" open({str(outside)!r},'w').write('x'); print('ok')\n"
        "except Exception as e: print(type(e).__name__)"
    )
    code = (
        "import subprocess, sys\n"
        f"nested={nested_code!r}\n"
        "p=subprocess.run([sys.executable,'-c',nested],capture_output=True,text=True)\n"
        "print(p.stdout.strip())"
    )
    config = AgyMcpChildContainmentConfig(
        python_runtime=True, additional_executables=[Path(sys.executable)]
    )
    _, _, proc = _python_probe(tmp_path, code, config)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "PermissionError"
    assert not outside.exists()


def test_operator_home_approved_subpath_is_denied_when_not_declared(tmp_path: Path) -> None:
    fake_home = tmp_path / "fake-operator-home"
    approved = fake_home / "approved"
    approved.mkdir(parents=True)
    (approved / "data.txt").write_text("data")
    builder = _builder(tmp_path)
    builder.operator_home = fake_home.resolve()
    code = (
        "import json\n"
        f"path={str(approved / 'data.txt')!r}\n"
        "try: print(open(path).read())\n"
        "except Exception as e: print(type(e).__name__)"
    )
    rendered = builder.render(
        server_name="fixture",
        command=sys.executable,
        args=["-c", code],
        env={},
        config=AgyMcpChildContainmentConfig(python_runtime=True),
    )
    proc = _run_rendered(rendered, sys.executable, ["-c", code])
    assert proc.stdout.strip() == "PermissionError"


def test_network_none_denies_non_loopback_local_interface_fixture(tmp_path: Path) -> None:
    host = _non_loopback_local_ipv4()
    if host is None:
        pytest.skip("no non-loopback local interface fixture address is available")

    listener = socket.socket()
    listener.bind((host, 0))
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
        f"try:\n s=socket.create_connection(({host!r},{port}),timeout=1); print('open'); s.close()\n"
        "except Exception as e: print(type(e).__name__)"
    )
    try:
        _, _, proc = _python_probe(tmp_path, code)
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.strip() == "PermissionError"
    finally:
        stopping = True
        listener.close()
        thread.join(timeout=1)


def test_localhost_endpoint_blocks_non_loopback_local_interface(tmp_path: Path) -> None:
    host = _non_loopback_local_ipv4()
    if host is None:
        pytest.skip("no non-loopback local interface fixture address is available")
    listener = socket.socket()
    listener.bind((host, 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    code = (
        "import socket\n"
        f"try:\n s=socket.create_connection(({host!r},{port}),timeout=1); print('open'); s.close()\n"
        "except Exception as e: print(type(e).__name__)"
    )
    config = AgyMcpChildContainmentConfig(
        python_runtime=True, network="endpoints", endpoints=["localhost:1"]
    )
    try:
        _, _, proc = _python_probe(tmp_path, code, config)
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.strip() == "PermissionError"
    finally:
        listener.close()


def test_literal_localhost_endpoint_is_explicitly_dual_stack_loopback(tmp_path: Path) -> None:
    v4 = socket.socket()
    v4.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    v4.bind(("127.0.0.1", 0))
    v4.listen(1)
    port = int(v4.getsockname()[1])
    v6 = socket.socket(socket.AF_INET6)
    try:
        v6.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            v6.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        except OSError:
            pass
        v6.bind(("::1", port))
        v6.listen(1)
    except OSError:
        v6.close()
        v4.close()
        pytest.skip("loopback IPv6 same-port fixture is unavailable")

    stopping = False

    def accept(listener: socket.socket) -> None:
        while not stopping:
            try:
                listener.settimeout(0.2)
                conn, _ = listener.accept()
                conn.close()
            except OSError:
                pass

    threads = [
        threading.Thread(target=accept, args=(listener,), daemon=True) for listener in (v4, v6)
    ]
    for thread in threads:
        thread.start()
    code = (
        "import json, socket\n"
        "out={}\n"
        f"for key,fam,addr in [('v4',socket.AF_INET,('127.0.0.1',{port})),('v6',socket.AF_INET6,('::1',{port},0,0))]:\n"
        " try:\n"
        "  s=socket.socket(fam); s.settimeout(1); s.connect(addr); out[key]='open'; s.close()\n"
        " except Exception as e: out[key]=type(e).__name__\n"
        "print(json.dumps(out))"
    )
    config = AgyMcpChildContainmentConfig(
        python_runtime=True, network="endpoints", endpoints=[f"localhost:{port}"]
    )
    try:
        _, _, proc = _python_probe(tmp_path, code, config)
        assert proc.returncode == 0, proc.stderr
        assert json.loads(proc.stdout) == {"v4": "open", "v6": "open"}
    finally:
        stopping = True
        v4.close()
        v6.close()
        for thread in threads:
            thread.join(timeout=1)


def test_server_write_and_network_grants_do_not_leak_across_servers(tmp_path: Path) -> None:
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = int(listener.getsockname()[1])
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
    write_root = tmp_path / "server-one-write-root"
    write_root.mkdir()
    target = write_root / "written.txt"
    code = (
        "import json, socket\n"
        "out={}\n"
        f"try:\n open({str(target)!r},'w').write('x'); out['write']='ok'\n"
        "except Exception as e: out['write']=type(e).__name__\n"
        f"try:\n s=socket.create_connection(('127.0.0.1',{port}),timeout=1); out['network']='open'; s.close()\n"
        "except Exception as e: out['network']=type(e).__name__\n"
        "print(json.dumps(out))"
    )
    builder = _builder(tmp_path)
    granted_config = AgyMcpChildContainmentConfig(
        python_runtime=True,
        write_roots=[write_root],
        network="endpoints",
        endpoints=[f"localhost:{port}"],
    )
    ungranted_config = AgyMcpChildContainmentConfig(python_runtime=True)
    granted = builder.render(
        server_name="granted",
        command=sys.executable,
        args=["-c", code],
        env={},
        config=granted_config,
    )
    ungranted = builder.render(
        server_name="ungranted",
        command=sys.executable,
        args=["-c", code],
        env={},
        config=ungranted_config,
    )
    try:
        granted_proc = _run_rendered(granted, sys.executable, ["-c", code])
        assert json.loads(granted_proc.stdout) == {"write": "ok", "network": "open"}
        target.unlink()
        ungranted_proc = _run_rendered(ungranted, sys.executable, ["-c", code])
        assert json.loads(ungranted_proc.stdout) == {
            "write": "PermissionError",
            "network": "PermissionError",
        }
        assert not target.exists()
    finally:
        stopping = True
        listener.close()
        thread.join(timeout=1)


def test_read_roots_do_not_grant_file_map_executable(tmp_path: Path) -> None:
    data_root = tmp_path / "data-only"
    data_root.mkdir()
    _, rendered = _render(
        tmp_path,
        config=AgyMcpChildContainmentConfig(python_runtime=True, read_roots=[data_root]),
    )
    profile = Path(rendered.spec_entry["profile_path"]).read_text()
    data_line = f'  (subpath "{data_root.resolve()}")'
    lines = profile.splitlines()
    idx = lines.index(data_line)
    # Walk back to the enclosing (allow ...) rule header.
    header = next(line for line in reversed(lines[:idx]) if line.startswith("(allow "))
    assert "file-map-executable" not in header
    assert "file-read*" in header


def test_runtime_root_ancestors_inside_operator_home_get_metadata_only(tmp_path: Path) -> None:
    builder = _builder(tmp_path)
    runtime_parent = Path(sys.prefix).resolve().parent
    builder.operator_home = runtime_parent
    rendered = builder.render(
        server_name="fixture",
        command=sys.executable,
        args=[],
        env={},
        config=AgyMcpChildContainmentConfig(python_runtime=True),
    )
    profile = Path(rendered.spec_entry["profile_path"]).read_text()
    assert "(allow file-read-metadata" in profile
    assert f'  (literal "{runtime_parent}")' in profile


def test_symlink_file_arg_is_rejected_before_render(tmp_path: Path) -> None:
    target = tmp_path / "target.py"
    target.write_text("print('hi')\n")
    link = tmp_path / "link.py"
    link.symlink_to(target)
    with pytest.raises(ValueError, match="must not be a symlink"):
        _render(tmp_path, args=[str(link)])


def test_ensure_dir_and_wrap_reject_wrong_uid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, rendered = _render(tmp_path)
    profile = Path(rendered.spec_entry["profile_path"])
    real_lstat = os.lstat

    def fake_lstat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        st = real_lstat(path, *args, **kwargs)
        if not kwargs.get("dir_fd") and Path(path) == profile:
            values = list(st)
            values[4] = os.getuid() + 1
            return os.stat_result(values)
        return st

    monkeypatch.setattr(child_containment.os, "lstat", fake_lstat)
    with pytest.raises(RuntimeError, match="owned by current user"):
        wrap_contained_argv(sys.executable, [], rendered.spec_entry)

    target_dir = tmp_path / "owned-check"
    target_dir.mkdir(mode=0o700)

    def fake_dir_lstat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        st = real_lstat(path, *args, **kwargs)
        if not kwargs.get("dir_fd") and Path(path) == target_dir:
            values = list(st)
            values[4] = os.getuid() + 1
            return os.stat_result(values)
        return st

    monkeypatch.setattr(child_containment.os, "lstat", fake_dir_lstat)
    with pytest.raises(ValueError, match="owned by current user"):
        AgyMcpChildContainmentBuilder._ensure_dir(target_dir)
