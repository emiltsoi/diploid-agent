"""Tests for the stable ACP control socket (Issue C: socket resurrection).

The control socket lives at a deterministic per-service path so a child's
baked ``DIPLOID_CONTROL_SOCKET`` survives transport generations and process
restarts. ``ensure_listening()`` re-binds after any ``close()``, and a
connect-probe keeps a new binder from stealing a *live* socket.

``DIPLOID_CONTROL_DIR`` scopes the whole namespace; conftest sets it to a
per-test tmpdir so parallel workers never share socket paths.
"""

import hashlib
import json
import os
import shutil
import socket
import stat
import threading
import time
import uuid
from pathlib import Path

import pytest

import diploid_agent.acp_client.control as control_mod
from diploid_agent._compat import short_temp_dir

pytestmark = pytest.mark.skipif(
    not hasattr(socket, "AF_UNIX"),
    reason="control channel needs AF_UNIX; absent on this platform",
)
from diploid_agent.acp_client.control import (
    ControlListener,
    ControlSocketInUseError,
)


def _name() -> str:
    return f"test-ctl-{uuid.uuid4().hex[:8]}.service"


def _listener(name: str, calls: list) -> ControlListener:
    return ControlListener(
        service_name=name,
        on_service_restart=lambda service, reason, **_kwargs: calls.append((service, reason)),
        control_timeout=30.0,
        watchdog_timeout=30.0,
    )


def _send_restart(
    path: Path,
    service: str,
    reason: str = "test",
    token: str | None = None,
    extra: dict | None = None,
) -> dict:
    payload = {"action": "restart_service", "service": service, "reason": reason}
    if token is not None:
        payload["token"] = token
    if extra:
        payload.update(extra)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(5.0)
        s.connect(str(path))
        s.sendall(json.dumps(payload).encode("utf-8"))
        return json.loads(s.recv(1024).decode("utf-8"))


def test_stable_path_and_dir_permissions() -> None:
    """The socket lives at $DIPLOID_CONTROL_DIR/diploid-ctl-<service>/control.sock with 0700."""
    name = _name()
    listener = _listener(name, [])
    try:
        path = listener.socket_path
        assert path.name == "control.sock"
        assert path.parent.name == f"diploid-ctl-{name}"
        mode = stat.S_IMODE(path.parent.stat().st_mode)
        assert mode == 0o700
        assert listener.env()["DIPLOID_CONTROL_SOCKET"] == str(path)
        assert path.exists()
    finally:
        listener.close()


def test_control_dir_defaults_to_tempdir(monkeypatch) -> None:
    """Without DIPLOID_CONTROL_DIR the socket base stays the system temp dir."""
    monkeypatch.delenv("DIPLOID_CONTROL_DIR", raising=False)
    name = _name()
    listener = _listener(name, [])
    try:
        intended = Path(control_mod.tempfile.gettempdir()) / f"diploid-ctl-{name}" / "control.sock"
        if len(os.fsencode(intended)) > 100:
            # Deep tempdir (macOS /var/folders/...) — the hashed /tmp fallback.
            assert listener.socket_path.parent.parent == short_temp_dir()
        else:
            assert listener.socket_path.parent.parent == Path(control_mod.tempfile.gettempdir())
            assert listener.socket_path.parent.name == f"diploid-ctl-{name}"
    finally:
        listener.close()


def test_control_dir_env_scopes_socket_base(monkeypatch) -> None:
    """DIPLOID_CONTROL_DIR relocates the per-service socket namespace."""
    # AF_UNIX sun_path is ~107 chars — the base must stay shallow. Pin under
    # /tmp: macOS mkdtemp honours the deep per-user TMPDIR.
    base = Path(control_mod.tempfile.mkdtemp(prefix="dpctl-a-", dir=short_temp_dir()))
    monkeypatch.setenv("DIPLOID_CONTROL_DIR", str(base))
    name = _name()
    listener = _listener(name, [])
    try:
        assert listener.socket_path == base / f"diploid-ctl-{name}" / "control.sock"
        assert listener.socket_path.exists()
        assert listener.env()["DIPLOID_CONTROL_SOCKET"] == str(listener.socket_path)
    finally:
        listener.close()
        shutil.rmtree(base, ignore_errors=True)


def test_control_dir_isolates_same_service_name(monkeypatch) -> None:
    """Same service name under two control dirs binds two separate sockets."""
    name = _name()
    paths: list[Path] = []
    for worker in ("w1", "w2"):
        base = Path(control_mod.tempfile.mkdtemp(prefix=f"dpctl-{worker}-", dir=short_temp_dir()))
        monkeypatch.setenv("DIPLOID_CONTROL_DIR", str(base))
        listener = _listener(name, [])
        try:
            paths.append(listener.socket_path)
        finally:
            listener.close()
    assert paths[0] != paths[1]
    for path in paths:
        shutil.rmtree(path.parent.parent, ignore_errors=True)


def test_deep_control_dir_falls_back_to_hashed_tmp_path(monkeypatch) -> None:
    """A base deep enough to overflow sun_path lands at /tmp/diploid-ctl-<sha>."""
    # A nested base under the (possibly deep) system tempdir guarantees the
    # intended path exceeds 100 bytes on every platform.
    base = (
        Path(
            control_mod.tempfile.mkdtemp(
                prefix="dpctl-deep-", dir=control_mod.tempfile.gettempdir()
            )
        )
        / "nested"
        / "deeper"
        / "still-going"
    )
    base.mkdir(parents=True)
    monkeypatch.setenv("DIPLOID_CONTROL_DIR", str(base))
    name = _name()
    intended = base / f"diploid-ctl-{name}" / "control.sock"
    assert len(os.fsencode(intended)) > 100

    listener = _listener(name, [])
    try:
        digest = hashlib.sha256(os.fsencode(intended)).hexdigest()[:16]
        assert listener.socket_path == short_temp_dir() / f"diploid-ctl-{digest}" / "control.sock"
        assert listener.socket_path.exists()
        assert listener.env()["DIPLOID_CONTROL_SOCKET"] == str(listener.socket_path)
        # Deterministic: close + re-listen rendezvous on the same fallback path.
        path = listener.socket_path
        listener.close()
        assert not path.exists()
        second = _listener(name, [])
        try:
            assert second.socket_path == path
            ack = _send_restart(path, name, token=second._token)
            assert ack["status"] == "ok"
        finally:
            second.close()
    finally:
        listener.close()
        shutil.rmtree(base.parent.parent, ignore_errors=True)


def test_close_then_ensure_listening_rebinds_same_path() -> None:
    """bind -> close -> ensure_listening() re-binds at the same stable path."""
    name = _name()
    calls: list = []
    listener = _listener(name, calls)
    try:
        path = listener.socket_path
        listener.close()
        assert not path.exists()

        listener.ensure_listening()
        assert listener.socket_path == path
        assert path.exists()

        # A restart request still reaches the handler after the re-bind.
        ack = _send_restart(path, name, reason="rebind", token=listener._token)
        assert ack["status"] == "ok"
        assert ack["pid"] == os.getpid()
        deadline = time.time() + 2.0
        while not calls and time.time() < deadline:
            time.sleep(0.02)
        assert calls == [(name, "rebind")]
    finally:
        listener.close()


def test_env_path_is_stable_across_generations() -> None:
    """env() reports the same path no matter how often the listener rebinds."""
    name = _name()
    listener = _listener(name, [])
    try:
        first = listener.env()["DIPLOID_CONTROL_SOCKET"]
        listener.close()
        listener.ensure_listening()
        second = listener.env()["DIPLOID_CONTROL_SOCKET"]
        assert first == second
    finally:
        listener.close()


def test_stale_socket_file_is_rebound() -> None:
    """A dead socket file at the stable path is unlinked and rebound."""
    name = _name()
    first = _listener(name, [])
    path = first.socket_path
    first.close()

    # Simulate a crashed owner: a leftover file nobody listens on.
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()

    calls: list = []
    second = _listener(name, calls)
    try:
        assert second.socket_path == path
        ack = _send_restart(path, name, token=second._token)
        assert ack["status"] == "ok"
    finally:
        second.close()


def test_foreign_live_socket_is_not_stolen(monkeypatch) -> None:
    """A connect-probe to a live foreign listener aborts instead of stealing."""
    monkeypatch.setattr(control_mod, "_PROBE_TIMEOUT_SECONDS", 0.1)
    monkeypatch.setattr(control_mod, "_PROBE_LIVE_RETRY_SECONDS", 0.3)
    monkeypatch.setattr(control_mod, "_PROBE_LIVE_RETRY_INTERVAL", 0.05)

    name = _name()
    base = Path(os.environ.get("DIPLOID_CONTROL_DIR") or control_mod.tempfile.gettempdir())
    path = base / f"diploid-ctl-{name}" / "control.sock"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)

    # A "foreign" owner: a live listener that accepts but never answers the
    # ping, and keeps draining its backlog so probes can always connect.
    foreign = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    foreign.bind(str(path))
    foreign.listen(4)
    foreign.settimeout(0.1)
    draining = threading.Event()

    def _drain() -> None:
        while not draining.is_set():
            try:
                conn, _ = foreign.accept()
            except (TimeoutError, OSError):
                continue
            conn.close()

    drain_thread = threading.Thread(target=_drain, daemon=True)
    drain_thread.start()
    try:
        listener = _listener(name, [])
        try:
            # __init__ soft-fails; the explicit ensure_listening() must abort.
            with pytest.raises(ControlSocketInUseError):
                listener.ensure_listening()
            # The foreign socket still owns the path — we never bound or unlinked.
            assert listener._bound_stat is None
            assert listener._control_listener_thread is None
            assert path.exists()
        finally:
            listener.close()
    finally:
        draining.set()
        drain_thread.join(timeout=1.0)
        foreign.close()
        path.unlink(missing_ok=True)


def test_in_process_listener_shares_live_socket() -> None:
    """A second in-process listener for the same service shares the live socket.

    This is the per-task ACP engine case: the child's env points at the stable
    path, which is served by the primary listener carrying the same callback.
    """
    name = _name()
    calls_a: list = []
    calls_b: list = []
    first = _listener(name, calls_a)
    second = _listener(name, calls_b)
    try:
        assert second.socket_path == first.socket_path
        assert second.env()["DIPLOID_CONTROL_SOCKET"] == str(first.socket_path)
        assert second._control_listener_thread is None

        # The sharer adopted the owner's token, so its children's requests pass.
        assert second.env()["DIPLOID_CONTROL_TOKEN"] == first._token
        ack = _send_restart(first.socket_path, name, reason="shared", token=second._token)
        assert ack["status"] == "ok"
        deadline = time.time() + 2.0
        while not calls_a and time.time() < deadline:
            time.sleep(0.02)
        assert calls_a == [(name, "shared")]
        assert calls_b == []
    finally:
        second.close()
        first.close()


def test_close_does_not_remove_stable_dir() -> None:
    """The per-service dir persists across restarts; only the socket is unlinked."""
    name = _name()
    listener = _listener(name, [])
    socket_dir = listener.socket_path.parent
    listener.close()
    assert socket_dir.is_dir()
    assert not listener.socket_path.exists()


def test_no_callback_means_no_listener() -> None:
    """Without a restart callback the listener stays inert (and unbound)."""
    listener = ControlListener(
        service_name=_name(),
        on_service_restart=None,
        control_timeout=30.0,
        watchdog_timeout=30.0,
    )
    try:
        assert listener._control_listener_thread is None
        # ensure_listening() is a no-op without a callback.
        listener.ensure_listening()
        assert listener._control_listener_thread is None
    finally:
        listener.close()


def test_control_socket_propagates_chat_and_continuation() -> None:
    """Harness-attested restart identity and continuation reach the callback."""
    name = _name()
    seen: dict[str, object] = {}

    def _on_restart(
        service: str,
        reason: str,
        *,
        chat_id: str | None = None,
        continuation: dict | None = None,
    ) -> str:
        seen.update(
            {
                "service": service,
                "reason": reason,
                "chat_id": chat_id,
                "continuation": continuation,
            }
        )
        return "scheduled"

    listener = ControlListener(
        service_name=name,
        on_service_restart=_on_restart,
        control_timeout=30.0,
        watchdog_timeout=30.0,
    )
    try:
        continuation = {"intent": {"probes": ["service_active"]}}
        ack = _send_restart(
            listener.socket_path,
            name,
            reason="continuity",
            token=listener._token,
            extra={"chat_id": "chat-1", "continuation": continuation},
        )
        assert ack["status"] == "scheduled"
        assert seen == {
            "service": name,
            "reason": "continuity",
            "chat_id": "chat-1",
            "continuation": continuation,
        }
    finally:
        listener.close()


def test_ack_carries_gate_status() -> None:
    """The socket ack reflects the restart gate's verdict string."""
    name = _name()
    listener = ControlListener(
        service_name=name,
        on_service_restart=lambda service, reason, **_kwargs: "rejected: gated",
        control_timeout=30.0,
        watchdog_timeout=30.0,
    )
    try:
        ack = _send_restart(listener.socket_path, name, reason="gated", token=listener._token)
        assert ack["status"] == "rejected: gated"
        assert ack["service"] == name
    finally:
        listener.close()


def test_restart_requires_control_token() -> None:
    """Restart requests must carry the listener's DIPLOID_CONTROL_TOKEN."""
    name = _name()
    calls: list = []
    listener = _listener(name, calls)
    try:
        # Missing token -> rejected, callback never fires.
        ack = _send_restart(listener.socket_path, name)
        assert ack["status"] == "rejected: bad control token"
        # Wrong token -> same.
        ack = _send_restart(listener.socket_path, name, token="forged")
        assert ack["status"] == "rejected: bad control token"
        # Correct token -> dispatched.
        ack = _send_restart(listener.socket_path, name, token=listener._token)
        assert ack["status"] == "ok"
        assert calls == [(name, "test")]
    finally:
        listener.close()


def test_unknown_action_rejected_without_auth() -> None:
    """Unknown control actions must be rejected, not acknowledged as ok."""
    name = _name()
    listener = _listener(name, [])
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(5.0)
            s.connect(str(listener.socket_path))
            s.sendall(json.dumps({"action": "bogus_action"}).encode("utf-8"))
            ack = json.loads(s.recv(1024).decode("utf-8"))
        assert ack["status"] == "rejected: unknown action"
    finally:
        listener.close()


def test_socket_file_permissions_are_0600() -> None:
    name = _name()
    listener = _listener(name, [])
    try:
        mode = stat.S_IMODE(listener.socket_path.stat().st_mode)
        assert mode == 0o600
    finally:
        listener.close()


def test_fragmented_request_is_reassembled() -> None:
    """A JSON request split across small sends must be reassembled."""
    name = _name()
    calls: list = []
    listener = _listener(name, calls)
    try:
        payload = json.dumps(
            {
                "action": "restart_service",
                "service": name,
                "reason": "frag",
                "token": listener._token,
            }
        ).encode("utf-8")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(5.0)
            s.connect(str(listener.socket_path))
            s.sendall(payload[:15])
            time.sleep(0.05)
            s.sendall(payload[15:])
            ack = json.loads(s.recv(1024).decode("utf-8"))
        assert ack["status"] == "ok"
        assert calls == [(name, "frag")]
    finally:
        listener.close()


def test_oversized_request_is_rejected() -> None:
    name = _name()
    listener = _listener(name, [])
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(5.0)
            s.connect(str(listener.socket_path))
            s.sendall(b"x" * (control_mod._MAX_REQUEST_BYTES + 100))
            ack = json.loads(s.recv(1024).decode("utf-8"))
        assert ack["status"] == "rejected: request too large"
    finally:
        listener.close()


def test_non_dir_control_path_rejected() -> None:
    name = _name()
    listener = _listener(name, [])
    try:
        listener.close()
        parent = listener.socket_path.parent
        shutil.rmtree(parent, ignore_errors=True)
        parent.write_text("not a dir")
        with pytest.raises(ControlSocketInUseError):
            listener._ensure_control_dir_permissions()
    finally:
        listener.socket_path.parent.unlink(missing_ok=True)
        listener.close()
