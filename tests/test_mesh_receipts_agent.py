"""receipt/1 harness-side tests: turn rows, refusal close, failure gate,
startup reconcile, and the status/clear-failures runtime methods."""

from __future__ import annotations

from pathlib import Path

import pytest

try:
    from diploid_mesh.receipts import (
        DELIVERED,
        TURN_ABORTED,
        TURN_COMPLETED,
        TURN_STARTED,
        make_row,
    )

    _HAS_MESH = True
except ImportError:
    _HAS_MESH = False

# diploid-mesh is an optional plugin dependency — CI installs diploid-agent
# alone, so these tests skip where the mesh package is absent.
pytestmark = pytest.mark.skipif(not _HAS_MESH, reason="diploid-mesh not installed")

from diploid_agent.config import (
    Config,
    DiploidConfig,
    HarnessConfig,
    MeshConfig,
    PersonaConfig,
    Secrets,
)
from diploid_agent.models import ChatResult, WakeEvent
from diploid_agent.runtime.agent_runtime import AgentRuntime
from diploid_agent.runtime.receipt_support import (
    mesh_receipt_store,
    reconcile_receipts,
)


def _fixture_root() -> Path:
    return Path(__file__).parent / "fixtures" / "test-pilot"


def _make_config(tmp_path: Path, *, mesh_enabled: bool = True) -> Config:
    return Config(
        diploid=DiploidConfig(bin="/bin/echo", model="swe-1-7"),
        persona=PersonaConfig(name="test-pilot", profile_root=_fixture_root()),
        harness=HarnessConfig(
            sessions_root=tmp_path / "sessions",
            session_store_path=tmp_path / "sessions.jsonl",
            memory={"backend": "file"},  # type: ignore[arg-type]
            mesh=MeshConfig(
                enabled=mesh_enabled,
                agent_name="test-pilot",
            ),
        ),
        secrets=Secrets(WINDSURF_API_KEY="test-key"),
    )


class _FakeEngine:
    def prompt(self, *a, **k):
        from diploid_agent.engine import TurnResult

        return TurnResult(reply="ok", session_id="s1")

    def list_models(self):
        return ["m1"]

    def restart(self):
        pass

    def is_stale_session_error(self, exc):
        return False

    def close(self):
        pass


def _mesh_wake(mid: str, reason: str = "mesh", payload: dict | None = None) -> WakeEvent:
    if payload is None:
        payload = {
            "user_message": "[peer] hello",
            "mesh": {
                "message_id": mid,
                "sender": "peer",
                "reply": "yes",
                "recipient": "test-pilot",
            },
        }
    return WakeEvent(
        id=f"w-{mid}",
        chat_id="mesh:peer",
        reason=reason,
        priority=1,
        scheduled_at=0.0,
        created_at=0.0,
        silent=True,
        ready=True,
        payload=payload,
    )


def _rows(store, mid: str) -> list[dict]:
    return [r for r in store.iter_rows() if r.get("message_id") == mid]


def test_store_disabled_without_mesh(tmp_path: Path) -> None:
    runtime = AgentRuntime(_make_config(tmp_path, mesh_enabled=False))
    assert runtime.mesh_receipt_store() is None
    assert runtime.mesh_receipt_status() == {"enabled": False, "protocol": "off"}


def test_mesh_wake_writes_started_and_completed(tmp_path: Path) -> None:
    runtime = AgentRuntime(_make_config(tmp_path))
    store = runtime.mesh_receipt_store()
    assert store is not None
    store.append(
        make_row(
            message_id="m-1",
            target_agent="test-pilot",
            state=DELIVERED,
            session=None,
            sender="peer",
            reply="yes",
        )
    )
    runtime.engine = _FakeEngine()
    e = runtime.wake_queue.enqueue(_mesh_wake("m-1"))
    result = runtime.wake("mesh:peer", event_id=e.id)
    assert result.reply
    states = [r["state"] for r in _rows(store, "m-1")]
    assert states == [DELIVERED, TURN_STARTED, TURN_COMPLETED]
    assert _rows(store, "m-1")[-1]["session"] == "mesh:peer"


def test_mesh_digest_fans_out_rows(tmp_path: Path) -> None:
    runtime = AgentRuntime(_make_config(tmp_path))
    store = runtime.mesh_receipt_store()
    for mid in ("d-1", "d-2"):
        store.append(
            make_row(
                message_id=mid,
                target_agent="test-pilot",
                state=DELIVERED,
                session=None,
                sender="peer",
                reply="yes",
            )
        )
    payload = {
        "messages": [
            {
                "text": "[peer] one",
                "mesh": {"message_id": "d-1", "sender": "peer", "reply": "yes"},
            },
            {
                "text": "[peer] two",
                "mesh": {"message_id": "d-2", "sender": "peer", "reply": "yes"},
            },
        ]
    }
    runtime.engine = _FakeEngine()
    e = runtime.wake_queue.enqueue(_mesh_wake("d", reason="mesh_digest", payload=payload))
    runtime.wake("mesh:peer", event_id=e.id)
    for mid in ("d-1", "d-2"):
        states = [r["state"] for r in _rows(store, mid)]
        assert states == [DELIVERED, TURN_STARTED, TURN_COMPLETED]


def test_refusal_writes_aborted_null_session(tmp_path: Path, monkeypatch) -> None:
    """A wake that never reaches turn start => turn_aborted, session=null."""
    runtime = AgentRuntime(_make_config(tmp_path))
    store = runtime.mesh_receipt_store()
    store.append(
        make_row(
            message_id="r-1",
            target_agent="test-pilot",
            state=DELIVERED,
            session=None,
            sender="peer",
            reply="yes",
        )
    )
    monkeypatch.setattr(
        runtime.turn_controller,
        "process",
        lambda *a, **k: ChatResult(reply="refused"),
    )
    e = runtime.wake_queue.enqueue(_mesh_wake("r-1"))
    runtime.wake("mesh:peer", event_id=e.id)
    last = _rows(store, "r-1")[-1]
    assert last["state"] == TURN_ABORTED and last["session"] is None


def test_write_failure_inside_attempt_suppresses_close(tmp_path: Path, monkeypatch) -> None:
    """failure_seq advanced during the attempt => NO speculative abort."""
    runtime = AgentRuntime(_make_config(tmp_path))
    store = runtime.mesh_receipt_store()
    store.append(
        make_row(
            message_id="f-1",
            target_agent="test-pilot",
            state=DELIVERED,
            session=None,
            sender="peer",
            reply="yes",
        )
    )

    def failing_process(*a, **k):
        store._record_failure()  # turn_completed write died inside
        return ChatResult(reply="refused")

    monkeypatch.setattr(runtime.turn_controller, "process", failing_process)
    e = runtime.wake_queue.enqueue(_mesh_wake("f-1"))
    runtime.wake("mesh:peer", event_id=e.id)
    states = [r["state"] for r in _rows(store, "f-1")]
    assert states == [DELIVERED]  # truth unknowable — nothing appended


def test_started_without_terminal_gets_defensive_abort(tmp_path: Path, monkeypatch) -> None:
    """Exception mid-turn (no terminal write) => turn_aborted with session."""
    runtime = AgentRuntime(_make_config(tmp_path))
    store = runtime.mesh_receipt_store()
    store.append(
        make_row(
            message_id="x-1",
            target_agent="test-pilot",
            state=DELIVERED,
            session=None,
            sender="peer",
            reply="yes",
        )
    )

    def half_turn(*a, **k):
        store.append(
            make_row(
                message_id="x-1",
                target_agent="test-pilot",
                state=TURN_STARTED,
                session="mesh:peer",
                sender="peer",
                reply="yes",
            )
        )
        return ChatResult(reply="died mid-turn")

    monkeypatch.setattr(runtime.turn_controller, "process", half_turn)
    e = runtime.wake_queue.enqueue(_mesh_wake("x-1"))
    runtime.wake("mesh:peer", event_id=e.id)
    last = _rows(store, "x-1")[-1]
    assert last["state"] == TURN_ABORTED and last["session"] == "mesh:peer"


def test_reconcile_aborts_wakeless_delivered(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    store = mesh_receipt_store(config, config.harness.sessions_root)
    store.append(
        make_row(
            message_id="orphan",
            target_agent="test-pilot",
            state=DELIVERED,
            session=None,
            sender="peer",
            reply="yes",
        )
    )
    n = reconcile_receipts(config, config.harness.sessions_root, pending_ids=set())
    assert n == 1
    last = _rows(store, "orphan")[-1]
    assert last["state"] == TURN_ABORTED and last["session"] is None


def test_reconcile_keeps_queued_delivered_and_dsn(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    store = mesh_receipt_store(config, config.harness.sessions_root)
    store.append(
        make_row(
            message_id="queued",
            target_agent="test-pilot",
            state=DELIVERED,
            session=None,
            sender="peer",
            reply="yes",
        )
    )
    store.append(
        make_row(
            message_id="dsn-1",
            target_agent="test-pilot",
            state=DELIVERED,
            session=None,
            sender="peer",
            reply="no",
            kind="dsn",
        )
    )
    n = reconcile_receipts(config, config.harness.sessions_root, pending_ids={"queued"})
    assert n == 0
    assert _rows(store, "queued")[-1]["state"] == DELIVERED
    assert _rows(store, "dsn-1")[-1]["state"] == DELIVERED


def test_reconcile_closes_orphan_turn_started(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    store = mesh_receipt_store(config, config.harness.sessions_root)
    store.append(
        make_row(
            message_id="st-1",
            target_agent="test-pilot",
            state=DELIVERED,
            session=None,
            sender="peer",
            reply="yes",
        )
    )
    store.append(
        make_row(
            message_id="st-1",
            target_agent="test-pilot",
            state=TURN_STARTED,
            session="mesh:peer",
            sender="peer",
            reply="yes",
        )
    )
    n = reconcile_receipts(config, config.harness.sessions_root, pending_ids={"st-1"})
    assert n == 1  # started rows close even with a pending wake
    last = _rows(store, "st-1")[-1]
    assert last["state"] == TURN_ABORTED and last["session"] == "mesh:peer"


def test_status_and_clear_failures(tmp_path: Path) -> None:
    runtime = AgentRuntime(_make_config(tmp_path))
    status = runtime.mesh_receipt_status()
    assert status["enabled"] is True and status["protocol"] == "receipt/1"
    assert status["receipt_write_failures"] == 0
    store = runtime.mesh_receipt_store()
    store._record_failure()
    assert runtime.mesh_receipt_status()["receipt_write_failures"] == 1
    out = runtime.mesh_receipt_clear_failures()
    assert out["ok"] is True and out["receipt_write_failures"] == 0


def test_mesh_sync_routes_are_not_async() -> None:
    import inspect

    from fastapi import FastAPI

    from diploid_agent.transport.http.routes.mesh import register_mesh

    app = FastAPI()
    register_mesh(app, object(), object(), object(), lambda x_api_key=None: None)  # type: ignore[arg-type]
    by_path = {route.path: route.endpoint for route in app.routes if hasattr(route, "endpoint")}
    for path in (
        "/mesh/receipt/status",
        "/mesh/receipt/clear-failures",
        "/mesh/chat-map",
        "/mesh/{chat_id}/notify",
    ):
        assert path in by_path
        assert not inspect.iscoroutinefunction(by_path[path]), f"{path} must be sync def"
