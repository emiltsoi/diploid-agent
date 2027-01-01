"""Tests for the global operator-permission audit writer."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self

import pytest

from diploid_agent.runtime import permission_events
from diploid_agent.runtime.permission_events import PERMISSION_AUDIT_SCHEMA, PermissionEventsLog


def _event_kwargs(**overrides: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "event": "request_received",
        "request_id": "req-test",
        "fingerprint": "fp-test",
        "persona": "test-pilot",
        "origin_chat_id": "111222333",
        "lane_class": "foreground_chat",
        "authority_state": "received",
        "acp_wire_outcome": "not_attempted",
        "telegram_render_state": "initial",
    }
    kwargs.update(overrides)
    return kwargs


def _append(log: PermissionEventsLog, **overrides: Any) -> dict[str, Any]:
    return log.append_durable(**_event_kwargs(**overrides))


def test_append_durable_writes_schema_state_provenance_and_evidence(tmp_path: Path) -> None:
    path = tmp_path / "permission-events.jsonl"
    log = PermissionEventsLog(path)
    decided_at = datetime(2026, 12, 30, 6, 10, 4, tzinfo=UTC)

    row = _append(
        log,
        evidence={
            "action_class": "read_file",
            "backend": "telegram",
            "canonical_path": Path("/tmp/canonical.txt"),
            "requested_path": "/tmp/requested.txt",
            "session_id": "session-1",
            "decided_at": decided_at,
        },
    )
    second = _append(log, event="prompt_sent", authority_state="pending")

    assert row["schema"] == PERMISSION_AUDIT_SCHEMA
    assert row["scope"] == "once"
    assert row["request_id"] == "req-test"
    assert row["fingerprint"] == "fp-test"
    assert row["persona"] == "test-pilot"
    assert row["origin_chat_id"] == "111222333"
    assert row["lane_class"] == "foreground_chat"
    assert row["authority_state"] == "received"
    assert row["acp_wire_outcome"] == "not_attempted"
    assert row["telegram_render_state"] == "initial"
    assert datetime.fromisoformat(row["timestamp"]).tzinfo is not None
    assert row["evidence"]["canonical_path"] == "/tmp/canonical.txt"
    assert row["evidence"]["decided_at"] == decided_at.isoformat()

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0]) == row
    assert json.loads(lines[1]) == second
    assert json.loads(lines[1])["event"] == "prompt_sent"
    if os.name == "posix":
        assert path.stat().st_mode & 0o777 == 0o600


def test_append_durable_orders_write_flush_file_fsync_close_and_directory_fsync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = PermissionEventsLog(tmp_path / "permission-events.jsonl")
    events: list[str] = []
    real_fdopen = permission_events.os.fdopen
    real_fsync = permission_events.os.fsync

    class RecordingStream:
        def __init__(self, stream: Any) -> None:
            self._stream = stream

        def write(self, data: str) -> int:
            events.append("write")
            return self._stream.write(data)

        def flush(self) -> None:
            events.append("flush")
            return self._stream.flush()

        def fileno(self) -> int:
            return self._stream.fileno()

        def __enter__(self) -> Self:
            self._stream.__enter__()
            return self

        def __exit__(self, *args: object) -> Any:
            events.append("close")
            return self._stream.__exit__(*args)

    def recording_fdopen(fd: int, mode: str, encoding: str) -> RecordingStream:
        return RecordingStream(real_fdopen(fd, mode, encoding=encoding))

    def recording_file_fsync(fd: int) -> None:
        events.append("file_fsync")
        real_fsync(fd)

    def recording_dir_fsync(_path: Path) -> None:
        events.append("dir_fsync")

    monkeypatch.setattr("diploid_agent.runtime.permission_events.os.fdopen", recording_fdopen)
    monkeypatch.setattr("diploid_agent.runtime.permission_events.os.fsync", recording_file_fsync)
    monkeypatch.setattr(permission_events, "fsync_dir", recording_dir_fsync)

    _append(log)

    assert events == ["write", "flush", "file_fsync", "close", "dir_fsync"]


def test_append_durable_failure_propagates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log = PermissionEventsLog(tmp_path / "permission-events.jsonl")

    def fail_fsync(_fd: int) -> None:
        raise OSError("simulated fsync failure")

    monkeypatch.setattr("diploid_agent.runtime.permission_events.os.fsync", fail_fsync)
    with pytest.raises(OSError, match="simulated fsync failure"):
        _append(log)


def test_directory_fsync_failure_propagates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = PermissionEventsLog(tmp_path / "permission-events.jsonl")

    def fail_dir_fsync(_path: Path) -> None:
        raise OSError("simulated directory fsync failure")

    monkeypatch.setattr(permission_events, "fsync_dir", fail_dir_fsync)
    with pytest.raises(OSError, match="simulated directory fsync failure"):
        _append(log)


@pytest.mark.parametrize(
    "forbidden_key",
    [
        "raw_payload",
        "payload",
        "params",
        "tool_call",
        "token",
        "api_key",
        "secret",
        "file_contents",
        "model_text",
        "notes",
    ],
)
def test_permission_audit_rejects_raw_payload_secret_and_freeform_evidence_keys(
    tmp_path: Path, forbidden_key: str
) -> None:
    path = tmp_path / "permission-events.jsonl"
    log = PermissionEventsLog(path)

    with pytest.raises(ValueError, match="unsupported permission audit evidence keys"):
        _append(log, evidence={forbidden_key: "must-not-be-audited"})
    assert not path.exists()


def test_permission_audit_rejects_nested_evidence(tmp_path: Path) -> None:
    log = PermissionEventsLog(tmp_path / "permission-events.jsonl")

    with pytest.raises(TypeError, match="must be text"):
        _append(log, evidence={"canonical_path": {"raw": "/tmp/canonical.txt"}})


def test_permission_audit_requires_once_scope(tmp_path: Path) -> None:
    log = PermissionEventsLog(tmp_path / "permission-events.jsonl")

    with pytest.raises(ValueError, match="scope must be 'once'"):
        _append(log, scope="session")


def test_permission_audit_rejects_persistent_permission_decisions(tmp_path: Path) -> None:
    log = PermissionEventsLog(tmp_path / "permission-events.jsonl")

    with pytest.raises(ValueError, match="decision must be 'allow_once' or 'deny'"):
        _append(log, evidence={"decision": "allow_always"})
