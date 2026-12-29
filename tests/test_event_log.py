"""Tests for the per-chat durable event log."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from diploid_agent.runtime.event_log import EventLog


def _log(tmp_path: Path) -> EventLog:
    return EventLog(chat_dir_fn=lambda chat_id: tmp_path / chat_id)


def test_append_assigns_monotonic_seq_and_persists(tmp_path: Path) -> None:
    log = _log(tmp_path)
    e1 = log.append("chat-1", "turn_started", {"user_message": "hi"})
    e2 = log.append("chat-1", "result", {"reply": "hello"})
    assert e1["seq"] == 1
    assert e2["seq"] == 2
    assert e2["kind"] == "result"

    path = tmp_path / "chat-1" / "chat_events.jsonl"
    assert path.exists()
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[1])["payload"]["reply"] == "hello"


def test_since_returns_only_later_events(tmp_path: Path) -> None:
    log = _log(tmp_path)
    for i in range(5):
        log.append("chat-1", "result", {"i": i})
    out = log.since("chat-1", since=2)
    assert [e["seq"] for e in out["events"]] == [3, 4, 5]
    assert out["next_seq"] == 6
    assert out["truncated"] is False


def test_seq_resumes_from_file_tail_after_restart(tmp_path: Path) -> None:
    _log(tmp_path).append("chat-1", "result", {"reply": "before"})
    log2 = _log(tmp_path)  # fresh instance = service restart
    e = log2.append("chat-1", "result", {"reply": "after"})
    assert e["seq"] == 2
    out = log2.since("chat-1", since=0)
    assert [ev["payload"]["reply"] for ev in out["events"]] == ["before", "after"]


def test_ring_bound_marks_truncation(tmp_path: Path) -> None:
    log = _log(tmp_path)
    for i in range(600):
        log.append("chat-1", "result", {"i": i})
    out = log.since("chat-1", since=0, limit=500)
    assert out["truncated"] is True
    assert out["events"][0]["seq"] == 101
    assert out["events"][-1]["seq"] == 600


def test_next_seq_starts_at_one(tmp_path: Path) -> None:
    assert _log(tmp_path).next_seq("chat-1") == 1


def test_since_long_poll_wakes_on_append(tmp_path: Path) -> None:
    log = _log(tmp_path)

    def appender() -> None:
        time.sleep(0.05)
        log.append("chat-1", "result", {"reply": "later"})

    threading.Thread(target=appender, daemon=True).start()
    start = time.perf_counter()
    out = log.since("chat-1", since=0, wait=5.0)
    elapsed = time.perf_counter() - start
    assert elapsed < 1.0
    assert out["events"][0]["payload"]["reply"] == "later"


def test_since_long_poll_returns_empty_after_timeout(tmp_path: Path) -> None:
    log = _log(tmp_path)
    start = time.perf_counter()
    out = log.since("chat-1", since=0, wait=0.05)
    assert time.perf_counter() - start < 1.0
    assert out["events"] == []
    assert out["next_seq"] == 1


def test_rings_are_per_chat(tmp_path: Path) -> None:
    log = _log(tmp_path)
    log.append("chat-a", "result", {"reply": "a"})
    log.append("chat-b", "result", {"reply": "b"})
    assert log.since("chat-a")["events"][0]["seq"] == 1
    assert log.since("chat-b")["events"][0]["seq"] == 1


def test_malformed_lines_in_file_are_skipped(tmp_path: Path) -> None:
    path = tmp_path / "chat-1" / "chat_events.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(
        '{"seq": 1, "kind": "result", "payload": {}}\nnot json\n{"seq": 3, "kind": "result", "payload": {}}\n',
        encoding="utf-8",
    )
    log = _log(tmp_path)
    assert log.next_seq("chat-1") == 4


def test_append_durable_carries_seq_and_survives_fresh_reader(tmp_path: Path) -> None:
    log = _log(tmp_path)
    event = log.append_durable(
        "chat-1",
        "restart_continuation_report",
        {"wake_id": "wake-1", "outcome": "cleared", "report": "visible"},
    )

    assert event["seq"] == 1
    assert event["payload"]["event_seq"] == 1
    fresh = _log(tmp_path)
    out = fresh.since("chat-1", since=0)
    assert out["events"][0]["kind"] == "restart_continuation_report"
    assert out["events"][0]["payload"]["wake_id"] == "wake-1"
    assert out["events"][0]["payload"]["report"] == "visible"


def test_append_durable_failure_does_not_expose_ring_event(tmp_path: Path, monkeypatch) -> None:
    log = _log(tmp_path)

    def fail_fsync(_fd: int) -> None:
        raise OSError("simulated fsync failure")

    monkeypatch.setattr("diploid_agent.runtime.event_log.os.fsync", fail_fsync)
    try:
        log.append_durable("chat-1", "restart_continuation_report", {"wake_id": "wake-1"})
    except OSError:
        pass
    else:  # pragma: no cover - assertion guard
        raise AssertionError("durable append should raise")

    assert log.since("chat-1", since=0)["events"] == []


def test_ring_reads_only_tail_bytes(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "chat-1" / "chat_events.jsonl"
    path.parent.mkdir(parents=True)
    # Build a file larger than the tail read window with a malformed-free tail.
    monkeypatch.setattr("diploid_agent.runtime.event_log._TAIL_READ_BYTES", 512)
    lines = [
        json.dumps(
            {
                "seq": i,
                "ts": float(i),
                "kind": "result",
                "chat_id": "chat-1",
                "payload": {"pad": "x" * 80},
            }
        )
        for i in range(1, 20)
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    log = _log(tmp_path)
    out = log.since("chat-1", since=0)
    assert out["next_seq"] == 20
    assert out["truncated"] is True
    assert out["events"][0]["seq"] > 1


def test_append_and_durable_sanitize_surrogates(tmp_path: Path) -> None:
    log = _log(tmp_path)
    ev1 = log.append("chat-1", "result", {"text": "bad\ud800surrogate"})
    ev2 = log.append_durable("chat-1", "result", {"text": "also\udfffbad"})
    assert ev1["payload"]["text"] == "bad\ufffdsurrogate"
    assert ev2["payload"]["text"] == "also\ufffdbad"

    reloaded = _log(tmp_path).since("chat-1", since=0)["events"]
    assert reloaded[0]["payload"]["text"] == "bad\ufffdsurrogate"
    assert reloaded[1]["payload"]["text"] == "also\ufffdbad"


def test_append_rotates_when_exceeding_max_bytes(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("diploid_agent.runtime.event_log._MAX_FILE_BYTES", 200)
    log = _log(tmp_path)
    log.append("chat-1", "result", {"data": "a" * 250})
    log.append("chat-1", "result", {"data": "b" * 10})

    path = tmp_path / "chat-1" / "chat_events.jsonl"
    rotated = tmp_path / "chat-1" / "chat_events.jsonl.1"
    assert rotated.exists()
    assert path.exists()
    assert json.loads(rotated.read_text(encoding="utf-8").splitlines()[0])["seq"] == 1
    assert json.loads(path.read_text(encoding="utf-8").splitlines()[0])["seq"] == 2

    # Ring stays intact across rotation.
    out = log.since("chat-1", since=0)
    assert [e["seq"] for e in out["events"]] == [1, 2]
    assert out["next_seq"] == 3
