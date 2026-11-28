"""Tests for the append-only continuation outcome journal."""

import json
import time
from pathlib import Path

import pytest

from diploid_agent.runtime.continuation_journal import ContinuationJournal


def test_append_terminal_creates_row(tmp_path: Path) -> None:
    j = ContinuationJournal(tmp_path / "continuation.jsonl")
    row, created = j.append_terminal(
        "rc-1", "cleared", chat_id="c1", restart_nonce="n1", evidence={"probes": "green"}
    )
    assert created is True
    assert row["outcome"] == "cleared"
    assert row["wake_id"] == "rc-1"


def test_terminal_outcome_dedupe_read(tmp_path: Path) -> None:
    j = ContinuationJournal(tmp_path / "continuation.jsonl")
    assert j.terminal_outcome("rc-1") is None
    j.append_terminal("rc-1", "cleared")
    found = j.terminal_outcome("rc-1")
    assert found is not None and found["outcome"] == "cleared"


def test_append_terminal_is_exactly_once(tmp_path: Path) -> None:
    j = ContinuationJournal(tmp_path / "continuation.jsonl")
    _first, created = j.append_terminal("rc-1", "cleared")
    assert created is True
    second, created = j.append_terminal("rc-1", "escalated", evidence={"sneaky": True})
    assert created is False
    assert second["outcome"] == "cleared"  # first-write-wins, not the later claim
    rows = [r for r in j.rows() if r.get("wake_id") == "rc-1"]
    assert len(rows) == 1


def test_distinct_wake_ids_do_not_interfere(tmp_path: Path) -> None:
    j = ContinuationJournal(tmp_path / "continuation.jsonl")
    j.append_terminal("rc-1", "cleared")
    row, created = j.append_terminal("rc-2", "expired")
    assert created is True
    assert row["outcome"] == "expired"


def test_invalid_outcome_refused(tmp_path: Path) -> None:
    j = ContinuationJournal(tmp_path / "continuation.jsonl")
    with pytest.raises(ValueError):
        j.append_terminal("rc-1", "kinda_done")


def test_cross_instance_visibility(tmp_path: Path) -> None:
    path = tmp_path / "continuation.jsonl"
    ContinuationJournal(path).append_terminal("rc-1", "cleared")
    rereader = ContinuationJournal(path)
    assert rereader.terminal_outcome("rc-1") is not None


def test_malformed_lines_skipped(tmp_path: Path) -> None:
    path = tmp_path / "continuation.jsonl"
    j = ContinuationJournal(path)
    j.append_terminal("rc-1", "cleared")
    with open(path, "a", encoding="utf-8") as f:
        f.write("not json at all\n")
    assert j.terminal_outcome("rc-1") is not None
    assert len(j.rows()) == 1


def test_evidence_roundtrips_and_sanitizes(tmp_path: Path) -> None:
    j = ContinuationJournal(tmp_path / "continuation.jsonl")
    j.append_terminal("rc-1", "escalated", evidence={"detail": "probe 2 red", "at": 123.0})
    row = j.terminal_outcome("rc-1")
    assert row["evidence"]["detail"] == "probe 2 red"


def test_file_contents_are_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "continuation.jsonl"
    j = ContinuationJournal(path)
    j.append_terminal("rc-1", "cleared", now=time.time())
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed["wake_id"] == "rc-1"
