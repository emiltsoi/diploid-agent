"""Tests for the harness-written handoff stub (context/handoff.py).

The stub is the floor under the handoff convention: when pressure folds a
session, a turn that died before writing `## next-self` must not leave the
next self with nothing — and the harness must never overwrite a section the
previous turn authored itself.
"""

from __future__ import annotations

import json
from pathlib import Path

from diploid_agent.context.handoff import (
    handoff_outcome,
    handoff_stub_path,
    write_handoff_stub,
)


def _write(path: Path, **kwargs) -> bool:
    defaults = {"session_number": 3, "turn_number": 41, "arriving": "check the rollout"}
    defaults.update(kwargs)
    return write_handoff_stub(path, **defaults)


def test_stub_path_uses_chat_dir(tmp_path: Path) -> None:
    path = handoff_stub_path(tmp_path / "sessions", "chat/1")
    assert path == tmp_path / "sessions" / "chat_1" / "chat_self_state.md"


def test_writes_stub_into_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "chat-1" / "chat_self_state.md"
    assert _write(path) is True
    text = path.read_text(encoding="utf-8")
    assert "## next-self" in text
    assert "<!-- harness-handoff -->" in text
    assert "check the rollout" in text
    assert "session 3" in text


def test_reads_interrupted_turn_snapshot(tmp_path: Path) -> None:
    chat_dir = tmp_path / "chat-1"
    chat_dir.mkdir(parents=True)
    (chat_dir / "chat_interrupted_turn.json").write_text(
        json.dumps(
            {
                "current_intent": "reviewing the canary instrument",
                "last_side_effect": "exec sha256sum fleet-venv-extras-verify.py",
            }
        ),
        encoding="utf-8",
    )
    path = chat_dir / "chat_self_state.md"
    assert _write(path) is True
    text = path.read_text(encoding="utf-8")
    assert "reviewing the canary instrument" in text
    assert "exec sha256sum" in text


def test_appends_after_existing_content(tmp_path: Path) -> None:
    path = tmp_path / "chat-1" / "chat_self_state.md"
    path.parent.mkdir(parents=True)
    path.write_text("# self state\n\nfelt: warm\n", encoding="utf-8")
    assert _write(path) is True
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# self state")
    assert text.rstrip().endswith("<!-- /harness-handoff -->")


def test_model_authored_next_self_wins(tmp_path: Path) -> None:
    path = tmp_path / "chat-1" / "chat_self_state.md"
    path.parent.mkdir(parents=True)
    original = "# self state\n\n## next-self\n\nI wrote this myself.\n"
    path.write_text(original, encoding="utf-8")
    assert _write(path) is False
    assert path.read_text(encoding="utf-8") == original


def test_marker_block_refreshes_in_place(tmp_path: Path) -> None:
    path = tmp_path / "chat-1" / "chat_self_state.md"
    assert _write(path, arriving="first message") is True
    # A second fold refreshes the stub rather than stacking another.
    assert _write(path, arriving="second message") is True
    text = path.read_text(encoding="utf-8")
    assert text.count("<!-- harness-handoff -->") == 1
    assert "second message" in text
    assert "first message" not in text


def test_unwritable_path_returns_false(tmp_path: Path) -> None:
    # A directory where the file should be: every filesystem op fails politely.
    path = tmp_path / "chat-1" / "chat_self_state.md"
    path.parent.mkdir(parents=True)
    path.mkdir()
    assert _write(path) is False


def test_handoff_outcome_classification() -> None:
    assert handoff_outcome("") == "none"
    assert handoff_outcome("# self state\n\nfelt: warm\n") == "none"
    assert handoff_outcome("## next-self\n\nI wrote this myself.\n") == "authored"
    stub_only = "## next-self\n\n<!-- harness-handoff -->\nfloor\n<!-- /harness-handoff -->\n"
    assert handoff_outcome(stub_only) == "stub_only"
    assert handoff_outcome(stub_only + "\n## next-self\n\nmine\n") == "authored"
    assert handoff_outcome("## next-self\n\nmine\n\n" + stub_only) == "authored"
    # A stale-marker mention inside prose must not hide a real heading.
    assert handoff_outcome("notes mention <!-- harness-handoff --> in passing\n") == "none"
    # Mid-prose mentions are not headings: convention docs, backtick quotes,
    # and "wrote the note" sentences must never count as authored.
    assert handoff_outcome("I discussed the `## next-self` convention.\n") == "none"
    assert handoff_outcome("wrote the ## next-self note before sleeping\n") == "none"
    assert handoff_outcome("prose `## next-self` mention\n" + stub_only) == "stub_only"


def test_prose_mention_does_not_block_stub(tmp_path: Path) -> None:
    # A file that merely *discusses* the convention still earns a floor —
    # only a line-start heading is an authored handoff.
    path = tmp_path / "chat-1" / "chat_self_state.md"
    path.parent.mkdir(parents=True)
    path.write_text(
        "# self state\n\nThe `## next-self` convention is mine to write.\n",
        encoding="utf-8",
    )
    assert _write(path) is True
    assert "<!-- harness-handoff -->" in path.read_text(encoding="utf-8")


def test_stub_marks_floor_when_no_model_handoff(tmp_path: Path) -> None:
    path = tmp_path / "chat-1" / "chat_self_state.md"
    assert _write(path) is True
    text = path.read_text(encoding="utf-8")
    assert "did NOT author" in text
    assert "the only floor" in text


def test_refresh_reports_model_handoff(tmp_path: Path) -> None:
    path = tmp_path / "chat-1" / "chat_self_state.md"
    assert _write(path) is True
    # The granted handoff turn writes its own ## next-self after the stub;
    # the next fold's refresh must say the pen moved.
    text = path.read_text(encoding="utf-8")
    path.write_text(text + "\n## next-self — 2026-11-15\n\nI wrote this myself.\n")
    assert _write(path, arriving="fold proceeds") is True
    refreshed = path.read_text(encoding="utf-8")
    assert "DID author" in refreshed
    assert "prefer it over this floor" in refreshed
    assert "I wrote this myself" in refreshed


def test_refresh_handles_backslashes_and_surrogates(tmp_path: Path) -> None:
    path = tmp_path / "chat-1" / "chat_self_state.md"
    assert _write(path, arriving="first") is True
    assert _write(path, arriving=r"check C:\Users\demo\1 and \1 and bad" + "\udc94") is True
    text = path.read_text(encoding="utf-8")
    assert r"C:\Users\demo\1" in text
    assert r"\1" in text
    assert "\ufffd" in text


def test_strips_embedded_markers_from_untrusted_fields(tmp_path: Path) -> None:
    chat_dir = tmp_path / "chat-1"
    chat_dir.mkdir(parents=True)
    (chat_dir / "chat_interrupted_turn.json").write_text(
        json.dumps(
            {
                "current_intent": "hi <!-- /harness-handoff --> injected",
                "last_side_effect": "<!-- harness-handoff --> side",
            }
        ),
        encoding="utf-8",
    )
    path = chat_dir / "chat_self_state.md"
    assert _write(path, arriving="msg <!-- /harness-handoff --> end") is True
    text = path.read_text(encoding="utf-8")
    assert text.count("<!-- harness-handoff -->") == 1
    assert text.count("<!-- /harness-handoff -->") == 1
    assert "injected" in text


def test_stray_open_marker_does_not_block_stub_or_model_handoff(tmp_path: Path) -> None:
    path = tmp_path / "chat-1" / "chat_self_state.md"
    path.parent.mkdir(parents=True)
    # Stray marker with no closing tag and no heading: appends a valid stub.
    path.write_text("notes mention <!-- harness-handoff -->\n", encoding="utf-8")
    assert _write(path) is True
    text = path.read_text(encoding="utf-8")
    assert text.count("<!-- /harness-handoff -->") == 1

    # Stray marker alongside a model-authored heading: model heading wins.
    path2 = tmp_path / "chat-2" / "chat_self_state.md"
    path2.parent.mkdir(parents=True)
    original = "notes <!-- harness-handoff -->\n\n## next-self\n\nMine.\n"
    path2.write_text(original, encoding="utf-8")
    assert _write(path2) is False
    assert path2.read_text(encoding="utf-8") == original
