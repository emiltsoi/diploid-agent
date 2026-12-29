"""Tests for read-only scoped file memory and its MCP surface."""

from __future__ import annotations

import hashlib
import io
import json
import socket
import sys
from pathlib import Path

import pytest

from diploid_agent.memory import MemoryItem, ScopedFileMemoryBackend, scoped_file_memory_evidence
from diploid_agent.scoped_memory_mcp import ScopedMemoryMcpServer


def _seed_memory_root(root: Path) -> None:
    root.mkdir(parents=True)
    (root / "chat_transcript.jsonl").write_text(
        json.dumps({"role": "user", "content": "I like Python."})
        + "\n"
        + json.dumps({"role": "assistant", "content": "Python is a good tool."})
        + "\n",
        encoding="utf-8",
    )
    (root / "chat_MEMORY.md").write_text(
        "## 2026-12-25 (decision)\n\nUse Postgres for storage.\n\n"
        "## 2026-12-25 (preference)\n\nTea is preferred.\n",
        encoding="utf-8",
    )
    (root / "chat_MEMORY_archive.md").write_text(
        "## 2026-09-01 (decision)\n\nAn older project used SQLite.\n",
        encoding="utf-8",
    )


def _snapshot(root: Path) -> dict[str, tuple[str, int, int]]:
    result: dict[str, tuple[str, int, int]] = {}
    for path in sorted(root.rglob("*")):
        rel = str(path.relative_to(root))
        st = path.stat()
        if path.is_file():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
        else:
            digest = "dir"
        result[rel] = (digest, st.st_size, st.st_mtime_ns)
    return result


def _exchange(monkeypatch, messages, root: Path):
    server = ScopedMemoryMcpServer(root)
    stdin = io.StringIO("\n".join(json.dumps(m) for m in messages) + "\n")
    stdout = io.StringIO()
    monkeypatch.setattr(sys, "stdin", stdin)
    monkeypatch.setattr(sys, "stdout", stdout)
    server.run()
    stdout.seek(0)
    return [json.loads(line) for line in stdout if line.strip()]


def test_scoped_backend_requires_existing_directory(tmp_path: Path) -> None:
    missing = tmp_path / "missing"
    with pytest.raises(ValueError, match="existing directory"):
        ScopedFileMemoryBackend(missing)
    assert not missing.exists()

    file_root = tmp_path / "file-root"
    file_root.write_text("not a directory")
    with pytest.raises(ValueError, match="existing directory"):
        ScopedFileMemoryBackend(file_root)


def test_scoped_backend_binds_resolved_root_exactly(tmp_path: Path) -> None:
    root = tmp_path / "seat memory"
    _seed_memory_root(root)
    backend = ScopedFileMemoryBackend(root)
    resolved = root.resolve()
    assert backend.memory_root == resolved
    assert backend._transcript_path == resolved / "chat_transcript.jsonl"
    assert backend.memory_path == resolved / "chat_MEMORY.md"
    assert backend._archive_path == resolved / "chat_MEMORY_archive.md"


def test_scoped_backend_write_methods_fail_loudly(tmp_path: Path) -> None:
    root = tmp_path / "seat"
    _seed_memory_root(root)
    backend = ScopedFileMemoryBackend(root)
    before = _snapshot(root)
    with pytest.raises(RuntimeError, match="read-only"):
        backend.append_transcript("new", "write")
    with pytest.raises(RuntimeError, match="read-only"):
        backend.append_system_note("note")
    with pytest.raises(RuntimeError, match="read-only"):
        backend.retain([MemoryItem(content="write", tags=["memory"])])
    backend.read_only = False
    with pytest.raises(RuntimeError, match="read-only"):
        backend.append_system_note("still denied")
    assert _snapshot(root) == before


def test_scoped_backend_constructor_does_not_migrate_legacy_files(tmp_path: Path) -> None:
    root = tmp_path / "seat"
    root.mkdir()
    (root / "transcript.jsonl").write_text("{}\n", encoding="utf-8")
    (root / "MEMORY.md").write_text("legacy\n", encoding="utf-8")
    before = _snapshot(root)
    backend = ScopedFileMemoryBackend(root)
    with pytest.raises(RuntimeError, match="read-only"):
        backend._maybe_migrate_legacy_files()
    assert _snapshot(root) == before
    assert (root / "transcript.jsonl").exists()
    assert (root / "MEMORY.md").exists()
    assert not (root / "chat_transcript.jsonl").exists()
    assert not (root / "chat_MEMORY.md").exists()


def test_scoped_backend_recalls_transcript_memory_archive_and_kind(tmp_path: Path) -> None:
    root = tmp_path / "seat"
    _seed_memory_root(root)
    backend = ScopedFileMemoryBackend(root)
    assert "Python" in backend.recall("Python")
    assert "Postgres" in backend.recall("Postgres")
    archive = backend.recall("SQLite")
    assert "SQLite" in archive
    assert "Memory (archive):" in archive
    assert "Postgres" in backend.recall("Postgres", kind="decision")
    assert backend.recall("Tea", kind="decision") == ""
    assert "Tea" in backend.recall("Tea", kind="preference")


def test_scoped_backend_sibling_roots_do_not_cross_recall(tmp_path: Path) -> None:
    root_a = tmp_path / "seat-a"
    root_b = tmp_path / "seat-b"
    _seed_memory_root(root_a)
    _seed_memory_root(root_b)
    (root_b / "chat_MEMORY.md").write_text(
        "## 2026-12-25 (fact)\n\nSibling-only fact about Chromium.\n",
        encoding="utf-8",
    )
    backend_a = ScopedFileMemoryBackend(root_a)
    backend_b = ScopedFileMemoryBackend(root_b)
    assert backend_a.recall("Chromium") == ""
    assert "Chromium" in backend_b.recall("Chromium")


def test_scoped_backend_read_paths_and_close_write_nothing(tmp_path: Path) -> None:
    root = tmp_path / "seat"
    _seed_memory_root(root)
    before = _snapshot(root)
    backend = ScopedFileMemoryBackend(root)
    assert backend.health() is True
    assert backend.recall("Python")
    assert backend.stats()["backend"] == "scoped-file"
    evidence = backend.scoped_evidence()
    assert evidence["read_only"] is True
    backend.close()
    assert _snapshot(root) == before


def test_scoped_evidence_is_shape_only(tmp_path: Path) -> None:
    root = tmp_path / "seat"
    _seed_memory_root(root)
    evidence = scoped_file_memory_evidence(root)
    assert evidence["schema"] == "scoped-file-memory-evidence/v1"
    assert evidence["backend"] == "scoped-file"
    assert evidence["read_only"] is True
    assert evidence["transcript_present"] is True
    assert evidence["memory_present"] is True
    assert evidence["archive_present"] is True
    assert evidence["memory_bytes"] > 0
    assert len(evidence["scope_realpath_sha256"]) == 64
    serialized = json.dumps(evidence)
    assert str(root) not in serialized
    assert "Postgres" not in serialized
    assert "Python" not in serialized


def test_scoped_mcp_lists_exact_read_only_tools(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "seat"
    _seed_memory_root(root)
    responses = _exchange(
        monkeypatch,
        [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        ],
        root,
    )
    assert responses[0]["result"]["serverInfo"]["name"] == "diploid-scoped-memory"
    tools = responses[1]["result"]["tools"]
    assert {t["name"] for t in tools} == {"scoped_memory_recall", "scoped_memory_status"}
    recall = next(t for t in tools if t["name"] == "scoped_memory_recall")
    assert "chat_id" not in recall["inputSchema"]["properties"]
    assert "tags" not in recall["inputSchema"]["properties"]
    assert recall["inputSchema"]["additionalProperties"] is False
    assert "decision" in recall["inputSchema"]["properties"]["kind"]["enum"]


def test_scoped_mcp_recall_and_status(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "seat"
    _seed_memory_root(root)
    responses = _exchange(
        monkeypatch,
        [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "scoped_memory_recall",
                    "arguments": {"query": "Postgres", "kind": "decision"},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "scoped_memory_status", "arguments": {}},
            },
        ],
        root,
    )
    assert not responses[1]["result"]["isError"]
    assert "Postgres" in responses[1]["result"]["content"][0]["text"]
    status = json.loads(responses[2]["result"]["content"][0]["text"])
    assert status["backend"] == "scoped-file"
    assert status["read_only"] is True


def test_scoped_mcp_denies_write_like_and_unknown_tools(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "seat"
    _seed_memory_root(root)
    before = _snapshot(root)
    responses = _exchange(
        monkeypatch,
        [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "memory_retain", "arguments": {"content": "write"}},
            },
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "memory_recall", "arguments": {"query": "x"}},
            },
        ],
        root,
    )
    assert "Unknown tool" in responses[1]["error"]["message"]
    assert "Unknown tool" in responses[2]["error"]["message"]
    assert _snapshot(root) == before


def test_scoped_mcp_rejects_invalid_kind_and_bad_arguments(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "seat"
    _seed_memory_root(root)
    responses = _exchange(
        monkeypatch,
        [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "scoped_memory_recall",
                    "arguments": {"query": "x", "kind": "everything"},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "scoped_memory_recall", "arguments": {"query": 7}},
            },
        ],
        root,
    )
    assert responses[1]["result"]["isError"] is True
    assert "Unknown memory kind" in responses[1]["result"]["content"][0]["text"]
    assert responses[2]["result"]["isError"] is True
    assert "query must be a string" in responses[2]["result"]["content"][0]["text"]


def test_scoped_mcp_ignores_harness_environment_and_does_no_network(
    tmp_path: Path, monkeypatch
) -> None:
    root = tmp_path / "seat"
    _seed_memory_root(root)
    monkeypatch.setenv("HARNESS_API_KEY", "ambient-test-key")
    monkeypatch.setenv("HARNESS_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("DEVIN_HARNESS_URL", "http://127.0.0.1:1")

    def forbidden_socket(*args, **kwargs):
        raise AssertionError("network use in scoped memory server")

    monkeypatch.setattr(socket, "socket", forbidden_socket)
    responses = _exchange(
        monkeypatch,
        [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "scoped_memory_recall", "arguments": {"query": "Python"}},
            },
        ],
        root,
    )
    assert not responses[1]["result"]["isError"]
    assert "Python" in responses[1]["result"]["content"][0]["text"]


def test_scoped_mcp_invalid_json_and_batch_behavior(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "seat"
    _seed_memory_root(root)
    server = ScopedMemoryMcpServer(root)
    stdin = io.StringIO(
        "not-json\n"
        + json.dumps(
            [
                {"jsonrpc": "2.0", "id": 1, "method": "ping", "params": {}},
                {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
            ]
        )
        + "\n"
    )
    stdout = io.StringIO()
    monkeypatch.setattr(sys, "stdin", stdin)
    monkeypatch.setattr(sys, "stdout", stdout)
    server.run()
    stdout.seek(0)
    responses = [json.loads(line) for line in stdout if line.strip()]
    assert "Invalid JSON" in responses[0]["error"]["message"]
    assert responses[1] == [{"jsonrpc": "2.0", "id": 1, "result": {}}]


def test_scoped_mcp_server_fails_closed_for_missing_root(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="existing directory"):
        ScopedMemoryMcpServer(tmp_path / "missing")


def test_scoped_backend_rejects_symlinks(tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("top-secret", encoding="utf-8")
    for name in ("chat_transcript.jsonl", "chat_MEMORY.md", "chat_MEMORY_archive.md"):
        root = tmp_path / f"root-{name}"
        root.mkdir()
        link = root / name
        try:
            link.symlink_to(outside)
        except OSError:
            pytest.skip("symlinks not permitted in this environment")
        with pytest.raises(ValueError, match="symlink"):
            ScopedFileMemoryBackend(root)


def test_scoped_mcp_validates_max_chars_bool_extra_args_and_notifications(
    tmp_path: Path, monkeypatch
) -> None:
    root = tmp_path / "seat"
    _seed_memory_root(root)
    with pytest.raises(ValueError, match="positive integer"):
        ScopedMemoryMcpServer(root, max_chars=0)
    with pytest.raises(ValueError, match="positive integer"):
        ScopedMemoryMcpServer(root, max_chars=-10)
    with pytest.raises(ValueError, match="positive integer"):
        ScopedMemoryMcpServer(root, max_chars=True)

    responses = _exchange(
        monkeypatch,
        [
            "bad-request",
            {"jsonrpc": "2.0", "id": 1, "method": "ping", "params": ["nope"]},
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "scoped_memory_recall", "arguments": ["nope"]},
            },
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "scoped_memory_recall",
                    "arguments": {"query": "x", "max_tokens": True},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "scoped_memory_recall",
                    "arguments": {"query": "x", "unexpected": 1},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "scoped_memory_status",
                    "arguments": {"extra": True},
                },
            },
            {"jsonrpc": "2.0", "method": "notifications/unknown", "params": {}},
            {"jsonrpc": "2.0", "method": "no_id_notification"},
        ],
        root,
    )
    assert len(responses) == 6
    assert "Invalid request" in responses[0]["error"]["message"]
    assert "Invalid params" in responses[1]["error"]["message"]
    assert "Invalid arguments" in responses[2]["error"]["message"]
    assert responses[3]["result"]["isError"] is True
    assert "max_tokens" in responses[3]["result"]["content"][0]["text"]
    assert responses[4]["result"]["isError"] is True
    assert "Unexpected arguments" in responses[4]["result"]["content"][0]["text"]
    assert responses[5]["result"]["isError"] is True
    assert "Unexpected arguments" in responses[5]["result"]["content"][0]["text"]
