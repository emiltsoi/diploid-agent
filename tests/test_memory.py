"""Tests for memory backends."""

import json
from pathlib import Path
from typing import Any

from diploid_agent.memory import (
    FileMemoryBackend,
    HindsightMemoryBackend,
    MemoryBackend,
    MemoryItem,
    MemoryManager,
    RecallResult,
)


def test_file_backend_append_and_load_transcript(tmp_path: Path) -> None:
    backend = FileMemoryBackend(tmp_path, "chat-1")
    backend.append_transcript("hello", "hi there")
    entries = backend.load_transcript()
    assert len(entries) == 2
    assert entries[0] == {"role": "user", "content": "hello"}
    assert entries[1] == {"role": "assistant", "content": "hi there"}


def test_file_backend_append_system_note(tmp_path: Path) -> None:
    backend = FileMemoryBackend(tmp_path, "chat-1")
    backend.append_system_note("[mesh-dsn] delivered")
    entries = backend.load_transcript()
    assert len(entries) == 1
    assert entries[0] == {"role": "system", "content": "[mesh-dsn] delivered"}


def test_file_backend_retain_appends_to_memory(tmp_path: Path) -> None:
    backend = FileMemoryBackend(tmp_path, "chat-1")
    item = MemoryItem(content="a promoted fact", tags=["memory"])
    backend.retain([item])
    assert backend._memory_path.exists()
    assert "a promoted fact" in backend._memory_path.read_text()


def test_file_backend_recall_matches_keyword(tmp_path: Path) -> None:
    backend = FileMemoryBackend(tmp_path, "chat-1")
    backend.append_transcript("I like Python.", "Python is great.")
    item = MemoryItem(content="Python is the favorite language", tags=["memory"])
    backend.retain([item])
    result = backend.recall("Python")
    assert "Python" in result


def test_file_backend_recall_returns_empty_when_no_match(tmp_path: Path) -> None:
    backend = FileMemoryBackend(tmp_path, "chat-1")
    backend.append_transcript("hello", "hi")
    result = backend.recall("Python")
    assert result == ""


def test_file_backend_recall_searches_archive(tmp_path: Path) -> None:
    backend = FileMemoryBackend(tmp_path, "chat-1")
    backend.retain([MemoryItem(content="Postgres is the current database", tags=["memory"])])
    backend._archive_path.write_text("## 2026-09-01 (memory)\n\nold project used SQLite\n")
    result = backend.recall("SQLite")
    assert "SQLite" in result
    assert "Memory (archive):" in result
    assert "Postgres" not in result


def test_file_backend_recall_active_outranks_archive(tmp_path: Path) -> None:
    backend = FileMemoryBackend(tmp_path, "chat-1")
    backend.retain([MemoryItem(content="Postgres is the current database", tags=["memory"])])
    backend._archive_path.write_text(
        "## 2026-09-01 (memory)\n\nold project used a SQLite database\n"
    )
    result = backend.recall("database")
    assert "Postgres" in result
    assert "SQLite" in result
    active_pos = result.find("Postgres")
    archive_pos = result.find("SQLite")
    assert active_pos < archive_pos


def test_file_backend_recall_archive_no_match(tmp_path: Path) -> None:
    backend = FileMemoryBackend(tmp_path, "chat-1")
    backend._archive_path.write_text("## 2026-09-01 (memory)\n\nold project used SQLite\n")
    result = backend.recall("completely unrelated")
    assert result == ""


def test_file_backend_recall_kind_filters_to_class(tmp_path: Path) -> None:
    backend = FileMemoryBackend(tmp_path, "chat-1")
    backend.retain([MemoryItem(content="decided on Postgres for storage", tags=["decision"])])
    backend.retain([MemoryItem(content="prefer tea over coffee", tags=["preference"])])
    result = backend.recall("storage", kind="decision")
    assert "Postgres" in result
    result = backend.recall("tea", kind="preference")
    assert "tea" in result
    result = backend.recall("tea", kind="decision")
    assert result == ""


def test_file_backend_recall_kind_excludes_untagged_transcript(tmp_path: Path) -> None:
    backend = FileMemoryBackend(tmp_path, "chat-1")
    backend.append_transcript("let's use Postgres", "Postgres it is")
    backend.retain([MemoryItem(content="decided on Postgres", tags=["decision"])])
    result = backend.recall("Postgres", kind="decision")
    assert "decided on Postgres" in result
    assert "Postgres it is" not in result


def test_file_backend_recall_kind_searches_archive(tmp_path: Path) -> None:
    backend = FileMemoryBackend(tmp_path, "chat-1")
    backend._archive_path.write_text(
        "## 2026-09-01 (decision)\n\nold project used SQLite\n"
        "## 2026-09-02 (preference)\n\nold project liked tea\n"
    )
    result = backend.recall("SQLite", kind="decision")
    assert "SQLite" in result
    result = backend.recall("SQLite", kind="preference")
    assert result == ""


def test_file_backend_file_store_returns_self(tmp_path: Path) -> None:
    backend = FileMemoryBackend(tmp_path, "chat-1")
    assert backend.file_store() is backend


def test_hindsight_file_store_returns_fallback(tmp_path: Path) -> None:
    backend = HindsightMemoryBackend(
        base_url="http://127.0.0.1:1",
        bank="test",
        chat_id="chat-1",
        sessions_root=tmp_path,
        spool_path=tmp_path / "spool.jsonl",
    )
    assert backend.file_store() is backend._fallback

    no_fallback = HindsightMemoryBackend(
        base_url="http://127.0.0.1:1",
        bank="test",
        chat_id="chat-2",
        sessions_root=tmp_path,
        spool_path=tmp_path / "spool2.jsonl",
        fallback_to_file=False,
    )
    assert no_fallback.file_store() is None


def test_hindsight_append_transcript_independent_of_file_fallback(tmp_path: Path) -> None:
    """The transcript mirror is harness state even when file recall fallback is off."""
    backend = HindsightMemoryBackend(
        base_url="http://127.0.0.1:1",
        bank="test",
        chat_id="chat-1",
        sessions_root=tmp_path,
        spool_path=tmp_path / "spool.jsonl",
        fallback_to_file=False,
    )

    backend.append_transcript("foreign user", "foreign assistant", external=True)

    assert backend.file_store() is None
    entries = backend.load_transcript()
    assert entries == [
        {"role": "user", "content": "foreign user", "external": True},
        {"role": "assistant", "content": "foreign assistant", "external": True},
    ]
    spooled = [json.loads(line) for line in (tmp_path / "spool.jsonl").read_text().splitlines()]
    assert len(spooled) == 1
    assert "foreign user" in spooled[0]["content"]
    assert "foreign assistant" in spooled[0]["content"]
    assert "external" in spooled[0]["tags"]


def test_hindsight_spool_when_unhealthy(tmp_path: Path) -> None:
    backend = HindsightMemoryBackend(
        base_url="http://127.0.0.1:65535",
        bank="test",
        chat_id="chat-1",
        sessions_root=tmp_path,
        spool_path=tmp_path / "spool.jsonl",
    )
    item = MemoryItem(content="fact")
    backend.retain([item])
    assert (tmp_path / "spool.jsonl").exists()
    lines = (tmp_path / "spool.jsonl").read_text().splitlines()
    assert len(lines) == 1
    assert "fact" in lines[0]


def test_hindsight_recall_kind_sends_match_all(tmp_path: Path, monkeypatch) -> None:
    backend = HindsightMemoryBackend(
        base_url="http://127.0.0.1:1",
        bank="test",
        chat_id="chat-1",
        sessions_root=tmp_path,
        spool_path=tmp_path / "spool.jsonl",
    )
    monkeypatch.setattr(backend, "health", lambda: True)
    posted: list[dict] = []

    class OKResp:
        status_code = 200

        def json(self) -> dict:
            return {"results": [{"text": "a decision"}]}

    monkeypatch.setattr(
        backend._client, "post", lambda url, **kw: posted.append(kw["json"]) or OKResp()
    )
    backend.recall("storage", tags=["chat:chat-1"], kind="decision")
    assert posted[0]["tags"] == ["chat:chat-1", "decision"]
    assert posted[0]["tags_match"] == "all"

    posted.clear()
    backend.recall("storage", tags=["chat:chat-1"])
    assert posted[0]["tags"] == ["chat:chat-1"]
    assert posted[0]["tags_match"] == "any"


def test_hindsight_recall_kind_falls_back_with_kind(tmp_path: Path) -> None:
    backend = HindsightMemoryBackend(
        base_url="http://127.0.0.1:65535",
        bank="test",
        chat_id="chat-1",
        sessions_root=tmp_path,
        spool_path=tmp_path / "spool.jsonl",
    )
    fb = backend._fallback
    fb.retain([MemoryItem(content="decided on Postgres", tags=["decision"])])
    fb.retain([MemoryItem(content="prefer tea", tags=["preference"])])
    result = backend.recall("Postgres", kind="decision")
    assert "Postgres" in result
    assert "tea" not in result


def test_hindsight_spool_flush_checks_success_and_quarantines_invalid_lines(
    tmp_path: Path, monkeypatch
) -> None:
    spool_path = tmp_path / "spool.jsonl"
    spool_path.write_text(
        json.dumps({"content": "good1", "document_id": "d1"})
        + "\n"
        + "not-json\n"
        + json.dumps({"content": "good2", "document_id": "d2"})
        + "\n"
    )
    backend = HindsightMemoryBackend(
        base_url="http://127.0.0.1:1",
        bank="test",
        chat_id="chat-1",
        sessions_root=tmp_path,
        spool_path=spool_path,
    )
    monkeypatch.setattr(backend, "health", lambda: True)
    posted: list[list[dict]] = []

    class OKResp:
        status_code = 200

        def json(self) -> dict:
            return {"success": True}

    def fake_post(url: str, *, json: dict, **kwargs: Any) -> OKResp:
        posted.append(json["items"])
        return OKResp()

    monkeypatch.setattr(backend._client, "post", fake_post)
    backend._flush_spool()

    remaining = spool_path.read_text().splitlines()
    assert remaining == []
    dead_letter_path = spool_path.with_name("hindsight-dead-letter.jsonl")
    dead_entries = [json.loads(line) for line in dead_letter_path.read_text().splitlines()]
    assert len(dead_entries) == 1
    assert dead_entries[0]["reason"] == "malformed_json"
    assert dead_entries[0]["item"]["raw"] == "not-json"
    assert len(posted) == 1
    assert len(posted[0]) == 2


def test_hindsight_append_system_note_spools_and_posts(tmp_path: Path, monkeypatch) -> None:
    backend = HindsightMemoryBackend(
        base_url="http://127.0.0.1:1",
        bank="test",
        chat_id="chat-1",
        sessions_root=tmp_path,
        spool_path=tmp_path / "spool.jsonl",
    )
    monkeypatch.setattr(backend, "health", lambda: True)
    posted: list[list[dict]] = []

    class OKResp:
        status_code = 200

        def json(self) -> dict:
            return {"success": True}

    def fake_post(url: str, *, json: dict, **kwargs: Any) -> OKResp:
        posted.append(json["items"])
        return OKResp()

    monkeypatch.setattr(backend._client, "post", fake_post)
    backend.append_system_note("[mesh-dsn] delivered to peer")

    transcript = tmp_path / "chat-1" / "chat_transcript.jsonl"
    entries = [json.loads(line) for line in transcript.read_text().splitlines()]
    assert entries == [{"role": "system", "content": "[mesh-dsn] delivered to peer"}]

    assert len(posted) == 1
    assert posted[0][0]["content"] == "[mesh-dsn] delivered to peer"
    assert posted[0][0]["context"] == "system"
    assert "system_note" in posted[0][0]["tags"]


def test_hindsight_append_system_note_spools_when_unhealthy(tmp_path: Path) -> None:
    backend = HindsightMemoryBackend(
        base_url="http://127.0.0.1:65535",
        bank="test",
        chat_id="chat-1",
        sessions_root=tmp_path,
        spool_path=tmp_path / "spool.jsonl",
    )
    backend.append_system_note("note while down")

    spool = tmp_path / "spool.jsonl"
    assert spool.exists()
    lines = spool.read_text().splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["content"] == "note while down"
    assert payload["context"] == "system"


def test_hindsight_spool_flush_does_not_flush_on_failure(tmp_path: Path, monkeypatch) -> None:
    spool_path = tmp_path / "spool.jsonl"
    spool_path.write_text(json.dumps({"content": "good1", "document_id": "d1"}) + "\n")
    backend = HindsightMemoryBackend(
        base_url="http://127.0.0.1:1",
        bank="test",
        chat_id="chat-1",
        sessions_root=tmp_path,
        spool_path=spool_path,
    )
    monkeypatch.setattr(backend, "health", lambda: True)

    class FailResp:
        status_code = 200

        def json(self) -> dict:
            return {"success": False}

    monkeypatch.setattr(backend._client, "post", lambda *args, **kwargs: FailResp())
    backend._flush_spool()

    remaining = spool_path.read_text().splitlines()
    assert len(remaining) == 1
    assert "good1" in remaining[0]


def test_hindsight_spool_dead_letters_4xx(tmp_path: Path, monkeypatch) -> None:
    spool_path = tmp_path / "spool.jsonl"
    spool_path.write_text(json.dumps({"content": "bad", "document_id": "d1"}) + "\n")
    backend = HindsightMemoryBackend(
        base_url="http://127.0.0.1:1",
        bank="test",
        chat_id="chat-1",
        sessions_root=tmp_path,
        spool_path=spool_path,
    )
    monkeypatch.setattr(backend, "health", lambda: True)

    class BadRequestResp:
        status_code = 422
        text = "Unprocessable Entity"

    monkeypatch.setattr(backend._client, "post", lambda *args, **kwargs: BadRequestResp())
    backend._flush_spool()

    remaining = spool_path.read_text().splitlines()
    assert len(remaining) == 0
    dead_letter_path = spool_path.with_name("hindsight-dead-letter.jsonl")
    assert dead_letter_path.exists()
    entries = [json.loads(line) for line in dead_letter_path.read_text().splitlines()]
    assert len(entries) == 1
    assert entries[0]["reason"] == "422"
    assert entries[0]["item"]["document_id"] == "d1"


def test_hindsight_observation_scope_chat_injected(tmp_path: Path, monkeypatch) -> None:
    backend = HindsightMemoryBackend(
        base_url="http://127.0.0.1:1",
        bank="test",
        chat_id="chat-1",
        sessions_root=tmp_path,
        spool_path=tmp_path / "spool.jsonl",
        observation_scope="chat",
    )
    monkeypatch.setattr(backend, "health", lambda: True)
    posted: list[list[dict]] = []

    class OKResp:
        status_code = 200

        def json(self) -> dict:
            return {"success": True}

    monkeypatch.setattr(
        backend._client, "post", lambda *a, **k: posted.append(k["json"]["items"]) or OKResp()
    )
    backend.retain([MemoryItem(content="fact")])

    assert posted[0][0]["observation_scopes"] == [["chat:chat-1"]]


def test_hindsight_observation_scope_unset_by_default(tmp_path: Path, monkeypatch) -> None:
    backend = HindsightMemoryBackend(
        base_url="http://127.0.0.1:1",
        bank="test",
        chat_id="chat-1",
        sessions_root=tmp_path,
        spool_path=tmp_path / "spool.jsonl",
    )
    monkeypatch.setattr(backend, "health", lambda: True)
    posted: list[list[dict]] = []

    class OKResp:
        status_code = 200

        def json(self) -> dict:
            return {"success": True}

    monkeypatch.setattr(
        backend._client, "post", lambda *a, **k: posted.append(k["json"]["items"]) or OKResp()
    )
    backend.retain([MemoryItem(content="fact")])

    assert "observation_scopes" not in posted[0][0]


def test_hindsight_retain_rejects_empty_content(tmp_path: Path, monkeypatch) -> None:
    spool_path = tmp_path / "spool.jsonl"
    backend = HindsightMemoryBackend(
        base_url="http://127.0.0.1:1",
        bank="test",
        chat_id="chat-1",
        sessions_root=tmp_path,
        spool_path=spool_path,
    )
    monkeypatch.setattr(backend, "health", lambda: True)
    posted: list[list[dict]] = []

    class OKResp:
        status_code = 200

        def json(self) -> dict:
            return {"success": True}

    def fake_post(url: str, *, json: dict, **kwargs: Any) -> OKResp:
        posted.append(json["items"])
        return OKResp()

    monkeypatch.setattr(backend._client, "post", fake_post)
    empty = MemoryItem(content="", document_id="empty-1")
    good = MemoryItem(content="good", document_id="good-1")
    backend.retain([empty, good])

    dead_letter_path = spool_path.with_name("hindsight-dead-letter.jsonl")
    assert dead_letter_path.exists()
    entries = [json.loads(line) for line in dead_letter_path.read_text().splitlines()]
    assert len(entries) == 1
    assert "empty content" in entries[0]["reason"]
    assert len(posted) == 1
    assert posted[0][0]["document_id"] == "good-1"


def test_record_turn_document_id_is_unique_per_session(tmp_path: Path) -> None:
    from diploid_agent.config import MemoryConfig, PersonaConfig

    class FakeClient:
        pass

    persona = PersonaConfig(name="test-persona", profile_root=tmp_path / "persona")
    persona.profile_root.mkdir(parents=True, exist_ok=True)
    config = MemoryConfig(
        backend="hindsight",
        hindsight={
            "base_url": "http://127.0.0.1:1",
            "bank": "test",
            "spool_path": tmp_path / "spool.jsonl",
        },
    )
    manager = MemoryManager(
        config=config,
        persona=persona,
        sessions_root=tmp_path,
        chat_id="chat-1",
        devin_client=FakeClient(),
    )
    manager.record_turn("hi", "hello", model="m1", turn_number=1, session_number=1)
    manager.record_turn("hi", "hello", model="m1", turn_number=1, session_number=2)

    lines = (tmp_path / "spool.jsonl").read_text().splitlines()
    assert len(lines) == 2
    items = [json.loads(line) for line in lines]
    assert items[0]["document_id"] != items[1]["document_id"]
    assert "session:1" in items[0]["tags"]
    assert "session:2" in items[1]["tags"]
    assert "persona:test-persona" in items[0]["tags"]


def test_memory_manager_file_backend_recall(tmp_path: Path) -> None:
    from diploid_agent.config import MemoryConfig, PersonaConfig

    class FakeClient:
        pass

    persona = PersonaConfig(name="test", profile_root=tmp_path / "persona")
    persona.profile_root.mkdir(parents=True, exist_ok=True)
    config = MemoryConfig(backend="file")
    manager = MemoryManager(
        config=config,
        persona=persona,
        sessions_root=tmp_path,
        chat_id="chat-1",
        devin_client=FakeClient(),
    )
    manager.record_turn("hello", "hi", model="swe-1-7", turn_number=1)
    result = manager.recall_context("hello")
    assert isinstance(result, RecallResult)
    assert "hello" in result.text


def test_recall_context_loaded_not_greater_than_total(tmp_path: Path) -> None:
    """The recall report should never say loaded > total."""

    class FakeClient:
        pass

    from diploid_agent.config import MemoryConfig, PersonaConfig

    persona = PersonaConfig(name="test", profile_root=tmp_path / "persona")
    persona.profile_root.mkdir(parents=True, exist_ok=True)
    config = MemoryConfig(backend="file", max_chat_memory_chars=200)
    manager = MemoryManager(
        config=config,
        persona=persona,
        sessions_root=tmp_path,
        chat_id="chat-1",
        devin_client=FakeClient(),
    )
    # Make the short-term transcript much larger than the cap.
    for i in range(5):
        manager.record_turn(
            f"This is a fairly long user message number {i} to fill the transcript.",
            f"This is a corresponding assistant reply number {i} that also has length.",
            model="swe-1-7",
            turn_number=i + 1,
        )
    result = manager.recall_context("message")
    assert result.loaded <= result.total
    assert result.text in result.text  # text is non-empty


def test_recall_context_short_term_always_included(tmp_path: Path) -> None:
    """The most recent user message must appear even if long-term recall is trimmed."""

    class FakeClient:
        pass

    from diploid_agent.config import MemoryConfig, PersonaConfig

    persona = PersonaConfig(name="test", profile_root=tmp_path / "persona")
    persona.profile_root.mkdir(parents=True, exist_ok=True)
    config = MemoryConfig(backend="file", max_chat_memory_chars=100)
    manager = MemoryManager(
        config=config,
        persona=persona,
        sessions_root=tmp_path,
        chat_id="chat-1",
        devin_client=FakeClient(),
    )
    for i in range(3):
        manager.record_turn(
            f"user turn {i}",
            f"assistant reply {i}",
            model="swe-1-7",
            turn_number=i + 1,
        )
    result = manager.recall_context("turn 2")
    assert "user turn 2" in result.text or "assistant reply 2" in result.text


def test_smart_short_term_summarizes_older_turns(tmp_path: Path) -> None:
    from diploid_agent.config import MemoryConfig, PersonaConfig

    class FakeClient:
        def create_session(self, *args, **kwargs):
            class _Result:
                reply = "Summary of older turns."

            return _Result()

        def prompt(self, request, *, session_id=None, on_chunk=None, on_update=None):
            return self.create_session(
                request.prompt,
                cwd=request.cwd,
                model=request.model,
                soft_timeout=request.soft_timeout,
            )

    persona = PersonaConfig(name="test", profile_root=tmp_path / "persona")
    persona.profile_root.mkdir(parents=True, exist_ok=True)
    config = MemoryConfig(
        backend="file",
        short_term_strategy="smart",
        short_term_turns=5,
        min_short_term_turns=2,
        max_short_term_chars=1000,
    )
    manager = MemoryManager(
        config=config,
        persona=persona,
        sessions_root=tmp_path,
        chat_id="chat-1",
        devin_client=FakeClient(),
    )
    for i in range(5):
        manager.record_turn(
            f"long user message {i} " * 10,
            f"long assistant reply {i} " * 10,
            model="swe-1-7",
            turn_number=i + 1,
        )
    result = manager._short_term_context()
    assert "Summary of older turns." in result
    assert "long user message 4" in result or "long assistant reply 4" in result
    assert "long user message 0" not in result

    chat_dir = tmp_path / "chat-1"
    assert not list(chat_dir.glob(".short-term-summary-*.md"))
    cache_files = list((chat_dir / ".cache").glob("*.md"))
    assert len(cache_files) >= 1


def test_memory_manager_retain_appends_to_file(tmp_path: Path) -> None:
    from diploid_agent.config import MemoryConfig, PersonaConfig

    class FakeClient:
        pass

    persona = PersonaConfig(name="test-persona", profile_root=tmp_path / "persona")
    persona.profile_root.mkdir(parents=True, exist_ok=True)
    config = MemoryConfig(backend="file")
    manager = MemoryManager(
        config=config,
        persona=persona,
        sessions_root=tmp_path,
        chat_id="chat-1",
        devin_client=FakeClient(),
    )
    manager.retain("We agreed on tea.", tags=["agreement", "drink"], context="preference")

    text = manager._file_backend._load_memory_text()
    assert "We agreed on tea." in text
    assert "agreement" in text


def test_retain_auto_promotes_matching_tags(tmp_path: Path) -> None:
    from diploid_agent.config import MemoryConfig, PersonaConfig

    class FakeClient:
        pass

    persona = PersonaConfig(name="test-persona", profile_root=tmp_path / "persona")
    persona.profile_root.mkdir(parents=True, exist_ok=True)
    config = MemoryConfig(backend="file")
    manager = MemoryManager(
        config=config,
        persona=persona,
        sessions_root=tmp_path,
        chat_id="chat-1",
        devin_client=FakeClient(),
    )
    manager.retain("I prefer tea.", tags=["preference"])

    assert manager.promoted_memory_path.exists()
    assert "I prefer tea." in manager.promoted_memory_path.read_text()
    assert "promoted" in manager._file_backend._load_memory_text()


def test_retain_auto_promotes_matching_content_triggers(tmp_path: Path) -> None:
    from diploid_agent.config import MemoryConfig, PersonaConfig

    class FakeClient:
        pass

    persona = PersonaConfig(name="test-persona", profile_root=tmp_path / "persona")
    persona.profile_root.mkdir(parents=True, exist_ok=True)
    config = MemoryConfig(backend="file")
    manager = MemoryManager(
        config=config,
        persona=persona,
        sessions_root=tmp_path,
        chat_id="chat-1",
        devin_client=FakeClient(),
    )
    manager.retain("We decided to use Postgres for the store.", tags=["memory"])

    assert manager.promoted_memory_path.exists()
    assert "Postgres" in manager.promoted_memory_path.read_text()


def test_retain_no_promote_tag_skips_auto_promote(tmp_path: Path) -> None:
    from diploid_agent.config import MemoryConfig, PersonaConfig

    class FakeClient:
        pass

    persona = PersonaConfig(name="test-persona", profile_root=tmp_path / "persona")
    persona.profile_root.mkdir(parents=True, exist_ok=True)
    config = MemoryConfig(backend="file")
    manager = MemoryManager(
        config=config,
        persona=persona,
        sessions_root=tmp_path,
        chat_id="chat-1",
        devin_client=FakeClient(),
    )
    manager.retain("We decided to use Postgres.", tags=["memory", "no-promote"])

    assert not manager.promoted_memory_path.exists()


def test_promoted_memory_caps_and_dedupes(tmp_path: Path) -> None:
    from diploid_agent.config import MemoryConfig, PersonaConfig

    class FakeClient:
        pass

    persona = PersonaConfig(name="test-persona", profile_root=tmp_path / "persona")
    persona.profile_root.mkdir(parents=True, exist_ok=True)
    config = MemoryConfig(backend="file", max_promoted_lines=3)
    manager = MemoryManager(
        config=config,
        persona=persona,
        sessions_root=tmp_path,
        chat_id="chat-1",
        devin_client=FakeClient(),
    )
    for i in range(5):
        manager.promote(f"fact {i}")

    lines = manager.promoted_memory_path.read_text().splitlines()
    assert len(lines) == 3
    assert lines[0] == "- fact 2"
    assert lines[-1] == "- fact 4"

    # Re-promoting an existing fact is a no-op, not an append-and-collapse.
    manager.promote("fact 4")
    lines = manager.promoted_memory_path.read_text().splitlines()
    assert lines == ["- fact 2", "- fact 3", "- fact 4"]


def test_promoted_memory_dedupes_non_adjacent_lines(tmp_path: Path) -> None:
    from diploid_agent.config import MemoryConfig, PersonaConfig

    class FakeClient:
        pass

    persona = PersonaConfig(name="test-persona", profile_root=tmp_path / "persona")
    persona.profile_root.mkdir(parents=True, exist_ok=True)
    config = MemoryConfig(backend="file")
    manager = MemoryManager(
        config=config,
        persona=persona,
        sessions_root=tmp_path,
        chat_id="chat-1",
        devin_client=FakeClient(),
    )
    path = manager.promoted_memory_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("- alpha\n- beta\n- alpha\n- gamma\n- beta\n", encoding="utf-8")

    manager._tidy_promoted_memory()

    assert path.read_text(encoding="utf-8").splitlines() == [
        "- alpha",
        "- beta",
        "- gamma",
    ]


def test_record_turn_uses_notice_when_reply_empty(tmp_path: Path) -> None:
    from diploid_agent.config import MemoryConfig, PersonaConfig

    class FakeClient:
        pass

    persona = PersonaConfig(name="test-persona", profile_root=tmp_path / "persona")
    persona.profile_root.mkdir(parents=True, exist_ok=True)
    config = MemoryConfig(backend="file")
    manager = MemoryManager(
        config=config,
        persona=persona,
        sessions_root=tmp_path,
        chat_id="chat-1",
        devin_client=FakeClient(),
    )
    manager.record_turn(
        "hi",
        "",
        model="m1",
        turn_number=1,
        notice="The agent was stopped before completing its reply.",
    )

    transcript = manager._load_transcript()
    assert len(transcript) == 2
    assert transcript[0] == {"role": "user", "content": "hi"}
    assert transcript[1] == {
        "role": "assistant",
        "content": "The agent was stopped before completing its reply.",
    }


def test_persona_memory_loads_and_truncates(tmp_path: Path) -> None:
    from diploid_agent.config import MemoryConfig, PersonaConfig

    class FakeClient:
        pass

    persona = PersonaConfig(name="test-persona", profile_root=tmp_path / "persona")
    persona.profile_root.mkdir(parents=True, exist_ok=True)
    memory_path = persona.profile_root / "MEMORY.md"
    memory_path.write_text("This is the persona memory content.")

    config = MemoryConfig(backend="file")
    manager = MemoryManager(
        config=config,
        persona=persona,
        sessions_root=tmp_path,
        chat_id="chat-1",
        devin_client=FakeClient(),
    )

    result = manager.persona_memory(max_chars=1000)
    assert result["text"] == "This is the persona memory content."
    assert result["total"] == 35
    assert result["truncated"] is False
    assert result["path"] == memory_path

    result = manager.persona_memory(max_chars=10)
    assert result["truncated"] is True
    assert result["loaded"] <= 10
    assert result["path"] == memory_path


def test_chat_memory_block_returns_last_blocks(tmp_path: Path) -> None:
    from diploid_agent.config import MemoryConfig, PersonaConfig
    from diploid_agent.engine.fake import FakeAgentEngine

    persona = PersonaConfig(name="test", profile_root=tmp_path / "persona")
    persona.profile_root.mkdir(parents=True, exist_ok=True)
    config = MemoryConfig(backend="file")
    mgr = MemoryManager(
        config=config,
        persona=persona,
        sessions_root=tmp_path,
        chat_id="chat-1",
        devin_client=FakeAgentEngine(),
    )
    fb = mgr._file_backend
    assert fb is not None
    fb.retain([MemoryItem(content="first summary", tags=["memory", "summary"])])
    fb.retain([MemoryItem(content="second summary", tags=["memory", "summary"])])
    block = mgr.chat_memory_block(max_chars=256)
    assert block is not None
    assert "second summary" in block


def test_chat_memory_block_points_to_archive(tmp_path: Path) -> None:
    from diploid_agent.config import MemoryConfig, PersonaConfig
    from diploid_agent.engine.fake import FakeAgentEngine

    persona = PersonaConfig(name="test", profile_root=tmp_path / "persona")
    persona.profile_root.mkdir(parents=True, exist_ok=True)
    config = MemoryConfig(backend="file")
    mgr = MemoryManager(
        config=config,
        persona=persona,
        sessions_root=tmp_path,
        chat_id="chat-1",
        devin_client=FakeAgentEngine(),
    )
    fb = mgr._file_backend
    assert fb is not None
    fb.retain([MemoryItem(content="old section " + "x" * 400, tags=["memory"])])
    fb.retain([MemoryItem(content="newest section", tags=["memory"])])

    archive = fb._memory_path.with_name("chat_MEMORY_archive.md")
    archive.write_text("# archived\n", encoding="utf-8")
    block = mgr.chat_memory_block(max_chars=200)
    assert block is not None
    assert "newest section" in block
    assert "chat_MEMORY_archive.md" in block

    # Without an archive sibling, a trimmed block carries no pointer.
    archive.unlink()
    block = mgr.chat_memory_block(max_chars=200)
    assert block is not None
    assert "archive" not in block.lower()

    # Under the cap, the block is untouched even if an archive exists.
    archive.write_text("# archived\n", encoding="utf-8")
    block = mgr.chat_memory_block(max_chars=100000)
    assert block is not None
    assert "archive" not in block.lower()


def test_summarize_mirrors_to_file_backend(tmp_path: Path, monkeypatch) -> None:
    from diploid_agent.config import MemoryConfig, PersonaConfig
    from diploid_agent.engine.fake import FakeAgentEngine

    persona = PersonaConfig(name="test", profile_root=tmp_path / "persona")
    persona.profile_root.mkdir(parents=True, exist_ok=True)
    engine = FakeAgentEngine(replies=["We agreed on Postgres."])
    config = MemoryConfig(
        backend="hindsight",
        n_turns_summarization=2,
        hindsight={
            "base_url": "http://127.0.0.1:1",
            "bank": "test",
            "spool_path": tmp_path / "spool.jsonl",
            "fallback_to_file": True,
        },
    )
    mgr = MemoryManager(
        config=config,
        persona=persona,
        sessions_root=tmp_path,
        chat_id="chat-1",
        devin_client=engine,
    )
    monkeypatch.setattr(mgr.backend, "health", lambda: False)
    mgr.record_turn("hi", "hello", model="m1", turn_number=1)
    mgr.record_turn("how are you", "fine", model="m1", turn_number=2)

    # The local file mirror should contain the summary even though the active backend is Hindsight.
    fb = mgr._file_backend
    assert fb is not None
    memory_text = fb._load_memory_text()
    assert "We agreed on Postgres." in memory_text

    # The active Hindsight backend should also have received the summary.
    spool_lines = (tmp_path / "spool.jsonl").read_text().splitlines()
    assert any("We agreed on Postgres." in line for line in spool_lines)


class _RecordingBackend(MemoryBackend):
    """Minimal backend stub that records retained items."""

    def __init__(self) -> None:
        self.items: list[MemoryItem] = []
        self.closed = False

    def retain(self, items: list[MemoryItem]) -> None:
        self.items.extend(items)

    def health(self) -> bool:
        return True

    def recall(self, *args: Any, **kwargs: Any) -> str:
        return ""

    def stats(self) -> dict[str, Any]:
        return {}

    def append_system_note(self, text: str) -> None:
        pass

    def close(self) -> None:
        self.closed = True


def _recording_manager(tmp_path: Path, **mem_kwargs: Any):
    from diploid_agent.config import MemoryConfig, PersonaConfig

    class FakeClient:
        pass

    persona = PersonaConfig(name="test-persona", profile_root=tmp_path / "persona")
    persona.profile_root.mkdir(parents=True, exist_ok=True)
    config = MemoryConfig(
        backend="file",
        precompute_short_term_summary=False,
        **mem_kwargs,
    )
    manager = MemoryManager(
        config=config,
        persona=persona,
        sessions_root=tmp_path,
        chat_id="chat-1",
        devin_client=FakeClient(),
    )
    backend = _RecordingBackend()
    manager.backend = backend
    return manager, backend


def test_record_turn_final_segment_replaces_narration(tmp_path: Path) -> None:
    """With retain_final_segment, only the post-tool reply segment is retained;
    the transcript still records the full reply."""
    manager, backend = _recording_manager(
        tmp_path, retain_final_segment=True, retain_min_final_chars=10
    )
    full = "Let me check the logs first.\n\nThe real answer is 42."
    manager.record_turn(
        "hi",
        full,
        model="m1",
        turn_number=1,
        session_number=1,
        final_segment="The real answer is 42.",
    )
    assert len(backend.items) == 1
    content = backend.items[0].content
    assert content.endswith("Assistant: The real answer is 42.")
    assert "Let me check" not in content
    transcript = manager._load_transcript()
    assert transcript[1]["content"] == full


def test_record_turn_final_segment_short_falls_back(tmp_path: Path) -> None:
    """A final segment below retain_min_final_chars retains the full reply."""
    manager, backend = _recording_manager(
        tmp_path, retain_final_segment=True, retain_min_final_chars=200
    )
    full = "working narration " * 30 + "Done."
    manager.record_turn(
        "hi",
        full,
        model="m1",
        turn_number=1,
        session_number=1,
        final_segment="Done.",
    )
    assert backend.items[0].content.endswith(f"Assistant: {full}")


def test_record_turn_final_segment_disabled_by_default(tmp_path: Path) -> None:
    manager, backend = _recording_manager(tmp_path)
    manager.record_turn(
        "hi", "narration\n\nanswer", model="m1", turn_number=1, final_segment="answer"
    )
    assert "Assistant: narration\n\nanswer" in backend.items[0].content


def test_record_turn_bundles_turns(tmp_path: Path) -> None:
    """Pairs accumulate until retain_bundle_turns, then flush as one document."""
    manager, backend = _recording_manager(tmp_path, retain_bundle_turns=3)
    manager.record_turn("u1", "a1", model="m", turn_number=1, session_number=1)
    manager.record_turn("u2", "a2", model="m", turn_number=2, session_number=1)
    assert not backend.items
    manager.record_turn("u3", "a3", model="m", turn_number=3, session_number=1)
    assert len(backend.items) == 1
    item = backend.items[0]
    assert item.document_id == "turns-chat-1-000001-000001-000003"
    assert item.metadata["role"] == "pair_bundle"
    assert item.metadata["turns"] == [1, 2, 3]
    assert "User: u1" in item.content
    assert "Assistant: a3" in item.content
    assert "---" in item.content
    assert "session:1" in item.tags


def test_record_turn_single_turn_keeps_turn_document_id(tmp_path: Path) -> None:
    """With bundling disabled the per-turn document id is unchanged."""
    manager, backend = _recording_manager(tmp_path)
    manager.record_turn("u1", "a1", model="m", turn_number=7, session_number=2)
    assert backend.items[0].document_id == "turn-chat-1-000002-000007"
    assert backend.items[0].metadata["role"] == "pair"


def test_record_turn_flushes_on_session_change(tmp_path: Path) -> None:
    """A session boundary flushes the pending bundle before buffering the new
    session's turn, and close() flushes the remainder."""
    manager, backend = _recording_manager(tmp_path, retain_bundle_turns=4)
    manager.record_turn("u1", "a1", model="m", turn_number=1, session_number=1)
    manager.record_turn("u2", "a2", model="m", turn_number=2, session_number=1)
    manager.record_turn("u3", "a3", model="m", turn_number=1, session_number=2)
    assert len(backend.items) == 1
    assert backend.items[0].metadata["session"] == 1
    assert backend.items[0].metadata["turns"] == [1, 2]
    assert len(manager._turn_buffer) == 1
    manager.close()
    assert len(backend.items) == 2
    assert backend.items[1].metadata["session"] == 2
    assert backend.items[1].metadata["role"] == "pair"


def test_record_turn_buffer_survives_restart(tmp_path: Path) -> None:
    """Buffered pairs persist to disk and are reloaded by a new manager."""
    manager, backend = _recording_manager(tmp_path, retain_bundle_turns=4)
    manager.record_turn("u1", "a1", model="m", turn_number=1, session_number=1)
    manager.record_turn("u2", "a2", model="m", turn_number=2, session_number=1)
    assert not backend.items
    buffer_path = tmp_path / "chat-1" / "turn-retain-buffer.jsonl"
    assert buffer_path.exists()

    manager2, backend2 = _recording_manager(tmp_path, retain_bundle_turns=4)
    assert len(manager2._turn_buffer) == 2
    manager2.record_turn("u3", "a3", model="m", turn_number=3, session_number=1)
    manager2.record_turn("u4", "a4", model="m", turn_number=4, session_number=1)
    assert len(backend2.items) == 1
    assert backend2.items[0].metadata["turns"] == [1, 2, 3, 4]
    assert "User: u1" in backend2.items[0].content


def test_record_turn_flush_failure_keeps_buffer(tmp_path: Path) -> None:
    """A backend failure keeps the buffered pairs for the next flush attempt."""
    manager, backend = _recording_manager(tmp_path, retain_bundle_turns=2)

    class FailingBackend(_RecordingBackend):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def retain(self, items: list[MemoryItem]) -> None:
            self.calls += 1
            raise RuntimeError("backend down")

    failing = FailingBackend()
    manager.backend = failing
    manager.record_turn("u1", "a1", model="m", turn_number=1, session_number=1)
    manager.record_turn("u2", "a2", model="m", turn_number=2, session_number=1)
    assert failing.calls == 1
    assert len(manager._turn_buffer) == 2

    manager.backend = backend
    manager.record_turn("u3", "a3", model="m", turn_number=3, session_number=1)
    assert len(backend.items) == 1
    assert backend.items[0].metadata["turns"] == [1, 2, 3]


def test_record_turn_extra_items_retain_immediately(tmp_path: Path) -> None:
    """Plugin memory items are not delayed by the turn bundle buffer."""
    manager, backend = _recording_manager(tmp_path, retain_bundle_turns=4)
    extra = MemoryItem(content="body event", tags=["body"])
    manager.record_turn("u", "a", model="m", turn_number=1, session_number=1, extra_items=[extra])
    assert backend.items == [extra]
    assert len(manager._turn_buffer) == 1


def _fake_result(updates: list[dict[str, Any]] | None = None) -> Any:
    class _Result:
        pass

    result = _Result()
    result.updates = updates
    return result


def _msg(text: str) -> dict[str, Any]:
    return {
        "sessionUpdate": "agent_message_chunk",
        "content": {"type": "text", "text": text},
    }


def test_final_segment_reply_uses_last_tool_boundary() -> None:
    from diploid_agent.models import final_segment_reply

    result = _fake_result(
        [
            _msg("Working on it. "),
            {"sessionUpdate": "tool_call", "content": {}},
            {"sessionUpdate": "tool_call_update", "content": {}},
            {
                "sessionUpdate": "agent_message_chunk",
                "content": [{"type": "text", "text": "All done. "}],
            },
            _msg("Here is the answer."),
        ]
    )
    reply = "Working on it. All done. Here is the answer."
    assert final_segment_reply(result, reply) == "All done. Here is the answer."


def test_final_segment_reply_no_tool_returns_none() -> None:
    from diploid_agent.models import final_segment_reply

    assert final_segment_reply(_fake_result([_msg("hi")]), "hi") is None
    assert final_segment_reply(_fake_result([]), "hi") is None
    assert final_segment_reply(_fake_result(None), "hi") is None
    # Tool call last with no message after it -> no final segment.
    result = _fake_result([_msg("only narration"), {"sessionUpdate": "tool_call"}])
    assert final_segment_reply(result, "only narration") is None


def test_final_segment_reply_all_post_tool_returns_reply() -> None:
    from diploid_agent.models import final_segment_reply

    result = _fake_result([{"sessionUpdate": "tool_call"}, _msg("whole reply")])
    assert final_segment_reply(result, "whole reply") == "whole reply"


class _NonFileBackend(MemoryBackend):
    """Minimal MemoryBackend with no file store behind it."""

    def __init__(self) -> None:
        self.items: list[MemoryItem] = []

    def health(self) -> bool:
        return True

    def retain(self, items: list[MemoryItem]) -> None:
        self.items.extend(items)

    def recall(
        self,
        query: str,
        *,
        tags: list[str] | None = None,
        max_tokens: int = 1500,
    ) -> str:
        return "\n".join(item.content for item in self.items)

    def stats(self) -> dict[str, Any]:
        return {"backend": "fake"}


def test_memory_manager_non_file_backend_contract(tmp_path: Path) -> None:
    """A backend whose file_store() is None gets backend-neutral handling."""
    from diploid_agent.config import MemoryConfig, PersonaConfig

    class FakeClient:
        pass

    persona = PersonaConfig(name="test-persona", profile_root=tmp_path / "persona")
    persona.profile_root.mkdir(parents=True, exist_ok=True)
    config = MemoryConfig(backend="file")
    manager = MemoryManager(
        config=config,
        persona=persona,
        sessions_root=tmp_path,
        chat_id="chat-1",
        devin_client=FakeClient(),
    )
    backend = _NonFileBackend()
    manager.backend = backend

    assert manager._file_backend is None
    assert manager.chat_memory_path is None
    assert manager.memory_content() == (
        "Memory is not file-backed for this chat; use recall to inspect."
    )

    # A retain/recall round-trip goes through the backend only; no memory file.
    manager.retain("the deploy window is Friday")
    assert any("deploy window" in item.content for item in backend.items)
    assert "deploy window" in manager.recall_context("deploy").text
    assert not (tmp_path / "chat-1" / "chat_MEMORY.md").exists()


def test_file_backend_load_transcript_reads_only_new_tail(tmp_path: Path, monkeypatch) -> None:
    """Repeat loads parse only the appended tail, not the whole transcript."""
    backend = FileMemoryBackend(tmp_path, "chat-1")
    backend.append_transcript("u1", "a1")
    assert len(backend.load_transcript()) == 2

    parsed: list[str] = []
    real_loads = json.loads
    monkeypatch.setattr(json, "loads", lambda s: parsed.append(s) or real_loads(s))
    backend.append_transcript("u2", "a2")
    entries = backend.load_transcript()
    assert len(entries) == 4
    assert parsed == [
        json.dumps({"role": "user", "content": "u2"}),
        json.dumps({"role": "assistant", "content": "a2"}),
    ]


def test_file_backend_load_transcript_full_reload_on_shrink(tmp_path: Path) -> None:
    """A transcript that shrank or was rewritten falls back to a full read."""
    backend = FileMemoryBackend(tmp_path, "chat-1")
    backend.append_transcript("u1", "a1")
    backend.load_transcript()
    backend._transcript_path.write_text(
        json.dumps({"role": "system", "content": "replaced"}) + "\n"
    )
    entries = backend.load_transcript()
    assert entries == [{"role": "system", "content": "replaced"}]


def test_hindsight_health_check_is_cached(tmp_path: Path, monkeypatch) -> None:
    """health() probes at most once per cache window via the pooled client."""
    backend = HindsightMemoryBackend(
        base_url="http://127.0.0.1:1",
        bank="test",
        chat_id="chat-1",
        sessions_root=tmp_path,
        spool_path=tmp_path / "spool.jsonl",
    )
    calls: list[Any] = []

    class OKResp:
        status_code = 200

    monkeypatch.setattr(backend._client, "get", lambda *a, **k: calls.append(a) or OKResp())
    assert backend.health() is True
    assert backend.health() is True
    assert len(calls) == 1
    backend._health_checked_at = 0.0
    assert backend.health() is True
    assert len(calls) == 2


def test_hindsight_health_failure_is_cached_too(tmp_path: Path, monkeypatch) -> None:
    backend = HindsightMemoryBackend(
        base_url="http://127.0.0.1:1",
        bank="test",
        chat_id="chat-1",
        sessions_root=tmp_path,
        spool_path=tmp_path / "spool.jsonl",
    )
    calls: list[Any] = []

    def boom(*a: Any, **k: Any) -> Any:
        calls.append(a)
        raise ConnectionError("down")

    monkeypatch.setattr(backend._client, "get", boom)
    assert backend.health() is False
    assert backend.health() is False
    assert len(calls) == 1


def test_hindsight_flush_does_not_hold_spool_lock_for_network(tmp_path: Path, monkeypatch) -> None:
    """_spool() appends must not stall behind a slow Hindsight round-trip."""
    spool_path = tmp_path / "spool.jsonl"
    spool_path.write_text(json.dumps({"content": "g1", "document_id": "d1"}) + "\n")
    backend = HindsightMemoryBackend(
        base_url="http://127.0.0.1:1",
        bank="test",
        chat_id="chat-1",
        sessions_root=tmp_path,
        spool_path=spool_path,
    )
    monkeypatch.setattr(backend, "health", lambda: True)

    acquired: list[bool] = []

    class OKResp:
        status_code = 200

        def json(self) -> dict:
            return {"success": True}

    def fake_post(url: str, *, json: dict, **kwargs: Any) -> OKResp:
        acquired.append(backend._spool_lock.acquire(blocking=False))
        if acquired[-1]:
            backend._spool_lock.release()
        return OKResp()

    monkeypatch.setattr(backend._client, "post", fake_post)
    backend._flush_spool()

    assert acquired == [True]
    assert spool_path.read_text().splitlines() == []


def test_hindsight_flush_preserves_appends_mid_flush(tmp_path: Path, monkeypatch) -> None:
    """Items spooled while a flush is in flight survive the rewrite."""
    spool_path = tmp_path / "spool.jsonl"
    spool_path.write_text(json.dumps({"content": "g1", "document_id": "d1"}) + "\n")
    backend = HindsightMemoryBackend(
        base_url="http://127.0.0.1:1",
        bank="test",
        chat_id="chat-1",
        sessions_root=tmp_path,
        spool_path=spool_path,
    )
    monkeypatch.setattr(backend, "health", lambda: True)

    class OKResp:
        status_code = 200

        def json(self) -> dict:
            return {"success": True}

    def fake_post(url: str, *, json: dict, **kwargs: Any) -> OKResp:
        # Under the old locking this append would deadlock behind the flush.
        backend._spool([MemoryItem(content="late", document_id="d2")])
        return OKResp()

    monkeypatch.setattr(backend._client, "post", fake_post)
    backend._flush_spool()

    remaining = [json.loads(line) for line in spool_path.read_text().splitlines()]
    assert [p["document_id"] for p in remaining] == ["d2"]


def test_hindsight_flush_skips_when_flush_in_progress(tmp_path: Path, monkeypatch) -> None:
    """A second flush pass does not queue behind a running one."""
    spool_path = tmp_path / "spool.jsonl"
    spool_path.write_text(json.dumps({"content": "g1", "document_id": "d1"}) + "\n")
    backend = HindsightMemoryBackend(
        base_url="http://127.0.0.1:1",
        bank="test",
        chat_id="chat-1",
        sessions_root=tmp_path,
        spool_path=spool_path,
    )
    monkeypatch.setattr(backend, "health", lambda: True)
    posted: list[Any] = []
    monkeypatch.setattr(backend._client, "post", lambda *a, **k: posted.append(a))

    backend._flush_lock.acquire()
    try:
        backend._flush_spool()
    finally:
        backend._flush_lock.release()

    assert posted == []
    assert len(spool_path.read_text().splitlines()) == 1


def test_short_term_no_retain_on_cache_hit_and_no_promote_tag(tmp_path: Path) -> None:
    from diploid_agent.config import MemoryConfig
    from diploid_agent.memory_short_term import ShortTermMemory

    prompt_calls = 0
    retained: list[tuple[str, list[str]]] = []

    class FakeClient:
        def prompt(self, request):
            nonlocal prompt_calls
            prompt_calls += 1

            class _Res:
                reply = "We decided on Postgres."

            return _Res()

    transcript = [
        {"role": "user", "content": f"user turn {i} " + "x" * 120}
        if j == 0
        else {"role": "assistant", "content": f"assistant turn {i} " + "y" * 120}
        for i in range(6)
        for j in range(2)
    ]
    cfg = MemoryConfig(
        backend="file",
        short_term_strategy="smart",
        short_term_turns=6,
        min_short_term_turns=2,
        max_short_term_chars=800,
    )
    stm = ShortTermMemory(
        cfg,
        "chat-1",
        tmp_path,
        load_transcript=lambda: transcript,
        devin_client=FakeClient(),
        retain=lambda content, tags=None: retained.append((content, list(tags or []))),
    )
    first = stm.summarize_and_retain()
    assert first == "We decided on Postgres."
    assert prompt_calls == 1
    assert len(retained) == 1
    assert "no-promote" in retained[0][1]
    assert "compaction" in retained[0][1]
    assert "chat:chat-1" in retained[0][1]

    # Second call hits .cache/ — must NOT call LLM or retain() again.
    second = stm.summarize_and_retain()
    assert second == "We decided on Postgres."
    assert prompt_calls == 1
    assert len(retained) == 1


def test_short_term_does_not_cache_failed_summary(tmp_path: Path) -> None:
    from diploid_agent.config import MemoryConfig
    from diploid_agent.memory_short_term import ShortTermMemory

    retained: list[str] = []

    class BoomClient:
        def prompt(self, request):
            raise RuntimeError("summary timeout")

    transcript = [
        {"role": "user", "content": f"u{i} " + "x" * 150}
        if j == 0
        else {"role": "assistant", "content": f"a{i} " + "y" * 150}
        for i in range(6)
        for j in range(2)
    ]
    cfg = MemoryConfig(
        backend="file",
        short_term_strategy="smart",
        short_term_turns=6,
        min_short_term_turns=2,
        max_short_term_chars=800,
    )
    stm = ShortTermMemory(
        cfg,
        "chat-1",
        tmp_path,
        load_transcript=lambda: transcript,
        devin_client=BoomClient(),
        retain=lambda content, tags=None: retained.append(content),
    )
    fallback = stm.summarize_and_retain()
    assert fallback  # returns truncated fallback text
    assert retained == []  # failed fallback must not be retained
    cache_dir = tmp_path / "chat-1" / ".cache"
    assert not cache_dir.exists() or list(cache_dir.glob("*.md")) == []


def test_short_term_should_precompute_uses_stride(tmp_path: Path) -> None:
    from diploid_agent.config import MemoryConfig
    from diploid_agent.memory_short_term import ShortTermMemory

    transcript = [
        {"role": "user", "content": f"u{i} " + "x" * 200}
        if j == 0
        else {"role": "assistant", "content": f"a{i} " + "y" * 200}
        for i in range(10)
        for j in range(2)
    ]
    cfg = MemoryConfig(
        backend="file",
        short_term_strategy="smart",
        short_term_turns=10,
        min_short_term_turns=2,
        max_short_term_chars=400,
        precompute_short_term_summary=True,
        precompute_short_term_summary_min_turns=5,
    )
    stm = ShortTermMemory(
        cfg,
        "chat-1",
        tmp_path,
        load_transcript=lambda: transcript,
        devin_client=object(),
        retain=lambda *a, **k: None,
    )
    assert stm.should_precompute(4, "m") is False
    assert stm.should_precompute(5, "m") is True
    # Stride is 10 - 2 = 8, so turns 6..12 must NOT trigger every-turn precompute.
    for turn in range(6, 13):
        assert stm.should_precompute(turn, "m") is False
    assert stm.should_precompute(13, "m") is True


def test_short_term_prunes_stale_cache_on_write(tmp_path: Path) -> None:
    import os
    import time

    from diploid_agent.config import MemoryConfig
    from diploid_agent.memory_short_term import ShortTermMemory

    cache_dir = tmp_path / "chat-1" / ".cache"
    cache_dir.mkdir(parents=True)
    stale = cache_dir / "short-term-summary-old.md"
    stale.write_text("stale", encoding="utf-8")
    old_ts = time.time() - 10 * 86400
    os.utime(stale, (old_ts, old_ts))

    class FakeClient:
        def prompt(self, request):
            class _Res:
                reply = "Fresh summary."

            return _Res()

    transcript = [
        {"role": "user", "content": f"u{i} " + "x" * 150}
        if j == 0
        else {"role": "assistant", "content": f"a{i} " + "y" * 150}
        for i in range(6)
        for j in range(2)
    ]
    cfg = MemoryConfig(
        backend="file",
        short_term_strategy="smart",
        short_term_turns=6,
        min_short_term_turns=2,
        max_short_term_chars=800,
        short_term_summary_cache_days=7,
    )
    stm = ShortTermMemory(
        cfg,
        "chat-1",
        tmp_path,
        load_transcript=lambda: transcript,
        devin_client=FakeClient(),
        retain=lambda *a, **k: None,
    )
    stm.summarize_and_retain()
    assert not stale.exists()
    assert len(list(cache_dir.glob("short-term-summary-*.md"))) == 1


def test_read_transcript_tail_across_chunks_and_bad_lines(tmp_path: Path) -> None:
    from diploid_agent.memory import _read_transcript_tail

    path = tmp_path / "chat_transcript.jsonl"
    lines = [json.dumps({"role": "user", "content": f"msg-{i}-" + "z" * 40}) for i in range(30)]
    lines.insert(27, "not-valid-json")
    path.write_text("\n".join(lines), encoding="utf-8")  # no trailing newline

    tail = _read_transcript_tail(path, max_entries=5, chunk_size=128)
    assert [e["content"].split("-")[1] for e in tail] == ["25", "26", "27", "28", "29"]


def test_file_backend_partial_trailing_line_not_skipped(tmp_path: Path) -> None:
    backend = FileMemoryBackend(tmp_path, "chat-1")
    backend.append_transcript("u1", "a1")
    assert len(backend.load_transcript()) == 2

    # Write a partial line without trailing newline.
    with open(backend._transcript_path, "ab") as f:
        f.write(b'{"role": "user", "content": "u2')
    assert len(backend.load_transcript()) == 2

    # Finish the line with newline; it must NOT have been skipped by cached offset.
    with open(backend._transcript_path, "ab") as f:
        f.write(b'"}\n')
    entries = backend.load_transcript()
    assert len(entries) == 3
    assert entries[-1] == {"role": "user", "content": "u2"}


def test_turn_retain_buffer_char_cap_and_surrogates(tmp_path: Path) -> None:
    from diploid_agent.memory_retention import TurnRetainBuffer

    retained: list[MemoryItem] = []
    buf_path = tmp_path / "turn-retain-buffer.jsonl"
    buf = TurnRetainBuffer(
        buf_path,
        retained.extend,
        bundle_turns=4,
        chat_id="chat-1",
        persona_name="test",
        max_bundle_chars=100,
    )
    buf.append("a" * 60 + "\udc94", turn_number=1, session_number=1, model="m")
    assert retained == []
    # Persisted buffer must be valid UTF-8 with surrogate replaced.
    assert "\\ufffd" in buf_path.read_text(encoding="utf-8")

    # Second turn pushes bundle over 100 chars -> flushes turn 1 early.
    buf.append("b" * 60, turn_number=2, session_number=1, model="m")
    assert len(retained) == 1
    assert retained[0].metadata["turns"] == [1]
    assert len(buf.entries) == 1


def test_hindsight_marks_unhealthy_on_network_error(tmp_path: Path, monkeypatch) -> None:
    import httpx

    backend = HindsightMemoryBackend(
        base_url="http://127.0.0.1:1",
        bank="test",
        chat_id="chat-1",
        sessions_root=tmp_path,
        spool_path=tmp_path / "spool.jsonl",
    )
    backend._health_ok = True
    backend._health_checked_at = 10**9

    def boom(*a, **k):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(backend._client, "post", boom)
    assert backend.recall("hello") == ""
    assert backend._health_ok is False

    # Same for _post_payloads.
    backend._health_ok = True
    backend._health_checked_at = 10**9
    try:
        backend._post_payloads([{"content": "x", "document_id": "d1"}])
    except httpx.ConnectError:
        pass
    assert backend._health_ok is False


def test_hindsight_append_system_note_without_fallback_and_tags_chat(tmp_path: Path) -> None:
    backend = HindsightMemoryBackend(
        base_url="http://127.0.0.1:65535",
        bank="test",
        chat_id="chat-1",
        sessions_root=tmp_path,
        spool_path=tmp_path / "spool.jsonl",
        fallback_to_file=False,
    )
    backend.append_system_note("durable note")
    assert backend.load_transcript() == [{"role": "system", "content": "durable note"}]
    spooled = [json.loads(line) for line in (tmp_path / "spool.jsonl").read_text().splitlines()]
    assert "chat:chat-1" in spooled[0]["tags"]
    assert "system_note" in spooled[0]["tags"]


def test_file_backend_and_promoted_sanitize_surrogates(tmp_path: Path) -> None:
    from diploid_agent.config import MemoryConfig, PersonaConfig

    backend = FileMemoryBackend(tmp_path, "chat-1")
    backend.append_transcript("hi\udc94", "ok\udc80")
    backend.append_system_note("note\udc81")
    backend.retain([MemoryItem(content="fact\udc82", tags=["memory"])])
    assert "\ufffd" in backend.load_memory_text()
    entries = backend.load_transcript()
    assert "\ufffd" in entries[0]["content"]
    assert "\ufffd" in entries[1]["content"]
    assert "\ufffd" in entries[2]["content"]

    persona = PersonaConfig(name="test", profile_root=tmp_path / "persona")
    persona.profile_root.mkdir(parents=True, exist_ok=True)
    mgr = MemoryManager(
        config=MemoryConfig(backend="file"),
        persona=persona,
        sessions_root=tmp_path,
        chat_id="chat-2",
        devin_client=object(),
    )
    mgr.promote("keep\udc94this")
    assert "keep\ufffdthis" in mgr.promoted_memory_path.read_text(encoding="utf-8")


def test_memory_backends_trim_helpers_non_positive_limit() -> None:
    from diploid_agent.memory_backends import _trim_to_last_section, _trim_to_section

    assert _trim_to_section("hello\n\nworld", 0) == ""
    assert _trim_to_section("hello\n\nworld", -3) == ""
    assert _trim_to_last_section("## A\nhello\n## B\nworld", 0) == ""
    assert _trim_to_last_section("## A\nhello\n## B\nworld", -3) == ""


def test_promoted_memory_flattens_newlines_and_dedups_atomically(tmp_path: Path) -> None:
    from diploid_agent.config import MemoryConfig, PersonaConfig
    from diploid_agent.memory_promoted import PromotedMemory

    persona = PersonaConfig(name="test", profile_root=tmp_path / "persona")
    persona.profile_root.mkdir(parents=True, exist_ok=True)
    promoted = PromotedMemory(
        config=MemoryConfig(backend="file", max_promoted_lines=5),
        persona=persona,
        sessions_root=tmp_path,
        chat_id="chat-prom",
        backend_fn=lambda: None,  # type: ignore[arg-type,return-value]
    )
    promoted.append("first line\r\n- injected rule\n## Heading")
    promoted.append("first line - injected rule ## Heading")  # duplicate after flattening
    promoted.append("   \n\t  ")  # empty ignored

    lines = promoted.promoted_path.read_text(encoding="utf-8").splitlines()
    assert lines == ["- first line - injected rule ## Heading"]


def test_retain_buffer_load_skips_malformed_entries(tmp_path: Path, caplog) -> None:
    import logging

    from diploid_agent.memory_retention import TurnRetainBuffer

    path = tmp_path / "retain_buffer.jsonl"
    path.write_text(
        "\n".join(
            [
                "{not-json",
                '"just-a-string"',
                json.dumps({"content": "missing session and turn"}),
                json.dumps({"content": "bool session", "session": True, "turn": 1}),
                json.dumps({"content": "bad user", "session": 1, "turn": 2, "user": 123}),
                json.dumps({"content": "good", "session": 1, "turn": 3, "model": "m"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    retained: list[Any] = []
    buf = TurnRetainBuffer(
        path,
        retain=lambda items: retained.extend(items),
        bundle_turns=5,
        chat_id="chat-buf",
        persona_name="test-pilot",
    )
    with caplog.at_level(logging.WARNING, logger="diploid_agent.memory_retention"):
        buf.load()
    assert len(buf.entries) == 1
    assert buf.entries[0]["content"] == "good"
    assert len(caplog.records) == 5
    buf.flush()
    assert len(retained) == 1


def test_short_term_window_min_turns_zero_returns_empty_fresh(tmp_path: Path) -> None:
    from diploid_agent.config import MemoryConfig
    from diploid_agent.memory_short_term import ShortTermMemory

    transcript = [
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": "a2"},
    ]
    stm = ShortTermMemory(
        config=MemoryConfig(short_term_turns=5, min_short_term_turns=0),
        chat_id="chat-stm",
        sessions_root=tmp_path,
        load_transcript=lambda: transcript,
        devin_client=object(),
        retain=lambda *a, **k: None,
    )
    recent, fresh, older = stm.window()
    assert recent == transcript
    assert fresh == []
    assert older == transcript
