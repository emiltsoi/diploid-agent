import os
from pathlib import Path

from diploid_agent.config import PluginConfig
from diploid_agent.plugin_incidents import PluginIncidentStore
from diploid_agent.plugins.manager import PluginManager


def test_incident_store_records_and_retrieves(tmp_path: Path) -> None:
    store = PluginIncidentStore(tmp_path / "incidents.jsonl")
    store.record(plugin="p1", phase="start", error="boom")
    assert len(store.recent()) == 1
    assert store.recent()[0]["plugin"] == "p1"


def test_manager_records_incident_on_failed_start(tmp_path: Path) -> None:
    store = PluginIncidentStore(tmp_path / "incidents.jsonl")
    bad = PluginConfig(name="bad", enabled=True, module="definitely.not.a.module")
    pm = PluginManager(
        plugins=[bad],
        sessions_root=tmp_path,
        instance_id="i1",
        instance_started_at=0.0,
        incident_store=store,
    )
    pm._get_or_create("c1", bad)
    assert any(i["plugin"] == "bad" for i in store.recent())


def test_incident_store_fsyncs_evidence_writes(tmp_path: Path, monkeypatch) -> None:
    store = PluginIncidentStore(tmp_path / "incidents.jsonl")
    fsynced: list[int] = []
    real_fsync = os.fsync

    def spy_fsync(fd: int) -> None:
        fsynced.append(fd)
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", spy_fsync)
    store.record(
        plugin="p1", phase="restart_continuation", error="witness", action="no_continuation"
    )
    assert fsynced


def test_record_if_absent_is_deterministic(tmp_path: Path) -> None:
    store = PluginIncidentStore(tmp_path / "incidents.jsonl")
    first, created = store.record_if_absent(
        "logical-1", plugin="self_management", phase="restart_continuation", error="boom"
    )
    second, created_second = store.record_if_absent(
        "logical-1", plugin="self_management", phase="restart_continuation", error="boom again"
    )
    assert created is True
    assert created_second is False
    assert first.id == second.id == "logical-1"
    assert len(store.recent()) == 1


def test_recent_skips_malformed_and_blank_lines(tmp_path: Path) -> None:
    path = tmp_path / "incidents.jsonl"
    path.write_text(
        '\n{not-json}\n"just-a-string"\n{"id":"1","ts":1.0,"plugin":"p1","chat_id":"","phase":"h","error":"e","action":""}\n\n',
        encoding="utf-8",
    )
    store = PluginIncidentStore(path)
    rows = store.recent()
    assert len(rows) == 1
    assert rows[0]["plugin"] == "p1"


def test_for_plugin_filters_before_limit(tmp_path: Path) -> None:
    store = PluginIncidentStore(tmp_path / "incidents.jsonl")
    store.record(plugin="quiet", phase="health", error="needle")
    for i in range(10):
        store.record(plugin="noisy", phase="health", error=f"spam-{i}")
    rows = store.for_plugin("quiet", limit=3)
    assert len(rows) == 1
    assert rows[0]["error"] == "needle"


def test_incident_store_rotates_on_max_bytes(tmp_path: Path) -> None:
    path = tmp_path / "incidents.jsonl"
    store = PluginIncidentStore(path, max_bytes=200)
    for i in range(10):
        store.record(plugin="p1", phase="health", error=f"error-payload-{i}-" + "x" * 40)
    rotated = tmp_path / "incidents.jsonl.1"
    assert rotated.exists()
    assert path.exists()


def test_incident_store_concurrent_record_integrity(tmp_path: Path) -> None:
    import threading

    store = PluginIncidentStore(tmp_path / "incidents.jsonl")
    errors: list[Exception] = []

    def _worker(tid: int) -> None:
        try:
            for i in range(15):
                store.record(plugin=f"p{tid}", phase="health", error=f"e-{i}")
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(t,)) for t in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert len(store.recent(limit=200)) == 60
