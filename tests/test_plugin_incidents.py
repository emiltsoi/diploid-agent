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
