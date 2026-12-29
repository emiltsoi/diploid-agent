"""Tests for the offline-first agy ACP probe harness."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

from probes.agy_acp_probe import (
    StdioAcpProbe,
    _canonical_sha,
    fixture_command,
    run_smoke_probe,
    sanitize,
)


def test_probe_fixture_emits_sanitized_capability_evidence(tmp_path: Path) -> None:
    output = tmp_path / "probe.json"

    evidence = run_smoke_probe(fixture_command(), output)

    assert output.exists()
    persisted = json.loads(output.read_text())
    assert persisted["schema"] == "agy-acp-probe/v1"
    assert persisted["fixture_only"] is True
    assert evidence["capabilities"]["protocol_version"] == 1
    assert evidence["capabilities"]["inline_mcp_payload_accepted"] is True
    assert "model" in evidence["capabilities"]["session_config_option_ids"]
    matrix = evidence["capability_matrix"]
    assert matrix["schema"] == "agy-acp-capability-matrix/v1"
    assert matrix["substrate"]["name"] == "fixture-acp"
    assert {row["status"] for row in matrix["rows"]} == {"observed"}
    assert {row["id"] for row in matrix["rows"]} >= {
        "acp.initialize.protocol_version",
        "acp.session.new",
        "acp.mcp.inline_stdio_payload",
        "acp.session.prompt",
    }
    schema = json.loads(Path("probes/schemas/agy-acp-capability-matrix.schema.json").read_text())
    assert schema["properties"]["schema"]["const"] == matrix["schema"]
    assert (
        matrix["rows"][0]["status"]
        in schema["properties"]["rows"]["items"]["properties"]["status"]["enum"]
    )
    assert evidence["transcript_sha256"] == _canonical_sha(evidence["transcript"])
    assert "fixture-secret" not in output.read_text()
    assert "<redacted>" in output.read_text()


def test_probe_sanitizer_redacts_sensitive_nested_values_and_home() -> None:
    home = str(Path.home())
    value = {
        "token": "secret-value",
        "nested": [{"authorization": "Bearer secret"}, {"path": f"{home}/scratch"}],
        "env": [{"name": "SAFE", "value": "visible"}],
    }

    clean = sanitize(value)

    assert clean["token"] == "<redacted>"
    assert clean["nested"][0]["authorization"] == "<redacted>"
    assert clean["nested"][1]["path"] == "<HOME>/scratch"
    assert clean["env"][0]["value"] == "visible"
    assert "secret-value" not in json.dumps(clean)


def test_probe_times_out_on_hung_stdout(tmp_path: Path) -> None:
    cmd = [sys.executable, "-c", "import time; time.sleep(10)"]
    start = time.monotonic()
    with (
        StdioAcpProbe(cmd, tmp_path, timeout=0.3) as probe,
        pytest.raises(TimeoutError, match="timed out waiting for initialize"),
    ):
        probe.request("initialize")
    elapsed = time.monotonic() - start
    assert elapsed < 3.0


def test_probe_drains_large_stderr_without_deadlock(tmp_path: Path) -> None:
    script = (
        "import json, sys; "
        "sys.stderr.write('x' * 262144); sys.stderr.flush(); "
        "req = json.loads(sys.stdin.readline()); "
        "print(json.dumps({'jsonrpc': '2.0', 'id': req['id'], 'result': {'ok': True}}), flush=True)"
    )
    cmd = [sys.executable, "-c", script]
    with StdioAcpProbe(cmd, tmp_path, timeout=5.0) as probe:
        result = probe.request("initialize")
        returncode, stderr = probe.close_process()
    assert result == {"ok": True}
    assert returncode == 0
    assert len(stderr) == 262144
