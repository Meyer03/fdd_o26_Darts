import json
import re
from datetime import datetime, timezone

from dartscore.eventlog import SCHEMA_VERSION, EventLog, new_session_id, write_current_session


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def test_session_id_format():
    assert new_session_id(datetime(2026, 12, 3, 9, 5, 7)) == "20261203-090507"


def test_emit_buffers_until_flush(tmp_path):
    path = tmp_path / "s" / "diagnostics.jsonl"
    log = EventLog(path, "sid")
    log.emit("startup", python="3.12")
    assert lines(path) == []
    log.flush()
    assert len(lines(path)) == 1
    log.flush()  # sin pendientes no duplica
    assert len(lines(path)) == 1
    log.close()


def test_line_has_common_fields(tmp_path):
    path = tmp_path / "d.jsonl"
    log = EventLog(path, "sid", clock_ns=lambda: 7_500_000, now=lambda: datetime(2026, 12, 3, tzinfo=timezone.utc))
    log.emit("startup", latency_ms=3)
    log.close()
    (rec,) = lines(path)
    assert rec["schema_version"] == SCHEMA_VERSION
    assert rec["session_id"] == "sid"
    assert re.search(r"[+-]\d\d:\d\d$", rec["ts"])
    assert rec["t_mono_ms"] == 7
    assert rec["event"] == "startup" and rec["latency_ms"] == 3


def test_t_mono_override(tmp_path):
    path = tmp_path / "d.jsonl"
    log = EventLog(path, "sid", clock_ns=lambda: 999_000_000)
    log.emit("dart_scored", t_mono_ns=5_000_000)
    log.close()
    assert lines(path)[0]["t_mono_ms"] == 5


def test_current_session_pointer(tmp_path):
    darts = tmp_path / "20261203-090507" / "darts.jsonl"
    p = write_current_session(tmp_path, "20261203-090507", darts)
    assert p == tmp_path / "current_session.json"
    data = json.loads(p.read_text())
    assert data["schema_version"] == SCHEMA_VERSION
    assert data["session_id"] == "20261203-090507"
    assert data["darts_path"] == str(darts.resolve())
    assert "started_at" in data
    # Una sesión nueva reemplaza el puntero y no deja temporales.
    write_current_session(tmp_path, "otra", tmp_path / "otra" / "darts.jsonl")
    assert json.loads(p.read_text())["session_id"] == "otra"
    assert [x.name for x in tmp_path.iterdir()] == ["current_session.json"]


def test_appends_across_instances(tmp_path):
    path = tmp_path / "d.jsonl"
    for _ in range(2):
        log = EventLog(path, "sid")
        log.emit("x")
        log.close()
    assert len(lines(path)) == 2
