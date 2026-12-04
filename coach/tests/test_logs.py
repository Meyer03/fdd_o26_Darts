import dataclasses
import json
import threading
from pathlib import Path

import numpy as np
import pytest

from coach.config import config_hash, load_config
from coach.logs import Session, to_jsonable

COMMON = {"schema_version", "session_id", "ts", "t_mono_ms", "event"}


@pytest.fixture
def files(tmp_path):
    cfg = tmp_path / "config.toml"
    cfg.write_text('[camera]\nwidth = 1280\nname = "cam"\n', encoding="utf-8")
    rules = tmp_path / "rules.toml"
    rules.write_text("rules_version = 3\nrules = []\n", encoding="utf-8")
    return cfg, rules


@pytest.fixture
def session(tmp_path, files):
    s = Session(tmp_path / "logs", *files)
    yield s
    s.close()


def read_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_every_line_is_valid_json_with_common_fields(session):
    session.emit("throws", "probe", a=float("nan"), b=np.inf, c=np.float32("-inf"))
    session.emit("diagnostics", "other", x=1)
    session.close()
    for name in ("diagnostics.jsonl", "throws.jsonl"):
        lines = read_lines(session.dir / name)
        assert lines
        for rec in lines:
            assert COMMON <= set(rec)
            assert rec["schema_version"] == 1
            assert rec["session_id"] == session.session_id
            assert isinstance(rec["t_mono_ms"], int)
            assert rec["ts"][-6] in "+-"  # offset de zona horaria
    rec = read_lines(session.dir / "throws.jsonl")[0]
    assert rec["event"] == "probe"
    assert rec["a"] is None and rec["b"] is None and rec["c"] is None


def test_session_start_contains_full_config_and_snapshot_exists(session, files):
    cfg_path, rules_path = files
    session.close()
    first = read_lines(session.dir / "diagnostics.jsonl")[0]
    assert first["event"] == "session_start"
    cfg = load_config(cfg_path)
    rules = load_config(rules_path)
    assert first["config"] == cfg
    assert first["config_hash"] == config_hash(cfg)
    assert first["rules"] == rules
    assert first["rules_version"] == 3
    assert first["rules_hash"] == config_hash(rules)
    assert set(first["versions"]) == {"python", "mediapipe", "numpy", "opencv", "pygame"}
    assert str(cfg_path) not in json.dumps(first)
    assert (session.dir / "config.snapshot.toml").read_bytes() == cfg_path.read_bytes()
    assert (session.dir / "rules.snapshot.toml").read_bytes() == rules_path.read_bytes()


def test_writer_error_is_reported_not_silent(session, monkeypatch, capsys):
    assert session.drain()
    capsys.readouterr()

    def boom(self, stream, line):
        raise OSError("disco lleno")

    monkeypatch.setattr(Session, "_write_line", boom)
    session.emit("throws", "x", a=1)
    assert session.drain()
    h = session.health()
    assert h["ok"] is False
    assert h["errors"] >= 1
    assert "disco lleno" in h["last_error"]
    assert "disco lleno" in capsys.readouterr().err
    session.emit("throws", "y", a=2)  # no lanza
    assert session.drain()
    assert session.health()["errors"] >= 2


def test_unserializable_object_is_reported(session, capsys):
    assert session.drain()
    capsys.readouterr()
    session.emit("throws", "x", bad=object())
    assert session.drain()
    assert session.health()["ok"] is False
    assert capsys.readouterr().err


def test_flush_per_line(session):
    session.emit("throws", "x", n=1)
    assert session.drain()
    assert len(read_lines(session.dir / "throws.jsonl")) == 1  # antes de close()
    assert session.health() == {"ok": True, "errors": 0, "last_error": None, "queued": 0}


def test_common_field_collision_raises(session):
    with pytest.raises(ValueError):
        session.emit("throws", "x", ts=1)
    with pytest.raises(ValueError):
        session.emit("throws", "x", event="otro")


def test_close_idempotent_and_emit_after_close_counts_error(session, capsys):
    session.close()
    session.close()
    capsys.readouterr()
    session.emit("throws", "late")
    assert session.health()["ok"] is False
    assert session.health()["errors"] == 1
    assert capsys.readouterr().err


def test_session_id_collision_gets_suffix(tmp_path, files, monkeypatch):
    monkeypatch.setattr("coach.logs._session_base", lambda: "20260101-000000")
    a = Session(tmp_path / "logs", *files)
    b = Session(tmp_path / "logs", *files)
    c = Session(tmp_path / "logs", *files)
    try:
        assert a.session_id == "20260101-000000"
        assert b.session_id == a.session_id + "-2"
        assert c.session_id == a.session_id + "-3"
        assert b.dir.exists()
    finally:
        a.close()
        b.close()
        c.close()


def test_emit_snapshots_mutable_values(session):
    frames = [{"x": 1}, {"x": 2}]
    arr = np.array([1.0, 2.0])
    session.emit("recording", "block", frames=frames, arr=arr)
    frames.clear()
    arr[:] = 99.0
    assert session.drain()
    rec = read_lines(session.dir / "recording.jsonl")[0]
    assert rec["frames"] == [{"x": 1}, {"x": 2}]
    assert rec["arr"] == [1.0, 2.0]


def test_missing_config_raises_and_leaves_no_thread(tmp_path, files):
    before = [t.name for t in threading.enumerate() if t.name == "coach-log-writer"]
    with pytest.raises(FileNotFoundError):
        Session(tmp_path / "logs", tmp_path / "no_existe.toml", files[1])
    after = [t.name for t in threading.enumerate() if t.name == "coach-log-writer"]
    assert after == before


def test_broken_stderr_does_not_kill_writer(session, monkeypatch):
    class Broken:
        def write(self, *_):
            raise ValueError("closed")

        def flush(self):
            raise ValueError("closed")

    session.drain()
    monkeypatch.setattr("sys.stderr", Broken())
    session.emit("throws", "x", bad=object())
    assert session.drain()
    assert session.health()["errors"] == 1
    monkeypatch.undo()
    session.emit("throws", "ok")
    assert session.drain()
    assert len(read_lines(session.dir / "throws.jsonl")) == 1


@dataclasses.dataclass
class P:
    x: float
    y: tuple


def test_to_jsonable():
    out = to_jsonable(
        {
            "arr": np.array([1.0, np.nan, np.inf]),
            "f": np.float32("inf"),
            "i": np.int64(3),
            "dc": P(np.nan, (1, 2)),
            "nest": {"t": (1, {"a": float("-inf")}), "p": Path("a/b")},
            "s": {5},
        }
    )
    assert out == {
        "arr": [1.0, None, None],
        "f": None,
        "i": 3,
        "dc": {"x": None, "y": [1, 2]},
        "nest": {"t": [1, {"a": None}], "p": "a/b"},
        "s": [5],
    }
    json.dumps(out, allow_nan=False)
