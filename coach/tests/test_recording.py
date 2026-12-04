"""Modo grabación: bloques de ~1 s, ida y vuelta sin pérdida y carga desde .jsonl / .jsonl.gz."""

import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from coach.logs import Session
from coach.recording import Recorder, load_recording
from coach.types import FrameSample

COACH_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = COACH_DIR / "config.toml"
RULES_PATH = COACH_DIR / "rules.toml"


@pytest.fixture
def session(tmp_path):
    s = Session(tmp_path / "logs", CONFIG_PATH, RULES_PATH)
    yield s
    s.close()


def rec_path(session) -> Path:
    return session.dir / "recording.jsonl"


def lines(session) -> list[dict]:
    session.drain()
    path = rec_path(session)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def sample(t: int, value: float = 0.5, width: int = 1280, height: int = 720) -> FrameSample:
    return FrameSample(t, width, height, np.full((33, 5), value))


def test_blocks_not_per_frame(session):
    rec = Recorder(session)
    assert rec.toggle() is True
    for i in range(60):
        rec.add(sample(round(i * 1000 / 30)))
    assert rec.toggle() is False
    blocks = [r for r in lines(session) if r["event"] == "frames"]
    assert len(blocks) == 2
    ts = [f["t_capture_ms"] for b in blocks for f in b["frames"]]
    assert ts == [round(i * 1000 / 30) for i in range(60)]
    assert blocks[0]["width"] == 1280 and blocks[0]["height"] == 720
    assert all(len(f["landmarks"]) == 33 and len(f["landmarks"][0]) == 5 for f in blocks[0]["frames"])
    assert rec.frames_recorded == 60


def test_start_stop_lines_and_marks(session):
    rec = Recorder(session)
    assert rec.recording is False
    rec.toggle(player_id="jugador_1")
    assert rec.recording is True
    rec.add(sample(100))
    rec.mark(100)
    rec.add(sample(133))
    rec.mark(133)
    rec.toggle()
    got = lines(session)
    events = [r["event"] for r in got]
    assert events[0] == "recording_start" and got[0]["player_id"] == "jugador_1"
    assert events.count("throw_mark") == 2
    assert [r["t_capture_ms"] for r in got if r["event"] == "throw_mark"] == [100, 133]
    stop = got[-1]
    assert stop["event"] == "recording_stop" and stop["frames"] == 2 and stop["marks"] == 2
    assert (rec.frames_recorded, rec.marks_recorded) == (2, 2)
    assert events.index("frames") < events.index("recording_stop")  # el bloque pendiente sale antes


def test_noop_when_not_recording(session):
    rec = Recorder(session)
    rec.add(sample(10))
    rec.mark(10)
    rec.flush()
    assert lines(session) == []
    assert (rec.frames_recorded, rec.marks_recorded) == (0, 0)


def test_add_copies_the_array(session):
    rec = Recorder(session)
    rec.toggle()
    arr = np.full((33, 5), 0.25)
    rec.add(FrameSample(0, 1280, 720, arr))
    arr[:] = 9.0
    rec.toggle()
    block = [r for r in lines(session) if r["event"] == "frames"][0]
    assert all(v == 0.25 for row in block["frames"][0]["landmarks"] for v in row)


def test_size_change_starts_new_block(session):
    rec = Recorder(session)
    rec.toggle()
    rec.add(sample(0, width=1280, height=720))
    rec.add(sample(33, width=640, height=480))
    rec.toggle()
    blocks = [r for r in lines(session) if r["event"] == "frames"]
    assert [(b["width"], b["height"]) for b in blocks] == [(1280, 720), (640, 480)]


def test_float32_compact_text(session):
    rec = Recorder(session)
    rec.toggle()
    rec.add(FrameSample(0, 1280, 720, np.full((33, 5), np.float32(0.1).astype(np.float64))))
    rec.toggle()
    session.drain()
    text = rec_path(session).read_text(encoding="utf-8")
    assert "0.10000000149011612" not in text
    assert "[0.1,0.1,0.1,0.1,0.1]" in text.replace(" ", "")


def _recorded(session, n=45):
    rng = np.random.default_rng(7)
    originals = []
    rec = Recorder(session)
    rec.toggle()
    for i in range(n):
        lm = rng.random((33, 5)) * 2 - 0.5
        if i == 3:
            lm = np.full((33, 5), np.nan)
        s = FrameSample(1000 + i * 33, 1280, 720, lm)
        originals.append(s)
        rec.add(s)
        if i in (10, 40):
            rec.mark(s.t_capture_ms)
    rec.toggle()
    session.drain()
    return originals


def _assert_same(originals, frames):
    assert len(frames) == len(originals)
    for o, f in zip(originals, frames):
        assert (f.t_capture_ms, f.width, f.height) == (o.t_capture_ms, o.width, o.height)
        assert f.landmarks.dtype == np.float64 and f.landmarks.shape == (33, 5)
        expected = o.landmarks.astype(np.float32).astype(np.float64)
        np.testing.assert_array_equal(f.landmarks, expected)  # NaN-aware, exacto


def test_roundtrip_load(session):
    originals = _recorded(session)
    frames, marks = load_recording(rec_path(session))
    _assert_same(originals, frames)
    assert np.isnan(frames[3].landmarks).all()
    assert marks == [originals[10].t_capture_ms, originals[40].t_capture_ms]


def test_roundtrip_gzip(session, tmp_path):
    originals = _recorded(session)
    gz = tmp_path / "recording.jsonl.gz"
    gz.write_bytes(gzip.compress(rec_path(session).read_bytes()))
    frames, marks = load_recording(gz)
    _assert_same(originals, frames)
    assert len(marks) == 2


def test_load_ignores_unknown_events(session, tmp_path):
    _recorded(session, n=5)
    path = tmp_path / "x.jsonl"
    extra = json.dumps({"event": "algo_nuevo", "x": 1})
    path.write_text(rec_path(session).read_text(encoding="utf-8") + extra + "\n", encoding="utf-8")
    frames, _ = load_recording(path)
    assert len(frames) == 5


@pytest.mark.parametrize(
    "bad",
    [
        "{no es json",
        "[1, 2]",
        json.dumps({"event": "frames", "width": 1, "height": 1}),
        json.dumps({"event": "frames", "width": 1, "height": 1, "frames": [{"t_capture_ms": 1, "landmarks": [[0.0]]}]}),
        json.dumps({"event": "throw_mark"}),
    ],
)
def test_malformed_line_raises_with_line_number(session, tmp_path, bad):
    _recorded(session, n=5)
    good = rec_path(session).read_text(encoding="utf-8").splitlines()
    path = tmp_path / "bad.jsonl"
    path.write_text("\n".join(good[:2] + [bad] + good[2:]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="línea 3"):
        load_recording(path)


def _two_segments(session):
    rec = Recorder(session)
    for base in (0, 5000):
        rec.toggle(player_id="jugador_1")
        rec.add(sample(base))
        rec.add(sample(base + 33))
        rec.toggle()
    session.drain()


def test_second_recording_start_raises_with_line_number(session):
    _two_segments(session)
    all_lines = rec_path(session).read_text(encoding="utf-8").splitlines()
    second = [i for i, line in enumerate(all_lines, start=1) if '"recording_start"' in line][1]
    with pytest.raises(ValueError, match=f"línea {second}") as exc:
        load_recording(rec_path(session))
    assert "recording.jsonl" in str(exc.value)


def test_file_without_recording_start_loads(session, tmp_path):
    _two_segments(session)
    kept = [line for line in rec_path(session).read_text(encoding="utf-8").splitlines() if "recording_start" not in line]
    path = tmp_path / "trimmed.jsonl"
    path.write_text("\n".join(kept) + "\n", encoding="utf-8")
    frames, _ = load_recording(path)
    assert [f.t_capture_ms for f in frames] == [0, 33, 5000, 5033]


def test_mark_line_before_its_frames_block_loads(session, tmp_path):
    rec = Recorder(session)
    rec.toggle()
    rec.add(sample(100))
    rec.mark(100)  # la marca se escribe ya; el bloque, al apagar
    rec.toggle()
    got = lines(session)
    kinds = [r["event"] for r in got]
    assert kinds.index("throw_mark") < kinds.index("frames")
    frames, marks = load_recording(rec_path(session))
    assert [f.t_capture_ms for f in frames] == [100] and marks == [100]
