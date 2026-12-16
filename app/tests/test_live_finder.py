"""Encontrar tiros en vivo: los mismos que con el clip completo, una sola vez cada uno."""

import json

import numpy as np
import pytest

from dartapp.live import LiveFinder
from dartapp.throws import find_throws
from dartapp.types import FrameSample
from test_throws import CFG, RECORDING, three_throws


def feed(finder, frames):
    """(ms del pico, ms en que se anunció) de cada tiro."""
    out = []
    for f in frames:
        for throw in finder.add(f):
            out.append((throw.window.frames[throw.window.peak_index].t_capture_ms, f.t_capture_ms))
    return out


def test_finds_each_throw_once():
    frames, truth, _ = three_throws(gap_frames=30)
    got = feed(LiveFinder(CFG), frames)
    assert [p for p, _ in got] == pytest.approx(truth, abs=70)
    assert all(500 <= seen - peak <= 700 for peak, seen in got)


@pytest.mark.skipif(not RECORDING.exists(), reason="la grabación es local")
def test_real_recording_matches_the_whole_clip():
    frames = []
    for line in RECORDING.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec["event"] == "frames":
            for f in rec["frames"]:
                frames.append(FrameSample(int(f["t_capture_ms"]), rec["width"], rec["height"], np.array(f["landmarks"], dtype=float)))
    whole = [f.window.frames[f.window.peak_index].t_capture_ms for f in find_throws(frames, CFG)]
    got = feed(LiveFinder(CFG), frames)
    assert len(got) == 12 and [p for p, _ in got] == pytest.approx(whole, abs=70)


def test_gap_in_time_starts_over():
    """Tras perder la cámara, el brazo "salta" de lugar: no debe parecer un tiro ni unir lo de antes."""
    frames, _, t0 = three_throws(gap_frames=30)
    finder = LiveFinder(CFG)
    feed(finder, frames[:20])
    later = FrameSample(frames[19].t_capture_ms + 5000, 1280, 720, frames[0].landmarks)
    assert feed(finder, [later]) == []
    assert len(finder.frames) == 1
