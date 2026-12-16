"""Encontrar los tiros de un clip completo."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from dartapp.config import load_config
from dartapp.throws import find_throws
from dartapp.types import FrameSample
from synthetic import FOREARM_PX, aim_then_lower, idle_sequence, synthetic_throw, walking_sequence

APP = Path(__file__).resolve().parents[1]
CFG = load_config(APP / "config.toml")
RECORDING = APP.parent / "coach" / "logs" / "20261204-104827" / "recording.jsonl"


def three_throws(gap_frames=0):
    """Tres tiros seguidos (con `gap_frames` sin pose entre ellos) y sus picos reales en ms."""
    frames, truth, t0 = [], [], 0
    for seed in range(3):
        s = synthetic_throw(t0_ms=t0, jitter_px=1.0, seed=seed)
        frames += s.frames
        truth.append(s.peak_t_ms)
        t0 = s.frames[-1].t_capture_ms + 33
        for _ in range(gap_frames):
            frames.append(FrameSample(t0, 1280, 720, np.full((33, 5), np.nan)))
            t0 += 33
    return frames, truth, t0


def peaks_ms(found):
    return [f.window.frames[f.window.peak_index].t_capture_ms for f in found]


def test_finds_three_throws_and_ignores_lowering():
    frames, truth, t0 = three_throws()
    frames += aim_then_lower(0.3, t0_ms=t0)
    found = find_throws(frames, CFG)
    assert len(found) == 3
    assert all(abs(p - t) <= 70 for p, t in zip(peaks_ms(found), truth))
    assert all(f.gate == (True, None) for f in found)


def drifting(frames, forearms_per_s):
    """El mismo gesto con todo el cuerpo desplazándose: la mano nunca queda quieta."""
    out = []
    for f in frames:
        points = f.landmarks.copy()
        points[:, 0] += forearms_per_s * FOREARM_PX / f.width * (f.t_capture_ms - frames[0].t_capture_ms) / 1000
        out.append(replace(f, landmarks=points))
    return out


def test_fluid_throw_without_a_still_frame():
    """Con un tiro fluido la mano solo se frena un cuadro, y la cámara puede saltárselo."""
    s = synthetic_throw(jitter_px=1.0)
    frames = drifting(s.frames, 1.3)
    strict = {**CFG, "search": {**CFG["search"], "fluid_wrist_speeds": []}}
    assert find_throws(frames, strict) == []
    (found,) = find_throws(frames, CFG)
    assert peaks_ms([found]) == pytest.approx([s.peak_t_ms], abs=70)
    assert found.metrics["elbow_min_angle_deg"] == pytest.approx(45, abs=3)


@pytest.mark.parametrize(
    "frames",
    [aim_then_lower(0.2), aim_then_lower(0.5), walking_sequence(6), idle_sequence(6), []],
    ids=["baja rápido", "baja lento", "camina", "quieto", "vacío"],
)
def test_no_throw(frames):
    assert find_throws(frames, CFG) == []


def test_max_throws_keeps_fastest_in_time_order():
    frames, truth, t0 = [], [], 0
    for forward_s in (0.20, 0.30, 0.22):  # el segundo es el más lento
        s = synthetic_throw(t0_ms=t0, forward_s=forward_s)
        frames += s.frames
        truth.append(s.peak_t_ms)
        t0 = s.frames[-1].t_capture_ms + 33
    found = find_throws(frames, CFG, max_throws=2)
    assert len(found) == 2
    assert all(abs(p - t) <= 70 for p, t in zip(peaks_ms(found), (truth[0], truth[2])))


def test_frames_without_pose():
    frames, truth, _ = three_throws(gap_frames=5)
    assert all(abs(p - t) <= 70 for p, t in zip(peaks_ms(find_throws(frames, CFG)), truth, strict=True))


def test_hidden_hip_fails_gate():
    frames = []
    for f in synthetic_throw().frames:
        lm = f.landmarks.copy()
        lm[24, 3] = 0.1
        frames.append(replace(f, landmarks=lm))
    found = find_throws(frames, CFG)
    assert [f.gate for f in found] == [(False, "no veo tu cadera")]


@pytest.mark.skipif(not RECORDING.is_file(), reason="grabación local, no está en Git")
def test_real_recording():
    frames = []
    for line in RECORDING.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec["event"] == "frames":
            for f in rec["frames"]:
                lm = np.array(f["landmarks"], dtype=float)
                frames.append(FrameSample(int(f["t_capture_ms"]), rec["width"], rec["height"], lm))
    t0 = frames[0].t_capture_ms
    got = [(p - t0) / 1000 for p in peaks_ms(find_throws(frames, CFG))]
    expected = [3.35, 17.82, 22.98, 28.55, 33.48, 38.55, 42.92, 46.95, 51.45, 56.12, 60.52, 64.22]
    assert got == pytest.approx(expected, abs=0.15)
