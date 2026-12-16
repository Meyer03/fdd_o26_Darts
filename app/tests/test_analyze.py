"""Medidas, consejo de la ronda y piso de ruido."""

from dataclasses import replace

import numpy as np
import pytest

from dartapp.analyze import ThrowView, analyze_frames, load_floor, measure_floor, round_advice, save_floor
from dartapp.config import resolve_path
from dartapp.metrics import METRIC_NAMES
from dartapp.rules import load_rules
from dartapp.types import RuleResult
from dartapp.video import ClipProblem
from synthetic import idle_sequence, synthetic_throw
from test_throws import APP, CFG, three_throws

RULES = load_rules(resolve_path(APP / "config.toml", CFG["coach"]["rules"]))
R1, R2 = RULES.rules[0], RULES.rules[1]
FLOOR = {name: 0.01 for name in METRIC_NAMES}


def view(fired=(), ok=True, values=(0.05, 0.05)):
    """Un tiro con las reglas R1 y R2 evaluadas (umbral 0,02) y activadas según `fired`."""
    rules = tuple(
        RuleResult(rid, v, 0.02, rid in fired, True) for rid, v in zip(("R1", "R2"), values)
    )
    return ThrowView(ok, None if ok else "no veo tu codo", {} if ok else None, rules if ok else (), 0, 1, None, None)


def advice(throws, floor=FLOOR):
    return round_advice(throws, RULES, floor, 2)


def test_advice_without_floor():
    a = advice([view(("R1",))] * 3, floor=None)
    assert (a.kind, a.observation) == ("no_floor", "Para darte consejos, primero mide tu brazo quieto.")


def test_advice_needs_two_evaluated_throws():
    a = advice([view(("R1",)), view(ok=False), view(ok=False)])
    assert (a.kind, a.observation) == (
        "insufficient",
        "Necesito al menos 2 tiros bien vistos para darte un consejo.",
    )


def test_advice_ignores_rule_seen_once():
    a = advice([view(("R1",)), view(), view()])
    assert (a.kind, a.observation, a.rule_id) == ("none", "Nada que destacar en esta ronda.", None)


def test_advice_repeats_rule_text():
    a = advice([view(("R1",)), view(("R1",)), view()])
    assert (a.kind, a.rule_id, a.observation, a.suggestion) == ("rule", "R1", R1.observation, R1.suggestion)


def test_two_rules_pick_largest_excess():
    a = advice([view(("R1", "R2"), values=(0.03, 0.09))] * 2)
    assert (a.rule_id, a.observation) == ("R2", R2.observation)


def test_elbow_drop_gives_r1():
    frames, t0 = [], 0
    for _ in range(3):
        s = synthetic_throw(t0_ms=t0, upper_arm_drop_deg=10.0)
        frames += s.frames
        t0 = s.frames[-1].t_capture_ms + 33
    result = analyze_frames(frames, CFG, RULES, FLOOR)
    assert len(result.throws) == 3
    assert result.advice.rule_id == "R1"


def test_gate_failure_has_no_metrics():
    frames = []
    for f in synthetic_throw().frames:
        lm = f.landmarks.copy()
        lm[24, 3] = 0.1
        frames.append(replace(f, landmarks=lm))
    (throw,) = analyze_frames(frames, CFG, RULES, FLOOR).throws
    assert (throw.ok, throw.reason, throw.metrics, throw.figure) == (False, "no veo tu cadera", None, None)


def test_figure_scale():
    (throw,) = analyze_frames(synthetic_throw().frames, CFG, RULES, None).throws
    arm = np.array(throw.figure["arm"])
    assert arm[0] == pytest.approx([0, 0])
    assert np.hypot(*arm[1]) == pytest.approx(1.0, abs=0.1)
    path = np.array(throw.figure["wrist_path"])
    assert len(path) >= 4 and np.isfinite(path).all()
    assert np.abs(path - arm[2]).sum(axis=1).min() == pytest.approx(0, abs=1e-9)  # pasa por la suelta


def test_throw_times_are_video_times():
    s = synthetic_throw(t0_ms=5000)
    (throw,) = analyze_frames(s.frames, CFG, RULES, None).throws
    assert 5000 < throw.start_ms < s.peak_t_ms < throw.end_ms <= s.frames[-1].t_capture_ms


def test_trace_is_normalized_and_marks_missing_pose():
    frames, _, _ = three_throws(gap_frames=2)
    trace = analyze_frames(frames, CFG, RULES, None).trace
    assert len(trace) == len(frames)
    assert {len(row) for row in trace} == {7, 1}
    f = frames[0]
    assert trace[0] == pytest.approx(
        [f.t_capture_ms, *f.landmarks[12, :2], *f.landmarks[14, :2], *f.landmarks[16, :2]], abs=1e-3
    )


def test_no_throws():
    result = analyze_frames(idle_sequence(3), CFG, RULES, FLOOR)
    assert result.throws == () and result.advice.kind == "insufficient"


def test_floor_roundtrip(tmp_path):
    floor = measure_floor(idle_sequence(30, sway_deg=0, jitter_px=1.0), CFG)
    assert set(floor) == set(METRIC_NAMES) and all(v > 0 for v in floor.values())
    path = tmp_path / "baselines" / "noise_floor.json"
    assert load_floor(path) is None
    save_floor(path, floor)
    assert load_floor(path) == floor
    assert [p.name for p in path.parent.iterdir()] == ["noise_floor.json"]


@pytest.mark.parametrize(
    "frames",
    [
        idle_sequence(10, sway_deg=0, jitter_px=1.0),
        idle_sequence(1),
        idle_sequence(27, sway_deg=0, jitter_px=1.0) + synthetic_throw(t0_ms=27100).frames,
    ],
    ids=["corto", "cortísimo", "con un tiro"],
)
def test_floor_rejects_throw_or_short(frames):
    with pytest.raises(ClipProblem, match="^Necesito 30 s con el brazo quieto. Intenta de nuevo.$"):
        measure_floor(frames, CFG)


def test_damaged_floor_file_counts_as_missing(tmp_path):
    path = tmp_path / "noise_floor.json"
    path.write_text("{a medias")
    assert load_floor(path) is None
