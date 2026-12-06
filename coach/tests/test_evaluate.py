"""Pruebas del pipeline puro `coach.evaluate` (ventana → fases → compuerta → métricas → reglas → retro).

Usan lanzamientos sintéticos (`tests/synthetic.py`), el `config.toml` y el `rules.toml` reales del repo.
Con `FLOOR` y el multiplicador 2, R1 se activa con `elbow_drop > 0.04` y R2 con `trunk_drift > 0.02`.
"""

import copy
import math
from pathlib import Path

import numpy as np
import pytest

from coach.config import load_config
from coach.evaluate import evaluate, evaluate_with_reference, reference_metrics
from coach.feedback import NO_PHASES_REASON, STATE_TEXTS
from coach.kinematics import ARM_LANDMARKS, smooth_window
from coach.metrics import compute_metrics
from coach.phases import find_phases
from coach.reference import LABEL_TYPICAL, select_reference
from coach.rules import load_rules
from coach.types import FrameSample, Phases, PoseKey, Reference, RuleSet, ThrowRecord, ThrowResult, ThrowWindow
from synthetic import idle_sequence, synthetic_throw

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "config.toml")
RULES = load_rules(ROOT / "rules.toml")
FLOOR = {
    "elbow_drift": 0.01,
    "trunk_drift": 0.01,
    "elbow_min_angle_deg": 1.0,
    "follow_through_angle_deg": 1.0,
    "throw_duration_ms": 33.0,
    "elbow_drop": 0.02,
}
SIDE = CFG["arm"]["side"]
ELBOW = ARM_LANDMARKS[SIDE][1]


def window_of(st, trigger="auto") -> ThrowWindow:
    return ThrowWindow(frames=tuple(st.frames), peak_index=st.peak_index, trigger=trigger)


def own_metrics(window: ThrowWindow) -> dict[str, float]:
    """Métricas calculadas a mano con las piezas de bajo nivel (independiente de `evaluate`)."""
    sm = smooth_window(window.frames, CFG)
    phases = find_phases(window, sm, CFG)
    assert phases is not None
    return compute_metrics(window, phases, sm, SIDE)


def pose(v: float = 0.0) -> PoseKey:
    return PoseKey(np.full((3, 2), v), np.full((3, 2), v), np.full((3, 2), v))


def record(i: int, metrics: dict, *, marked: bool = False) -> ThrowRecord:
    return ThrowRecord(f"t{i}", "jugador_1", dict(metrics), pose(float(i)), None, marked)


def _same_float_dict(a: dict | None, b: dict | None) -> None:
    if a is None or b is None:
        assert a is b
        return
    assert a.keys() == b.keys()
    for k in a:
        x, y = a[k], b[k]
        if x is None or y is None:
            assert x is y, k
        elif math.isnan(x):
            assert math.isnan(y), k
        else:
            assert x - y == 0.0, k  # métricas a 0 de diferencia


def _same_pose(a: PoseKey | None, b: PoseKey | None) -> None:
    if a is None or b is None:
        assert a is b
        return
    for name in ("aim", "backswing", "release"):
        assert np.array_equal(getattr(a, name), getattr(b, name), equal_nan=True)


def assert_same_result(a: ThrowResult, b: ThrowResult) -> None:
    assert isinstance(a, ThrowResult) and isinstance(b, ThrowResult)
    assert a.phases == b.phases
    assert a.gate == b.gate
    _same_float_dict(a.metrics, b.metrics)
    _same_pose(a.pose_key, b.pose_key)
    ra, rb = a.reference, b.reference
    assert (ra.kind, ra.label, ra.throw_ids, ra.impacts) == (rb.kind, rb.label, rb.throw_ids, rb.impacts)
    _same_float_dict(ra.median, rb.median)
    _same_float_dict(ra.scale, rb.scale)
    _same_pose(ra.pose_key, rb.pose_key)
    assert a.feedback == b.feedback  # mismo `Feedback` (texto, decisión y reglas evaluadas)


def _frames_snapshot(frames) -> list[tuple[int, int, int, np.ndarray]]:
    return [(f.t_capture_ms, f.width, f.height, f.landmarks.copy()) for f in frames]


# --- pureza -----------------------------------------------------------------------------------------


def test_evaluate_is_pure():
    st = synthetic_throw(jitter_px=1.0, seed=3)
    window = window_of(st)
    base = own_metrics(window)
    history = [record(i, base, marked=i < 3) for i in range(4)]
    noise_floor = dict(FLOOR)
    cfg = copy.deepcopy(CFG)
    frames_before = _frames_snapshot(window.frames)
    history_before = [(r.throw_id, dict(r.metrics), r.marked_good, r.impact) for r in history]
    cfg_before = copy.deepcopy(cfg)
    floor_before = dict(noise_floor)

    first = evaluate(window, history, "T20", noise_floor, RULES, cfg, throw_number=5)
    second = evaluate(window, history, "T20", noise_floor, RULES, cfg, throw_number=5)

    assert first.metrics is not None and first.reference.kind == "marked"  # el caso no es trivial
    assert_same_result(first, second)
    # Las entradas no cambian.
    assert len(history) == 4
    assert [(r.throw_id, r.metrics, r.marked_good, r.impact) for r in history] == history_before
    assert cfg == cfg_before
    assert noise_floor == floor_before
    after = _frames_snapshot(window.frames)
    assert [(t, w, h) for t, w, h, _ in after] == [(t, w, h) for t, w, h, _ in frames_before]
    assert all(np.array_equal(a[3], b[3], equal_nan=True) for a, b in zip(after, frames_before))


def test_evaluate_has_no_state_between_calls():
    """Evaluar otro lanzamiento entre medias no cambia el resultado (One Euro nuevo en cada llamada, C2)."""
    st = synthetic_throw(jitter_px=1.0, seed=4)
    other = synthetic_throw(upper_arm_drop_deg=12.0, jitter_px=2.0, seed=5)
    alone = evaluate(window_of(st), [], "T20", FLOOR, RULES, CFG, throw_number=1)
    evaluate(window_of(other), [], "T20", FLOOR, RULES, CFG, throw_number=1)
    again = evaluate(window_of(st), [], "T20", FLOOR, RULES, CFG, throw_number=1)
    assert_same_result(alone, again)


# --- ramas de evaluate ------------------------------------------------------------------------------


def test_valid_throw_with_empty_history_is_collecting():
    st = synthetic_throw()
    window = window_of(st)
    res = evaluate(window, [], "T20", {}, RULES, CFG, throw_number=1)
    assert isinstance(res.phases, Phases)
    assert res.gate == (True, None)
    _same_float_dict(res.metrics, own_metrics(window))
    assert isinstance(res.pose_key, PoseKey)
    assert res.reference.kind == "none" and res.reference.throw_ids == ()
    fb = res.feedback
    assert fb.kind == "collecting" and fb.case == "general_collecting"
    assert fb.observation == STATE_TEXTS["collecting"].format(n=1)
    # Sin piso de ruido ninguna regla se evalúa (pero todas se registran).
    assert [r.rule_id for r in fb.rules_evaluated] == ["R1", "R2", "R3"]
    assert not any(r.evaluated or r.fired for r in fb.rules_evaluated)


def test_identical_typical_history_with_floor_is_consistent():
    st = synthetic_throw()
    window = window_of(st)
    base = own_metrics(window)
    history = [record(i, base) for i in range(3)]
    res = evaluate(window, history, "T20", FLOOR, RULES, CFG, throw_number=4)
    assert res.reference.kind == "typical" and res.reference.throw_ids == ("t0", "t1", "t2")
    # MAD = 0: la escala es el piso; z = 0 en todas las métricas.
    assert res.reference.scale["throw_duration_ms"] == FLOOR["throw_duration_ms"]
    fb = res.feedback
    assert fb.kind == "consistent" and fb.case == "general_consistent"
    assert fb.observation == f"Como en {LABEL_TYPICAL}"
    assert all(v == 0.0 for v in fb.z.values())
    # Con piso, R1 y R2 se evalúan y no se activan (el brazo no baja ni el cuerpo se mueve).
    by_id = {r.rule_id: r for r in fb.rules_evaluated}
    assert by_id["R1"].evaluated and not by_id["R1"].fired and by_id["R1"].threshold == pytest.approx(0.04)
    assert by_id["R2"].evaluated and not by_id["R2"].fired


def test_identical_typical_history_without_floor_is_insufficient():
    st = synthetic_throw()
    window = window_of(st)
    base = own_metrics(window)
    res = evaluate(window, [record(i, base) for i in range(3)], "T20", {}, RULES, CFG, throw_number=4)
    # MAD = 0 y piso sin medir: escala 0 en todo → nunca "consistente" (Review Focus 2).
    assert res.feedback.kind == "insufficient"
    assert res.feedback.observation == STATE_TEXTS["insufficient"].format(n=4)


def test_typical_history_slower_gives_deviation_by_hand():
    st = synthetic_throw()
    window = window_of(st)
    base = own_metrics(window)
    slower = dict(base, throw_duration_ms=base["throw_duration_ms"] + 167.0)
    res = evaluate(window, [record(i, slower) for i in range(3)], "T20", FLOOR, RULES, CFG, throw_number=4)
    # z = (233 − 400) / 33 ≈ −5,06 y |233 − 400| = 167 > 2 × 33: desviación "menor" en la duración.
    fb = res.feedback
    assert fb.kind == "deviation" and fb.metric == "throw_duration_ms"
    assert fb.z["throw_duration_ms"] == pytest.approx(-167.0 / 33.0)
    assert fb.observation == f"Lanzaste más rápido que en {LABEL_TYPICAL}"


def test_dropping_elbow_with_floor_fires_r1():
    st = synthetic_throw(upper_arm_drop_deg=10.0)
    res = evaluate(window_of(st), [], "T20", FLOOR, RULES, CFG, throw_number=1)
    assert res.metrics["elbow_drop"] > 0.04
    fb = res.feedback
    by_id = {r.rule_id: r for r in fb.rules_evaluated}
    assert by_id["R1"].fired and by_id["R1"].value == pytest.approx(res.metrics["elbow_drop"])
    assert not by_id["R3"].fired  # disputada: nunca se activa
    assert fb.kind == "rule" and fb.rule_id == "R1" and fb.observation == "Tu codo bajó antes de soltar"


def test_window_without_extension_is_no_eval_with_no_phases_reason():
    frames = idle_sequence(1.5)
    window = ThrowWindow(frames=tuple(frames), peak_index=len(frames) // 2, trigger="manual")
    res = evaluate(window, [], "T20", FLOOR, RULES, CFG, throw_number=2)
    assert res.phases is None
    assert res.gate == (False, NO_PHASES_REASON)
    assert res.metrics is None and res.pose_key is None
    fb = res.feedback
    assert fb.kind == "no_eval" and fb.case == "no_eval"
    assert fb.observation == STATE_TEXTS["no_eval"].format(motivo=NO_PHASES_REASON)
    assert fb.rules_evaluated == ()


def _hide_elbow(frames, visibility=0.1):
    out = []
    for f in frames:
        lm = f.landmarks.copy()
        lm[ELBOW, 3] = visibility
        out.append(FrameSample(f.t_capture_ms, f.width, f.height, lm))
    return tuple(out)


def test_low_elbow_visibility_reason_wins_over_phases():
    frames = _hide_elbow(idle_sequence(1.5))
    window = ThrowWindow(frames=frames, peak_index=len(frames) // 2, trigger="manual")
    res = evaluate(window, [], "T20", FLOOR, RULES, CFG, throw_number=1)
    assert res.phases is None  # tampoco hay fases, pero el motivo es el de la articulación
    assert res.gate == (False, "no veo tu codo")
    assert res.metrics is None and res.pose_key is None
    assert res.feedback.kind == "no_eval"
    assert res.feedback.observation == "No pude evaluar este lanzamiento: no veo tu codo"


def test_low_elbow_visibility_on_a_real_throw_is_no_eval():
    st = synthetic_throw()
    window = ThrowWindow(frames=_hide_elbow(st.frames), peak_index=st.peak_index, trigger="auto")
    res = evaluate(window, [], "T20", FLOOR, RULES, CFG, throw_number=1)
    assert isinstance(res.phases, Phases)  # las fases salen del suavizado, sin mirar la visibilidad
    assert res.gate == (False, "no veo tu codo")
    assert res.metrics is None and res.pose_key is None and res.feedback.rules_evaluated == ()


@pytest.mark.parametrize("case", ["empty", "typical", "marked", "no_eval"])
def test_evaluate_equals_evaluate_with_reference(case):
    drop = 10.0 if case == "marked" else 0.0  # en "marked" el codo baja: R1 se activa y hay conflicto
    st = synthetic_throw(upper_arm_drop_deg=drop, jitter_px=1.0, seed=7)
    window = window_of(st)
    base = own_metrics(window)
    history = {
        "empty": [],
        "typical": [record(i, dict(base, elbow_drift=base["elbow_drift"] + 0.01 * i)) for i in range(4)],
        "marked": [record(i, dict(base, elbow_drop=0.08), marked=True) for i in range(3)],
        "no_eval": [record(i, base) for i in range(3)],
    }[case]
    if case == "no_eval":
        window = ThrowWindow(frames=_hide_elbow(st.frames), peak_index=st.peak_index, trigger="auto")
    full = evaluate(window, history, "T20", FLOOR, RULES, CFG, throw_number=9)
    if case == "marked":
        assert full.feedback.conflict and full.feedback.conflict_rules == ("R1",)  # usa `ref_metrics`
    ref_metrics = reference_metrics(history, full.reference)
    again = evaluate_with_reference(window, full.reference, ref_metrics, 9, FLOOR, RULES, CFG)
    assert_same_result(full, again)


def test_reference_metrics_follow_throw_ids_order():
    history = [record(i, {"elbow_drift": float(i)}) for i in range(4)]
    ref = Reference("impacts", "x", ("t3", "t0", "t2"), {}, {}, None, ())
    out = reference_metrics(history, ref)
    assert out == [{"elbow_drift": 3.0}, {"elbow_drift": 0.0}, {"elbow_drift": 2.0}]
    assert reference_metrics(history, Reference("none", "", (), {}, {}, None, ())) == []


def test_reference_metrics_does_not_alias_history():
    history = [record(0, {"elbow_drift": 0.5})]
    out = reference_metrics(history, Reference("typical", "x", ("t0",), {}, {}, None, ()))
    out[0]["elbow_drift"] = 9.0
    assert history[0].metrics == {"elbow_drift": 0.5}


def test_reference_matches_select_reference():
    st = synthetic_throw()
    window = window_of(st)
    base = own_metrics(window)
    history = [record(i, base, marked=i % 2 == 0) for i in range(6)]
    res = evaluate(window, history, "T20", FLOOR, RULES, CFG, throw_number=7)
    expected = select_reference(history, "T20", FLOOR, CFG)
    assert res.reference.kind == expected.kind == "marked"
    assert res.reference.throw_ids == expected.throw_ids == ("t0", "t2", "t4")


def test_empty_rule_set_evaluates_nothing():
    st = synthetic_throw(upper_arm_drop_deg=10.0)
    res = evaluate(window_of(st), [], "T20", FLOOR, RuleSet(0, "", ()), CFG, throw_number=1)
    assert res.feedback.rules_evaluated == () and res.feedback.kind == "collecting"
