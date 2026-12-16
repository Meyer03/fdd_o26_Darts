"""Pruebas de `find_phases`, `quality_gate` y del orden de las fases (spec §7 y §8)."""

import copy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from dartapp.config import load_config
from dartapp.kinematics import ARM_LANDMARKS, HIP_LANDMARKS, smooth_window, speeds
from dartapp.phases import elbow_angles, find_phases, quality_gate
from dartapp.types import FrameSample, Phases, ThrowWindow
from synthetic import arm_frames, cosine_profile, frame_times, synthetic_throw

CFG = load_config(Path(__file__).resolve().parents[1] / "config.toml")
MIN_VIS = CFG["quality"]["min_visibility"]
FRAC = CFG["quality"]["min_frame_fraction"]


def cfg_for(side="right", **detector):
    cfg = copy.deepcopy(CFG)
    cfg["arm"]["side"] = side
    cfg["detector"].update(detector)
    return cfg


def make(side="right", **kw):
    """(ThrowWindow, smoothed, verdad) de un lanzamiento sintético completo."""
    st = synthetic_throw(side=side, **kw)
    window = ThrowWindow(tuple(st.frames), st.peak_index, "auto")
    return window, smooth_window(window.frames, CFG), st


def frame_of(st, t_ms):
    return int(np.argmin([abs(f.t_capture_ms - t_ms) for f in st.frames]))


# --- fases ---------------------------------------------------------------------
def test_phases_order():
    window, sm, _ = make()
    ph = find_phases(window, sm, cfg_for())
    assert ph is not None
    assert ph.aim_end < ph.backswing_end < ph.release < ph.follow_end
    assert ph.release == window.peak_index


@pytest.mark.parametrize("side", ["right", "left"])
@pytest.mark.parametrize("jitter,seed", [(0.0, 0), (0.5, 1), (1.0, 2), (1.0, 3)])
def test_phases_match_ground_truth_within_one_frame(side, jitter, seed):
    window, sm, st = make(side=side, jitter_px=jitter, seed=seed)
    ph = find_phases(window, sm, cfg_for(side))
    assert ph is not None
    assert abs(ph.aim_end - frame_of(st, st.aim_end_t_ms)) <= 1
    assert abs(ph.backswing_end - frame_of(st, st.backswing_end_t_ms)) <= 1
    assert ph.release == st.peak_index
    # El sintético se queda en meseta tras extender: el fin del acompañamiento es el primer frame cerca del máximo.
    truth = frame_of(st, st.follow_end_t_ms)
    assert abs(ph.follow_end - truth) <= 2


@pytest.mark.parametrize("side", ["right", "left"])
def test_follow_end_is_the_true_elbow_peak_within_one_frame(side):
    # El codo se extiende hasta 175 grados y luego se relaja a 150: el máximo es un pico real.
    elbow = cosine_profile(90.0, [(1.0, 90.0), (0.3, 45.0), (0.24, 175.0), (0.3, 150.0), (1.0, 150.0)], 0)
    frames = arm_frames(
        frame_times(91),
        shoulder=lambda t: (560.0, 360.0),
        upper_deg=lambda t: 10.0,
        elbow_deg=elbow,
        side=side,
    )
    sm = smooth_window(frames, CFG)
    t = np.array([f.t_capture_ms for f in frames])
    wrist = sm[:, ARM_LANDMARKS[side][2]]
    peak = int(np.argmax(speeds(wrist, t)))
    window = ThrowWindow(tuple(frames), peak, "auto")
    ph = find_phases(window, sm, cfg_for(side))
    assert ph is not None
    assert abs(ph.aim_end - 30) <= 1  # 1,0 s
    assert abs(ph.backswing_end - 39) <= 1  # 1,3 s
    assert abs(ph.follow_end - 46) <= 1  # 1,54 s


def test_phases_with_a_trimmed_window():
    # Ventana como la del detector: 1 s antes del pico y 0,5 s después.
    st = synthetic_throw()
    p = st.peak_index
    frames = tuple(st.frames[p - 30 : p + 16])
    window = ThrowWindow(frames, 30, "auto")
    ph = find_phases(window, smooth_window(frames, CFG), cfg_for())
    assert ph is not None and ph.release == 30
    assert ph.aim_end < ph.backswing_end < ph.release < ph.follow_end <= 45


def test_phases_deterministic():
    window, sm, _ = make(jitter_px=1.0, seed=4)
    assert find_phases(window, sm, cfg_for()) == find_phases(window, sm, cfg_for())


def test_phases_all_nan_window_is_none():
    window, sm, _ = make()
    assert find_phases(window, np.full_like(sm, np.nan), cfg_for()) is None


def test_phases_empty_and_short_windows_are_none():
    window, sm, _ = make()
    empty = ThrowWindow((), 0, "auto")
    assert find_phases(empty, np.empty((0, 33, 2)), cfg_for()) is None
    short = ThrowWindow(window.frames[:2], 1, "auto")
    assert find_phases(short, sm[:2], cfg_for()) is None


def test_phases_peak_out_of_range_is_none():
    window, sm, _ = make()
    assert find_phases(replace(window, peak_index=len(window.frames)), sm, cfg_for()) is None
    assert find_phases(replace(window, peak_index=-1), sm, cfg_for()) is None


def test_phases_peak_at_first_frame_is_none():
    window, sm, _ = make()
    assert find_phases(replace(window, peak_index=0), sm, cfg_for()) is None


def test_phases_no_frames_after_release_is_none():
    window, sm, _ = make()
    last = len(window.frames) - 1
    assert find_phases(replace(window, peak_index=last), sm, cfg_for()) is None


def test_phases_no_slow_frame_before_backswing_is_none():
    window, sm, _ = make()
    # Con umbral 0 ningún frame cumple "rapidez < umbral".
    assert find_phases(window, sm, cfg_for(aim_wrist_speed_max=0.0)) is None


def test_phases_frame_zero_without_wrist_is_not_a_slow_frame():
    # El frame 0 tiene rapidez 0 por convención, pero si no hay muñeca no cuenta como quieto.
    st = synthetic_throw(aim_s=0.0)
    window = ThrowWindow(tuple(st.frames), st.peak_index, "auto")
    sm = smooth_window(window.frames, CFG)
    cfg = cfg_for(aim_wrist_speed_max=1e-9)
    sm_nan = sm.copy()
    sm_nan[0, ARM_LANDMARKS["right"][2]] = np.nan
    assert find_phases(window, sm_nan, cfg) is None


def test_phases_nan_frames_in_the_middle_are_skipped():
    window, sm, st = make()
    clean = find_phases(window, sm, cfg_for())
    assert clean is not None
    sm2 = sm.copy()
    for k in (clean.aim_end - 4, clean.backswing_end + 1, clean.release + 1, clean.follow_end - 3):
        sm2[k] = np.nan
    assert find_phases(window, sm2, cfg_for()) == clean


def test_phases_nan_at_aim_end_frame_moves_to_previous_slow_frame():
    window, sm, _ = make()
    clean = find_phases(window, sm, cfg_for())
    sm2 = sm.copy()
    sm2[clean.aim_end] = np.nan
    ph = find_phases(window, sm2, cfg_for())
    assert ph is not None and ph.aim_end < clean.aim_end
    assert (ph.backswing_end, ph.release, ph.follow_end) == (clean.backswing_end, clean.release, clean.follow_end)


def test_phases_use_configured_side():
    window, sm, _ = make(side="left")
    left = find_phases(window, sm, cfg_for("left"))
    assert left is not None
    # Con el lado equivocado se miran los landmarks del otro brazo (quieto en el sintético): no hay extensión.
    assert find_phases(window, sm, cfg_for("right")) is None


def test_a_still_arm_has_no_phases():
    # Disparo manual sin lanzamiento, o brazo equivocado: el codo no se extiende. No se inventan fases (C3).
    window, sm = hand_window([90.0] * 20, 12)
    assert find_phases(window, sm, cfg_for()) is None


@pytest.mark.parametrize("extension, found", [(8.0, False), (12.0, True)])
def test_a_throw_needs_an_elbow_extension_of_at_least_elbow_min_rise_deg(extension, found):
    # Codo quieto en 60, se dobla a 50 y se abre `extension` grados; la suelta es el frame 8.
    ang = [60.0] * 5 + [50.0, 50.0, 50.0 + extension / 2] + [50.0 + extension] * 4
    window, sm = hand_window(ang, 8)
    ph = find_phases(window, sm, cfg_for(elbow_min_rise_deg=10.0))
    assert (ph is not None) == found
    if found:
        assert (ph.backswing_end, ph.release, ph.follow_end) == (6, 8, 9)


def hand_window(angles, release, step=100):
    """Ventana a mano: codo en (100,200), hombro en (100,100); la muñeca gira alrededor del codo (radio 100).

    `angles[i]` es el ángulo interior del codo del frame i (grados). Devuelve (ThrowWindow, smoothed).
    """
    n = len(angles)
    sm = np.zeros((n, 33, 2))
    sm[:, 12], sm[:, 14] = (100.0, 100.0), (100.0, 200.0)
    for i, th in enumerate(angles):
        r = np.radians(th)
        sm[i, 16] = (100.0 + 100.0 * np.sin(r), 200.0 - 100.0 * np.cos(r))
    frames = tuple(FrameSample(i * step, 1280, 720, np.zeros((33, 5))) for i in range(n))
    return ThrowWindow(frames, release, "auto"), sm


def test_backswing_lookback_bound_is_inclusive():
    # release en t=2000 ms y lookback 1,0 s: el frame 10 (t=1000) está justo en el borde y es el mínimo
    # de la ventana; el frame 9 es aún más bajo pero queda fuera.
    ang = [90.0] * 30
    ang[9], ang[10] = 20.0, 30.0
    for i in range(22, 30):
        ang[i] = 170.0
    window, sm = hand_window(ang, 20)
    ph = find_phases(window, sm, cfg_for(elbow_min_lookback_s=1.0))
    assert ph is not None
    assert ph.backswing_end == 10
    assert ph.aim_end == 8


def test_backswing_lookback_excludes_older_frames():
    ang = [90.0] * 30
    ang[9], ang[10] = 20.0, 30.0
    for i in range(22, 30):
        ang[i] = 170.0
    window, sm = hand_window(ang, 20)
    # Con 0,9 s el frame 10 (t=1000) queda fuera de [1100, 2000]: el mínimo ya no es el retroceso.
    ph = find_phases(window, sm, cfg_for(elbow_min_lookback_s=0.9))
    assert ph is None or ph.backswing_end >= 11


def test_aim_end_lookback_bound_is_inclusive():
    # Mínimo del codo en el frame 10 (t=1000), lookback 0,5 s: el único frame quieto dentro
    # de [500, 1000) es el 5 (t=500, justo en el borde); del 6 al 9 la muñeca va rápida.
    ang = [90.0] * 20
    ang[6], ang[7], ang[8], ang[9], ang[10] = 120.0, 90.0, 120.0, 90.0, 30.0
    for i in range(13, 20):
        ang[i] = 170.0
    window, sm = hand_window(ang, 12)
    ph = find_phases(window, sm, cfg_for(elbow_min_lookback_s=0.5))
    assert ph is not None
    assert (ph.aim_end, ph.backswing_end, ph.release) == (5, 10, 12)


def folded_throw(hold_s, *, side="right", jitter=0.0, seed=0, fold_s=1.0):
    """Estilo "doblar sin pausa": sube el brazo doblando el codo (110 -> 40 grados), se queda quieto y
    doblado `hold_s`, y extiende (40 -> 150 en 0,24 s). Devuelve (window, smoothed, t_hold_start_ms, t_hold_end_ms)."""
    elbow = cosine_profile(110.0, [(fold_s, 40.0), (hold_s, 40.0), (0.24, 150.0), (1.0, 150.0)], 0)
    total = fold_s + hold_s + 0.24 + 1.0
    frames = arm_frames(
        frame_times(int(total * 30) + 1),
        shoulder=lambda t: (560.0, 360.0),
        upper_deg=lambda t: 10.0,
        elbow_deg=elbow,
        side=side,
        jitter_px=jitter,
        seed=seed,
    )
    sm = smooth_window(frames, CFG)
    t = np.array([f.t_capture_ms for f in frames])
    peak = int(np.argmax(speeds(sm[:, ARM_LANDMARKS[side][2]], t)))
    window = ThrowWindow(tuple(frames), peak, "auto")
    return window, sm, fold_s * 1000.0, (fold_s + hold_s) * 1000.0


@pytest.mark.parametrize("hold", [0.1, 0.3, 0.5])
def test_folded_hold_backswing_end_is_the_end_of_the_plateau(hold):
    for seed in range(20):
        window, sm, t0, t1 = folded_throw(hold, jitter=1.0, seed=seed)
        ph = find_phases(window, sm, cfg_for())
        assert ph is not None, (hold, seed)
        end = round(t1 / 1000.0 * 30)
        assert abs(ph.backswing_end - end) <= 2, (hold, seed, ph)
        start = round(t0 / 1000.0 * 30)
        if hold >= 0.3:
            assert ph.backswing_end - start >= 6, (hold, seed)  # nunca al comienzo de la meseta


def test_backswing_end_with_a_sharp_minimum_is_the_argmin():
    ang = [90.0, 90.0, 80.0, 60.0, 40.0, 30.0, 45.0, 70.0, 90.0, 120.0, 150.0, 170.0, 170.0]
    window, sm = hand_window(ang, 10)
    ph = find_phases(window, sm, cfg_for(aim_wrist_speed_max=1e9))
    assert ph is not None and ph.backswing_end == 5


@pytest.mark.parametrize("hold", [0.3, 0.5])
def test_folded_aim_style_aim_end_lies_on_the_hold_and_duration_is_stable(hold):
    durs = []
    for seed in range(20):
        window, sm, t0, t1 = folded_throw(hold, jitter=1.0, seed=seed)
        ph = find_phases(window, sm, cfg_for())
        assert ph is not None, (hold, seed)
        assert 1 <= ph.backswing_end - ph.aim_end <= 4, (hold, seed, ph)
        assert ph.aim_end >= round(t0 / 1000.0 * 30), (hold, seed, ph)
        t = [f.t_capture_ms for f in window.frames]
        durs.append(t[ph.follow_end] - t[ph.aim_end])
    durs = np.array(durs, dtype=float)
    assert durs.std() < 40.0
    assert 200.0 < durs.mean() < 600.0  # la extensión dura ~0,24 s: la duración es corta, no la meseta


@pytest.mark.parametrize("side", ["right", "left"])
def test_classic_style_aim_end_is_the_end_of_the_extended_aim(side):
    for seed in range(8):
        st = synthetic_throw(side=side, jitter_px=1.0, seed=seed)  # sin pausa en el fondo del retroceso
        window = ThrowWindow(tuple(st.frames), st.peak_index, "auto")
        ph = find_phases(window, smooth_window(window.frames, CFG), cfg_for(side))
        assert ph is not None, seed
        assert abs(ph.aim_end - frame_of(st, st.aim_end_t_ms)) <= 1, (seed, ph)


def test_no_measured_slow_frame_in_the_lookback_is_none():
    # Los frames 1..5 están quietos, pero sin muñeca medida (NaN): no hay rapidez medida, no hay apuntado.
    ang = [90.0] * 6 + [30.0, 60.0, 100.0, 120.0, 150.0, 170.0, 170.0, 170.0]
    window, sm = hand_window(ang, 8)
    assert find_phases(window, sm, cfg_for()) is not None
    sm_nan = sm.copy()
    sm_nan[1:6, 16] = np.nan
    assert find_phases(window, sm_nan, cfg_for()) is None


def test_window_starting_mid_backswing_is_none_not_frame_zero():
    st = synthetic_throw()
    start = frame_of(st, 1100.0)  # el retroceso va de 1,0 s a 1,3 s
    frames = tuple(st.frames[start:])
    window = ThrowWindow(frames, st.peak_index - start, "auto")
    assert find_phases(window, smooth_window(frames, CFG), cfg_for()) is None


def test_still_moment_older_than_lookback_is_not_used():
    st = synthetic_throw()
    window = ThrowWindow(tuple(st.frames), st.peak_index, "auto")
    sm = smooth_window(window.frames, CFG)
    assert find_phases(window, sm, cfg_for()) is not None
    # El apuntado terminó 0,3 s antes del mínimo del codo: con 0,2 s de lookback queda fuera.
    assert find_phases(window, sm, cfg_for(elbow_min_lookback_s=0.2)) is None


def test_first_frame_speed_is_not_a_measurement():
    # Ventana donde solo el frame 0 sería "quieto" por convención (rapidez 0): no cuenta (única guarda:
    # la rapidez del frame 0 se trata como NaN).
    ang = [90.0, 120.0, 90.0, 120.0, 90.0, 120.0, 30.0, 90.0, 90.0] + [170.0] * 6
    window, sm = hand_window(ang, 8)
    assert find_phases(window, sm, cfg_for()) is None


# --- fin del acompañamiento -----------------------------------------------------
def held_throw_duration_stats(seeds, jitter=1.0):
    """(follow_end - verdad en frames, duración en ms) para cada semilla con extensión sostenida."""
    errs, durs = [], []
    for seed in seeds:
        st = synthetic_throw(jitter_px=jitter, seed=seed)
        window = ThrowWindow(tuple(st.frames), st.peak_index, "auto")
        sm = smooth_window(window.frames, CFG)
        ph = find_phases(window, sm, cfg_for())
        assert ph is not None, seed
        errs.append(ph.follow_end - frame_of(st, st.follow_end_t_ms))
        durs.append(st.frames[ph.follow_end].t_capture_ms - st.frames[ph.aim_end].t_capture_ms)
    return np.array(errs), np.array(durs, dtype=float)


def test_follow_end_on_a_held_extension_is_stable_across_jitter_seeds():
    errs, durs = held_throw_duration_stats(range(24))
    assert np.all(np.abs(errs) <= 2)
    assert durs.std() < 40.0  # con el argmax simple la desviación era de ~126 ms


def test_follow_end_is_strictly_after_release_even_if_release_is_near_the_maximum():
    ang = [90.0] * 6 + [30.0, 100.0, 170.0, 171.0, 171.0, 170.5]
    window, sm = hand_window(ang, 8)  # el ángulo en release (170) ya está dentro de la tolerancia del máximo (171)
    ph = find_phases(window, sm, cfg_for())
    assert ph == Phases(aim_end=5, backswing_end=6, release=8, follow_end=9)


def test_release_as_the_strict_maximum_means_no_follow_through():
    # El máximo incluye el frame de la suelta: si el codo ya solo se cierra después, no hay acompañamiento.
    ang = [90.0] * 6 + [30.0, 100.0, 170.0, 160.0, 150.0, 140.0]
    window, sm = hand_window(ang, 8)
    assert find_phases(window, sm, cfg_for()) is None


def test_follow_end_tolerance_is_measured_from_a_maximum_at_release():
    # Máximo en la suelta (170); después 160, 169 (dentro de la tolerancia de 2 grados), 150.
    ang = [90.0] * 6 + [30.0, 100.0, 170.0, 160.0, 169.0, 150.0]
    window, sm = hand_window(ang, 8)
    ph = find_phases(window, sm, cfg_for())
    assert ph is not None and ph.follow_end == 10


def test_extension_exactly_at_elbow_min_rise_deg_counts():
    ang = [60.0] * 5 + [50.0, 50.0, 56.0] + [62.0] * 4
    window, sm = hand_window(ang, 8)
    a = elbow_angles(sm, "right")
    rise = float(a[8:].max() - a[:9].min())  # la extensión exacta que mide el código (~12 grados)
    assert rise == pytest.approx(12.0, abs=1e-6)
    assert find_phases(window, sm, cfg_for(elbow_min_rise_deg=rise)) is not None
    assert find_phases(window, sm, cfg_for(elbow_min_rise_deg=float(np.nextafter(rise, np.inf)))) is None


def test_follow_end_is_first_frame_within_tolerance_of_the_maximum():
    # Mínimo del codo en el frame 6, suelta en el 8; tras la suelta: 100 120 150 169,5 171 172 172 171,5 172 171.
    ang = [90.0] * 6 + [30.0, 60.0, 100.0, 120.0, 150.0, 169.5, 171.0, 172.0, 172.0, 171.5, 172.0, 171.0]
    window, sm = hand_window(ang, 8)
    ph = find_phases(window, sm, cfg_for())
    # Máximo 172, tolerancia 2: el primer frame con >= 170 es el 12 (171).
    assert ph is not None and (ph.aim_end, ph.backswing_end, ph.release, ph.follow_end) == (5, 6, 8, 12)
    cfg = cfg_for()
    cfg["phases"]["follow_end_tolerance_deg"] = 0.0
    assert find_phases(window, sm, cfg).follow_end == 13  # primer 172 exacto
    cfg["phases"]["follow_end_tolerance_deg"] = 3.0
    assert find_phases(window, sm, cfg).follow_end == 11  # 169,5 >= 172 - 3


# --- compuerta de calidad -------------------------------------------------------
N = 60
PH = Phases(aim_end=10, backswing_end=20, release=30, follow_end=49)  # intervalo 10..49 = 40 frames


def gate_window(n=N):
    st = synthetic_throw()
    return ThrowWindow(tuple(st.frames[:n]), n // 2, "auto")


def hide(window, landmark, frames, vis=0.2):
    out = list(window.frames)
    for i in frames:
        lm = out[i].landmarks.copy()
        lm[landmark, 3] = vis
        out[i] = replace(out[i], landmarks=lm)
    return replace(window, frames=tuple(out))


def gate(window, phases=PH, side="right", min_vis=MIN_VIS, frac=FRAC):
    return quality_gate(window, phases, side, min_vis, min_frame_fraction=frac)


def test_quality_gate_passes_when_everything_is_visible():
    assert gate(gate_window()) == (True, None)


def test_quality_gate_reports_worst_joint():
    w = gate_window()
    elbow = ARM_LANDMARKS["right"][1]
    # 30 % de los frames de la ventana con vis 0,2 en el codo.
    w = hide(w, elbow, range(10, 10 + 12))
    assert gate(w) == (False, "no veo tu codo")


@pytest.mark.parametrize(
    "landmark,reason",
    [
        (ARM_LANDMARKS["right"][1], "no veo tu codo"),
        (ARM_LANDMARKS["right"][0], "no veo tu hombro"),
        (ARM_LANDMARKS["right"][2], "no veo tu muñeca"),
        (HIP_LANDMARKS["right"], "no veo tu cadera"),
    ],
)
def test_quality_gate_each_reason(landmark, reason):
    w = hide(gate_window(), landmark, range(10, 50))
    assert gate(w) == (False, reason)


def test_quality_gate_left_arm_uses_left_landmarks():
    w = gate_window()
    left = ARM_LANDMARKS["left"]
    assert gate(hide(w, left[1], range(10, 50)), side="left") == (False, "no veo tu codo")
    assert gate(hide(w, HIP_LANDMARKS["left"], range(10, 50)), side="left") == (False, "no veo tu cadera")
    # El codo derecho oculto no afecta al brazo izquierdo.
    assert gate(hide(w, ARM_LANDMARKS["right"][1], range(10, 50)), side="left") == (True, None)


def test_quality_gate_picks_the_lowest_visible_fraction():
    w = hide(gate_window(), ARM_LANDMARKS["right"][2], range(10, 20))  # muñeca: 25 % oculta
    w = hide(w, HIP_LANDMARKS["right"], range(10, 30))  # cadera: 50 % oculta
    assert gate(w) == (False, "no veo tu cadera")


def test_quality_gate_ties_broken_elbow_shoulder_wrist_hip():
    sh, el, wr = ARM_LANDMARKS["right"]
    hip = HIP_LANDMARKS["right"]
    base = gate_window()
    hidden = range(10, 50)
    w = base
    for lm in (hip, wr, sh, el):
        w = hide(w, lm, hidden)
    assert gate(w) == (False, "no veo tu codo")
    w = base
    for lm in (hip, wr, sh):
        w = hide(w, lm, hidden)
    assert gate(w) == (False, "no veo tu hombro")
    w = hide(hide(base, hip, hidden), wr, hidden)
    assert gate(w) == (False, "no veo tu muñeca")


def test_quality_gate_exact_ninety_percent_boundary():
    ph = Phases(0, 3, 6, 9)  # 10 frames
    el = ARM_LANDMARKS["right"][1]
    w = gate_window()
    assert gate(hide(w, el, [4]), ph) == (True, None)  # 9/10 = 0,9 pasa
    assert gate(hide(w, el, [4, 5]), ph) == (False, "no veo tu codo")  # 8/10 no pasa


def test_quality_gate_visibility_equal_to_threshold_counts_as_visible():
    el = ARM_LANDMARKS["right"][1]
    w = hide(gate_window(), el, range(10, 50), vis=MIN_VIS)
    assert gate(w) == (True, None)


def test_quality_gate_only_looks_inside_the_interval():
    el = ARM_LANDMARKS["right"][1]
    w = hide(gate_window(), el, list(range(0, 10)) + list(range(50, 60)))
    assert gate(w) == (True, None)


def test_quality_gate_nan_visibility_is_not_visible():
    el = ARM_LANDMARKS["right"][1]
    w = hide(gate_window(), el, range(10, 50), vis=np.nan)
    assert gate(w) == (False, "no veo tu codo")


def test_quality_gate_without_phases_uses_whole_window():
    w = gate_window()
    assert gate(w, None) == (True, None)
    wr = ARM_LANDMARKS["right"][2]
    assert gate(hide(w, wr, range(0, N)), None) == (False, "no veo tu muñeca")
    # Ocultar solo dentro del intervalo de las fases no basta si se evalúa toda la ventana.
    assert gate(hide(w, wr, range(10, 50)), None) == (False, "no veo tu muñeca")


def test_quality_gate_empty_window_fails_with_elbow_reason():
    assert gate(ThrowWindow((), 0, "auto"), None) == (False, "no veo tu codo")
    assert gate(gate_window(), Phases(20, 21, 22, 5)) == (False, "no veo tu codo")  # intervalo vacío


def test_quality_gate_uses_raw_visibility_and_min_vis_argument():
    el = ARM_LANDMARKS["right"][1]
    w = hide(gate_window(), el, range(10, 50), vis=0.6)
    assert gate(w, min_vis=0.5) == (True, None)
    assert gate(w, min_vis=0.7) == (False, "no veo tu codo")


def test_quality_gate_reason_never_mentions_error():
    w = hide(gate_window(), ARM_LANDMARKS["right"][1], range(10, 50))
    assert "error" not in gate(w)[1].lower()
