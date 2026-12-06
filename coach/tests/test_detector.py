"""Pruebas del detector automático de lanzamientos (máquina de estados pura, spec §7)."""

import copy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from coach.config import load_config
from coach.detector import MAX_FRAME_GAP_MS, Detector, StateChange
from coach.kinematics import ARM_LANDMARKS, smooth_window, speeds
from synthetic import FOREARM_PX, aim_then_lower, arm_frames, cosine_profile, frame_times, idle_sequence
from synthetic import synthetic_throw, walking_sequence

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.toml"
CFG = load_config(CONFIG_PATH)
DET = CFG["detector"]
POST_PEAK_MS = DET["post_peak_s"] * 1000
REFRACTORY_MS = DET["refractory_s"] * 1000


def cfg_with(**detector):
    """Copia de la config con claves de `[detector]` cambiadas (solo en memoria)."""
    cfg = copy.deepcopy(CFG)
    cfg["detector"].update(detector)
    return cfg


def run(frames, side="right", det=None):
    """Alimenta los frames en orden; devuelve (detector, picos, estados tras cada frame, cambios)."""
    det = det or Detector(CFG, side)
    peaks, states, changes = [], [], []
    for f in frames:
        p = det.update(f)
        if p is not None:
            peaks.append(p)
        states.append(det.state)
        changes.extend(det.changes)
    return det, peaks, states, changes


def shift(frames, dt_ms):
    return [replace(f, t_capture_ms=f.t_capture_ms + dt_ms) for f in frames]


def wrist_speed_forearms(frames, side="right"):
    """Rapidez de muñeca de referencia (antebrazos/s) con el suavizado por ventana de kinematics."""
    sm = smooth_window(frames, CFG)
    t = np.array([f.t_capture_ms for f in frames])
    return speeds(sm[:, ARM_LANDMARKS[side][2]], t) / FOREARM_PX


def with_landmarks(frame, fn):
    lm = frame.landmarks.copy()
    fn(lm)
    return replace(frame, landmarks=lm)


# --- tests del plan ------------------------------------------------------------


def test_single_throw_detected_once():
    st = synthetic_throw(jitter_px=1.0, seed=3)
    det, peaks, states, _ = run(st.frames)
    assert len(peaks) == 1
    assert abs(peaks[0] - st.peak_t_ms) <= 1000 / 30 + 1  # ±1 frame del pico real
    assert "throwing" in states and states[-1] in ("rest", "aiming")


def test_double_peak_counts_once():
    # Picos iguales (gana el primero) y segundo pico más alto (el pico se mueve): un solo lanzamiento.
    for fraction in (0.5, 0.35):
        st = synthetic_throw(double_peak_ms=400, first_stroke_fraction=fraction)
        _, peaks, _, _ = run(st.frames)
        assert len(peaks) == 1, fraction
        assert abs(peaks[0] - st.peak_t_ms) <= 1000 / 30 + 1, fraction
    # Con el segundo más alto el pico devuelto es el segundo, 400 ms después del primero.
    st = synthetic_throw(double_peak_ms=400, first_stroke_fraction=0.35)
    _, peaks, _, _ = run(st.frames)
    assert peaks[0] >= st.backswing_end_t_ms + 400


def test_refractory_blocks_manual_after_auto():
    st = synthetic_throw()
    det = Detector(CFG, "right")
    t_detect = None
    for f in st.frames:
        if det.update(f) is not None:
            t_detect = f.t_capture_ms
            break
    assert t_detect is not None and det.state == "cooldown"
    assert det.manual(t_detect + 100) is None
    assert det.changes == ()
    assert det.state == "cooldown"
    # Pasado el refractario, Espacio vuelve a valer.
    later = [f for f in st.frames if f.t_capture_ms >= t_detect + REFRACTORY_MS]
    det.update(later[0])
    assert det.state == "rest"
    assert det.manual(later[0].t_capture_ms + 10) == later[0].t_capture_ms + 10


def test_no_throw_when_only_walking():
    frames = walking_sequence(6.0, jitter_px=1.0)
    # La secuencia no es trivial: muñeca bajo el codo, pero rápida y con mínimos del codo.
    r, e, w = ARM_LANDMARKS["right"]
    assert all(f.landmarks[w, 1] > f.landmarks[e, 1] for f in frames)
    sp = wrist_speed_forearms(frames)
    assert np.nanmax(sp) > 2 * DET["throw_wrist_speed_min"]
    assert np.mean(sp > DET["throw_wrist_speed_min"]) > 0.5
    _, peaks, states, _ = run(frames)
    assert peaks == []
    assert "throwing" not in states and "aiming" not in states


# --- estados y transiciones ----------------------------------------------------


def test_state_sequence_and_changes_of_one_throw():
    st = synthetic_throw()
    det, peaks, states, changes = run(st.frames)
    assert [(c.from_state, c.to_state) for c in changes] == [
        ("rest", "aiming"),
        ("aiming", "throwing"),
        ("throwing", "cooldown"),
        ("cooldown", "rest"),
    ]
    assert all(isinstance(c, StateChange) for c in changes)
    t = {(c.from_state, c.to_state): c.t_capture_ms for c in changes}
    # REPOSO → APUNTANDO: aim_still_s de quietud con la muñeca arriba (el primer frame no tiene rapidez).
    first_still = st.frames[1].t_capture_ms
    aim_due = first_still + DET["aim_still_s"] * 1000
    assert aim_due <= t[("rest", "aiming")] <= aim_due + 34
    assert st.backswing_end_t_ms < t[("aiming", "throwing")] <= peaks[0]
    assert t[("cooldown", "rest")] - t[("throwing", "cooldown")] >= REFRACTORY_MS
    assert t[("cooldown", "rest")] - t[("throwing", "cooldown")] < REFRACTORY_MS + 34


def test_peak_is_max_speed_frame_and_returned_once_post_peak_after():
    st = synthetic_throw(jitter_px=0.8, seed=11)
    det = Detector(CFG, "right")
    returns = [(f.t_capture_ms, det.update(f)) for f in st.frames]
    hits = [(t, p) for t, p in returns if p is not None]
    assert len(hits) == 1
    t_ret, peak = hits[0]
    times = [f.t_capture_ms for f in st.frames]
    i_peak = times.index(peak)
    assert abs(i_peak - st.peak_index) <= 1
    # Coincide también con el máximo de la rapidez de referencia (±1 frame).
    assert abs(i_peak - int(np.nanargmax(wrist_speed_forearms(st.frames)))) <= 1
    # Se devuelve en el primer frame con t − pico ≥ post_peak_s.
    i_ret = times.index(t_ret)
    assert t_ret - peak >= POST_PEAK_MS
    assert times[i_ret - 1] - peak < POST_PEAK_MS


def test_left_arm_side():
    st = synthetic_throw(side="left", jitter_px=1.0, seed=5)
    _, peaks, _, _ = run(st.frames, side="left")
    assert len(peaks) == 1 and abs(peaks[0] - st.peak_t_ms) <= 34
    # El brazo derecho de esa secuencia cuelga quieto: con side="right" no hay lanzamiento.
    _, peaks_r, states_r, _ = run(st.frames, side="right")
    assert peaks_r == [] and "throwing" not in states_r


def test_fast_motion_without_elbow_minimum_does_not_trigger():
    # Apuntado y después solo un retroceso rápido (el codo se dobla sin volver a abrirse).
    st = synthetic_throw(backswing_s=0.15, backswing_elbow_deg=20.0, end_elbow_deg=20.0, forward_s=0.2)
    sp = wrist_speed_forearms(st.frames)
    assert np.nanmax(sp) > DET["throw_wrist_speed_min"]
    _, peaks, states, _ = run(st.frames)
    assert "aiming" in states
    assert peaks == [] and "throwing" not in states


def test_fast_translation_with_constant_elbow_does_not_trigger():
    # Todo el brazo se desplaza rápido (el jugador da un paso) con el codo fijo: sin mínimo del codo.
    from synthetic import arm_frames, frame_times

    times = frame_times(90)

    def shoulder(t):
        u = min(max((t - 1000) / 400.0, 0.0), 1.0)
        return (400.0 + 600.0 * (1 - np.cos(np.pi * u)) / 2, 360.0)

    frames = arm_frames(times, shoulder=shoulder, upper_deg=lambda t: 10.0, elbow_deg=lambda t: 90.0)
    assert np.nanmax(wrist_speed_forearms(frames)) > DET["throw_wrist_speed_min"]
    _, peaks, states, _ = run(frames)
    assert "aiming" in states and "throwing" not in states and peaks == []


def test_aiming_returns_to_rest_when_arm_lowers():
    # Apunta 1 s y después baja el brazo despacio (3 s, por debajo del umbral de lanzamiento).
    from synthetic import arm_frames, cosine_profile, frame_times

    times = frame_times(150)
    frames = arm_frames(
        times,
        shoulder=lambda t: (560.0, cosine_profile(360.0, [(1.0, 360.0), (3.0, 250.0)], 0)(t)),
        upper_deg=cosine_profile(10.0, [(1.0, 10.0), (3.0, -90.0)], 0),
        elbow_deg=cosine_profile(90.0, [(1.0, 90.0), (3.0, 165.0)], 0),
    )
    assert np.nanmax(wrist_speed_forearms(frames)) < DET["throw_wrist_speed_min"]
    r, e, w = ARM_LANDMARKS["right"]
    t_below = next(f.t_capture_ms for f in frames if f.landmarks[w, 1] > f.landmarks[e, 1])
    det, peaks, states, changes = run(frames)
    assert [(c.from_state, c.to_state) for c in changes] == [("rest", "aiming"), ("aiming", "rest")]
    t_back = changes[1].t_capture_ms
    assert t_below + DET["aim_still_s"] * 1000 <= t_back <= t_below + DET["aim_still_s"] * 1000 + 100
    assert states[-1] == "rest" and peaks == []


def test_invalid_frame_breaks_aim_streak():
    st = synthetic_throw(aim_s=2.0)
    vis = ARM_LANDMARKS["right"][1]
    frames = list(st.frames)
    # Codo poco visible en el frame 5: la racha de quietud empieza de nuevo después.
    frames[5] = with_landmarks(frames[5], lambda lm: lm.__setitem__((vis, 3), 0.1))
    _, _, _, changes = run(frames)
    t_aim = next(c.t_capture_ms for c in changes if c.to_state == "aiming")
    assert t_aim >= frames[6].t_capture_ms + DET["aim_still_s"] * 1000
    _, _, _, changes_clean = run(st.frames)
    assert t_aim > next(c.t_capture_ms for c in changes_clean if c.to_state == "aiming")


@pytest.mark.parametrize("kind", ["low_visibility", "nan"])
def test_short_invalid_run_during_aiming_keeps_state_and_still_detects(kind):
    st = synthetic_throw(aim_s=1.5)
    frames = list(st.frames)
    joints = list(ARM_LANDMARKS["right"])

    def spoil(lm):
        if kind == "nan":
            lm[:] = np.nan
        else:
            lm[joints, 3] = 0.2

    bad = range(25, 29)  # ~130 ms, dentro del apuntado (< aim_still_s)
    for i in bad:
        frames[i] = with_landmarks(frames[i], spoil)
    _, peaks, states, _ = run(frames)
    assert states[24] == "aiming"
    assert all(states[i] == "aiming" for i in bad)
    assert len(peaks) == 1 and abs(peaks[0] - st.peak_t_ms) <= 34


def test_invalid_frames_never_move_the_peak():
    st = synthetic_throw()
    times = [f.t_capture_ms for f in st.frames]
    _, clean_peaks, clean_states, _ = run(st.frames)
    frames = list(st.frames)
    w = ARM_LANDMARKS["right"][2]
    # Justo después del pico, un frame poco visible con la muñeca "teletransportada".
    i = times.index(clean_peaks[0]) + 2
    assert clean_states[i] == "throwing"

    def glitch(lm):
        lm[w, 0] = 0.05
        lm[w, 3] = 0.1

    frames[i] = with_landmarks(frames[i], glitch)
    _, peaks, _, _ = run(frames)
    assert peaks == clean_peaks
    # Control: el mismo salto con buena visibilidad sí movería el pico (la prueba no es vacía).
    frames[i] = with_landmarks(st.frames[i], lambda lm: lm.__setitem__((w, 0), 0.05))
    _, moved, _, _ = run(frames)
    assert moved != clean_peaks


def test_frame_gap_resets_to_rest():
    st = synthetic_throw(aim_s=1.0)
    aim = st.frames[:25]  # ya apuntando
    det, _, states, _ = run(aim)
    assert states[-1] == "aiming"
    # La cámara se pierde más de 1 s: el resto del gesto llega tarde y sin apuntado previo.
    rest_of_throw = shift(st.frames[25:], MAX_FRAME_GAP_MS + 500)
    p = det.update(rest_of_throw[0])
    assert det.state == "rest"
    assert [(c.from_state, c.to_state) for c in det.changes] == [("aiming", "rest")]
    assert det.changes[0].t_capture_ms == rest_of_throw[0].t_capture_ms
    assert p is None
    _, peaks, states, _ = run(rest_of_throw[1:], det=det)
    # Tras el reinicio hace falta volver a apuntar aim_still_s: el lanzamiento ya en curso no cuenta.
    assert peaks == [] and "throwing" not in states


def test_gap_of_exactly_max_is_not_a_reset():
    st = synthetic_throw(aim_s=1.0)
    det, _, _, _ = run(st.frames[:25])
    nxt = replace(st.frames[25], t_capture_ms=st.frames[24].t_capture_ms + MAX_FRAME_GAP_MS)
    det.update(nxt)
    assert det.state == "aiming" and det.changes == ()


def test_cooldown_then_rest_then_second_throw():
    a = synthetic_throw(jitter_px=0.5, seed=1)
    b = synthetic_throw(jitter_px=0.5, seed=2, t0_ms=a.frames[-1].t_capture_ms + 33)
    _, peaks, _, _ = run(a.frames + b.frames)
    assert len(peaks) == 2
    assert abs(peaks[0] - a.peak_t_ms) <= 34 and abs(peaks[1] - b.peak_t_ms) <= 34


def test_idle_never_detects():
    """Solo cubre el reposo quieto o lento; los casos rápidos son caminar y bajar el brazo."""
    frames = idle_sequence(10.0, jitter_px=1.5, seed=4)
    _, peaks, states, _ = run(frames)
    assert peaks == [] and set(states) == {"rest"}


def test_determinism_two_fresh_detectors():
    a = synthetic_throw(jitter_px=1.5, seed=7)
    b = synthetic_throw(jitter_px=1.5, seed=8, t0_ms=a.frames[-1].t_capture_ms + 33, double_peak_ms=400)
    frames = a.frames + walking_sequence(3.0, t0_ms=b.frames[-1].t_capture_ms + 33) + b.frames
    frames = sorted(frames, key=lambda f: f.t_capture_ms)
    _, p1, s1, c1 = run(frames)
    _, p2, s2, c2 = run(frames)
    assert p1 == p2 and s1 == s2 and c1 == c2
    assert len(p1) >= 1


def test_changes_exposed_per_call():
    st = synthetic_throw()
    det = Detector(CFG, "right")
    assert det.state == "rest" and det.changes == ()
    n_with_change = 0
    for f in st.frames:
        det.update(f)
        assert isinstance(det.changes, tuple)
        n_with_change += bool(det.changes)
        for c in det.changes:
            assert c.t_capture_ms == f.t_capture_ms
    assert n_with_change == 4


# --- manual (Espacio) ----------------------------------------------------------


def _detector_in(state):
    st = synthetic_throw()
    det = Detector(CFG, "right")
    last = None
    for f in st.frames:
        det.update(f)
        last = f.t_capture_ms
        if det.state == state:
            return det, last, st
    raise AssertionError(f"nunca llegó a {state}")


@pytest.mark.parametrize("state", ["aiming", "throwing"])
def test_manual_accepted_outside_cooldown(state):
    det, last, st = _detector_in(state)
    assert det.manual(last + 5) == last + 5
    assert det.state == "cooldown"
    assert det.changes == (StateChange(state, "cooldown", last + 5),)
    # Nada automático después: el manual canceló la detección en curso.
    later = [f for f in st.frames if f.t_capture_ms > last]
    _, peaks, _, _ = run(later, det=det)
    assert peaks == []


def test_manual_in_rest():
    det = Detector(CFG, "right")
    assert det.manual(1234) == 1234
    assert det.state == "cooldown"
    assert det.changes == (StateChange("rest", "cooldown", 1234),)
    # El refractario cuenta desde la pulsación.
    frames = idle_sequence(2.0, t0_ms=1250)
    _, _, _, changes = run(frames, det=det)
    back = [c for c in changes if c.to_state == "rest"]
    assert back and back[0].t_capture_ms >= 1234 + REFRACTORY_MS
    assert back[0].t_capture_ms < 1234 + REFRACTORY_MS + 34


def test_manual_in_cooldown_ignored():
    det, last, _ = _detector_in("cooldown")
    assert det.manual(last + 1) is None
    assert det.changes == () and det.state == "cooldown"


def test_manual_twice_second_ignored():
    det = Detector(CFG, "right")
    assert det.manual(100) == 100
    assert det.manual(400) is None


# --- mínimo real del codo (ronda 1) ----------------------------------------------


@pytest.mark.parametrize("lower_s", [0.3, 0.5, 0.8, 1.2])
@pytest.mark.parametrize("jitter_px", [0.0, 1.0])
def test_lowering_the_arm_after_aiming_is_not_a_throw(lower_s, jitter_px):
    frames = aim_then_lower(lower_s, jitter_px=jitter_px, seed=int(lower_s * 10))
    _, peaks, states, _ = run(frames)
    assert "aiming" in states  # sí apuntó: la prueba llega a la condición de lanzamiento
    assert peaks == [] and "throwing" not in states


def test_dip_requirement_is_what_blocks_the_lowering():
    frames = aim_then_lower(0.5, jitter_px=1.0, seed=5)
    assert np.nanmax(wrist_speed_forearms(frames)) > DET["throw_wrist_speed_min"]
    _, peaks, states, _ = run(frames, det=Detector(cfg_with(elbow_min_dip_deg=0.0), "right"))
    assert len(peaks) == 1 and "throwing" in states


def test_throw_still_detected_with_dip_rule_and_jitter():
    for seed in range(5):
        st = synthetic_throw(jitter_px=1.5, seed=seed)
        _, peaks, _, _ = run(st.frames)
        assert len(peaks) == 1 and abs(peaks[0] - st.peak_t_ms) <= 34, seed


# --- mutantes que sobrevivían (ronda 1) ------------------------------------------


def test_gap_reset_forgets_pre_gap_wrist():
    # Apuntando; la cámara se pierde 1,5 s y vuelve con el brazo quieto, desplazado 100 px.
    still = synthetic_throw(aim_s=3.0).frames[:25]
    det, _, states, _ = run(still)
    assert states[-1] == "aiming"
    t1 = still[-1].t_capture_ms + MAX_FRAME_GAP_MS + 500
    moved = synthetic_throw(aim_s=3.0, shoulder_xy=(660.0, 360.0), t0_ms=t1).frames[:20]
    _, _, _, changes = run(moved, det=det)
    assert (changes[0].from_state, changes[0].to_state) == ("aiming", "rest")
    t_aim = next(c.t_capture_ms for c in changes if c.to_state == "aiming")
    # Tras el reinicio el primer frame no tiene rapidez (el salto no cuenta): la racha empieza en el segundo.
    assert t_aim >= moved[1].t_capture_ms + DET["aim_still_s"] * 1000
    assert t_aim < moved[1].t_capture_ms + DET["aim_still_s"] * 1000 + 34


def test_one_frame_forearm_foreshortening_does_not_trigger():
    # Pliegue y extensión lentos (codo 90 → 70 → 110, rapidez < umbral) y, en mitad de la extensión,
    # un frame con el codo saltando hacia la muñeca (antebrazo aparente ×0,25; la muñeca no se mueve).
    times = frame_times(120)
    elbow = cosine_profile(90.0, [(1.0, 90.0), (0.5, 70.0), (0.5, 110.0), (1.5, 110.0)], 0)
    frames = arm_frames(times, shoulder=lambda t: (560.0, 360.0), upper_deg=lambda t: 10.0, elbow_deg=elbow)
    sp = wrist_speed_forearms(frames)
    assert np.nanmax(sp) < DET["throw_wrist_speed_min"]
    _, clean_peaks, clean_states, _ = run(frames)
    assert clean_peaks == [] and "aiming" in clean_states
    s_i, e_i, w_i = ARM_LANDMARKS["right"]
    k = times.index(next(t for t in times if t >= 1750))

    def foreshorten(lm):
        lm[e_i, :2] = lm[e_i, :2] + 0.75 * (lm[w_i, :2] - lm[e_i, :2])

    frames[k] = with_landmarks(frames[k], foreshorten)
    _, peaks, states, _ = run(frames)
    assert peaks == [] and "throwing" not in states


def test_elbow_minimum_older_than_lookback_does_not_count():
    # Pliega el codo, espera apuntando más que elbow_min_lookback_s y acelera sin volver a plegar.
    hold_s = DET["elbow_min_lookback_s"] + 0.5
    st = synthetic_throw(backswing_hold_s=hold_s)
    _, peaks, states, _ = run(st.frames)
    t_forward = st.backswing_end_t_ms + hold_s * 1000
    i_forward = next(i for i, f in enumerate(st.frames) if f.t_capture_ms >= t_forward)
    assert states[i_forward - 1] == "aiming"  # sigue apuntando al empezar la aceleración
    assert peaks == [] and "throwing" not in states
    # Control: con la espera más corta que el lookback sí es un lanzamiento.
    st = synthetic_throw(backswing_hold_s=DET["elbow_min_lookback_s"] / 4)
    assert len(run(st.frames)[1]) == 1


def test_elbow_history_stays_bounded():
    det = Detector(CFG, "right")
    frames = idle_sequence(60.0, jitter_px=1.0)
    run(frames, det=det)
    fps = 30
    assert len(det._elbow_hist) <= DET["elbow_min_lookback_s"] * fps + 2


def test_minimum_at_oldest_sample_never_counts_even_without_dip():
    # Con elbow_min_dip_deg = 0 solo queda "el mínimo no es la muestra más antigua": un codo que se
    # abre sin parar (apuntado abriéndose despacio y después una extensión rápida) no pasa por un mínimo.
    forward = cosine_profile(100.0, [(0.24, 175.0), (1.0, 175.0)], 1000)
    frames = arm_frames(
        frame_times(60),
        shoulder=lambda t: (560.0, 360.0),
        upper_deg=lambda t: 10.0,
        elbow_deg=lambda t: 90.0 + 10.0 * t / 1000.0 if t < 1000 else forward(t),
    )
    assert np.nanmax(wrist_speed_forearms(frames)) > DET["throw_wrist_speed_min"]
    _, peaks, states, _ = run(frames, det=Detector(cfg_with(elbow_min_dip_deg=0.0), "right"))
    assert "aiming" in states
    assert peaks == [] and "throwing" not in states
