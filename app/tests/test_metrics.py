"""Pruebas de `compute_metrics` y `pose_key` (spec §8): valores calculados a mano, escala, NaN."""

import math
from pathlib import Path

import numpy as np
import pytest

from dartapp.config import load_config
from dartapp.kinematics import smooth_window, speeds, to_pixels
from dartapp.metrics import compute_metrics, pose_key
from dartapp.phases import find_phases
from dartapp.types import FrameSample, Phases, PoseKey, ThrowWindow
from synthetic import arm_frames, cosine_profile, frame_times, synthetic_throw

CFG = load_config(Path(__file__).resolve().parents[1] / "config.toml")
KEYS = {
    "elbow_drift",
    "trunk_drift",
    "elbow_min_angle_deg",
    "follow_through_angle_deg",
    "throw_duration_ms",
    "elbow_drop",
}

# Ventana construida a mano: 12 frames cada 100 ms; fases en 2, 5, 8 y 11.
T = 12
PH = Phases(aim_end=2, backswing_end=5, release=8, follow_end=11)
SHOULDER_R, SHOULDER_L = (100.0, 100.0), (80.0, 100.0)  # derecho (12) e izquierdo (11)
HIP_R, HIP_L = (100.0, 400.0), (80.0, 400.0)  # tronco: de (90,100) a (90,400) -> 300 px
ELBOW = (100.0, 200.0)  # brazo superior: 100 px
WRIST = (200.0, 200.0)  # ángulo del codo: 90 grados


def window_t(n=T, step=100):
    frames = tuple(FrameSample(i * step, 1280, 720, np.zeros((33, 5))) for i in range(n))
    return ThrowWindow(frames, 8, "auto")


def base():
    """(T, 33, 2) con el brazo derecho en reposo."""
    sm = np.zeros((T, 33, 2))
    sm[:, 12], sm[:, 11] = SHOULDER_R, SHOULDER_L
    sm[:, 14], sm[:, 16] = ELBOW, WRIST
    sm[:, 24], sm[:, 23] = HIP_R, HIP_L
    return sm


def wrist_at(theta_deg):
    """Muñeca a 100 px del codo (100,200) con ángulo interior del codo `theta_deg` (hombro en (100,100))."""
    r = math.radians(theta_deg)
    return (100.0 + 100.0 * math.sin(r), 200.0 - 100.0 * math.cos(r))


def handmade():
    """Ventana con valores conocidos (ver comentarios)."""
    sm = base()
    sm[0, 14] = (100.0, 1100.0)  # atípico: mediana del brazo superior sigue en 100 (la media no)
    # Las métricas de intervalo parten de backswing_end (frame 5), no de aim_end (frame 2): el frame 5 se mueve.
    sm[5, 14] = (103.0, 204.0)  # codo en backswing_end
    sm[5, 12], sm[5, 11] = (105.0, 109.0), (85.0, 109.0)  # punto medio de hombros (95,109)
    sm[8, 14] = (106.0, 208.0)  # codo en la suelta: desde backswing_end (3, 4) -> 5 px, 4 px hacia abajo
    sm[8, 12], sm[8, 11] = (109.0, 112.0), (89.0, 112.0)  # punto medio (99,112): desde (95,109) = (4, 3) -> 5 px
    sm[4, 16] = wrist_at(60.0)  # frame 4 (entre aim_end y release): codo a 60 grados, el mínimo
    sm[9, 16] = (100.0, 300.0)  # frame 9 (tras la suelta): codo a 180 grados, el máximo
    sm[11, 16] = wrist_at(170.0)  # frame follow_end: 170 grados (no es el máximo)
    return window_t(), sm


def test_metrics_exact_keys_and_plain_floats():
    w, sm = handmade()
    m = compute_metrics(w, PH, sm, "right")
    assert set(m) == KEYS
    assert all(type(v) is float for v in m.values())


def test_metrics_handmade_values():
    w, sm = handmade()
    m = compute_metrics(w, PH, sm, "right")
    assert m["elbow_drift"] == pytest.approx(0.05, abs=1e-12)  # 5 px / 100 px (con aim_end serían 10 px)
    assert m["elbow_drop"] == pytest.approx(0.04, abs=1e-12)  # 4 px abajo / 100 px (con aim_end: 8 px)
    assert m["trunk_drift"] == pytest.approx(5.0 / 300.0, abs=1e-12)  # 5 px / 300 px (con aim_end: 15 px)
    # Extremos, no el ángulo en el índice de la fase (frame 5 = 90, frame 11 = 170).
    assert m["elbow_min_angle_deg"] == pytest.approx(60.0, abs=1e-9)  # mínimo en aim_end..release (frame 4)
    assert m["follow_through_angle_deg"] == pytest.approx(180.0, abs=1e-9)  # máximo en release..fin (frame 9)
    assert m["throw_duration_ms"] == 600.0  # t(follow_end=11) - t(backswing_end=5); con aim_end serían 900


def test_interval_metrics_start_at_backswing_end_not_aim_end():
    sm = base()
    sm[2, 14] = (50.0, 150.0)  # aim_end: lejos de todo; no debe influir en las métricas de intervalo
    sm[2, 12], sm[2, 11] = (150.0, 150.0), (130.0, 150.0)
    sm[5, 14] = (100.0, 200.0)
    sm[8, 14] = (100.0, 210.0)
    m = compute_metrics(window_t(), PH, sm, "right")
    assert m["elbow_drift"] == pytest.approx(0.1, abs=1e-12)
    assert m["elbow_drop"] == pytest.approx(0.1, abs=1e-12)
    assert m["trunk_drift"] == pytest.approx(0.0, abs=1e-12)
    assert m["throw_duration_ms"] == 600.0


def test_elbow_min_includes_the_aim_end_frame():
    sm = base()
    sm[2, 16] = wrist_at(20.0)  # el mínimo está exactamente en aim_end
    m = compute_metrics(window_t(), PH, sm, "right")
    assert m["elbow_min_angle_deg"] == pytest.approx(20.0, abs=1e-9)


def test_elbow_min_includes_the_release_frame():
    sm = base()
    sm[8, 16] = wrist_at(10.0)  # el mínimo está exactamente en release
    m = compute_metrics(window_t(), PH, sm, "right")
    assert m["elbow_min_angle_deg"] == pytest.approx(10.0, abs=1e-9)


def test_follow_through_includes_the_release_frame_and_the_last_frame():
    sm = base()
    sm[8, 16] = wrist_at(179.0)  # el máximo está exactamente en release
    assert compute_metrics(window_t(), PH, sm, "right")["follow_through_angle_deg"] == pytest.approx(179.0, abs=1e-9)
    sm = base()
    sm[T - 1, 16] = wrist_at(177.0)  # y en el último frame de la ventana
    assert compute_metrics(window_t(), PH, sm, "right")["follow_through_angle_deg"] == pytest.approx(177.0, abs=1e-9)


def test_extrema_metrics_are_not_the_angle_at_the_phase_index():
    # Meseta con vaivén: el mínimo y el máximo no caen en backswing_end ni en follow_end.
    sm = base()
    sm[4, 16] = wrist_at(40.0)  # mínimo real
    sm[5, 16] = wrist_at(43.0)  # backswing_end (dentro de la tolerancia)
    sm[9, 16] = wrist_at(175.0)  # máximo real
    sm[11, 16] = wrist_at(172.0)  # follow_end
    m = compute_metrics(window_t(), PH, sm, "right")
    assert m["elbow_min_angle_deg"] == pytest.approx(40.0, abs=1e-9)
    assert m["follow_through_angle_deg"] == pytest.approx(175.0, abs=1e-9)
    # Fuera de los intervalos no cuenta: un valle antes de aim_end no es el mínimo.
    sm[1, 16] = wrist_at(5.0)  # antes de aim_end
    m = compute_metrics(window_t(), PH, sm, "right")
    assert m["elbow_min_angle_deg"] == pytest.approx(40.0, abs=1e-9)
    sm[0, 16] = wrist_at(179.0)
    sm[7, 16] = wrist_at(178.0)  # entre backswing_end y release: tampoco cuenta para el máximo
    m = compute_metrics(window_t(), PH, sm, "right")
    assert m["follow_through_angle_deg"] == pytest.approx(175.0, abs=1e-9)


def test_metrics_angles_read_the_right_frames():
    w, sm = handmade()
    sm[4, 16] = wrist_at(30.0)  # nuevo mínimo en aim_end..release
    sm[9, 16] = wrist_at(120.0)  # nuevo máximo en release..fin
    sm[11, 16] = wrist_at(110.0)
    m = compute_metrics(w, PH, sm, "right")
    assert m["elbow_min_angle_deg"] == pytest.approx(30.0, abs=1e-9)
    assert m["follow_through_angle_deg"] == pytest.approx(120.0, abs=1e-9)


def test_elbow_drop_positive_when_elbow_goes_down():
    sm = base()
    sm[8, 14] = (100.0, 210.0)  # baja 10 px de 100 -> 0,1 brazos
    m = compute_metrics(window_t(), PH, sm, "right")
    assert m["elbow_drop"] == pytest.approx(0.1, abs=1e-12)
    assert m["elbow_drift"] == pytest.approx(0.1, abs=1e-12)


def test_elbow_drop_negative_when_elbow_goes_up():
    sm = base()
    sm[8, 14] = (100.0, 190.0)
    m = compute_metrics(window_t(), PH, sm, "right")
    assert m["elbow_drop"] == pytest.approx(-0.1, abs=1e-12)
    assert m["elbow_drift"] == pytest.approx(0.1, abs=1e-12)  # el desplazamiento no tiene signo


def test_elbow_drop_zero_for_horizontal_elbow_move():
    sm = base()
    sm[8, 14] = (110.0, 200.0)
    m = compute_metrics(window_t(), PH, sm, "right")
    assert m["elbow_drop"] == pytest.approx(0.0, abs=1e-12)
    assert m["elbow_drift"] == pytest.approx(0.1, abs=1e-12)


def test_trunk_drift_reacts_to_shoulders_not_to_the_arm():
    sm = base()
    sm[8, 14] = (140.0, 230.0)  # solo el codo se mueve
    sm[8, 16] = (300.0, 300.0)  # y la muñeca
    m = compute_metrics(window_t(), PH, sm, "right")
    assert m["trunk_drift"] == pytest.approx(0.0, abs=1e-12)
    sm = base()
    sm[8, 12] = (130.0, 100.0)
    sm[8, 11] = (110.0, 100.0)  # punto medio se mueve 30 px en x
    m = compute_metrics(window_t(), PH, sm, "right")
    assert m["trunk_drift"] == pytest.approx(0.1, abs=1e-12)  # 30 / 300


def test_trunk_length_is_median_not_mean():
    sm = base()
    sm[0, 24] = sm[0, 23] = (90.0, 5000.0)  # frame atípico: tronco enorme
    sm[8, 12] = (130.0, 100.0)
    sm[8, 11] = (110.0, 100.0)
    m = compute_metrics(window_t(), PH, sm, "right")
    assert m["trunk_drift"] == pytest.approx(0.1, abs=1e-12)


def test_forearm_angle_uses_the_side_requested():
    sm = base()
    # Brazo izquierdo: hombro 11, codo 13, muñeca 15; se pone recto (180).
    sm[:, 11], sm[:, 13], sm[:, 15] = (100.0, 100.0), (100.0, 200.0), (100.0, 300.0)
    sm[:, 12] = (120.0, 100.0)
    m = compute_metrics(window_t(), PH, sm, "left")
    assert m["elbow_min_angle_deg"] == pytest.approx(180.0, abs=1e-9)
    m_right = compute_metrics(window_t(), PH, sm, "right")
    assert m_right["elbow_min_angle_deg"] != pytest.approx(180.0, abs=1e-3)


def test_metrics_scale_invariant():
    w, sm = handmade()
    m1 = compute_metrics(w, PH, sm, "right")
    m2 = compute_metrics(w, PH, sm * 2.0, "right")
    for k in KEYS:
        assert m2[k] == pytest.approx(m1[k], abs=1e-12), k


def test_metrics_translation_invariant():
    w, sm = handmade()
    m1 = compute_metrics(w, PH, sm, "right")
    m2 = compute_metrics(w, PH, sm + np.array([321.0, -77.0]), "right")
    for k in KEYS:
        assert m2[k] == pytest.approx(m1[k], abs=1e-9), k


def test_metrics_invariant_to_frame_size():
    st = synthetic_throw()
    window = ThrowWindow(tuple(st.frames), st.peak_index, "auto")
    sm = np.stack([to_pixels(f.landmarks, f.width, f.height) for f in window.frames])
    ph = find_phases(window, smooth_window(window.frames, CFG), CFG)
    assert ph is not None
    m1 = compute_metrics(window, ph, sm, "right")
    # Mismo gesto en un frame de 1920x1080: los mismos landmarks normalizados dan píxeles x1,5.
    big = tuple(FrameSample(f.t_capture_ms, 1920, 1080, f.landmarks) for f in window.frames)
    sm_big = np.stack([to_pixels(f.landmarks, f.width, f.height) for f in big])
    m2 = compute_metrics(ThrowWindow(big, st.peak_index, "auto"), ph, sm_big, "right")
    for k in KEYS:
        assert m2[k] == pytest.approx(m1[k], abs=1e-9), k


def test_metrics_nan_at_needed_frame_gives_nan_without_raising():
    w, sm = handmade()
    s = sm.copy()
    s[8, 14] = np.nan  # codo en la suelta
    m = compute_metrics(w, PH, s, "right")
    assert math.isnan(m["elbow_drift"]) and math.isnan(m["elbow_drop"])
    assert m["trunk_drift"] == pytest.approx(5.0 / 300.0, abs=1e-12)
    assert type(m["elbow_drift"]) is float
    s = sm.copy()
    s[4, 16] = np.nan  # un frame NaN se salta: el mínimo pasa a ser el siguiente más bajo (frames con 90)
    m = compute_metrics(w, PH, s, "right")
    # Sin el frame 4 el mínimo es el del frame 8 (hombro (109,112), codo (106,208), muñeca (200,200)).
    u, v = (109.0 - 106.0, 112.0 - 208.0), (200.0 - 106.0, 200.0 - 208.0)
    cos = (u[0] * v[0] + u[1] * v[1]) / (math.hypot(*u) * math.hypot(*v))
    assert m["elbow_min_angle_deg"] == pytest.approx(math.degrees(math.acos(cos)), abs=1e-9)
    s = sm.copy()
    s[2:9, 16] = np.nan  # toda la ventana aim_end..release sin muñeca: no hay mínimo
    m = compute_metrics(w, PH, s, "right")
    assert math.isnan(m["elbow_min_angle_deg"])
    assert m["follow_through_angle_deg"] == pytest.approx(180.0, abs=1e-9)
    s = sm.copy()
    s[8:, 16] = np.nan  # sin muñeca de la suelta en adelante: no hay máximo
    m = compute_metrics(w, PH, s, "right")
    assert math.isnan(m["follow_through_angle_deg"])
    assert m["elbow_min_angle_deg"] == pytest.approx(60.0, abs=1e-9)
    s = sm.copy()
    s[5, 12] = np.nan  # hombro en backswing_end (inicio del intervalo): el tronco no se puede evaluar
    m = compute_metrics(w, PH, s, "right")
    assert math.isnan(m["trunk_drift"])
    s = sm.copy()
    s[2, 12] = np.nan  # hombro en aim_end: ya no interviene en trunk_drift
    assert compute_metrics(w, PH, s, "right")["trunk_drift"] == pytest.approx(5.0 / 300.0, abs=1e-12)


def test_metrics_all_nan_or_zero_length_never_raise():
    w = window_t()
    m = compute_metrics(w, PH, np.full((T, 33, 2), np.nan), "right")
    assert set(m) == KEYS
    assert all(math.isnan(m[k]) for k in KEYS if k != "throw_duration_ms")
    assert m["throw_duration_ms"] == 600.0
    m = compute_metrics(w, PH, np.zeros((T, 33, 2)), "right")  # longitudes cero
    assert math.isnan(m["elbow_drift"]) and math.isnan(m["trunk_drift"]) and math.isnan(m["elbow_drop"])


def test_metrics_deterministic_bit_identical():
    st = synthetic_throw(jitter_px=1.0, seed=5)
    window = ThrowWindow(tuple(st.frames), st.peak_index, "auto")
    sm = smooth_window(window.frames, CFG)
    ph = find_phases(window, sm, CFG)
    a = compute_metrics(window, ph, sm, "right")
    b = compute_metrics(window, ph, smooth_window(window.frames, CFG), "right")
    assert a == b
    assert all(type(v) is float for v in a.values())


def test_metrics_on_synthetic_throw_are_plausible():
    st = synthetic_throw(upper_arm_drop_deg=10.0)
    window = ThrowWindow(tuple(st.frames), st.peak_index, "auto")
    sm = smooth_window(window.frames, CFG)
    ph = find_phases(window, sm, CFG)
    m = compute_metrics(window, ph, sm, "right")
    assert m["elbow_min_angle_deg"] == pytest.approx(45.0, abs=3.0)
    assert m["follow_through_angle_deg"] == pytest.approx(175.0, abs=3.0)
    assert m["elbow_drop"] > 0.0  # el brazo superior baja durante la aceleración
    assert m["trunk_drift"] == pytest.approx(0.0, abs=1e-6)  # el hombro sintético no se mueve
    t = [f.t_capture_ms for f in window.frames]
    assert m["throw_duration_ms"] == float(t[ph.follow_end] - t[ph.backswing_end]) > 0.0


def test_elbow_drift_matches_upper_arm_drop_geometry():
    deg = 10.0
    st = synthetic_throw(upper_arm_drop_deg=deg, upper_arm_px=230.0)
    window = ThrowWindow(tuple(st.frames), st.peak_index, "auto")
    sm = smooth_window(window.frames, CFG)
    ph = find_phases(window, sm, CFG)
    m = compute_metrics(window, ph, sm, "right")
    # El codo gira alrededor del hombro: desplazamiento = 2 sen(delta/2) brazos, con delta <= 10 grados.
    assert 0.0 < m["elbow_drift"] <= 2 * math.sin(math.radians(deg) / 2) + 1e-6


# --- pose clave ------------------------------------------------------------------
def pose_window():
    sm = base()
    sm[2, 12], sm[2, 14], sm[2, 16] = (100.0, 100.0), (100.0, 200.0), (200.0, 200.0)
    sm[5, 12], sm[5, 14], sm[5, 16] = (110.0, 120.0), (110.0, 220.0), (130.0, 150.0)
    sm[8, 12], sm[8, 14], sm[8, 16] = (90.0, 90.0), (190.0, 90.0), (190.0, 20.0)
    return sm


def test_pose_key_shoulder_at_origin_and_unit_upper_arm():
    pk = pose_key(pose_window(), PH, "right")
    assert isinstance(pk, PoseKey)
    for pose in (pk.aim, pk.backswing, pk.release):
        assert pose.shape == (3, 2)
        assert np.all(pose[0] == 0.0)
        assert np.linalg.norm(pose[1]) == pytest.approx(1.0, abs=1e-12)


def test_pose_key_values_and_orientation_preserved():
    pk = pose_key(pose_window(), PH, "right")
    # Escala: mediana de |hombro-codo| = 100 (los 9 frames sin tocar valen 100).
    np.testing.assert_allclose(pk.aim, [[0, 0], [0, 1], [1, 1]], atol=1e-12)  # y hacia abajo se conserva
    np.testing.assert_allclose(pk.backswing, [[0, 0], [0, 1], [0.2, 0.3]], atol=1e-12)
    np.testing.assert_allclose(pk.release, [[0, 0], [1, 0], [1, -0.7]], atol=1e-12)


def test_pose_key_shares_one_scale_across_instants():
    sm = pose_window()
    pk = pose_key(sm, PH, "right")
    # Escala común: la longitud del brazo superior en la suelta (100 px aquí) se divide por la misma mediana.
    sm2 = sm.copy()
    sm2[8, 14] = (90.0 + 50.0, 90.0)  # codo de 50 px en la suelta
    pk2 = pose_key(sm2, PH, "right")
    assert np.linalg.norm(pk2.release[1]) == pytest.approx(0.5, abs=1e-12)
    np.testing.assert_allclose(pk2.aim, pk.aim, atol=1e-12)


def test_pose_key_scale_and_translation_invariant():
    sm = pose_window()
    a = pose_key(sm, PH, "right")
    b = pose_key(sm * 3.0 + np.array([40.0, -9.0]), PH, "right")
    for x, y in zip((a.aim, a.backswing, a.release), (b.aim, b.backswing, b.release)):
        np.testing.assert_allclose(x, y, atol=1e-12)


def test_pose_key_left_arm_not_mirrored():
    sm = base()
    sm[:, 11], sm[:, 13], sm[:, 15] = (100.0, 100.0), (0.0, 100.0), (0.0, -50.0)
    sm[:, 12] = (140.0, 100.0)
    pk = pose_key(sm, PH, "left")
    np.testing.assert_allclose(pk.aim, [[0, 0], [-1, 0], [-1, -1.5]], atol=1e-12)


def test_pose_key_on_synthetic_throw_has_unit_upper_arm():
    st = synthetic_throw()
    window = ThrowWindow(tuple(st.frames), st.peak_index, "auto")
    sm = smooth_window(window.frames, CFG)
    ph = find_phases(window, sm, CFG)
    pk = pose_key(sm, ph, "right")
    for pose in (pk.aim, pk.backswing, pk.release):
        assert np.linalg.norm(pose[1]) == pytest.approx(1.0, abs=1e-2)
        assert pose[2, 1] < 0  # la muñeca queda por encima del hombro (y de imagen negativa)


# --- las métricas de intervalo significan lo mismo en cualquier estilo ----------------
def forward_stroke_throw(style, *, seed=0, jitter=0.0):
    """El MISMO golpe hacia adelante (extensión 40 -> 150 en 0,24 s desde t=1,5 s, con el brazo superior
    bajando 10 grados) tras tres preparaciones distintas. Devuelve (window, smoothed, fases)."""
    t_f = 1.5
    forward = [(0.24, 150.0), (1.0, 150.0)]
    if style == "folded":  # sube doblando el codo sin pausa y espera quieto y doblado 0,3 s
        segs = [(1.2, 40.0), (0.3, 40.0)]
        start = 110.0
    elif style == "classic":  # apuntado extendido 1,0 s y retroceso fluido (sin pausa) de 0,5 s
        segs = [(1.0, 90.0), (0.5, 40.0)]
        start = 90.0
    elif style == "classic_pause":  # igual, pero con 0,2 s de pausa abajo
        segs = [(1.0, 90.0), (0.3, 40.0), (0.2, 40.0)]
        start = 90.0
    else:
        raise ValueError(style)
    assert abs(sum(d for d, _ in segs) - t_f) < 1e-9
    elbow = cosine_profile(start, segs + forward, 0)
    # El codo se desplaza antes del golpe (el brazo superior sube 15 grados entre 1,0 y 1,3 s) y durante él baja 10.
    upper = cosine_profile(10.0, [(1.0, 10.0), (0.3, 25.0), (0.2, 25.0), (0.24, 15.0)], 0)
    frames = arm_frames(
        frame_times(int((t_f + 1.24) * 30) + 1),
        shoulder=lambda t: (560.0, 360.0),
        upper_deg=upper,
        elbow_deg=elbow,
        jitter_px=jitter,
        seed=seed,
    )
    sm = smooth_window(frames, CFG)
    t = np.array([f.t_capture_ms for f in frames])
    peak = int(np.argmax(speeds(sm[:, 16], t)))
    window = ThrowWindow(tuple(frames), peak, "auto")
    ph = find_phases(window, sm, CFG)
    assert ph is not None, style
    return window, sm, ph


def test_interval_metrics_agree_across_aiming_styles():
    out = {}
    for style in ("folded", "classic", "classic_pause"):
        window, sm, ph = forward_stroke_throw(style)
        out[style] = (compute_metrics(window, ph, sm, "right"), ph, sm)
    ref = out["folded"][0]
    assert ref["elbow_drift"] > 0.02 and ref["elbow_drop"] > 0.02  # el golpe tiene desplazamiento real
    for style, (m, _, _) in out.items():
        assert m["elbow_drift"] == pytest.approx(ref["elbow_drift"], abs=0.005), style
        assert m["elbow_drop"] == pytest.approx(ref["elbow_drop"], abs=0.005), style
        assert m["trunk_drift"] == pytest.approx(ref["trunk_drift"], abs=1e-6), style
        assert m["throw_duration_ms"] == pytest.approx(ref["throw_duration_ms"], abs=34.0), style
    # Si partieran de aim_end NO coincidirían: aim_end difiere entre sin pausa y con pausa...
    (_, ph_b, sm_b), (_, ph_c, sm_c) = out["classic"], out["classic_pause"]
    assert abs(ph_b.aim_end - ph_c.aim_end) >= 5
    # ...y el desplazamiento del codo desde aim_end sería muy distinto.
    def drift_from_aim(sm, ph):
        e = sm[:, 14]
        return float(np.hypot(*(e[ph.release] - e[ph.aim_end])) / np.median(np.hypot(*(sm[:, 12] - sm[:, 14]).T)))

    assert abs(drift_from_aim(sm_b, ph_b) - drift_from_aim(sm_c, ph_c)) > 0.05
