"""Pruebas de dartapp.kinematics: píxeles, ángulos, velocidades y One Euro."""

import math
import warnings

import numpy as np
import pytest

from dartapp.kinematics import D_CUTOFF_HZ, OneEuro, angle_deg, smooth_window, speeds, to_pixels
from dartapp.types import FrameSample

CFG = {"smoothing": {"min_cutoff": 1.0, "beta": 0.05}}


def make_frames(n=30, w=1920, h=1080, seed=0, dt=33):
    rng = np.random.default_rng(seed)
    frames = []
    for i in range(n):
        lm = np.zeros((33, 5))
        lm[:, :2] = 0.5 + 0.01 * rng.standard_normal((33, 2))
        lm[:, 2:] = 1.0
        frames.append(FrameSample(1000 + i * dt, w, h, lm))
    return frames


# --- to_pixels ---------------------------------------------------------------

def test_to_pixels_shapes_and_no_mutation():
    lm = np.random.default_rng(1).random((33, 5))
    copy = lm.copy()
    out = to_pixels(lm, 200, 100)
    assert out.shape == (33, 2) and out.dtype == np.float64
    np.testing.assert_array_equal(out[:, 0], lm[:, 0] * 200)
    np.testing.assert_array_equal(out[:, 1], lm[:, 1] * 100)
    np.testing.assert_array_equal(lm, copy)
    assert to_pixels(np.zeros((7, 33, 5)), 10, 10).shape == (7, 33, 2)


def test_to_pixels_propagates_nan():
    lm = np.full((33, 5), np.nan)
    assert np.isnan(to_pixels(lm, 640, 480)).all()


# --- angle_deg ---------------------------------------------------------------

def test_angle_right_angle_is_90():
    assert angle_deg((1, 0), (0, 0), (0, 1)) == pytest.approx(90.0)


def test_angle_straight_line_is_180_and_folded_is_0():
    assert angle_deg((-1, 0), (0, 0), (1, 0)) == pytest.approx(180.0)
    assert angle_deg((1, 0), (0, 0), (2, 0)) == pytest.approx(0.0)


def test_angle_degenerate_is_nan_without_warnings():
    with np.errstate(all="raise"), warnings.catch_warnings():
        warnings.simplefilter("error")
        assert math.isnan(angle_deg((0, 0), (0, 0), (1, 1)))
        assert math.isnan(angle_deg((1, 1), (0, 0), (0, 0)))
        assert math.isnan(angle_deg((np.nan, 0), (0, 0), (1, 1)))


def test_aspect_ratio_corrected():
    # Ángulo real de 90° en un cuadro 1920x1080: segmentos de 100 px en x y en y.
    w, h = 1920, 1080
    a_px, b_px, c_px = (100.0, 0.0), (0.0, 0.0), (0.0, 100.0)
    lm = np.zeros((33, 5))
    for i, (x, y) in enumerate([a_px, b_px, c_px]):
        lm[i, 0], lm[i, 1] = x / w, y / h
    px = to_pixels(lm, w, h)
    assert angle_deg(px[0], px[1], px[2]) == pytest.approx(90.0)
    # Con un ángulo oblicuo de 45 reales, medir sobre normalizadas da otro valor.
    a, b, c = (100.0, 0.0), (0.0, 0.0), (100.0, 100.0)  # 45 reales
    for i, (x, y) in enumerate([a, b, c]):
        lm[i, 0], lm[i, 1] = x / w, y / h
    px = to_pixels(lm, w, h)
    assert angle_deg(px[0], px[1], px[2]) == pytest.approx(45.0)
    wrong = angle_deg(lm[0, :2], lm[1, :2], lm[2, :2])
    assert abs(wrong - 45.0) > 5.0


# --- speeds ------------------------------------------------------------------

def test_speeds_known_values():
    pts = np.array([[0.0, 0.0], [30.0, 0.0], [30.0, 40.0]])
    t = np.array([0, 100, 200])
    s = speeds(pts, t)
    assert s.shape == (3,)
    assert s[0] == 0.0
    assert s[1] == pytest.approx(300.0)
    assert s[2] == pytest.approx(400.0)


def test_speeds_bad_dt_and_nan_and_empty():
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [np.nan, 0.0], [4.0, 0.0]])
    t = np.array([0, 10, 10, 20, 30])
    with np.errstate(all="raise"):
        s = speeds(pts, t)
        assert s[0] == 0.0 and s[1] == pytest.approx(100.0)
        assert math.isnan(s[2])  # dt = 0
        assert math.isnan(s[3]) and math.isnan(s[4])  # punto NaN
        assert math.isnan(speeds(pts[:2], np.array([10, 5]))[1])  # dt < 0
        assert speeds(np.zeros((0, 2)), np.zeros(0)).shape == (0,)


# --- OneEuro -----------------------------------------------------------------

def ref_one_euro(xs, ts_ms, min_cutoff, beta):
    """Referencia escalar independiente de la fórmula del artículo (CHI 2012)."""
    def alpha(fc, te):
        return 1.0 / (1.0 + (1.0 / (2.0 * math.pi * fc)) / te)

    out, x_prev, dx_prev, t_prev = [], None, 0.0, None
    for x, t in zip(xs, ts_ms):
        if x_prev is None:
            x_prev, t_prev = x, t
            out.append(x)
            continue
        te = (t - t_prev) / 1000.0
        dx = (x - x_prev) / te
        dx_hat = alpha(D_CUTOFF_HZ, te) * dx + (1 - alpha(D_CUTOFF_HZ, te)) * dx_prev
        fc = min_cutoff + beta * abs(dx_hat)
        a = alpha(fc, te)
        x_prev = a * x + (1 - a) * x_prev
        dx_prev, t_prev = dx_hat, t
        out.append(x_prev)
    return out


def test_one_euro_matches_scalar_reference():
    rng = np.random.default_rng(7)
    ts = np.cumsum(rng.integers(5, 60, size=200))
    xs = np.cumsum(rng.standard_normal(200) * 5.0)
    f = OneEuro(1.3, 0.04)
    got = [float(f.filter(np.array(x), t)) for x, t in zip(xs, ts)]
    np.testing.assert_allclose(got, ref_one_euro(xs, ts, 1.3, 0.04), rtol=0, atol=1e-12)


def test_one_euro_shape_change_raises_until_reset():
    f = OneEuro(1.0, 0.05)
    f.filter(np.array([1.0, 2.0]), 0)
    with pytest.raises(ValueError, match="forma"):
        f.filter(np.array([5.0, 6.0, 7.0]), 33)
    f.reset()
    np.testing.assert_array_equal(f.filter(np.array([5.0, 6.0, 7.0]), 33), [5.0, 6.0, 7.0])


def test_one_euro_first_sample_unchanged_and_constant_stays():
    f = OneEuro(1.0, 0.05)
    x0 = np.array([[3.0, 4.0], [5.0, 6.0]])
    np.testing.assert_array_equal(f.filter(x0, 0), x0)
    for i in range(1, 20):
        np.testing.assert_allclose(f.filter(x0, i * 33), x0, atol=1e-12)


def test_one_euro_returns_new_array_and_does_not_mutate():
    f = OneEuro(1.0, 0.05)
    x = np.array([1.0, 2.0])
    out = f.filter(x, 0)
    out[0] = 99.0
    assert x[0] == 1.0


def test_one_euro_reduces_noise_on_still_signal():
    rng = np.random.default_rng(3)
    noisy = 100.0 + rng.standard_normal(300)
    f = OneEuro(1.0, 0.0)
    out = np.array([f.filter(np.array(v), i * 33) for i, v in enumerate(noisy)])
    assert out[50:].var() < 0.3 * noisy[50:].var()


def test_one_euro_higher_beta_lags_less_on_fast_ramp():
    def lag(beta):
        f = OneEuro(1.0, beta)
        err = 0.0
        for i in range(60):
            x = 50.0 * i  # rampa de ~1500 px/s a 33 ms
            err = abs(f.filter(np.array(x), i * 33) - x)
        return err
    assert lag(0.05) < lag(0.0)
    assert lag(0.5) < lag(0.05)


def test_one_euro_nan_element_keeps_state_and_resumes():
    f = OneEuro(1.0, 0.05)
    f.filter(np.array([0.0, 0.0]), 0)
    out = f.filter(np.array([np.nan, 10.0]), 33)
    assert np.isnan(out[0])
    ref1 = ref_one_euro([0.0, 10.0], [0, 33], 1.0, 0.05)
    assert out[1] == pytest.approx(ref1[1], abs=1e-12)  # el otro elemento no se ve afectado
    # tras el hueco, el elemento 0 equivale a la referencia con solo las muestras válidas
    resumed = f.filter(np.array([8.0, 10.0]), 66)
    ref0 = ref_one_euro([0.0, 8.0], [0, 66], 1.0, 0.05)
    assert resumed[0] == pytest.approx(ref0[1], abs=1e-12)


def test_one_euro_nan_first_sample_then_valid_is_first():
    f = OneEuro(1.0, 0.05)
    assert np.isnan(f.filter(np.array([np.nan]), 0)[0])
    assert f.filter(np.array([7.0]), 33)[0] == 7.0


def test_one_euro_non_positive_dt_returns_previous_without_update():
    f = OneEuro(1.0, 0.05)
    f.filter(np.array([0.0]), 100)
    a = f.filter(np.array([10.0]), 133)
    same = f.filter(np.array([50.0]), 133)
    back = f.filter(np.array([50.0]), 120)
    assert same[0] == a[0] and back[0] == a[0]
    g = OneEuro(1.0, 0.05)
    g.filter(np.array([0.0]), 100)
    g.filter(np.array([10.0]), 133)
    assert f.filter(np.array([20.0]), 166)[0] == g.filter(np.array([20.0]), 166)[0]


def test_one_euro_reset_gives_identical_output():
    frames = make_frames()
    xs = [fr.landmarks[:, :2] * [fr.width, fr.height] for fr in frames]
    f = OneEuro(1.0, 0.05)
    first = np.stack([f.filter(x, fr.t_capture_ms) for x, fr in zip(xs, frames)])
    f.reset()
    second = np.stack([f.filter(x, fr.t_capture_ms) for x, fr in zip(xs, frames)])
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(smooth_window(frames, CFG), smooth_window(frames, CFG))


# --- smooth_window -----------------------------------------------------------

def test_smooth_window_shape_empty_and_purity():
    frames = make_frames(10)
    before = [fr.landmarks.copy() for fr in frames]
    out = smooth_window(frames, CFG)
    assert out.shape == (10, 33, 2) and out.dtype == np.float64
    for fr, b in zip(frames, before):
        np.testing.assert_array_equal(fr.landmarks, b)
    assert smooth_window([], CFG).shape == (0, 33, 2)


def test_smooth_window_fresh_filter_per_call():
    a, b = make_frames(15, seed=1), make_frames(15, seed=2)
    alone = smooth_window(b, CFG)
    smooth_window(a, CFG)
    np.testing.assert_array_equal(smooth_window(b, CFG), alone)
    np.testing.assert_array_equal(alone[0], to_pixels(b[0].landmarks, 1920, 1080))


def test_smooth_window_uses_each_frames_size():
    lm = np.full((33, 5), 0.5)
    fr = [FrameSample(0, 100, 50, lm), FrameSample(33, 200, 50, lm)]
    out = smooth_window(fr, CFG)
    np.testing.assert_allclose(out[0], [[50.0, 25.0]] * 33)
    assert (out[1][:, 0] > 50.0).all()  # se movió hacia 100 px


def test_smooth_window_nan_frame_only_affects_itself():
    frames = make_frames(9)
    frames[4] = FrameSample(frames[4].t_capture_ms, 1920, 1080, np.full((33, 5), np.nan))
    out = smooth_window(frames, CFG)
    assert np.isnan(out[4]).all()
    assert np.isfinite(np.delete(out, 4, axis=0)).all()
