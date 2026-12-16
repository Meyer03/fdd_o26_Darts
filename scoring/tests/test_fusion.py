"""Día 3, Tarea 6: pistas de dos cámaras en mm (puntas y cruce de los ejes) y métodos de fusión."""

import dataclasses
import math
import tomllib
from pathlib import Path

import pytest

from dartscore.calibration import board_to_image
from dartscore.detection_config import load_fusion_config
from dartscore.fusion import ViewTip, board_line, fuse, intersect
import synth

BASE, _ = load_fusion_config(tomllib.loads((Path(__file__).resolve().parents[1] / "config.toml").read_text()), {})


def cfg(method, **kw):
    return dataclasses.replace(BASE, method=method, **kw)


def line_at(point, deg):
    a = math.radians(deg)
    return (point, (math.cos(a), math.sin(a)))


def close(p, q, tol=0.01):
    return math.dist(p, q) <= tol


def test_intersect_perpendicular_lines():
    point, ang = intersect(((0, 0), (1, 0)), ((10, -5), (0, 1)))
    assert close(point, (10, 0)) and ang == pytest.approx(90)


def test_intersect_parallel_is_none():
    assert intersect(((0, 0), (1, 0)), ((0, 5), (1, 0))) is None


def test_board_line_passes_through_mapped_points():
    c = board_to_image(synth.H, 0, 100)
    (px, py), (dx, dy) = board_line(synth.H, c, (1.0, 0.0))
    assert close((px, py), (0, 100), 0.05)
    assert abs(dx) == pytest.approx(1, abs=1e-6) and dy == pytest.approx(0, abs=1e-6)


def _behind_both():
    v1 = ViewTip((-20.0, 100.0), line_at((0.0, 100.0), 135), 0.9)
    v2 = ViewTip((20.0, 100.0), line_at((0.0, 100.0), 45), 0.5)
    return v1, v2


def test_fuse_cross_recovers_tip_behind_both():
    v1, v2 = _behind_both()
    f = fuse(v1, v2, cfg("cross"))
    assert close(f.board_xy_mm, (0, 100)) and f.source == "cross"
    assert f.cross_deg == pytest.approx(90) and f.spread_mm == pytest.approx(40)
    assert close(fuse(v1, v2, cfg("mean")).board_xy_mm, (0, 100))
    b = fuse(v1, v2, cfg("best"))
    assert close(b.board_xy_mm, (-20, 100)) and b.source == "cam1"
    assert set(f.candidates) == {"cam1", "cam2", "best", "mean", "cross"}


def test_fuse_best_ties_go_to_cam1():
    v1 = ViewTip((1.0, 1.0), None, 0.7)
    v2 = ViewTip((5.0, 5.0), None, 0.7)
    assert fuse(v1, v2, cfg("best")).source == "cam1"


def test_fuse_falls_back_to_best_when_lines_nearly_parallel():
    v1 = ViewTip((-2.0, 100.0), line_at((0.0, 100.0), 0), 0.4)
    v2 = ViewTip((2.0, 100.0), line_at((0.0, 103.0), 10), 0.8)  # 10° → cruce lejano
    for m in ("cross", "cross_checked"):
        f = fuse(v1, v2, cfg(m, min_cross_deg=25.0))
        assert close(f.board_xy_mm, (2, 100)) and f.source == "cam2", m


def test_fuse_cross_checked_rejects_far_cross():
    v1 = ViewTip((-5.0, 0.0), line_at((0.0, 150.0), 0), 0.9)
    v2 = ViewTip((5.0, 0.0), line_at((0.0, 150.0), 90), 0.5)
    assert fuse(v1, v2, cfg("cross")).source == "cross"
    f = fuse(v1, v2, cfg("cross_checked", max_cross_shift_mm=100.0))
    assert f.source == "cam1" and close(f.board_xy_mm, (-5, 0))


def test_fuse_without_lines_falls_back_to_best():
    v1 = ViewTip((0.0, 0.0), None, 0.3)
    v2 = ViewTip((4.0, 0.0), line_at((4.0, 0.0), 90), 0.6)
    f = fuse(v1, v2, cfg("cross"))
    assert f.source == "cam2" and f.cross_deg is None


def test_fuse_single_view():
    v2 = ViewTip((3.0, 4.0), None, 0.5)
    for m in ("cam1", "best", "mean", "cross", "cross_checked"):
        f = fuse(None, v2, cfg(m))
        assert f.source == "cam2" and close(f.board_xy_mm, (3, 4)) and f.spread_mm is None, m
    assert fuse(None, None, cfg("mean")) is None


# --- mean_agree: promedio solo si las dos puntas coinciden (hipótesis de la sesión 20261215-174606) ---

def test_mean_agree_averages_when_tips_close():
    v1 = ViewTip((0.0, 100.0), None, 0.4)
    v2 = ViewTip((8.0, 100.0), None, 0.9)
    f = fuse(v1, v2, cfg("mean_agree", mean_max_spread_mm=12.0))
    assert close(f.board_xy_mm, (4, 100)) and f.source == "mean"


def test_mean_agree_keeps_camera_1_when_tips_far():
    v1 = ViewTip((0.0, 100.0), None, 0.4)
    v2 = ViewTip((30.0, 100.0), None, 0.9)  # la cámara 2 se equivocó: no arrastra el promedio
    f = fuse(v1, v2, cfg("mean_agree", mean_max_spread_mm=12.0))
    assert close(f.board_xy_mm, (0, 100)) and f.source == "cam1"


def test_mean_agree_single_view():
    f = fuse(None, ViewTip((3.0, 4.0), None, 0.5), cfg("mean_agree"))
    assert f.source == "cam2"
