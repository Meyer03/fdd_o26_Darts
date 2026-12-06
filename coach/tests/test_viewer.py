"""Visor en vivo (tarea 8b): números del overlay, texto, ventana pygame (driver dummy) y su integración en la app."""

import copy
import math
import re
from pathlib import Path

import numpy as np
import pygame
import pytest

from coach.app import App
from coach.config import load_config
from coach.feedback import make_feedback
from coach.kinematics import smooth_window, to_pixels
from coach.logs import Session
from coach.metrics import compute_metrics
from coach.phases import elbow_angles, find_phases
from coach.rules import evaluate_rules, load_rules
from coach.types import Feedback, FrameSample, Reference, ThrowWindow
from coach import viewer as viewer_mod
from coach.viewer import (
    JOINT_NAMES,
    NOT_SEEN_COLOR,
    NOTE_COLOR,
    SEEN_COLOR,
    TEXT_COLOR,
    FeedbackHighlight,
    Viewer,
    feedback_highlight,
    overlay_lines,
    viewer_lines,
    overlay_values,
    viewer_position,
)
from synthetic import synthetic_throw
from test_app_smoke import (
    CONFIG_PATH,
    RULES_PATH,
    FakeCapture,
    FakeClock,
    FakePose,
    SpySession,
    events,
    read_lines,
    rig,  # noqa: F401  (fixture de test_app_smoke)
)

CFG = load_config(CONFIG_PATH)
MIN_VIS = CFG["quality"]["min_visibility"]


def lm_with(points: dict[int, tuple[float, float]], vis: float = 0.9, w: int = 1000, h: int = 500) -> np.ndarray:
    """Landmarks (33,5) normalizados con las posiciones en píxeles dadas; el resto en (0.5, 0.5)."""
    lm = np.full((33, 5), 0.5)
    lm[:, 3] = vis
    for idx, (x, y) in points.items():
        lm[idx, 0], lm[idx, 1] = x / w, y / h
    return lm


# --- overlay_values: coincide con las métricas de la Tarea 8 ---------------------


@pytest.mark.parametrize("side", ["right", "left"])
def test_viewer_overlay_values(side):
    st = synthetic_throw(side=side, upper_arm_drop_deg=15.0)
    window = ThrowWindow(tuple(st.frames), st.peak_index, "auto")
    cfg = copy.deepcopy(CFG)
    cfg["arm"]["side"] = side
    ph = find_phases(window, smooth_window(window.frames, cfg), cfg)
    assert ph is not None
    px = np.stack([to_pixels(f.landmarks, f.width, f.height) for f in window.frames])  # SIN suavizar
    expected_angles = elbow_angles(px, side)
    ov = [overlay_values(f.landmarks, f.width, f.height, side, MIN_VIS) for f in window.frames]

    for i in (0, ph.aim_end, ph.backswing_end, ph.release, len(ov) - 1):
        assert ov[i].elbow_angle_deg == pytest.approx(expected_angles[i], abs=1e-9)
    # El mínimo de los ángulos del overlay en aim_end..release es la métrica de la Tarea 8.
    metrics = compute_metrics(window, ph, px, side)
    lo = min(o.elbow_angle_deg for o in ov[ph.aim_end : ph.release + 1])
    assert metrics["elbow_min_angle_deg"] == pytest.approx(lo, abs=1e-9)
    # La altura del codo: elbow_drop = altura(release) − altura(backswing_end) (brazo superior constante).
    assert abs(metrics["elbow_drop"]) > 0.01  # el caso no pasa en vacío
    diff = ov[ph.release].elbow_height - ov[ph.backswing_end].elbow_height
    assert metrics["elbow_drop"] == pytest.approx(diff, abs=1e-9)


@pytest.mark.parametrize("side,shoulder,elbow,wrist", [("right", 12, 14, 16), ("left", 11, 13, 15)])
def test_elbow_height_by_hand(side, shoulder, elbow, wrist):
    # Brazo superior de exactamente 100 px; el codo 50 px por debajo del hombro (y crece hacia abajo) = +0.5.
    below = lm_with({shoulder: (500, 200), elbow: (500 + math.sqrt(100**2 - 50**2), 250), wrist: (650, 300)})
    above = lm_with({shoulder: (500, 200), elbow: (500 + math.sqrt(100**2 - 50**2), 150), wrist: (650, 100)})
    assert overlay_values(below, 1000, 500, side, MIN_VIS).elbow_height == pytest.approx(0.5, abs=1e-9)
    assert overlay_values(above, 1000, 500, side, MIN_VIS).elbow_height == pytest.approx(-0.5, abs=1e-9)


def test_overlay_values_joints_and_visibility():
    lm = lm_with({12: (100, 100), 14: (200, 100), 16: (200, 200), 24: (100, 400)})
    lm[14, 3] = 0.2
    lm[16, 3] = np.nan
    lm[24, :2] = np.nan
    ov = overlay_values(lm, 1000, 500, "right", MIN_VIS)
    assert ov.has_pose
    assert tuple(j.name for j in ov.joints) == JOINT_NAMES
    shoulder, elbow, wrist, hip = ov.joints
    assert shoulder.xy_px == (100.0, 100.0) and shoulder.seen and shoulder.visibility == pytest.approx(0.9)
    assert elbow.seen is False and elbow.visibility == pytest.approx(0.2)
    assert wrist.visibility is None and wrist.seen is False
    assert hip.xy_px is None


def test_overlay_values_all_nan_has_no_pose_and_does_not_raise():
    ov = overlay_values(np.full((33, 5), np.nan), 1280, 720, "right", MIN_VIS)
    assert ov.has_pose is False
    assert math.isnan(ov.elbow_angle_deg) and math.isnan(ov.elbow_height)
    assert all(j.xy_px is None and j.visibility is None and not j.seen for j in ov.joints)


def test_overlay_values_degenerate_upper_arm_is_nan_not_inf():
    lm = lm_with({12: (100, 100), 14: (100, 100), 16: (200, 200)})
    ov = overlay_values(lm, 1000, 500, "right", MIN_VIS)
    assert math.isnan(ov.elbow_height)


# --- overlay_lines ---------------------------------------------------------------


def _values(vis=(0.98, 0.9, 0.8, 0.7)):
    lm = lm_with({12: (500, 200), 14: (500 + math.sqrt(100**2 - 12**2), 212), 16: (650, 150), 24: (500, 450)})
    for idx, v in zip((12, 14, 16, 24), vis, strict=True):
        lm[idx, 3] = v
    return overlay_values(lm, 1000, 500, "right", MIN_VIS)


def test_overlay_lines_literals_and_colors():
    ov = _values()
    lines = overlay_lines(ov, 30.0, 18.4)
    texts = [t for t, _ in lines]
    assert len(lines) == 8
    assert texts[0] == f"Ángulo del codo: {ov.elbow_angle_deg:.1f}°"
    assert texts[1] == "Codo respecto al hombro: +0.12 brazos (+ = abajo)"
    assert texts[2:6] == ["Hombro: se ve (0.98)", "Codo: se ve (0.90)", "Muñeca: se ve (0.80)", "Cadera: se ve (0.70)"]
    assert texts[6] == "30.0 fps · pose 18 ms"
    assert texts[7] == "Landmarks crudos, sin suavizar"
    assert [c for _, c in lines] == [TEXT_COLOR, TEXT_COLOR, *[SEEN_COLOR] * 4, NOTE_COLOR, NOTE_COLOR]
    assert (SEEN_COLOR, NOT_SEEN_COLOR, TEXT_COLOR, NOTE_COLOR) == ((0, 200, 0), (220, 40, 40), (255, 255, 255), (160, 160, 160))


def test_overlay_lines_not_seen_hides_numbers_that_depend_on_that_joint():
    ov = _values(vis=(0.98, 0.31, 0.8, 0.7))  # el codo no se ve
    lines = overlay_lines(ov, None, None)
    texts = [t for t, _ in lines]
    assert texts[0] == "Ángulo del codo: —"
    assert texts[1] == "Codo respecto al hombro: —"
    assert texts[3] == "Codo: no se ve (0.31)"
    assert lines[3][1] == NOT_SEEN_COLOR and lines[2][1] == SEEN_COLOR
    assert texts[6] == "— fps · pose — ms"
    # La cadera no entra en las dos primeras cifras: si no se ve, los números siguen.
    texts = [t for t, _ in overlay_lines(_values(vis=(0.98, 0.9, 0.8, 0.1)), 30.0, 18.0)]
    assert texts[0].startswith("Ángulo del codo: ") and texts[0] != "Ángulo del codo: —"
    assert texts[5] == "Cadera: no se ve (0.10)"
    # La muñeca solo afecta al ángulo.
    texts = [t for t, _ in overlay_lines(_values(vis=(0.98, 0.9, 0.1, 0.7)), 30.0, 18.0)]
    assert texts[0] == "Ángulo del codo: —" and texts[1].startswith("Codo respecto al hombro: +")


@pytest.mark.parametrize("dy", [-0.4, -0.01, 0.0, 0.4])
def test_overlay_lines_never_show_negative_zero(dy):
    # El codo a `dy` px del hombro con brazo superior de 100 px: |altura| < 0.005 se redondea a cero.
    lm = lm_with({12: (500, 200), 14: (500 + math.sqrt(100**2 - dy**2), 200 + dy), 16: (650, 150), 24: (500, 450)})
    ov = overlay_values(lm, 1000, 500, "right", MIN_VIS)
    text = overlay_lines(ov, 30.0, 18.0)[1][0]
    assert text == "Codo respecto al hombro: +0.00 brazos (+ = abajo)"
    assert "-0.00" not in text


def test_overlay_lines_negative_height_keeps_its_sign():
    lm = lm_with({12: (500, 200), 14: (500 + math.sqrt(100**2 - 50**2), 150), 16: (650, 100), 24: (500, 450)})
    text = overlay_lines(overlay_values(lm, 1000, 500, "right", MIN_VIS), 30.0, 18.0)[1][0]
    assert text == "Codo respecto al hombro: -0.50 brazos (+ = abajo)"


def test_overlay_lines_joint_without_visibility_has_no_number():
    lm = lm_with({12: (500, 200), 14: (590, 250), 16: (650, 300), 24: (500, 450)})
    lm[14, 3] = np.nan
    texts = [t for t, _ in overlay_lines(overlay_values(lm, 1000, 500, "right", MIN_VIS), 30.0, 18.0)]
    assert texts[3] == "Codo: no se ve"


def test_overlay_lines_nan_value_shows_dash_even_if_seen():
    lm = lm_with({12: (100, 100), 14: (100, 100), 16: (200, 200), 24: (100, 400)})  # brazo superior de 0 px
    texts = [t for t, _ in overlay_lines(overlay_values(lm, 1000, 500, "right", MIN_VIS), 30.0, 18.0)]
    assert texts[0] == "Ángulo del codo: —" and texts[1] == "Codo respecto al hombro: —"


def test_overlay_lines_without_pose():
    ov = overlay_values(np.full((33, 5), np.nan), 1280, 720, "right", MIN_VIS)
    texts = [t for t, _ in overlay_lines(ov, 30.0, 18.0)]
    assert texts == ["Sin pose", "30.0 fps · pose 18 ms", "Landmarks crudos, sin suavizar"]


def test_overlay_lines_never_use_forbidden_words():
    all_lines = []
    for ov in (_values(), _values(vis=(0.1, 0.1, 0.1, 0.1)), overlay_values(np.full((33, 5), np.nan), 10, 10, "left", 0.5)):
        for fps, lat in ((30.0, 18.0), (None, None)):
            all_lines += [t.lower() for t, _ in overlay_lines(ov, fps, lat)]
    for text in all_lines + [viewer_mod.VIEWER_TITLE.lower()]:
        assert "error" not in text and "bien" not in text.split() and "mal" not in text.split()


# --- viewer_position -------------------------------------------------------------


def test_viewer_position():
    corner = ((40, 60), 0)
    assert viewer_position(1, 0, False) == corner
    assert viewer_position(2, 1, False) == corner  # Coach en ventana de respaldo
    assert viewer_position(2, 1, True) == ((0x2FFF0000, 0x2FFF0000), 0)
    assert viewer_position(2, 0, True) == ((0x2FFF0001, 0x2FFF0001), 1)
    assert viewer_position(3, 0, True)[1] == 1 and viewer_position(3, 1, True)[1] == 0


# --- ventana ---------------------------------------------------------------------


@pytest.fixture
def pg():
    pygame.display.init()
    pygame.font.init()
    yield
    pygame.display.quit()


def make_viewer(max_fps=0):
    cfg = copy.deepcopy(CFG)
    cfg["viewer"] = {"max_fps": max_fps}
    return Viewer(cfg)


def sample_at(t: int, lm: np.ndarray | None = None, w: int = 1280, h: int = 720) -> FrameSample:
    if lm is None:
        lm = lm_with({12: (500, 200), 14: (590, 300), 16: (700, 250), 24: (500, 600)}, w=w, h=h)
    return FrameSample(t, w, h, lm)


def frame(w=1280, h=720):
    return np.full((h, w, 3), 90, dtype=np.uint8)


def test_viewer_open_draw_close(pg):
    v = make_viewer()
    assert not v.is_open and v.window_id is None
    info = v.open()
    assert v.is_open and isinstance(v.window_id, int)
    assert set(info) == {"display_index", "size", "position", "max_fps"}
    assert info["size"] == [960, 540] and info["display_index"] == 0 and info["max_fps"] == 0
    assert v.draw(frame(), sample_at(0), fps=30.0, pose_latency_ms=18.0) is True
    assert v.frames_drawn == 1
    assert v.close() == {"frames_drawn": 1}
    assert not v.is_open and v.window_id is None
    assert v.close() is None  # idempotente
    assert v.draw(frame(), sample_at(33), fps=None, pose_latency_ms=None) is False
    assert v.frames_drawn == 1


def test_viewer_draw_paints_frame_with_letterbox_and_skeleton(pg):
    v = make_viewer()
    v.open()
    # Frame cuadrado en una ventana 960x540: bandas negras a los lados.
    sq = np.full((500, 500, 3), (255, 0, 0), dtype=np.uint8)  # BGR: azul
    lm = lm_with({12: (400, 450), 14: (250, 250), 16: (400, 100), 24: (450, 480)}, w=500, h=500)
    assert v.draw(sq, FrameSample(0, 500, 500, lm), fps=30.0, pose_latency_ms=5.0)
    surf = v._window.get_surface()  # noqa: SLF001
    assert surf.get_at((5, 270))[:3] == (0, 0, 0)  # banda izquierda
    assert surf.get_at((955, 270))[:3] == (0, 0, 0)  # banda derecha
    assert tuple(surf.get_at((480, 400)))[:3] == (0, 0, 255)  # BGR (255,0,0) se ve azul (RGB 0,0,255)
    # Escala 540/500 = 1.08; offset x = (960 − 540) / 2 = 210. Hombro en (210 + 432, 486), fuera del texto.
    assert tuple(surf.get_at((642, 486)))[:3] == SEEN_COLOR
    v.close()


def test_viewer_not_seen_joint_is_drawn_red(pg):
    v = make_viewer()
    v.open()
    lm = lm_with({12: (400, 450), 14: (250, 250), 16: (400, 100), 24: (450, 480)}, w=500, h=500)
    lm[12, 3] = 0.1
    v.draw(np.zeros((500, 500, 3), dtype=np.uint8), FrameSample(0, 500, 500, lm), fps=None, pose_latency_ms=None)
    assert tuple(v._window.get_surface().get_at((642, 486)))[:3] == NOT_SEEN_COLOR  # noqa: SLF001
    v.close()


def test_viewer_image_is_not_mirrored(pg):
    v = make_viewer()
    v.open()
    img = np.zeros((540, 960, 3), dtype=np.uint8)
    img[:, :480] = (0, 0, 255)  # BGR rojo en la mitad izquierda
    v.draw(img, sample_at(0, np.full((33, 5), np.nan), 960, 540), fps=None, pose_latency_ms=None)
    surf = v._window.get_surface()  # noqa: SLF001
    assert tuple(surf.get_at((300, 500)))[:3] == (255, 0, 0)
    assert tuple(surf.get_at((800, 500)))[:3] == (0, 0, 0)
    v.close()


def test_viewer_fps_limit_zero_draws_every_frame(pg):
    v = make_viewer(0)
    v.open()
    n = 60
    assert all(v.draw(frame(), sample_at(round(i * 1000 / 30)), fps=None, pose_latency_ms=None) for i in range(n))
    assert v.frames_drawn == n
    v.close()


def test_viewer_fps_limit_averages_max_fps(pg):
    v = make_viewer(15)
    v.open()
    n = 150
    drawn = sum(v.draw(frame(), sample_at(round(i * 1000 / 30)), fps=None, pose_latency_ms=None) for i in range(n))
    assert v.frames_drawn == drawn
    assert 0.48 * n <= drawn <= 0.52 * n
    v.close()


def test_viewer_fps_limit_no_burst_after_long_gap(pg):
    v = make_viewer(15)
    v.open()
    for i in range(10):
        v.draw(frame(), sample_at(round(i * 1000 / 30)), fps=None, pose_latency_ms=None)
    t0 = 2000  # 2 s sin frames
    results = [v.draw(frame(), sample_at(t0 + round(i * 1000 / 30)), fps=None, pose_latency_ms=None) for i in range(10)]
    assert results[0] is True  # tras el hueco se dibuja enseguida
    # El calendario queda como mucho un intervalo atrasado: unos pocos frames seguidos y vuelve a ~15 fps.
    assert False in results[:6] and sum(results) <= 7  # sin el tope serían los 10
    tail = [v.draw(frame(), sample_at(t0 + 400 + round(i * 1000 / 30)), fps=None, pose_latency_ms=None) for i in range(150)]
    assert 0.48 * 150 <= sum(tail) <= 0.52 * 150
    v.close()


def test_viewer_first_frame_after_reopen_always_drawn(pg):
    v = make_viewer(15)
    v.open()
    v.draw(frame(), sample_at(1000), fps=None, pose_latency_ms=None)
    v.close()
    v.open()
    assert v.draw(frame(), sample_at(1010), fps=None, pose_latency_ms=None) is True
    v.close()


def test_viewer_open_failure_resets_frames_drawn(pg, monkeypatch):
    v = make_viewer()
    v.open()
    v.draw(frame(), sample_at(0), fps=None, pose_latency_ms=None)
    v.close()
    assert v.frames_drawn == 1

    def boom(*a, **k):
        raise pygame.error("sin ventana")

    monkeypatch.setattr(pygame, "Window", boom)
    with pytest.raises(pygame.error):
        v.open()
    assert v.frames_drawn == 0 and not v.is_open


@pytest.mark.parametrize(
    "bad",
    [np.zeros((720, 1280), dtype=np.uint8), np.zeros((720, 1280, 4), dtype=np.uint8), np.zeros((720, 1280, 3)), np.zeros((0, 0, 3), dtype=np.uint8)],
)
def test_viewer_draw_with_odd_frame_keeps_black_background_and_does_not_raise(pg, bad):
    v = make_viewer()
    v.open()
    assert v.draw(bad, sample_at(0), fps=None, pose_latency_ms=None) is True
    assert tuple(v._window.get_surface().get_at((480, 500)))[:3] == (0, 0, 0)  # noqa: SLF001
    v.close()


def test_viewer_draw_survives_nan_landmarks_and_resize(pg):
    v = make_viewer()
    v.open()
    assert v.draw(frame(), sample_at(0, np.full((33, 5), np.nan)), fps=None, pose_latency_ms=None)
    v._window.size = (700, 400)  # noqa: SLF001
    assert v.draw(frame(), sample_at(33), fps=30.0, pose_latency_ms=1.0)
    assert v._window.get_surface().get_size() == (700, 400)  # noqa: SLF001
    v.close()


def test_viewer_reopen_resets_frames_drawn(pg):
    v = make_viewer()
    v.open()
    v.draw(frame(), sample_at(0), fps=None, pose_latency_ms=None)
    v.close()
    v.open()
    assert v.frames_drawn == 0
    v.close()


def test_viewer_config_without_viewer_section_defaults_to_every_frame(pg):
    cfg = copy.deepcopy(CFG)
    cfg.pop("viewer", None)
    v = Viewer(cfg)
    assert v.open()["max_fps"] == 0
    v.close()


def test_config_toml_has_viewer_section():
    assert CFG["viewer"]["max_fps"] == 0


# --- resaltado de la retro (tarea 11, R7) ------------------------------------------


def fb_of(kind: str, joint: str | None = None, case: str = "E_ok_P_fail", label: str = "Según tus mejores tiros",
          observation: str = "Tu codo se movió más que en tus mejores tiros",
          suggestion: str = "Prueba: deja el codo quieto hasta soltar") -> Feedback:
    return Feedback(kind, observation, suggestion, label, None, joint, None, {}, "hybrid", case, None, (), False, ())


@pytest.mark.parametrize("kind", ["rule", "experiment", "deviation", "corrective"])
@pytest.mark.parametrize("joint,name", [("elbow", "Codo"), ("shoulder", "Hombro")])
def test_feedback_highlight_joint_kinds(kind, joint, name):
    hl = feedback_highlight(fb_of(kind, joint))
    assert hl == FeedbackHighlight(
        "joint",
        name,
        (
            "Último lanzamiento · E_ok_P_fail",
            "Según tus mejores tiros",
            "Tu codo se movió más que en tus mejores tiros",
            "Prueba: deja el codo quieto hasta soltar",
        ),
    )


def test_feedback_highlight_joint_kind_without_joint_has_no_ring_but_keeps_lines():
    hl = feedback_highlight(fb_of("deviation", None))
    assert hl.ring is None and hl.joint is None and len(hl.lines) == 4


def test_feedback_highlight_other_kinds():
    hl = feedback_highlight(fb_of("consistent", None, case="E_ok_P_ok", observation="Como en tus mejores tiros",
                                  suggestion="Prueba: repite este mismo lanzamiento"))
    assert (hl.ring, hl.joint) == ("all", None)
    hl = feedback_highlight(fb_of("no_eval", None, case="no_eval", label="", suggestion="",
                                  observation="No pude evaluar este lanzamiento: no veo tu codo"))
    assert hl == FeedbackHighlight("no_eval", None, ("Último lanzamiento · no_eval",
                                                     "No pude evaluar este lanzamiento: no veo tu codo"))
    for kind in ("collecting", "insufficient"):
        hl = feedback_highlight(fb_of(kind, None, case="general_collecting", label="", suggestion="",
                                      observation="Lanzamiento 2 registrado. Sin observaciones por ahora"))
        assert hl.ring is None and hl.joint is None
        assert hl.lines == ("Último lanzamiento · general_collecting",
                            "Lanzamiento 2 registrado. Sin observaciones por ahora")
    assert feedback_highlight(None) == FeedbackHighlight(None, None, ())


@pytest.mark.parametrize(
    "kind,joint,color",
    [
        ("deviation", "elbow", viewer_mod.HIGHLIGHT_COLOR),
        ("rule", "shoulder", viewer_mod.HIGHLIGHT_COLOR),
        ("consistent", None, SEEN_COLOR),
        ("no_eval", None, NOTE_COLOR),
        ("collecting", None, TEXT_COLOR),
        ("insufficient", None, TEXT_COLOR),
        ("deviation", None, TEXT_COLOR),  # sin articulación: sin anillo, texto blanco
    ],
)
def test_viewer_lines_feedback_goes_below_overlay_in_ring_color(kind, joint, color):
    values = _values()
    hl = feedback_highlight(fb_of(kind, joint, case=kind))
    overlay = overlay_lines(values, 30.0, 18.0)
    lines = viewer_lines(values, 30.0, 18.0, hl)
    assert lines[: len(overlay)] == overlay  # las líneas actuales, intactas y primero
    assert lines[len(overlay):] == [(text, color) for text in hl.lines]
    assert len(hl.lines) >= 2


def test_viewer_lines_without_feedback_is_the_overlay():
    values = _values()
    assert viewer_lines(values, None, None, feedback_highlight(None)) == overlay_lines(values, None, None)


def _engine_feedbacks() -> list[Feedback]:
    """Retros reales del motor (tarea 11) para cada rama, con el `rules.toml` del repo."""
    rules = load_rules(RULES_PATH)
    floor = {"elbow_drift": 0.01, "trunk_drift": 0.01, "elbow_min_angle_deg": 1.0, "elbow_drop": 0.02}
    base = {"elbow_drift": 0.1, "trunk_drift": 0.01, "elbow_min_angle_deg": 60.0, "elbow_drop": 0.0}
    scale = {"elbow_drift": 0.05, "trunk_drift": 0.02, "elbow_min_angle_deg": 5.0, "elbow_drop": 0.03}
    out = []
    for kind, label in (("impacts", "tus mejores tiros"), ("typical", "tu tiro típico"), ("none", "")):
        ref = Reference(kind, label, ("a",) * (kind != "none"), base if kind != "none" else {},
                        scale if kind != "none" else {}, None, ())
        for over in ({}, {"elbow_drop": 0.1}, {"elbow_drift": 0.3}, {"elbow_drop": 0.1, "elbow_drift": 0.3},
                     {"trunk_drift": 0.03, "elbow_min_angle_deg": 40.0}):
            m = dict(base, **over)
            rr = evaluate_rules(m, rules, floor, 2.0)
            out.append(make_feedback(m, (True, None), ref, [], rr, rules, floor, CFG, throw_number=5))
        out.append(make_feedback(base, (False, "no veo tu codo"), ref, [], (), rules, floor, CFG, throw_number=5))
        out.append(make_feedback(base, (True, None), Reference(kind, label, (), base, {}, None, ()), [], (), rules,
                                 {}, CFG, throw_number=5))
    return out


def test_feedback_highlight_lines_never_use_forbidden_words():
    feedbacks = _engine_feedbacks()
    assert {f.kind for f in feedbacks} >= {"no_eval", "collecting", "insufficient", "consistent", "deviation",
                                           "rule", "experiment", "corrective"}
    for f in feedbacks:
        hl = feedback_highlight(f)
        assert hl.lines[1:] == tuple(t for t in (f.label, f.observation, f.suggestion) if t)  # sin reescribir
        for text in hl.lines:
            low = text.lower()
            words = re.findall(r"\w+", low)
            assert "error" not in low and "bien" not in words and "mal" not in words, text


# Geometría de los tests de ventana: frame 500x500 en 960x540 → escala 1.08, offset x 210.
HL_LM = {12: (400, 450), 14: (250, 400), 16: (420, 340), 24: (450, 480)}  # lejos del bloque de texto


def _window_xy(xy):
    return (210 + xy[0] * 1.08, xy[1] * 1.08)


def _ring_colors(surf, center) -> set[tuple[int, int, int]]:
    """Colores de un cuadro alrededor de la articulación, fuera de su círculo relleno."""
    cx, cy = round(center[0]), round(center[1])
    colors = set()
    r_out = viewer_mod.RING_RADIUS + 1
    for dx in range(-r_out, r_out + 1):
        for dy in range(-r_out, r_out + 1):
            if dx * dx + dy * dy > (viewer_mod.JOINT_RADIUS + 1) ** 2:
                colors.add(tuple(surf.get_at((cx + dx, cy + dy)))[:3])
    return colors


def _draw_hl(v, feedback, lm=None, **kw):
    lm = lm_with(HL_LM, w=500, h=500) if lm is None else lm
    return v.draw(np.zeros((500, 500, 3), dtype=np.uint8), FrameSample(0, 500, 500, lm), fps=30.0,
                  pose_latency_ms=5.0, feedback=feedback, **kw)


def test_highlight_ring_is_drawn_around_feedback_joint_and_keeps_fill(pg):
    assert viewer_mod.HIGHLIGHT_COLOR == (255, 210, 0)
    assert viewer_mod.RING_RADIUS - viewer_mod.RING_WIDTH > viewer_mod.JOINT_RADIUS  # el anillo va por fuera
    v = make_viewer()
    v.open()
    elbow, shoulder = _window_xy(HL_LM[14]), _window_xy(HL_LM[12])
    _draw_hl(v, None)
    surf = v._window.get_surface()  # noqa: SLF001
    assert viewer_mod.HIGHLIGHT_COLOR not in _ring_colors(surf, elbow)
    assert _draw_hl(v, fb_of("deviation", "elbow"))
    surf = v._window.get_surface()  # noqa: SLF001
    assert viewer_mod.HIGHLIGHT_COLOR in _ring_colors(surf, elbow)
    assert viewer_mod.HIGHLIGHT_COLOR not in _ring_colors(surf, shoulder)
    assert tuple(surf.get_at((round(elbow[0]), round(elbow[1]))))[:3] == SEEN_COLOR  # relleno: visibilidad
    v.close()


def test_highlight_ring_keeps_red_fill_when_joint_not_seen(pg):
    v = make_viewer()
    v.open()
    lm = lm_with(HL_LM, w=500, h=500)
    lm[12, 3] = 0.1
    shoulder = _window_xy(HL_LM[12])
    _draw_hl(v, fb_of("rule", "shoulder"), lm)
    surf = v._window.get_surface()  # noqa: SLF001
    assert tuple(surf.get_at((round(shoulder[0]), round(shoulder[1]))))[:3] == NOT_SEEN_COLOR
    assert viewer_mod.HIGHLIGHT_COLOR in _ring_colors(surf, shoulder)
    v.close()


@pytest.mark.parametrize("kind,color", [("consistent", SEEN_COLOR), ("no_eval", NOTE_COLOR)])
def test_highlight_all_joints_ring_color(pg, kind, color):
    v = make_viewer()
    v.open()
    lm = lm_with(HL_LM, w=500, h=500)
    lm[24, 3] = 0.1  # cadera no se ve: su relleno es rojo y el anillo sigue siendo del color del caso
    _draw_hl(v, fb_of(kind, None, case=kind), lm)
    surf = v._window.get_surface()  # noqa: SLF001
    for idx in (12, 14, 16, 24):
        assert color in _ring_colors(surf, _window_xy(HL_LM[idx])), idx
    hip = _window_xy(HL_LM[24])
    assert tuple(surf.get_at((round(hip[0]), round(hip[1]))))[:3] == NOT_SEEN_COLOR
    v.close()


@pytest.mark.parametrize(
    "feedback",
    [None]
    + [fb_of(k, j) for k in ("rule", "experiment", "deviation", "corrective") for j in ("elbow", "shoulder", None)]
    + [fb_of(k, None, case=k) for k in ("consistent", "no_eval", "collecting", "insufficient")],
)
def test_draw_with_any_feedback_does_not_raise_and_counts_frame(pg, feedback):
    v = make_viewer()
    v.open()
    assert v.draw(frame(), sample_at(0), fps=30.0, pose_latency_ms=5.0, feedback=feedback) is True
    assert v.draw(frame(), sample_at(33, np.full((33, 5), np.nan)), fps=None, pose_latency_ms=None,
                  feedback=feedback) is True
    lm = lm_with(HL_LM, w=500, h=500)
    lm[14, :2] = np.nan  # la articulación resaltada sin posición: no se dibuja su anillo
    assert _draw_hl(v, feedback, lm) is True
    assert v.frames_drawn == 3
    v.close()


def test_draw_without_feedback_is_byte_identical(pg):
    v = make_viewer()
    v.open()
    v.draw(frame(), sample_at(0), fps=30.0, pose_latency_ms=5.0)
    before = pygame.image.tobytes(v._window.get_surface(), "RGB")  # noqa: SLF001
    v.draw(frame(), sample_at(0), fps=30.0, pose_latency_ms=5.0, feedback=None)
    assert pygame.image.tobytes(v._window.get_surface(), "RGB") == before  # noqa: SLF001
    v.draw(frame(), sample_at(0), fps=30.0, pose_latency_ms=5.0, feedback=fb_of("collecting", None, case="c"))
    assert pygame.image.tobytes(v._window.get_surface(), "RGB") != before  # noqa: SLF001  (añade líneas)
    v.close()


# --- integración con la app ------------------------------------------------------


class SpyDisplay:
    """Display real (driver dummy) que cuenta las llamadas al panel."""

    def __init__(self, inner, calls: list):
        self._inner = inner
        self.calls = calls
        for name in ("show_state", "show_feedback", "add_impact"):
            setattr(self, name, self._wrap(name))

    def _wrap(self, name):
        fn = getattr(self._inner, name)

        def call(*a, **k):
            self.calls.append(name)
            return fn(*a, **k)

        return call

    def __getattr__(self, name):
        return getattr(self._inner, name)


@pytest.fixture
def real_rig(tmp_path, monkeypatch):
    """App con Display y Viewer reales (dummy), captura y pose falsas, y una Session real."""
    from coach.display import Display

    monkeypatch.setattr(pygame.display, "get_num_displays", lambda: 1)
    cfg = copy.deepcopy(CFG)
    record: list = []
    clock = FakeClock(0)
    session = SpySession(Session(tmp_path / "logs", CONFIG_PATH, RULES_PATH), record)
    capture, pose = FakeCapture(), FakePose(clock)
    calls: list = []
    display = SpyDisplay(Display(cfg, tmp_path / "nada.toml"), calls)
    viewer = Viewer(cfg)
    app = App(cfg, session=session, capture=capture, pose=pose, display=display, clock=clock, sleep=lambda s: None, viewer=viewer)

    class R:
        pass

    r = R()
    r.cfg, r.record, r.clock, r.session, r.capture, r.pose = cfg, record, clock, session, capture, pose
    r.display, r.viewer, r.app, r.calls, r.dir = display, viewer, app, calls, session.dir
    r.keys = []

    def press(*keys):
        r.keys.extend(keys)

    r.press = press

    def frame_step(t):
        clock.t = t
        capture.frames.append((np.zeros((720, 1280, 3), dtype=np.uint8), t))
        return app.step()

    r.frame_step = frame_step
    real_poll = display.poll_keys

    def poll():
        out, r.keys = list(r.keys), []
        return out + real_poll()

    display.poll_keys = poll
    yield r
    app.shutdown("test")
    pygame.display.quit()


def diag(r):
    r.session.drain()  # el hilo escritor es asíncrono
    return read_lines(r.dir / "diagnostics.jsonl")


def throws(r):
    r.session.drain()
    return [e for e in read_lines(r.dir / "throws.jsonl") if e["event"] == "throw"]


def names(r):
    return [e["event"] for e in diag(r)]


def test_viewer_does_not_redraw_coach_panel(real_rig):
    r = real_rig
    r.app.start()
    for t in (100, 133, 166):
        r.frame_step(t)
    r.press("space")
    r.frame_step(200)  # registra un lanzamiento y dibuja la retro
    assert r.calls.count("show_feedback") == 1
    calls_before = list(r.calls)
    r.press("v")
    r.app.step()  # sin frame nuevo: solo abre el visor
    assert r.viewer.is_open
    panel = pygame.display.get_surface()
    before = pygame.image.tobytes(panel, "RGB")
    n = 12
    for i in range(n):
        r.frame_step(233 + 33 * i)
    assert r.calls == calls_before  # ni show_state, ni show_feedback, ni add_impact
    assert pygame.image.tobytes(pygame.display.get_surface(), "RGB") == before
    assert r.viewer.frames_drawn == n  # el visor sí dibujó (el test no pasa en vacío)
    r.press("v")
    r.app.step()
    assert not r.viewer.is_open
    assert pygame.image.tobytes(pygame.display.get_surface(), "RGB") == before
    assert r.calls == calls_before


def test_v_toggles_viewer_and_logs_open_close(real_rig):
    r = real_rig
    r.app.start()
    assert not r.viewer.is_open  # por defecto cerrado
    r.press("v")
    r.frame_step(100)
    opened = [e for e in diag(r) if e["event"] == "viewer_opened"]
    assert len(opened) == 1 and r.viewer.is_open
    assert set(opened[0]) >= {"display_index", "size", "position", "max_fps"}
    for t in (133, 166):
        r.frame_step(t)
    r.press("v")
    r.app.step()
    closed = [e for e in diag(r) if e["event"] == "viewer_closed"]
    assert len(closed) == 1 and closed[0]["reason"] == "key" and closed[0]["frames_drawn"] == 2  # el frame 100 llegó antes de abrir
    assert not r.viewer.is_open


def test_close_viewer_key_closes_only_if_open(real_rig):
    r = real_rig
    r.app.start()
    r.press("close_viewer")
    r.app.step()
    assert "viewer_closed" not in names(r)
    r.press("v")
    r.app.step()
    r.press("close_viewer")
    r.app.step()
    closed = [e for e in diag(r) if e["event"] == "viewer_closed"]
    assert [c["reason"] for c in closed] == ["window_close"] and not r.viewer.is_open


def test_viewer_window_close_event_closes_viewer_not_app(real_rig):
    r = real_rig
    r.app.start()
    r.press("v")
    r.app.step()
    pygame.event.post(pygame.event.Event(pygame.WINDOWCLOSE, window=r.viewer._window))  # noqa: SLF001
    assert r.app.step() is True
    assert not r.viewer.is_open
    assert [e["reason"] for e in diag(r) if e["event"] == "viewer_closed"] == ["window_close"]


def test_no_per_frame_logs_with_viewer_open(real_rig):
    r = real_rig
    r.app.start()
    r.press("v")
    r.app.step()
    before = len(diag(r))
    for i in range(40):
        r.frame_step(100 + 33 * i)
    assert r.viewer.frames_drawn == 40
    assert len(diag(r)) == before


def test_space_with_viewer_open_registers_throw_and_viewer_draws_after_feedback(real_rig):
    r = real_rig
    r.app.start()
    r.press("v")
    r.app.step()
    drawn = []
    real_draw = r.viewer.draw

    def spy_draw(*a, **k):
        drawn.append(len(r.calls))  # cuántas llamadas al panel había cuando se dibujó el visor
        r.record.append(("viewer_draw",))
        return real_draw(*a, **k)

    r.viewer.draw = spy_draw
    r.frame_step(100)
    r.press("space")
    r.frame_step(133)
    assert len(throws(r)) == 1
    assert drawn[-1] == len(r.calls) and "show_feedback" in r.calls  # visor después de la retro
    # el `emit` del `throw` ocurre antes del dibujo del visor en ese paso (no se retrasa por el visor)
    last_draw = max(i for i, x in enumerate(r.record) if x == ("viewer_draw",))
    throw_emit = r.record.index(("emit", "throws", "throw"))
    assert throw_emit < last_draw
    assert r.viewer.frames_drawn == 2


def test_viewer_draw_exception_closes_viewer_and_loop_continues(real_rig):
    r = real_rig
    r.app.start()
    r.press("v")
    r.app.step()

    def boom(*a, **k):
        raise RuntimeError("visor roto")

    r.viewer.draw = boom
    r.frame_step(100)
    ev = diag(r)
    exc = [e for e in ev if e["event"] == "viewer_exception"]
    assert len(exc) == 1 and "visor roto" in exc[0]["traceback"]
    closed = [e for e in ev if e["event"] == "viewer_closed"]
    assert [c["reason"] for c in closed] == ["exception"]
    assert not r.viewer.is_open
    r.press("space")
    r.frame_step(133)
    assert len(throws(r)) == 1


def test_viewer_open_exception_is_logged_and_loop_continues(real_rig):
    r = real_rig

    def boom():
        raise RuntimeError("no abre")

    r.viewer.open = boom
    r.app.start()
    r.press("v")
    assert r.app.step() is True
    ev = diag(r)
    assert any(e["event"] == "viewer_exception" for e in ev)
    assert [e["reason"] for e in ev if e["event"] == "viewer_closed"] == ["exception"]
    assert "viewer_opened" not in [e["event"] for e in ev]


def test_viewer_open_failure_after_earlier_session_reports_zero_frames(real_rig, monkeypatch):
    r = real_rig
    r.app.start()
    r.press("v")
    r.app.step()
    for t in (100, 133):
        r.frame_step(t)
    r.press("v")
    r.app.step()  # cierra con frames_drawn == 2

    def boom(*a, **k):
        raise pygame.error("sin ventana")

    monkeypatch.setattr(pygame, "Window", boom)
    r.press("v")
    r.app.step()
    closed = [e for e in diag(r) if e["event"] == "viewer_closed"]
    assert [(c["reason"], c["frames_drawn"]) for c in closed] == [("key", 2), ("exception", 0)]


def test_viewer_close_failure_during_failure_handling_is_logged(real_rig):
    r = real_rig
    r.app.start()
    r.press("v")
    r.app.step()

    def boom(*a, **k):
        raise RuntimeError("dibujo roto")

    def boom_close():
        raise RuntimeError("cierre roto")

    r.viewer.draw = boom
    r.viewer.close = boom_close
    r.frame_step(100)
    ev = diag(r)
    exc = [e for e in ev if e["event"] == "viewer_exception"]
    assert len(exc) == 2  # la del dibujo y la del cierre, cada una con su traza
    assert "dibujo roto" in exc[0]["traceback"] and "cierre roto" in exc[1]["traceback"]
    assert [e["reason"] for e in ev if e["event"] == "viewer_closed"] == ["exception"]


def test_shutdown_with_viewer_open_closes_it_before_app_stop(real_rig):
    r = real_rig
    r.app.start()
    r.press("v")
    r.app.step()
    r.app.shutdown("test")
    ev = names(r)
    assert ev.index("viewer_closed") < ev.index("app_stop")
    assert [e["reason"] for e in diag(r) if e["event"] == "viewer_closed"] == ["shutdown"]
    assert not r.viewer.is_open


def test_shutdown_with_viewer_closed_emits_no_viewer_closed(real_rig):
    r = real_rig
    r.app.start()
    r.app.shutdown("test")
    assert "viewer_closed" not in names(r)


def test_viewer_close_failure_at_shutdown_is_logged_and_does_not_block(real_rig):
    r = real_rig
    r.app.start()
    r.press("v")
    r.app.step()

    def boom():
        raise RuntimeError("no cierra")

    r.viewer.close = boom
    r.app.shutdown("test")
    ev = diag(r)
    assert [e["component"] for e in ev if e["event"] == "shutdown_exception"] == ["viewer"]
    assert "app_stop" in [e["event"] for e in ev]
    r.viewer.__dict__.pop("close")
    r.viewer.close()


def test_app_without_viewer_ignores_v(rig):
    rig.app.start()
    rig.display.keys.append("v")
    rig.frame_step(100)
    rig.app.shutdown("test")
    assert not [e for e in events(rig) if e["event"].startswith("viewer")]


def test_live_stats_over_last_30_frames(real_rig):
    from coach.app import LIVE_STATS_FRAMES, LiveStats

    assert LIVE_STATS_FRAMES == 30
    s = LiveStats()
    assert s.fps() is None and s.pose_latency_ms() is None
    s.add(1000, 10)
    assert s.fps() is None and s.pose_latency_ms() == 10
    s.add(1000, 20)
    assert s.fps() is None  # intervalo 0
    s = LiveStats()
    for i in range(100):
        s.add(i * 50, i)  # 20 fps
    assert s.fps() == pytest.approx(20.0)
    assert s.pose_latency_ms() == pytest.approx(np.median(range(70, 100)))
    s = LiveStats()
    for i in range(3):
        s.add(i * 100, 5)
    assert s.fps() == pytest.approx(10.0)


def test_viewer_gets_live_fps_and_latency(real_rig):
    r = real_rig
    r.pose.latency_ms = 18
    r.app.start()
    r.press("v")
    r.app.step()
    seen = []
    real_draw = r.viewer.draw

    def spy(frame_, sample, *, fps, pose_latency_ms, feedback=None):
        seen.append((fps, pose_latency_ms))
        return real_draw(frame_, sample, fps=fps, pose_latency_ms=pose_latency_ms, feedback=feedback)

    r.viewer.draw = spy
    for i in range(5):
        r.frame_step(100 + 50 * i)
    assert seen[0][0] is None
    assert seen[-1][0] == pytest.approx(20.0) and seen[-1][1] == 18


def test_viewer_constructor_does_not_open_a_window():
    v = Viewer(CFG, num_displays=2, coach_display_index=1, coach_fullscreen=True)
    assert not v.is_open and v.window_id is None
