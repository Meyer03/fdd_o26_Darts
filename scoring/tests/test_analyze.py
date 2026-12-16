import math

import cv2
import numpy as np

from dartscore.analyze import analyze_change, is_empty_board
from dartscore.vision import board_geometry, crop_gray
from synth import FRAME_SIZE, H, board_frame, cfg, draw_dart, to_bgr

C = cfg()
GEOM = board_geometry(H, FRAME_SIZE, C)


def crop(gray):
    return crop_gray(to_bgr(gray), GEOM)


def test_analyze_dart():
    r = analyze_change(crop(board_frame(0)), crop(draw_dart(board_frame(1), (430, 280), 60)), GEOM, C)
    assert r.kind == "dart"
    assert math.dist(r.tip_px, (430, 280)) <= 3
    assert r.quality == 1.0 and 80 <= r.area_mm2 <= 5000


def test_analyze_noise_is_none():
    r = analyze_change(crop(board_frame(0)), crop(board_frame(1)), GEOM, C)
    assert r.kind == "none" and r.tip_px is None


def test_analyze_big_blob_is_occluded():
    cur = board_frame(1)
    cur[150:550, 200:600] = 250
    assert analyze_change(crop(board_frame(0)), crop(cur), GEOM, C).kind == "occluded"


def test_projection_text_is_not_a_dart():
    cur = board_frame(1).astype(np.int32)
    for i in range(6):  # 6 renglones de "texto" proyectado: luz aditiva sobre la diana
        y = 260 + 30 * i
        for x in range(300, 500, 14):
            cur[y:y + 10, x:x + 9] += 60
    cur = np.clip(cur, 0, 255).astype(np.uint8)
    assert analyze_change(crop(board_frame(0)), crop(cur), GEOM, C).kind != "dart"


def test_empty_board_after_takeout():
    ok, frac = is_empty_board(crop(board_frame(0)), crop(np.clip(board_frame(1) * 1.2, 0, 255).astype(np.uint8)), GEOM, C)
    assert ok and frac < C.takeout_residual_frac


def test_board_with_dart_is_not_empty():
    ok, _ = is_empty_board(crop(board_frame(0)), crop(draw_dart(board_frame(1), (430, 280), 60)), GEOM, C)
    assert not ok


def watermark(img):
    """Marca de agua proyectada que entra por el borde: cruza el anillo centinela y el disco."""
    out = img.astype(np.int32)
    out[330:372, 560:680] += 90  # de 160 a 280 mm del centro, a la derecha
    return np.clip(out, 0, 255).astype(np.uint8)


def test_change_in_sentinel_ring_is_projection():
    r = analyze_change(crop(board_frame(0)), crop(watermark(board_frame(1))), GEOM, C)
    assert r.kind == "projection" and r.tip_px is None


def test_dart_with_quiet_ring_is_still_dart():
    r = analyze_change(crop(board_frame(0)), crop(draw_dart(board_frame(1), (430, 280), 60)), GEOM, C)
    assert r.kind == "dart"


def test_dark_flight_reaching_sentinel_ring_is_still_dart():
    # dardo arriba de la diana: por la perspectiva la aleta (oscura) sobresale hasta el anillo centinela
    # punta a 120 mm del centro y dardo largo: casi todo dentro del disco, la aleta en el anillo
    cur = draw_dart(board_frame(1), (400, 230), 90, length=120, value=5)
    ring_px = (350 - (230 - 145))  # la aleta llega a ~265 mm del centro
    assert ring_px > C.sentinel_inner_mm
    r = analyze_change(crop(board_frame(0)), crop(cur), GEOM, C)
    assert r.kind == "dart"


def test_small_elongated_blob_is_not_a_dart():
    # un dardo ya clavado que se mueve o cuelga un poco deja una mancha alargada de ~150 mm²;
    # en las sesiones reales los fantasmas medían 82–262 mm² y los dardos reales ≥ 321 mm²
    cur = board_frame(1)
    cv2.line(cur, (420, 300), (470, 300), 250, 3)
    r = analyze_change(crop(board_frame(0)), crop(cur), GEOM, C)
    assert r.kind == "none" and 100 <= r.area_mm2 < C.min_dart_area_mm2




def test_change_result_axis_is_in_full_frame():
    tip = (430, 280)
    r = analyze_change(crop(board_frame(0)), crop(draw_dart(board_frame(1), tip, 60)), GEOM, C)
    ys, xs = np.nonzero(draw_dart(np.zeros(board_frame(0).shape, np.uint8), tip, 60) > 0)
    (cx, cy), (ax, ay) = r.axis_px
    assert math.dist((cx, cy), (xs.mean(), ys.mean())) <= 3
    to_tip = np.array(tip) - np.array([cx, cy])
    assert float(np.dot((ax, ay), to_tip)) > 0.95 * float(np.linalg.norm(to_tip))
