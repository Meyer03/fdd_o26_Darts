import math
import tomllib

import numpy as np
import pytest

from dartscore.board import CALIBRATION_POINTS_MM, score_point
from dartscore.calibration import (
    board_diameter_px,
    board_to_image,
    compute_homography,
    image_to_board,
    load_calibration,
    save_calibration,
    viewing_geometry,
)

# Cámara sintética: 2 px por mm, centro en (500, 400), eje y de la imagen hacia abajo.
PTS = [(500 + 2 * x, 400 - 2 * y) for x, y in CALIBRATION_POINTS_MM]


@pytest.fixture
def H():
    return compute_homography(PTS)


def test_center_maps_to_origin(H):
    assert np.allclose(image_to_board(H, 500, 400), (0, 0), atol=1e-6)


def test_roundtrip(H):
    assert np.allclose(image_to_board(H, *board_to_image(H, 30, -70)), (30, -70), atol=1e-6)


def test_t20_scores_through_homography(H):
    assert score_point(*image_to_board(H, 500, 400 - 2 * 103)).label == "T20"


def test_perspective_view_still_scores():
    # Diana vista desde arriba y un poco de lado: la homografía debe deshacer la perspectiva.
    import cv2

    persp = np.array([[1.0, 0.1, 0.0], [0.05, 0.8, 0.0], [0.0003, 0.0004, 1.0]])
    src = np.array([[[500 + 2 * x, 400 - 2 * y]] for x, y in CALIBRATION_POINTS_MM], dtype=np.float64)
    pts = [tuple(p[0]) for p in cv2.perspectiveTransform(src, persp)]
    H = compute_homography(pts)
    target = cv2.perspectiveTransform(np.array([[[500.0, 400 - 2 * 103]]]), persp)[0][0]
    assert score_point(*image_to_board(H, *target)).label == "T20"


def test_diameter_px():
    assert board_diameter_px(PTS) == pytest.approx(680)


def test_viewing_angle_frontal_is_zero(H):
    angle, major, minor = viewing_geometry(H)
    assert angle == pytest.approx(0, abs=0.5)
    assert major == pytest.approx(680, rel=1e-3) and minor == pytest.approx(680, rel=1e-3)


def test_viewing_angle_tilted_40():
    c = math.cos(math.radians(40))
    pts = [(500 + 2 * x, 400 - 2 * y * c) for x, y in CALIBRATION_POINTS_MM]
    angle, major, minor = viewing_geometry(compute_homography(pts))
    assert angle == pytest.approx(40, abs=0.5)
    assert minor == pytest.approx(680 * c, rel=1e-2)


def test_wrong_count_raises():
    with pytest.raises(ValueError):
        compute_homography(PTS[:3])


def test_save_load_roundtrip(tmp_path):
    path = tmp_path / "settings.local.toml"
    path.write_text("[camera]\nindex = 1\n")
    save_calibration(path, PTS, 1920, 1080)
    assert np.allclose(load_calibration(path), PTS)
    data = tomllib.loads(path.read_text())
    assert data["camera"]["index"] == 1
    assert data["calibration"]["frame_width_px"] == 1920
    # Guardar otra vez reemplaza la calibración sin duplicar la sección.
    save_calibration(path, PTS[::-1], 1280, 720)
    data = tomllib.loads(path.read_text())
    assert data["calibration"]["frame_width_px"] == 1280
    assert data["camera"]["index"] == 1


def test_collinear_points_raise():
    with pytest.raises(ValueError):
        compute_homography([(0, 0), (1, 1), (2, 2), (3, 3)])


def test_load_missing_returns_none(tmp_path):
    assert load_calibration(tmp_path / "x.toml") is None
