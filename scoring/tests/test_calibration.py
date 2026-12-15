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


# --- Día 3: dos cámaras ----------------------------------------------------------------------

def _squashed_H(theta_deg, c=math.cos(math.radians(32))):
    """Cámara sintética que ve la diana encogida por c en la dirección theta (en mm de la diana)."""
    t = math.radians(theta_deg)
    u = np.array([math.cos(t), math.sin(t)])
    squash = np.eye(2) - (1 - c) * np.outer(u, u)
    pts = []
    for p in CALIBRATION_POINTS_MM:
        x, y = squash @ np.array(p)
        pts.append((800 + 2 * x, 500 - 2 * y))
    return compute_homography(pts)


def test_view_azimuth_follows_squashed_direction():
    from dartscore.calibration import view_azimuth_deg
    assert view_azimuth_deg(_squashed_H(90)) == pytest.approx(90, abs=2)
    assert view_azimuth_deg(_squashed_H(45)) == pytest.approx(45, abs=2)


def test_camera_separation():
    from dartscore.calibration import camera_separation_deg
    assert camera_separation_deg(_squashed_H(135), _squashed_H(45)) == pytest.approx(90, abs=2)
    assert camera_separation_deg(_squashed_H(10), _squashed_H(170)) == pytest.approx(20, abs=2)
    assert camera_separation_deg(_squashed_H(0), _squashed_H(0)) == pytest.approx(0, abs=2)


def test_second_calibration_section_keeps_first(tmp_path):
    p = tmp_path / "settings.local.toml"
    pts1 = PTS
    pts2 = [(u + 10.0, v + 5.0) for u, v in PTS]
    save_calibration(p, pts1, 1920, 1080)
    save_calibration(p, pts2, 1280, 720, section="calibration_2")
    assert load_calibration(p) == [tuple(map(float, q)) for q in pts1]
    assert load_calibration(p, "calibration_2") == pts2
    assert tomllib.loads(p.read_text())["calibration_2"]["frame_width_px"] == 1280
