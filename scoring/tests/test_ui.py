import numpy as np

from dartscore.board import CALIBRATION_POINTS_MM
from dartscore.calibration import compute_homography
from dartscore.controller import Controller
from dartscore.eventlog import EventLog
from dartscore.ui import PANEL_W, board_overlay, layout, render


def make_ctrl(tmp_path):
    log = EventLog(tmp_path / "d.jsonl", "sid")
    return Controller(["jugador_1", "jugador_2"], "sid", log, log, tmp_path / "s.toml")


def test_render_without_camera(tmp_path):
    ctrl = make_ctrl(tmp_path)
    lay = layout(None, 1280)
    img = render(None, ctrl, lay, None, "lost", {})
    assert img.shape[1] == 1280 and img.shape[2] == 3


def test_render_with_frame_and_overlay(tmp_path):
    ctrl = make_ctrl(tmp_path)
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    H = compute_homography([(960 + x, 540 - y) for x, y in CALIBRATION_POINTS_MM])
    lay = layout((1920, 1080), 1280)
    img = render(frame, ctrl, lay, board_overlay(H), "ok", {"camera": "1920x1080 (ok)"})
    assert img.shape[1] == 1280
    assert img[: lay.view_h, : lay.view_w].any()  # se dibujaron anillos sobre el cuadro negro


def test_layout_scale():
    lay = layout((1920, 1080), 1280)
    assert lay.view_w == 1280 - PANEL_W
    assert abs(lay.scale - (1280 - PANEL_W) / 1920) < 1e-9


def test_overlay_has_rings_sectors_and_labels():
    H = compute_homography([(960 + x, 540 - y) for x, y in CALIBRATION_POINTS_MM])
    ov = board_overlay(H)
    assert len(ov["lines"]) == 6 + 20 and len(ov["labels"]) == 20
    label, (u, v) = ov["labels"][0]
    assert label == "20" and abs(u - 960) < 1e-6 and v < 540  # el 20 queda arriba


def test_render_draws_detected_darts(tmp_path):
    from dartscore.board import parse_hit
    from dartscore.proposal import Proposal
    from synth import cfg

    log = EventLog(tmp_path / "d.jsonl", "sid")
    ctrl = Controller(["jugador_1"], "sid", log, log, tmp_path / "s.toml", detection=cfg())
    ctrl.auto_dart(Proposal(parse_hit("T20"), (0.0, 103.0), 0.9, None, (960.0, 400.0), "heuristic_v0"), 1)
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    lay = layout((1920, 1080), 1280)
    img = render(frame, ctrl, lay, None, "ok", {})
    u, v = int(960 * lay.scale), int(400 * lay.scale)
    patch = img[v - 15:v + 15, u - 15:u + 15]
    yellow = (patch[..., 0] < 50) & (patch[..., 1] > 180) & (patch[..., 2] > 180)
    assert yellow.any()


def test_panel_shows_collection(tmp_path):
    ctrl = make_ctrl(tmp_path)
    lay = layout((1920, 1080), 1280)
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    before = render(frame, ctrl, lay, None, "ok", {})
    ctrl.handle_key(ord("r"))
    after = render(frame, ctrl, lay, None, "ok", {})
    assert not np.array_equal(before[:, lay.view_w:], after[:, lay.view_w:])


# --- Día 3: dos cámaras a la vez ---------------------------------------------------------------

from dartscore.board import CALIBRATION_POINTS_MM as _CP  # noqa: E402
from dartscore.calibration import board_to_image  # noqa: E402
from synth import H as SYNTH_H  # noqa: E402

H1 = compute_homography([(960 + x, 540 - y) for x, y in _CP])
H2 = compute_homography([(640 + 1.5 * x, 360 - 1.5 * y) for x, y in _CP])


def test_layout2_single_camera_matches_today():
    from dartscore.ui import layout2
    (v,) = layout2([(1920, 1080)], [None], 1280)
    assert (v.camera, v.x0, v.y0) == (1, 0, 0)
    assert abs(v.scale - (1280 - PANEL_W) / 1920) < 1e-9
    assert v.src == (0, 0, 1920, 1080)


def test_layout2_two_cameras_side_by_side():
    from dartscore.ui import layout2
    a, b = layout2([(1920, 1080), (1280, 720)], [H1, H2], 1280)
    half = (1280 - PANEL_W) // 2
    assert (a.camera, b.camera) == (1, 2)
    assert a.x0 + a.w <= half <= b.x0  # no se enciman
    assert b.x0 + b.w <= 1280 - PANEL_W
    assert a.w <= half and b.w <= half


def test_view_source_crops_to_board():
    from dartscore.ui import view_source
    x0, y0, x1, y1 = view_source(SYNTH_H, (800, 700))
    assert (x1 - x0) * (y1 - y0) < 800 * 700
    for x, y in _CP:
        u, v = board_to_image(SYNTH_H, x, y)
        assert x0 <= u <= x1 and y0 <= v <= y1
    assert view_source(None, (800, 700)) == (0, 0, 800, 700)


def test_window_to_frame_maps_each_view():
    from dartscore.ui import layout2, window_to_frame
    views = layout2([(1920, 1080), (1280, 720)], [H1, H2], 1280)
    b = views[1]
    cam, u, v = window_to_frame(views, b.x0 + b.w / 2, b.y0 + b.h / 2)
    sx0, sy0, sx1, sy1 = b.src
    assert cam == 2 and abs(u - (sx0 + sx1) / 2) < 2 and abs(v - (sy0 + sy1) / 2) < 2
    assert window_to_frame(views, 1280 - PANEL_W + 10, 50) is None


def test_render_two_views_draws_both(tmp_path):
    from dartscore.ui import layout2, render_views
    ctrl = make_ctrl(tmp_path)
    ctrl.H, ctrl.H2 = H1, H2
    f1 = np.full((1080, 1920, 3), 200, np.uint8)
    f2 = np.full((720, 1280, 3), 60, np.uint8)
    views = layout2([(1920, 1080), (1280, 720)], [H1, H2], 1280)
    img = render_views([f1, f2], ctrl, views, [None, None], ["ok", "ok"], {})
    assert img.shape[1] == 1280
    a, b = views
    assert img[a.y0 + a.h // 2, a.x0 + a.w // 2].mean() > 150
    assert img[b.y0 + b.h // 2, b.x0 + b.w // 2].mean() < 100


def test_dart_point_on_camera_2_projects_through_board(tmp_path):
    from dartscore.ui import dart_point
    ctrl = make_ctrl(tmp_path)
    ctrl.H, ctrl.H2 = H1, H2
    tip1 = board_to_image(H1, 0.0, 103.0)
    assert dart_point(ctrl, tip1, 1) == tip1
    assert np.allclose(dart_point(ctrl, tip1, 2), board_to_image(H2, 0.0, 103.0), atol=0.5)
    ctrl.H2 = None
    assert dart_point(ctrl, tip1, 2) is None
