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
