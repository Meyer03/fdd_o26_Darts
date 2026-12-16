import json

from dartscore.app import _Detection
from dartscore.controller import Controller
from dartscore.eventlog import EventLog
from synth import H, board_frame, cfg, draw_dart, to_bgr

DT = 50_000_000


def make(tmp_path):
    darts = EventLog(tmp_path / "darts.jsonl", "sid")
    diag = EventLog(tmp_path / "diag.jsonl", "sid")
    ctrl = Controller(["jugador_1"], "sid", darts, diag, tmp_path / "s.toml", detection=cfg())
    ctrl.H = H
    return ctrl, _Detection(cfg(), ctrl, diag), darts, diag


def read(log):
    log.flush()
    return [json.loads(x) for x in log.path.read_text().splitlines()]


def feed(det, frames, t0=0):
    for i, f in enumerate(frames):
        det.step(to_bgr(f), t0 + (i + 1) * DT)


def test_dart_in_camera_becomes_auto_dart(tmp_path):
    ctrl, det, darts, diag = make(tmp_path)
    feed(det, [board_frame(i) for i in range(10)] + [draw_dart(board_frame(50 + i), (430, 280), 60) for i in range(10)])
    (rec,) = [e for e in read(darts) if e["event"] == "dart_scored"]
    assert rec["origin"] == "auto" and rec["position_source"] == "detected"
    names = [e["event"] for e in read(diag)]
    assert "detector_ready" in names and "watcher_reset" in names and "dart_detected" in names


def test_takeout_in_camera_fills_turn(tmp_path):
    ctrl, det, darts, diag = make(tmp_path)
    occl = []
    for i in range(5):
        f = board_frame(80 + i)
        f[100:600, 150:650] = 250
        occl.append(f)
    feed(det, [board_frame(i) for i in range(10)] + [draw_dart(board_frame(50 + i), (430, 280), 60) for i in range(10)]
         + occl + [board_frame(90 + i) for i in range(10)])
    sectors = [e["sector"] for e in read(darts) if e["event"] == "dart_scored"]
    assert len(sectors) == 3 and sectors[1:] == ["0", "0"]
    assert any(e["event"] == "takeout_detected" and e["filled"] == 2 for e in read(diag))


def test_disabled_detection_does_nothing(tmp_path):
    ctrl, _, darts, diag = make(tmp_path)
    det = _Detection(cfg(enabled=False), ctrl, diag)
    feed(det, [board_frame(i) for i in range(5)] + [draw_dart(board_frame(50 + i), (430, 280), 60) for i in range(10)])
    assert [e["event"] for e in read(darts)] == ["game_started"]


def test_capture_saves_dart_and_takeout_cases(tmp_path):
    from dartscore.fixtures import CaptureWriter, list_cases, load_case

    ctrl, _, darts, diag = make(tmp_path)
    ctrl.calib_pts = [(400 + x, 350 - y) for x, y in __import__("dartscore.board", fromlist=["x"]).CALIBRATION_POINTS_MM]
    det = _Detection(cfg(), ctrl, diag, capture=CaptureWriter(tmp_path / "cap", "sid"))
    occl = []
    for i in range(5):
        f = board_frame(80 + i)
        f[100:600, 150:650] = 250
        occl.append(f)
    feed(det, [board_frame(i) for i in range(10)] + [draw_dart(board_frame(50 + i), (430, 280), 60) for i in range(10)]
         + occl + [board_frame(90 + i) for i in range(10)])
    cases = [load_case(d) for d in list_cases(tmp_path / "cap")]
    assert [c.kind for c in cases] == ["dart", "takeout"]
    assert cases[0].expected_sector == ctrl.records[0]["sector"]
    assert cases[0].before.shape == cases[0].after.shape



def test_frame_size_change_rebuilds_without_error(tmp_path):
    import cv2
    ctrl, det, darts, diag = make(tmp_path)
    feed(det, [board_frame(i) for i in range(5)])
    small = cv2.resize(to_bgr(board_frame(9)), (640, 560))
    det.safe_step(small, 99 * DT)
    det.safe_step(small, 100 * DT)
    assert det.geom.roi[2] <= 640
    assert not any(e["event"] == "detection_error" for e in read(diag))


def test_detection_error_is_logged_once_and_swallowed(tmp_path):
    ctrl, det, darts, diag = make(tmp_path)
    feed(det, [board_frame(i) for i in range(3)])

    def boom(*a, **k):
        raise RuntimeError("falla de prueba")

    det.watcher.update = boom
    assert det.safe_step(to_bgr(board_frame(10)), 10 * DT) is None
    det.watcher.update = boom  # aunque falle otra vez enseguida, no se registra de nuevo
    det.safe_step(to_bgr(board_frame(11)), 11 * DT)
    det.watcher.update = boom
    det.safe_step(to_bgr(board_frame(12)), 12 * DT)
    errs = [e for e in read(diag) if e["event"] == "detection_error"]
    assert len(errs) == 1 and "falla de prueba" in errs[0]["error"]


def test_camera_recovered_with_darts_keeps_empty(tmp_path):
    ctrl, det, darts, diag = make(tmp_path)
    feed(det, [board_frame(i) for i in range(10)] + [draw_dart(board_frame(50 + i), (430, 280), 60) for i in range(10)])
    assert ctrl.darts_since_takeout == 1
    det.camera_recovered = True
    feed(det, [draw_dart(board_frame(70 + i), (430, 280), 60) for i in range(2)], t0=30 * DT)
    assert det.watcher._maybe_darts is True


def test_scene_change_warns_to_recalibrate(tmp_path):
    import numpy as np
    ctrl, det, darts, diag = make(tmp_path)
    n = int(cfg().occluded_rebaseline_s * 20) + 5
    feed(det, [np.full_like(board_frame(0), 3)] + [board_frame(100 + i) for i in range(n)])
    assert ctrl.message_is_error and "K" in ctrl.message


def test_collection_pauses_detection_and_resumes_with_empty_board(tmp_path):
    ctrl, det, darts, diag = make(tmp_path)
    feed(det, [board_frame(i) for i in range(10)])
    ctrl.handle_key(ord("r"))  # empieza la recolección
    # la mano y los dardos se mueven frente a la diana: nada se anota
    feed(det, [board_frame(20 + i) for i in range(5)]
         + [draw_dart(board_frame(25 + i), (430, 280), 60) for i in range(10)], t0=10 * DT)
    assert [e["event"] for e in read(darts) if e["event"] == "dart_scored"] == []
    ctrl.handle_key(ord("r"))  # termina: lo que se ve ahora es la diana vacía
    feed(det, [draw_dart(board_frame(40 + i), (430, 280), 60) for i in range(10)], t0=30 * DT)
    assert [e for e in read(darts) if e["event"] == "dart_scored"] == []
    resets = [e for e in read(diag) if e["event"] == "watcher_reset"]
    assert resets[-1]["reason"] == "requested" and resets[-1]["empty"] is True
    # un dardo nuevo después de reanudar sí se detecta
    feed(det, [draw_dart(draw_dart(board_frame(60 + i), (430, 280), 60), (360, 420), 120) for i in range(10)],
         t0=40 * DT)
    assert len([e for e in read(darts) if e["event"] == "dart_scored"]) == 1


# --- Día 3: dos cámaras ----------------------------------------------------------------------

def test_parse_args_camera2_defaults_to_none():
    from dartscore.app import parse_args
    assert parse_args([]).camera2 is None
    assert parse_args(["--camera2", "2"]).camera2 == 2


def test_size_mismatch_on_camera_2_disables_it(tmp_path):
    from dartscore.app import _check_calibration_size
    from dartscore.board import CALIBRATION_POINTS_MM
    from dartscore.calibration import compute_homography, save_calibration
    ctrl, _, _, diag = make(tmp_path)
    pts = [(640 + x, 360 - y) for x, y in CALIBRATION_POINTS_MM]
    save_calibration(ctrl.settings_path, pts, 1920, 1080, section="calibration_2")
    ctrl.H2 = compute_homography(pts)
    _check_calibration_size(ctrl, {"actual_width_px": 1280, "actual_height_px": 720}, diag, camera=2)
    assert ctrl.H2 is None
    (e,) = [x for x in read(diag) if x["event"] == "calibration_size_mismatch"]
    assert e["camera"] == 2 and "camara 2" in ctrl.message


# --- Día 3, Tarea 5: la cámara 2 acompaña a la 1 -----------------------------------------------

def make_pair(tmp_path, capture_pair=None, **fusion):
    import tomllib
    from pathlib import Path
    from dartscore.detection_config import load_fusion_config
    fus, _ = load_fusion_config(tomllib.loads((Path(__file__).resolve().parents[1] / "config.toml").read_text()),
                                {"fusion": fusion})
    darts = EventLog(tmp_path / "darts.jsonl", "sid")
    diag = EventLog(tmp_path / "diag.jsonl", "sid")
    ctrl = Controller(["jugador_1"], "sid", darts, diag, tmp_path / "s.toml", detection=cfg())
    ctrl.H, ctrl.H2 = H, H
    ctrl.calib_pts = ctrl.calib_pts2 = [(400 + x, 350 - y) for x, y in
                                        __import__("dartscore.board", fromlist=["x"]).CALIBRATION_POINTS_MM]
    det = _Detection(cfg(), ctrl, diag, fusion=fus, camera2=True, capture_pair=capture_pair)
    return ctrl, det, darts, diag


def feed_pair(det, frames1, frames2, t0=0):
    for i, (f1, f2) in enumerate(zip(frames1, frames2)):
        t = t0 + (i + 1) * DT
        det.step2(to_bgr(f2), t)
        det.step(to_bgr(f1), t)


def empties(seed, n):
    return [board_frame(seed + i) for i in range(n)]


def darts_at(seed, n, tip, angle=60):
    return [draw_dart(board_frame(seed + i), tip, angle) for i in range(n)]


def test_pair_dart_emits_dart_pair_and_scores_like_camera_1(tmp_path):
    ctrl, det, darts, diag = make_pair(tmp_path, method="cam1")
    feed_pair(det, empties(0, 10) + darts_at(50, 25, (430, 280)), empties(200, 10) + darts_at(250, 25, (432, 278), 120))
    (rec,) = [e for e in read(darts) if e["event"] == "dart_scored"]
    assert rec["origin"] == "auto"
    (pair,) = [e for e in read(diag) if e["event"] == "dart_pair"]
    assert pair["camera2_kind"] == "dart" and pair["throw_id"] == rec["throw_id"]
    assert pair["cam2_tip_px"] is not None and pair["waited_ms"] >= 0
    (det_ev,) = [e for e in read(diag) if e["event"] == "dart_detected"]
    assert det_ev["fusion_source"] in ("cam1", "mean")


def test_camera2_lost_dart_still_scored(tmp_path):
    ctrl, det, darts, diag = make_pair(tmp_path)
    feed_pair(det, empties(0, 10), empties(200, 10))
    det.camera2_lost()
    assert "Camara 2 perdida" in ctrl.message
    feed(det, darts_at(50, 10, (430, 280)), t0=20 * DT)
    assert len([e for e in read(darts) if e["event"] == "dart_scored"]) == 1
    (pair,) = [e for e in read(diag) if e["event"] == "dart_pair"]
    assert pair["camera2_kind"] == "unavailable"


def test_capture_pairs_written(tmp_path):
    from dartscore.fixtures import CaptureWriter, list_pairs, load_case
    ctrl, det, darts, diag = make_pair(tmp_path, capture_pair=CaptureWriter(tmp_path / "pairs", "sid"))
    feed_pair(det, empties(0, 10) + darts_at(50, 25, (430, 280)), empties(200, 10) + darts_at(250, 25, (432, 278), 120))
    det.finalize_capture()
    (d,) = list_pairs(tmp_path / "pairs")
    c1, c2 = load_case(d / "cam1"), load_case(d / "cam2")
    assert c1.expected_sector == ctrl.records[0]["sector"] == c2.expected_sector
    assert c1.after.shape == c1.before.shape and c2.after.shape == c2.before.shape



# --- Tarea 9: la decisión con las dos cámaras en vivo -------------------------------------------

def _one_dart(det, tip1, tip2):
    feed_pair(det, empties(0, 10) + darts_at(50, 25, tip1), empties(200, 10) + darts_at(250, 25, tip2, 120))


def test_pair_detection_uses_fused_point(tmp_path):
    from dartscore.calibration import image_to_board
    ctrl, det, darts, diag = make_pair(tmp_path, method="mean")
    _one_dart(det, (430, 280), (436, 280))
    (rec,) = [e for e in read(darts) if e["event"] == "dart_scored"]
    (dd,) = [e for e in read(diag) if e["event"] == "dart_detected"]
    (pair,) = [e for e in read(diag) if e["event"] == "dart_pair"]
    assert dd["fusion_source"] == "mean" and dd["fusion_method"] == "mean" and dd["camera2_kind"] == "dart"
    x1, _ = image_to_board(ctrl.H, *dd["tip_px"])
    x2, _ = image_to_board(ctrl.H2, *pair["cam2_tip_px"])
    assert min(x1, x2) - 0.5 <= rec["board_x_mm"] <= max(x1, x2) + 0.5
    assert dd["spread_mm"] is not None and rec["origin"] == "auto"


def test_disagreeing_views_are_marked_for_review(tmp_path):
    ctrl, det, darts, diag = make_pair(tmp_path, method="mean_agree", agree_mm=5.0)
    _one_dart(det, (430, 280), (452, 280))
    (rec,) = [e for e in read(darts) if e["event"] == "dart_scored"]
    (dd,) = [e for e in read(diag) if e["event"] == "dart_detected"]
    assert dd["spread_mm"] > 5 and rec["confidence"] < cfg().confidence_low


def test_mean_agree_far_views_score_with_camera_1(tmp_path):
    ctrl, det, darts, diag = make_pair(tmp_path, method="mean_agree", mean_max_spread_mm=12.0)
    _one_dart(det, (430, 280), (460, 280))
    (dd,) = [e for e in read(diag) if e["event"] == "dart_detected"]
    assert dd["fusion_source"] == "cam1"


def test_single_camera_path_unchanged(tmp_path):
    ctrl, det, darts, diag = make(tmp_path)
    feed(det, [board_frame(i) for i in range(10)] + [draw_dart(board_frame(50 + i), (430, 280), 60) for i in range(10)])
    (dd,) = [e for e in read(diag) if e["event"] == "dart_detected"]
    assert dd["method"] == "heuristic_v0" and "fusion_source" not in dd


def test_camera2_lost_mid_game_falls_back(tmp_path):
    ctrl, det, darts, diag = make_pair(tmp_path, method="mean_agree")
    _one_dart(det, (430, 280), (432, 278))
    det.camera2_lost()
    both = [draw_dart(draw_dart(board_frame(80 + i), (430, 280), 60), (360, 420), 120) for i in range(25)]
    feed(det, both, t0=40 * DT)
    dds = [e for e in read(diag) if e["event"] == "dart_detected"]
    assert len(dds) == 2
    assert dds[1]["fusion_source"] == "cam1" and dds[1]["camera2_kind"] == "unavailable"
    assert "Camara 2 perdida" in ctrl.message


# --- Revisión final: dardo pendiente con N o R, y la cámara 2 que vuelve con otra resolución ------

def _pending_dart(det):
    """Dardo de la cámara 1 detectado mientras la cámara 2 sigue moviéndose (queda pendiente)."""
    f1 = empties(0, 10) + darts_at(50, 25, (430, 280))
    f2 = empties(200, 10) + [draw_dart(board_frame(300 + i), (430 + 15 * (i % 3), 280 - 20 * (i % 2)), 120)
                             for i in range(25)]
    for i, (a, b) in enumerate(zip(f1, f2)):
        t = (i + 1) * DT
        det.step2(to_bgr(b), t)
        det.step(to_bgr(a), t)
        if det._pending is not None:
            return t
    raise AssertionError("el dardo nunca quedó pendiente")


def test_pending_dart_is_not_scored_into_new_game(tmp_path):
    ctrl, det, darts, diag = make_pair(tmp_path)
    t = _pending_dart(det)
    ctrl.handle_key(ord("n"))
    feed_pair(det, darts_at(500, 20, (430, 280)), darts_at(600, 20, (432, 278), 120), t0=t)
    names = [e["event"] for e in read(darts)]
    assert names[-1] == "game_started" and "dart_scored" not in names
    assert any(e["event"] == "dart_discarded" for e in read(diag))
    assert det._pending is None


def test_pending_dart_is_scored_before_collection_closes_turn(tmp_path):
    ctrl, det, darts, diag = make_pair(tmp_path)
    t = _pending_dart(det)
    ctrl.handle_key(ord("r"))
    scored = [e for e in read(darts) if e["event"] == "dart_scored"]
    # primero el dardo pendiente, en su turno; después los 2 fallos que llena el retiro de R
    assert scored[0]["origin"] == "auto" and scored[0]["position_source"] == "detected"
    assert scored[0]["dart_number"] == 1 and [e["sector"] for e in scored[1:]] == ["0", "0"]
    assert det._pending is None
    feed_pair(det, empties(700, 20), empties(800, 20), t0=t)
    ctrl.handle_key(ord("r"))
    feed_pair(det, empties(900, 20), empties(950, 20), t0=t + 40 * DT)
    assert len([e for e in read(darts) if e["event"] == "dart_scored"]) == 3


def test_camera2_recovered_at_other_resolution_disables_it(tmp_path):
    from dartscore.app import on_camera_event
    from dartscore.calibration import save_calibration
    ctrl, det, darts, diag = make_pair(tmp_path)
    save_calibration(ctrl.settings_path, ctrl.calib_pts2, 1920, 1080, "calibration_2")
    on_camera_event(ctrl, det, diag, 2, "camera_recovered", {"actual_width_px": 1280, "actual_height_px": 720})
    assert ctrl.H2 is None and "camara 2" in ctrl.message
    assert any(e["event"] == "calibration_size_mismatch" and e["camera"] == 2 for e in read(diag))


def test_camera1_recovered_at_other_resolution_warns(tmp_path):
    from dartscore.app import on_camera_event
    from dartscore.calibration import save_calibration
    ctrl, det, darts, diag = make_pair(tmp_path)
    save_calibration(ctrl.settings_path, ctrl.calib_pts, 1920, 1080)
    on_camera_event(ctrl, det, diag, 1, "camera_recovered", {"actual_width_px": 1280, "actual_height_px": 720})
    assert det.camera_recovered and ctrl.message_is_error and "K" in ctrl.message
