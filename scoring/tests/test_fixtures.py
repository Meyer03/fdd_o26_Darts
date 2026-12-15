import json

import numpy as np

from dartscore.board import CALIBRATION_POINTS_MM
from dartscore.evaluate import CaseResult, run_case, summarize
from dartscore.fixtures import CaptureWriter, list_cases, load_case, write_case
from synth import CENTER, H, board_frame, cfg, draw_dart, to_bgr

C = cfg()
PTS = [(CENTER[0] + x, CENTER[1] - y) for x, y in CALIBRATION_POINTS_MM]
TIP = (400.0, 247.0)  # (0, 103) mm → T20


def make(tmp_path, name, kind, before, after, sector=None, tip=None):
    d = tmp_path / name
    write_case(d, to_bgr(before), to_bgr(after), PTS, kind, sector, tip, notes="sintético", source_session="test")
    return d


def test_load_case_roundtrip(tmp_path):
    d = make(tmp_path, "c1", "dart", board_frame(0), board_frame(1), "T20", TIP)
    case = load_case(d)
    assert np.allclose(case.H, H) and case.kind == "dart"
    assert case.expected_sector == "T20" and case.expected_tip_px == TIP
    assert case.before.shape == (700, 800, 3) and list_cases(tmp_path) == [d]


def test_run_case_dart_passes(tmp_path):
    d = make(tmp_path, "c1", "dart", board_frame(0), draw_dart(board_frame(1), TIP, 60), "T20", TIP)
    r = run_case(load_case(d), C)
    assert r.passed and r.got_sector == "T20" and r.tip_error_px <= 3


def test_run_case_no_dart(tmp_path):
    light = np.clip(board_frame(1) * 1.3, 0, 255).astype(np.uint8)
    r = run_case(load_case(make(tmp_path, "n1", "no_dart", board_frame(0), light)), C)
    assert r.passed and r.kind_got != "dart"


def test_run_case_takeout(tmp_path):
    r = run_case(load_case(make(tmp_path, "t1", "takeout", board_frame(0), board_frame(1))), C)
    assert r.passed


def test_summarize_counts():
    rs = [CaseResult("a", True, "T20", 1.0, "dart", "dart", "T20"), CaseResult("b", True, "S5", 3.0, "dart", "dart", "S5"),
          CaseResult("c", False, "S1", 5.0, "dart", "dart", "D1"), CaseResult("n", True, None, None, "none", "no_dart", None)]
    s = summarize(rs)
    assert s["n"] == 4 and s["accuracy_pct"] == 66.7 and s["accuracy_td_pct"] == 50.0
    assert s["false_dart_pct"] == 0.0
    assert s["tip_error_px_median"] == 3.0


def test_capture_writes_case_with_final_sector(tmp_path):
    cw = CaptureWriter(tmp_path / "cap", "sess")
    cw.add("dart", to_bgr(board_frame(0)), to_bgr(board_frame(1)), PTS, (0, 0), record_index=0,
           detected_sector="T20", tip_px=TIP)
    cw.finalize(records=[{"sector": "S20", "position_source": "clicked"}],
                tips=[(401.0, 250.0)])
    (case_dir,) = list_cases(tmp_path / "cap")
    meta = json.loads((case_dir / "case.json").read_text())
    assert meta["expected_sector"] == "S20" and meta["detected_sector"] == "T20"
    assert meta["expected_tip_px"] == [401.0, 250.0] and meta["source_session"] == "sess"


# --- Día 3: pares de dos cámaras ---------------------------------------------------------------

def test_add_pair_writes_two_loadable_cases(tmp_path):
    from dartscore.fixtures import list_pairs
    cw = CaptureWriter(tmp_path / "pairs", "sess")
    before, after = to_bgr(board_frame(0)), to_bgr(draw_dart(board_frame(1), TIP, 60))
    cam1 = (before, after, PTS, (0, 0), TIP)
    cam2 = (before, after, PTS, (0, 0), (402.0, 249.0))
    d = cw.add_pair(cam1, cam2, record_index=0, detected_sector="T20", extra={"waited_ms": 120.0,
                                                                                "camera2_kind": "dart"})
    cw.finalize(records=[{"sector": "S20", "position_source": "clicked"}], tips=[(401.0, 250.0)])
    assert list_pairs(tmp_path / "pairs") == [d]
    pair = json.loads((d / "pair.json").read_text())
    assert pair["expected_sector"] == "S20" and pair["kind"] == "dart" and pair["source_session"] == "sess"
    assert pair["waited_ms"] == 120.0 and pair["camera2_kind"] == "dart"
    c1, c2 = load_case(d / "cam1"), load_case(d / "cam2")
    assert c1.expected_sector == "S20" and c2.expected_sector == "S20"
    assert c1.expected_tip_px == (401.0, 250.0)  # el clic se hizo en px de la cámara 1
    assert c2.expected_tip_px is None  # la cámara 2 se marca a mano (label_tips --pairs)
    assert np.allclose(c2.H, H)


def test_add_pair_without_camera_2_keeps_camera_1(tmp_path):
    cw = CaptureWriter(tmp_path / "pairs", "sess")
    d = cw.add_pair((to_bgr(board_frame(0)), to_bgr(board_frame(1)), PTS, (0, 0), TIP), None,
                    record_index=0, detected_sector="T20", extra={"camera2_kind": "unavailable"})
    cw.finalize(records=[{"sector": "T20", "position_source": "detected"}], tips=[TIP])
    assert (d / "cam1" / "case.json").exists() and not (d / "cam2").exists()
    assert json.loads((d / "pair.json").read_text())["expected_sector"] == "T20"
