"""Día 3, Tarea 6: evaluar pares de dos cámaras con cada método de fusión."""

import tomllib
from pathlib import Path

from dartscore.board import CALIBRATION_POINTS_MM, score_point
from dartscore.calibration import image_to_board
from dartscore.detection_config import FUSION_METHODS, load_fusion_config
from dartscore.evaluate import default_config
from dartscore.evaluate_pair import main, run_pair, summarize
from dartscore.fixtures import CaptureWriter, list_pairs
from dartscore.label_tips import set_expected_tip
import synth

FUS, _ = load_fusion_config(tomllib.loads((Path(__file__).resolve().parents[1] / "config.toml").read_text()), {})
PTS = [(synth.CENTER[0] + x, synth.CENTER[1] - y) for x, y in CALIBRATION_POINTS_MM]
TIP = (430.0, 280.0)


def make_pair(root, tip=TIP, label=True, cw=None):
    cw = cw or CaptureWriter(root, "sess")
    before = synth.to_bgr(synth.board_frame(0))
    a1 = synth.to_bgr(synth.draw_dart(synth.board_frame(1), tip, 60))
    a2 = synth.to_bgr(synth.draw_dart(synth.board_frame(2), tip, 120))
    expected = score_point(*image_to_board(synth.H, *tip)).label
    d = cw.add_pair((before, a1, PTS, (0, 0), tip), (before, a2, PTS, (0, 0), tip), record_index=0,
                    detected_sector=expected)
    cw.finalize(records=[{"sector": expected, "position_source": "detected"}], tips=[tip])
    if label:
        set_expected_tip(d / "cam1", tip)
        set_expected_tip(d / "cam2", (tip[0] + 1.0, tip[1]))
    return d, expected


def test_run_pair_on_synthetic_pair(tmp_path):
    d, expected = make_pair(tmp_path / "pairs")
    r = run_pair(d, default_config(), FUS)
    assert r.expected_sector == expected
    assert set(FUSION_METHODS) <= set(r.methods)
    assert r.methods["cam1"][0] == expected and r.methods["mean"][0] == expected
    assert r.truth_mm is not None and 0 < r.label_gap_mm < 2
    assert r.methods["cam1"][1] is not None


def test_run_pair_without_labels_has_no_error(tmp_path):
    d, _ = make_pair(tmp_path / "pairs", label=False)
    r = run_pair(d, default_config(), FUS)
    assert r.truth_mm is None and r.label_gap_mm is None
    assert all(err is None for _, err in r.methods.values())


def test_summarize_counts_per_method(tmp_path):
    root = tmp_path / "pairs"
    d, _ = make_pair(root)
    rs = [run_pair(d, default_config(), FUS)]
    s = summarize(rs)
    assert s["cam1"]["n"] == 1 and s["cam1"]["accuracy_pct"] == 100.0
    assert s["cam1"]["err_mm_median"] is not None and s["label_gap_mm_max"] < 2


def test_cli_prints_tables(tmp_path, capsys):
    make_pair(tmp_path / "pairs")
    assert main([str(tmp_path / "pairs"), "--json", str(tmp_path / "out.json")]) == 0
    out = capsys.readouterr().out
    assert "cross_checked" in out and (tmp_path / "out.json").exists()
    assert len(list_pairs(tmp_path / "pairs")) == 1
