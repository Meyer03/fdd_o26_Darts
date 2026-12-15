import json

import pytest

from dartscore.label_tips import set_expected_tip, view_to_image, zoom_window


def test_zoom_window_is_clamped_to_image():
    assert zoom_window((50, 500), (800, 600), 100) == (0, 400, 200, 600)
    assert zoom_window((400, 300), (800, 600), 100) == (300, 200, 500, 400)


def test_click_maps_to_pixel_center():
    # con zoom 4, el píxel (300, 200) ocupa la vista [0, 4): su centro (2, 2) es exactamente ese píxel
    assert view_to_image((2, 2), (300, 200), 4) == pytest.approx((300.0, 200.0))
    assert view_to_image((6, 10), (300, 200), 4) == pytest.approx((301.0, 202.0))


def test_set_expected_tip_keeps_other_fields(tmp_path):
    d = tmp_path / "c1"
    d.mkdir()
    meta = {"kind": "dart", "expected_sector": "S7", "expected_tip_px": None, "notes": "x", "detected_tip_px": [1, 2]}
    (d / "case.json").write_text(json.dumps(meta))
    set_expected_tip(d, (10.25, 20.5))
    out = json.loads((d / "case.json").read_text())
    assert out == {**meta, "expected_tip_px": [10.25, 20.5]}
