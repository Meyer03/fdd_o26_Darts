import numpy as np

from dartscore.cameras import CameraProbe, format_table, probe


def _opener(index):
    sizes = {0: (1920, 1080), 2: (1280, 720)}
    if index not in sizes:
        return False, None
    w, h = sizes[index]
    return True, np.zeros((h, w, 3), np.uint8)


def test_probe_reports_each_index():
    found = probe(3, _opener)
    assert [p.ok for p, _ in found] == [True, False, True, False]
    assert (found[0][0].width, found[0][0].height) == (1920, 1080)
    assert (found[2][0].width, found[2][0].height) == (1280, 720)
    assert found[1][1] is None and found[2][1] is not None


def test_format_table_marks_missing():
    text = format_table([CameraProbe(0, True, 1920, 1080), CameraProbe(1, False, None, None)])
    lines = text.splitlines()
    assert any("0" in l and "1920x1080" in l for l in lines)
    assert any(l.strip().startswith("1") and "no responde" in l for l in lines)
