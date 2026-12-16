import math

import numpy as np
import pytest

from dartscore.tip import locate_tip
from synth import draw_dart


@pytest.mark.parametrize("angle", [0, 45, 120, 250])
def test_tip_found_at_narrow_end(angle):
    comp = draw_dart(np.zeros((300, 300), np.uint8), (150, 160), angle) > 0
    t = locate_tip(comp)
    assert math.dist((t.u, t.v), (150, 160)) <= 3
    assert t.elongation > 3 and t.area_px == int(comp.sum())


def test_tip_none_on_empty():
    assert locate_tip(np.zeros((50, 50), bool)) is None




def test_tip_axis_points_to_tip():
    tip = (150.0, 160.0)
    comp = draw_dart(np.zeros((300, 300), np.uint8), tip, 30) > 0
    t = locate_tip(comp)
    to_tip = np.array(tip) - np.array(t.center)
    assert abs(math.hypot(*t.axis) - 1) < 1e-9
    assert float(np.dot(t.axis, to_tip)) > 0.95 * float(np.linalg.norm(to_tip))
