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


