import math
import random

from dartscore.board import CALIBRATION_POINTS_MM, score_point
from dartscore.calibration import compute_homography
from dartscore.proposal import propose

H = compute_homography([(960 + x, 540 - y) for x, y in CALIBRATION_POINTS_MM])


def img(x, y):
    return (960 + x, 540 - y)


def polar(r, deg):
    return r * math.cos(math.radians(deg)), r * math.sin(math.radians(deg))


def test_center_of_t20():
    p = propose(img(0, 103), H, 3.0)
    assert p.hit.label == "T20" and p.alternative is None and p.confidence == 1.0
    assert p.method == "heuristic_v0" and p.tip_px == img(0, 103)


def test_sector_line_20_1_gives_alternative():
    p = propose(img(*polar(80, 81.0)), H, 3.0)  # 81° = borde entre 20 y 1
    assert {p.hit.label, p.alternative.label} == {"S20", "S1"}
    assert p.confidence < 1.0


def test_treble_inner_edge_gives_alternative():
    p = propose(img(0, 99.5), H, 3.0)
    assert p.alternative is not None and {p.hit.label, p.alternative.label} == {"S20", "T20"}


def test_quality_scales_confidence():
    assert propose(img(0, 103), H, 3.0, quality=0.5).confidence == 0.5


def test_hit_matches_score_point():
    rng = random.Random(1)
    for _ in range(50):
        p = propose(img(rng.uniform(-180, 180), rng.uniform(-180, 180)), H, 3.0)
        assert p.hit == score_point(*p.board_xy_mm)


def test_propose_board_matches_propose_at_center():
    from dartscore.proposal import propose_board
    import synth
    p = propose_board((0.0, 0.0), synth.H, 2.0)
    assert p.hit.label == "50" and p.method == "pair"
    t = propose_board((0.0, 103.0), synth.H, 2.0)
    assert t.hit.label == "T20" and t.confidence == 1.0
    edge = propose_board((0.0, 99.0), synth.H, 2.0)  # borde interior del triple
    assert edge.confidence < 1.0 and edge.alternative is not None
