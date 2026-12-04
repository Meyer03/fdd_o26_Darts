import math

import pytest

from dartscore.board import CALIBRATION_POINTS_MM, Hit, parse_hit, score_point, segment_center_mm


def polar(r_mm: float, angle_deg: float) -> tuple[float, float]:
    a = math.radians(angle_deg)
    return r_mm * math.cos(a), r_mm * math.sin(a)


def test_center_is_double_bull():
    assert score_point(0, 0) == Hit(25, 2)


def test_outer_bull():
    assert score_point(10, 0).points == 25


def test_top_treble_is_t20():
    assert score_point(0, 103).label == "T20"


def test_right_double_is_d6():
    assert score_point(166, 0).label == "D6"


def test_bottom_single_is_3():
    assert score_point(0, -50).label == "S3"


def test_left_single_is_11():
    assert score_point(-130, 0).label == "S11"


def test_outside_board_is_miss():
    assert score_point(0, 175).points == 0


def test_sector_boundary_side():
    assert score_point(*polar(80, 98.9)).segment == 20
    assert score_point(*polar(80, 99.1)).segment == 5


def test_calibration_points_on_double_outer():
    assert len(CALIBRATION_POINTS_MM) == 4
    assert all(abs(math.hypot(x, y) - 170) < 1e-9 for x, y in CALIBRATION_POINTS_MM)


def test_calibration_points_are_the_right_crossings():
    # 20/5, 13/6, 17/3, 8/11: cada punto queda justo en el borde entre esos dos sectores.
    expected = [(20, 5), (13, 6), (17, 3), (8, 11)]
    for (x, y), pair in zip(CALIBRATION_POINTS_MM, expected):
        angle = math.degrees(math.atan2(y, x))
        left = score_point(*polar(100, angle + 1)).segment
        right = score_point(*polar(100, angle - 1)).segment
        assert {left, right} == set(pair)


@pytest.mark.parametrize(
    "txt,exp",
    [("T20", 60), ("t20", 60), ("D16", 32), ("S5", 5), ("5", 5), ("25", 25),
     ("B", 25), ("50", 50), ("DB", 50), ("0", 0), ("M", 0), (" d20 ", 40)],
)
def test_parse_valid(txt, exp):
    assert parse_hit(txt).points == exp


def test_parse_50_is_double():
    assert parse_hit("50").is_double
    assert not parse_hit("25").is_double


@pytest.mark.parametrize("txt", ["T25", "D0", "21", "X", "", "T", "D50", "S0", "T0"])
def test_parse_invalid(txt):
    with pytest.raises(ValueError):
        parse_hit(txt)


@pytest.mark.parametrize("txt", ["T20", "D16", "S5", "5", "25", "50", "T3", "D11", "S6"])
def test_segment_center_scores_back_to_same_hit(txt):
    hit = parse_hit(txt)
    assert score_point(*segment_center_mm(hit)) == hit


def test_segment_center_of_miss_is_none():
    assert segment_center_mm(parse_hit("0")) is None


def test_labels_roundtrip():
    for txt in ["T20", "D16", "S5", "25", "50", "0"]:
        assert parse_hit(txt).label == txt
