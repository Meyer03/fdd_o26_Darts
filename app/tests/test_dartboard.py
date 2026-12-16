"""Sector de un punto y cuenta de 501."""

import math

import pytest

from dartapp.dartboard import ORDER, points_of, sector_at, turn_501


def test_every_number_and_ring():
    for i, n in enumerate(ORDER):
        for r, ring in ((60, "S"), (103, "T"), (130, "S"), (166, "D")):
            a = math.radians(18 * i)
            assert sector_at(r * math.sin(a), r * math.cos(a)) == f"{ring}{n}"


def test_bull_and_outside():
    assert [sector_at(0, r) for r in (0, 6.3, 6.4, 15.8, 16, 170, 170.1)] == ["50", "50", "25", "25", "S20", "D20", "0"]


def test_real_darts_of_the_first_practice():
    assert [sector_at(*p) for p in ((28.87, 45.73), (77.39, 75.29), (11.82, 85.95), (-36.71, 66.29))] == ["S18", "S4", "S20", "S12"]


def test_points():
    assert [points_of(s) for s in ("T20", "D16", "S5", "25", "50", "0")] == [60, 32, 5, 25, 50, 0]


@pytest.mark.parametrize("start, sectors, expected", [
    (501, ["T20", "T20", "T20"], (321, None)),
    (501, [], (501, None)),
    (40, ["D20"], (0, "checkout")),
    (50, ["50"], (0, "checkout")),
    (40, ["S20", "S20"], (40, "bust")),   # llegó a 0 sin doble
    (40, ["S19", "S20"], (40, "bust")),   # dejó 1
    (40, ["T20"], (40, "bust")),
    (40, ["S20", "D10", "S5"], (0, "checkout")),  # lo que sigue ya no cuenta
])
def test_turn_501(start, sectors, expected):
    assert turn_501(start, sectors) == expected
