"""Rondas marcadas por los dardos: gestos, correcciones, 501 y final."""

import pytest

from dartapp.dart_rounds import DartRounds
from dartapp.types import Refused
from test_rounds import LIVE, dart, filler, view

REVIEW = int(LIVE["review_s"] * 1000)


class Game:
    def __init__(self, mode="free"):
        self.r, self.n = DartRounds(mode, LIVE), 0

    def throw(self, t, ok=True):
        self.r.add_throw(f"t{t}", view(ok), t, t + 600)

    def dart(self, t, sector="S20", **k):
        self.n += 1
        self.r.add_darts([dart(self.n, t, sector, **k)], t)
        return f"d{self.n}"

    def round_(self, t, sectors=("S20", "S5", "S1")):
        """Tres tiros con su dardo y el retiro. Devuelve los dardos."""
        ids = []
        for i, s in enumerate(sectors):
            ids.append(self.dart(t + i * 4000 + 300, s))  # la diana suele verlo antes de que se anuncie el tiro
            self.throw(t + i * 4000)
        self.r.takeout(t + 15_000, t + 15_000)
        return ids

    def snap(self, now):
        return self.r.snapshot(now)

    def slots(self, now):
        return [(s["throw_id"], s["dart"]["sector"]) for s in self.snap(now)["slots"]]


def test_gestures_never_show():
    g = Game()
    for t in (1000, 5000, 9000, 13_000):
        g.throw(t)
    s = g.snap(14_000)
    assert (s["by_darts"], s["round_number"], s["slots"], s["complete"]) == (True, 1, [], False)


@pytest.mark.parametrize("seen_first", [True, False])
def test_dart_takes_its_throw_in_any_order(seen_first):
    g = Game()
    if seen_first:
        g.dart(10_300)
        g.throw(10_000)
    else:
        g.throw(10_000)
        g.dart(10_900)
    assert g.slots(11_000) == [("t10000", "S20")]
    (p,) = g.r.tick(11_000)
    assert (p.throw_id, p.how, p.dt_ms) == ("t10000", "time", 300 if seen_first else 900)
    assert g.r.tick(11_000) == []


def test_dart_without_a_seen_arm_shows_at_once_and_is_logged_later():
    g = Game()
    g.dart(10_000)
    assert g.slots(10_000) == [(None, "S20")] and g.r.tick(10_100) == []
    (p,) = g.r.tick(10_000 + LIVE["hold_ms"])
    assert (p.throw_id, p.how) == (None, "late")


def test_the_practice_of_december_15():
    """Las horas reales: 12 "tiros", 3 dardos y un S12 falso al sacarlos. Es una sola ronda."""
    g = Game()
    throws = [38_000, 45_000, 56_700, 92_300, 93_600, 96_100, 97_100, 99_000, 103_000, 113_000]
    darts = {38_244: "S18", 45_314: "S4", 56_988: "S20", 95_600: "S12"}
    for t in sorted([*throws, *darts]):
        g.dart(t, darts[t]) if t in darts else g.throw(t)
    g.r.takeout(107_800, 107_800)
    g.r.add_darts([filler("f1", 107_300), filler("f2", 107_300)], 107_800)
    assert [[s.dart.sector for s in r.slots] for r in g.r.rounds] == [["S18", "S4", "S20"]]
    assert [s.throw_id for s in g.r.rounds[0].slots] == ["t38000", "t45000", "t56700"]


def test_round_stays_until_a_while_after_the_takeout():
    g = Game()
    g.round_(10_000)
    s = g.snap(25_000 + REVIEW - 1)
    assert (s["round_number"], s["complete"], len(s["slots"])) == (1, True, 3)
    s = g.snap(25_000 + REVIEW)
    assert (s["round_number"], s["complete"], s["slots"]) == (2, False, [])


def test_nothing_enters_until_the_darts_are_out():
    g = Game()
    for t in (1000, 5000, 9000):
        g.dart(t)
    assert g.snap(9000)["extra"] == 0
    g.r.tick(13_000)
    g.dart(20_000)
    s = g.snap(20_000)
    assert (s["round_number"], len(s["slots"]), s["extra"]) == (1, 3, 1)
    assert [p.how for p in g.r.tick(20_000)] == ["ignored"]
    g.r.next_round(21_000)  # el retiro no se notó: lo dice la persona
    g.dart(25_000)
    s = g.snap(25_000)
    assert (s["round_number"], len(s["slots"]), s["extra"]) == (2, 1, 0)


def test_next_button_is_immediate():
    g = Game()
    assert not g.r.next_round(500)
    g.dart(1000)
    assert g.r.next_round(5000)
    assert g.snap(5000)["round_number"] == 2
    assert not g.r.next_round(5100)


def test_fillers_complete_the_round_and_never_open_one():
    g = Game()
    g.r.add_darts([filler("f0", 500)], 500)
    assert g.r.rounds == []
    g.dart(1000)
    g.r.takeout(8000, 8000)
    g.r.add_darts([filler("f1", 8000), filler("f2", 8000), filler("f3", 8000)], 8000)
    s = g.snap(8000)
    assert [x["dart"]["sector"] for x in s["slots"]] == ["S20", "0", "0"] and len(g.r.rounds) == 1
    assert [x["dart"]["unsure"] for x in s["slots"]] == [False, True, True]


def test_takeout_before_the_first_dart_does_not_close_the_round():
    g = Game()
    g.dart(5000)
    g.r.takeout(4000, 5100)
    assert g.r.rounds[0].closed_ms is None


def test_undo_and_rescore_in_scoring_keeps_the_place():
    g = Game()
    g.round_(10_000)
    g.r.undo(["d2", "d3"], 26_000)
    g.r.add_darts([dart("n2", 14_300, "T20"), dart("n3", 18_300, "S1")], 26_000)
    assert g.slots(26_000) == [("t10000", "S20"), ("t14000", "T20"), ("t18000", "S1")]


def test_correcting_in_scoring_keeps_what_was_fixed_here():
    g = Game()
    g.round_(10_000)
    g.r.tick(40_000)
    g.r.fix("d3", 0, 0, 26_000)
    g.r.undo(["d3", "d2"], 26_000)  # corregir el segundo vuelve a anotar el tercero
    g.r.add_darts([dart("n2", 14_300, "T20"), dart("n3", 18_300, "S1")], 26_000)
    assert [s for _, s in g.slots(26_000)] == ["S20", "T20", "50"]
    assert [p.how for p in g.r.tick(26_000)] == ["corrected", "corrected"]


def test_two_fillers_with_the_same_time_are_corrected_in_place():
    g = Game()
    g.dart(1000)
    g.r.takeout(8000, 8000)
    g.r.add_darts([filler("f1", 8000), filler("f2", 8000)], 8000)
    g.r.undo(["df2", "df1"], 9000)
    g.r.add_darts([dart("n1", 8000, "T20"), filler("n2", 8000)], 9000)
    assert [s for _, s in g.slots(9000)] == ["S20", "T20", "0"] and len(g.r.rounds) == 1


def test_fix_add_and_remove():
    g = Game()
    a = g.dart(1000)
    fixed = g.r.fix(a, 0, 103, 2000)
    assert (fixed.sector, fixed.points, fixed.position_source, fixed.throw_id) == ("T20", 60, "clicked", a)
    g.r.fix(a, None, None, 2000)
    assert g.slots(2000) == [(None, "0")]
    g.r.add(0.0, 0.0, 3000)
    b = g.dart(4000)
    assert [s for _, s in g.slots(4000)] == ["0", "50", "S20"]
    with pytest.raises(ValueError):
        g.r.add(0, 0, 5000)
    g.r.remove(b, 5000)
    s = g.snap(5000)
    assert len(s["slots"]) == 2 and not s["complete"] and s["can_add"]
    for bad in (("no", 0, 0), (a, "1", 0), (a, 0, None), (a, float("nan"), 0), (a, 0, 1e9), (a, True, 0)):
        with pytest.raises(ValueError):
            g.r.fix(*bad, 6000)


def test_removing_the_only_dart_does_not_skip_a_round():
    g = Game("routine")
    g.round_(0, ("T20", "S20", "S1"))
    g.round_(30_000, ("T20", "S20", "S1"))
    phantom = g.dart(60_000)
    g.r.remove(phantom, 61_000)
    s = g.snap(61_000)
    assert (s["round_number"], s["target"], s["slots"]) == (3, "T20", [])  # la siguiente ya sería de bull
    undone = g.dart(62_000)
    g.r.undo([undone], 63_000)  # lo mismo si se deshace en `scoring/`
    assert g.snap(63_000)["round_number"] == 3
    g.dart(64_000)
    assert [(r.number, len(r.slots)) for r in g.r.rounds] == [(1, 3), (2, 3), (3, 1)]


def test_a_removed_dart_does_not_come_back():
    g = Game()
    first, hand = g.dart(1000, "S1"), g.dart(5000, "S2")
    g.r.remove(hand, 6000)
    g.r.undo([hand, first], 7000)  # corregir el primero en `scoring/` vuelve a anotar los que siguen
    g.r.add_darts([dart("n1", 1000, "T20"), dart("n2", 5000, "S2")], 7000)
    assert g.slots(7000) == [(None, "T20")]
    g.r.undo(["dn1"], 8000)
    g.r.add_darts([dart("n3", 1000, "S1"), dart("n4", 5000, "T19")], 8000)  # ese sí lo corrigieron: sí era un dardo
    assert g.slots(8000) == [(None, "S1"), (None, "T19")]


def win_501(g):
    for n in range(2):
        g.round_(n * 30_000, ("T20", "T20", "T20"))
    g.dart(60_000, "T20")
    g.dart(64_000, "T19")
    return g.dart(68_000, "D12")


def test_a_wrong_checkout_can_be_corrected_after_the_end():
    g = Game("501")
    last = win_501(g)
    g.r.takeout(70_000, 70_000)
    late = 10**6
    assert g.snap(late)["finished"]
    g.r.reopen(late)
    s = g.snap(late + 60_000)  # se queda hasta que la persona decida
    assert not s["finished"] and s["outcome"] == "checkout" and s["slots"][-1]["dart"]["id"] == last
    g.r.fix(last, 0.0, -120.0, late + 60_000)
    s = g.snap(late + 60_100)
    assert not s["finished"] and s["remaining"] == 21
    g.dart(late + 70_000, "S1")
    assert g.snap(late + 70_100)["round_number"] == 4


def test_reopening_and_finishing_again():
    g = Game("501")
    win_501(g)
    g.r.reopen(10**6)
    g.r.finish(10**6 + 1)
    assert g.snap(10**6 + 2)["finished"]


def test_an_early_finish_can_be_taken_back():
    g = Game()
    g.round_(0)
    g.r.finish(10**6)
    g.r.reopen(10**6 + 1)
    s = g.snap(10**6 + 2)
    assert not s["finished"] and len(s["slots"]) == 3  # la última ronda, para corregirla
    assert g.r.next_round(10**6 + 3) and g.snap(10**6 + 4)["round_number"] == 2


def test_a_dart_is_added_to_the_round_it_was_chosen_for():
    g = Game()
    g.dart(1000)
    g.r.takeout(5000, 5000)
    old = g.snap(5500)["round_id"]
    late = 5000 + REVIEW + 1000  # se tardó en elegir dónde cayó
    g.r.add(0.0, 103.0, late, old)
    assert [len(r.slots) for r in g.r.rounds] == [2]
    g.r.add(0.0, 103.0, late, old)
    with pytest.raises(Refused, match="3 dardos"):
        g.r.add(0.0, 103.0, late, old)
    with pytest.raises(Refused):
        g.r.add(0.0, 103.0, late, "otra")


def test_routine_advances_and_summarizes():
    g = Game("routine")
    for n in range(9):
        g.round_(n * 30_000, ("T20", "S20", "S1"))
        g.dart(n * 30_000 + 16_000, "S3") if n == 8 else None  # después del último ya no entra ninguno
    s = g.snap(10**7)
    assert s["finished"] and len(g.r.rounds) == 9
    assert [h["hits"] for h in s["summary"]["hits"]] == [3, 0, 0]
    assert (s["summary"]["darts"], s["summary"]["rounds"], s["summary"]["top"]) == (27, 9, ["20", "1"])
    assert len(s["summary"]["heat"]) == 27
    assert not g.snap(8 * 30_000 + 15_500)["finished"]  # da tiempo de ver el último


def test_routine_shows_target_and_hits():
    g = Game("routine")
    g.round_(0, ("T20", "T20", "S1"))
    s = g.snap(15_000)
    assert (s["target"], s["next_target"], s["hits"], s["rounds_total"]) == ("T20", "T20", 2, 9)


def test_501_counts_busts_and_wins():
    g = Game("501")
    assert g.snap(0)["remaining"] == 501
    for n in range(2):
        g.round_(n * 30_000, ("T20", "T20", "T20"))
    assert g.snap(50_000)["remaining"] == 141
    g.dart(60_000, "T20")
    g.dart(64_000, "T20")
    last = g.dart(68_000, "S20")  # deja 1
    s = g.snap(68_000)
    assert (s["outcome"], s["remaining"], s["complete"]) == ("bust", 141, True)
    g.r.fix(last, 0, 0, 69_000)  # bull de 50: también se pasa
    assert g.snap(69_000)["outcome"] == "bust"
    g.r.fix(last, None, None, 70_000)
    assert (g.snap(70_000)["outcome"], g.snap(70_000)["remaining"]) == (None, 21)
    g.r.takeout(71_000, 71_000)
    g.dart(80_000, "S1")
    g.dart(84_000, "D10")
    s = g.snap(84_000)
    assert (s["outcome"], s["remaining"], s["finished"]) == ("checkout", 0, False)
    g.dart(88_000)  # la partida ya acabó
    s = g.snap(84_001 + LIVE["summary_delay_s"] * 1000)
    assert s["finished"] and s["summary"]["won"] and s["summary"]["darts"] == 11


def test_bust_closes_the_round_for_the_next_dart():
    g = Game("501")
    for n in range(2):
        g.round_(n * 30_000, ("T20", "T20", "T20"))
    g.round_(60_000, ("T20", "T20", "S1"))  # quedan 20
    g.dart(90_000, "T20")
    g.r.add_darts([dart("x", 94_000, "S2")], 94_000)  # ya no cuenta
    g.r.takeout(95_000, 95_000)
    g.r.add_darts([dart("y", 98_000, "S2"), dart("z", 99_000, "S2")], 99_000)
    assert [len(r.slots) for r in g.r.rounds] == [3, 3, 3, 1, 2]
    assert g.snap(98_000)["remaining"] == 16


def test_finish_stops_everything():
    g = Game()
    g.round_(0)
    g.r.finish(16_000)
    g.dart(17_000)
    s = g.snap(17_000)
    assert s["finished"] and s["summary"]["darts"] == 3 and not s["summary"]["won"]
    empty = Game("501")
    empty.r.finish(0)
    assert empty.snap(0)["summary"]["heat"] == [] and empty.snap(0)["summary"]["darts"] == 0


def test_unknown_mode():
    with pytest.raises(ValueError):
        DartRounds("cricket", LIVE)
