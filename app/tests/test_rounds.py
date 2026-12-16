"""La ronda en vivo: qué dardo es de qué tiro, cuándo cambia la ronda y cuántos aciertos hay."""

import pytest

from dartapp.analyze import ThrowView
from dartapp.metrics import METRIC_NAMES
from dartapp.rounds import LiveRounds, is_hit
from dartapp.types import Impact
from test_throws import CFG

LIVE = CFG["live"]


def view(ok=True):
    metrics = {name: 1.0 for name in METRIC_NAMES}
    figure = {"arm": [[0, 0], [1, 0], [1, 1]], "wrist_path": [[1, 1]]}
    return ThrowView(ok, None if ok else "no veo tu codo", metrics if ok else None, (), 0, 0, figure if ok else None, None)


def dart(n, t, sector="T20", source="detected"):
    return Impact(f"d{n}", "jugador_1", t, 0.0, 103.0, source, sector, 60, 0.9)


def filler(n, t):
    """Lo que `scoring/` anota al sacar los dardos si a su turno le faltaban: un "fuera" que nadie lanzó."""
    return Impact(f"d{n}", "jugador_1", t, None, None, "none", "0", 0, None)


class Game:
    def __init__(self, mode="routine"):
        self.r = LiveRounds(mode, LIVE)

    def throw(self, t, ok=True):
        """Tiro soltado en `t`; la app lo anuncia 600 ms después."""
        self.r.add_throw(f"t{t}", view(ok), t, t + 600)
        return self.r.tick(t + 600)

    def dart(self, n, t, sector="T20", now=None):
        self.r.add_darts([dart(n, t, sector)], now or t)
        return self.r.tick(now or t)

    def add(self, now, *impacts):
        self.r.add_darts(impacts, now)
        return self.r.tick(now) + self.r.tick(now + LIVE["hold_ms"])

    def round_(self, t, sectors=("T20", "S20", "S1")):
        for i, s in enumerate(sectors):
            self.throw(t + i * 4000)
            self.dart(f"{t}-{i}", t + i * 4000 + 900, s)

    def snap(self, now=10**9):
        return self.r.snapshot(now)

    def slots(self, now=10**9):
        return [(s["throw_id"], s["dart"]["sector"] if s["dart"] else None) for s in self.snap(now)["slots"]]


def test_is_hit():
    assert is_hit("T20", "T20") and not is_hit("T20", "S20")
    assert is_hit("BULL", "25") and is_hit("BULL", "50") and not is_hit("BULL", "S1")
    assert is_hit("D16", "D16") and not is_hit(None, "T20")


def test_before_the_first_throw():
    s = Game().snap()
    assert (s["round_number"], s["rounds_total"], s["target"], s["slots"], s["complete"]) == (1, 9, "T20", [], False)


def test_throw_then_its_dart():
    g = Game()
    g.throw(10_000)
    assert g.slots() == [("t10000", None)]
    (p,) = g.dart(1, 10_900)
    assert (p.throw_id, p.impact.throw_id, p.how, p.dt_ms) == ("t10000", "d1", "time", 900)
    assert g.slots() == [("t10000", "T20")]


def test_dart_seen_before_the_throw_is_announced():
    g = Game()
    assert g.dart(1, 10_400) == []
    assert g.slots(10_400) == []
    (p,) = g.throw(10_000)
    assert p.how == "time" and g.slots() == [("t10000", "T20")]


def test_dart_goes_to_the_latest_possible_throw():
    g = Game()
    g.throw(10_000)
    g.throw(11_200)
    g.dart(2, 12_000, "S5")
    assert g.slots() == [("t10000", None), ("t11200", "S5")]


@pytest.mark.parametrize("dt, how", [(99, None), (100, "time"), (2500, "time"), (2501, None)])
def test_pairing_window_edges(dt, how):
    g = Game()
    g.throw(10_000)
    got = g.dart(1, 10_000 + dt, now=10_000 + max(dt, 600))
    assert [p.how for p in got] == ([how] if how else [])


def test_dart_without_a_seen_throw_still_counts():
    g = Game()
    g.throw(10_000)
    g.dart(1, 10_900)
    g.dart(2, 15_000, "S5")
    (p,) = g.r.tick(16_500)
    assert p.how == "late" and p.throw_id is None
    assert g.slots() == [("t10000", "T20"), (None, "S5")]
    assert g.snap()["slots"][1]["reason"] == "No vi tu brazo"


def test_dart_typed_later_fills_the_empty_place():
    g = Game()
    g.throw(10_000)
    g.throw(14_000)
    g.dart(2, 14_900, "S5")
    g.dart(1, 30_000, "S1")
    (p,) = g.r.tick(31_500)
    assert (p.throw_id, p.how) == ("t10000", "late")
    assert g.slots() == [("t10000", "S1"), ("t14000", "S5")]


def test_late_dart_does_not_steal_the_place_of_a_fresh_throw():
    g = Game()
    for t in (10_000, 14_000):
        g.throw(t)
        g.dart(t, t + 900)
    g.dart("x", 17_000, "S7")  # su tiro no se vio
    g.throw(18_000)  # ronda llena: el tercero está recién soltado
    assert g.slots(18_600)[2] == ("t18000", None)


def test_fourth_throw_opens_the_next_round():
    g = Game()
    g.round_(10_000)
    s = g.snap()
    assert (s["round_number"], s["complete"], s["hits"], s["next_target"]) == (1, True, 1, "T20")
    g.throw(60_000)
    s = g.snap()
    assert (s["round_number"], s["complete"], len(s["slots"])) == (2, False, 1)


def test_next_target_changes_group():
    g = Game()
    for i in range(3):
        g.round_(10_000 + i * 60_000)
    assert g.snap()["next_target"] == "BULL"


def test_correction_returns_to_its_place_even_in_a_past_round():
    g = Game()
    g.round_(10_000, ("S1", "S20", "S1"))
    g.throw(60_000)
    first = g.r.rounds[0].round_id
    g.r.undo(["d10000-2", "d10000-1", "d10000-0"], 61_000)
    g.r.add_darts([dart("a", 10_900, "T20"), dart("b", 14_900, "S20"), dart("c", 18_900, "S1")], 61_000)
    assert [p.how for p in g.r.tick(61_000)] == ["corrected"] * 3
    assert [s.dart.sector for s in g.r.rounds[0].slots] == ["T20", "S20", "S1"]
    assert g.r.hits_of(first) == 1 and g.slots(61_000) == [("t60000", None)]


def test_undo_of_a_ghost_dart_removes_it():
    g = Game()
    g.dart(1, 10_000)
    g.r.tick(12_000)
    assert len(g.slots()) == 1
    g.r.undo(["d1"], 13_000)
    assert g.slots() == []
    g.r.undo(["desconocido"], 13_000)


def test_undo_of_a_waiting_dart():
    g = Game()
    g.dart(1, 10_000)
    g.r.undo(["d1"], 10_100)
    assert g.r.tick(20_000) == [] and g.slots() == []


def test_drop_a_throw_by_name():
    g = Game()
    g.round_(10_000)
    g.throw(60_000)  # un gesto que no era tiro
    assert g.r.drop("t60000", 61_000)
    s = g.snap()
    assert (s["round_number"], s["complete"]) == (1, True)
    assert not g.r.drop("t60000", 61_000)  # segundo toque, u otra página: no borra el tiro anterior
    assert g.slots()[2] == ("t18000", "S1")
    assert g.r.drop("t18000", 61_000)
    assert g.slots()[2] == (None, "S1")  # el dardo sí cayó: se queda
    assert not Game().r.drop("nada", 0)


def test_fillers_never_open_a_place():
    g = Game()
    g.round_(10_000)
    got = g.add(40_000, filler("x", 40_000), filler("y", 40_000))
    assert [(p.how, p.round_id) for p in got] == [("ignored", None)] * 2
    g.throw(60_000)
    assert g.snap()["round_number"] == 2 and g.slots() == [("t60000", None)]
    g.r.tick(90_000)
    assert g.slots(90_000) == [("t60000", None)]  # ni llenan un lugar más tarde


def test_filler_before_the_first_throw_is_ignored():
    g = Game()
    g.add(5_000, filler("x", 5_000))
    assert g.slots() == []


def three_with_one_lost():
    g = Game()
    for t, sector in ((10_000, "T20"), (14_000, "S1"), (18_000, None)):
        g.throw(t)
        if sector:
            g.dart(t, t + 900, sector)
    return g


def test_filler_does_not_hide_an_unseen_dart():
    g = three_with_one_lost()
    (p,) = g.add(40_000, filler("x", 40_000))
    assert p.how == "late" and g.slots()[2] == ("t18000", "0")
    s = g.snap()
    assert len(s["unmarked"]) == 1 and (s["hits"], s["darts_known"]) == (1, 2)


def test_filler_does_not_change_the_marked_hits():
    g = three_with_one_lost()
    g.r.set_hits(g.snap()["round_id"], 2)
    g.add(40_000, filler("x", 40_000))
    s = g.snap()
    assert (s["hits"], s["darts_known"], s["unmarked"]) == (2, 3, [])


def test_filler_after_a_dropped_gesture_goes_to_the_round_with_the_gap():
    g = three_with_one_lost()
    g.throw(30_000)
    g.r.drop("t30000", 31_000)
    g.add(40_000, filler("x", 40_000))
    s = g.snap()
    assert s["round_number"] == 1 and g.slots()[2] == ("t18000", "0")


def test_unseen_arm_in_a_new_round_does_not_fill_the_old_gap():
    g = three_with_one_lost()
    g.throw(60_000)
    g.dart("a", 60_900, "T20")
    g.add(70_000, dart("b", 70_000, "S5"))
    assert g.slots() == [("t60000", "T20"), (None, "S5")]


def test_dropping_a_throw_forgets_the_marked_hits():
    g = Game()
    for t in (10_000, 14_000, 18_000):
        g.throw(t)
    g.r.set_hits(g.snap()["round_id"], 3)
    g.r.drop("t18000", 30_000)
    g.throw(40_000)
    assert g.snap()["hits"] is None and len(g.snap()["unmarked"]) == 1


def test_hits_by_hand_only_without_darts():
    g = Game()
    for t in (10_000, 14_000, 18_000):
        g.throw(t)
    s = g.snap()
    assert s["hits"] is None and [u["round_number"] for u in s["unmarked"]] == [1]
    first = s["round_id"]
    g.throw(60_000)
    assert [u["round_id"] for u in g.snap()["unmarked"]] == [first]  # también después
    g.r.set_hits(first, 2)
    assert g.r.hits_of(first) == 2 and g.snap()["unmarked"] == []
    for bad in (("otra", 1), (first, 4), (first, True)):
        with pytest.raises(ValueError):
            g.r.set_hits(*bad)
    h = Game()
    h.round_(10_000)
    with pytest.raises(ValueError):
        h.r.set_hits(h.snap()["round_id"], 3)


def test_a_missing_dart_asks_for_the_hits():
    g = Game()
    for t, sector in ((10_000, "T20"), (14_000, "S1"), (18_000, None)):
        g.throw(t)
        if sector:
            g.dart(t, t + 900, sector)
    assert g.snap(20_500)["unmarked"] == []  # el dardo todavía puede llegar
    s = g.snap()
    assert s["hits"] == 1 and len(s["unmarked"]) == 1  # 1 es lo que se vio
    g.r.set_hits(s["round_id"], 2)
    s = g.snap()
    assert s["hits"] == 2 and s["unmarked"] == []
    g.dart("tarde", 40_000, "T20")
    g.r.tick(41_500)
    g.r.undo(["d10000"], 42_000)
    g.r.add_darts([dart("bien", 10_900, "S5")], 42_000)
    g.r.tick(42_000)
    assert g.snap()["hits"] == 1  # con los tres dardos, mandan los sectores


def test_routine_ends_after_a_pause():
    g = Game()
    for i in range(9):
        g.round_(10_000 + i * 60_000, ("T20", "25", "D20"))
    end = 10_000 + 8 * 60_000 + 8_900
    assert not g.snap(end + 7_000)["finished"]
    s = g.snap(end + 8_001)
    assert s["finished"] and s["next_target"] is None
    assert [(h["label"], h["hits"], h["darts"]) for h in s["summary"]["hits"]] == [("T20", 3, 9), ("Bull", 3, 9), ("Dobles", 1, 9)]
    g.throw(end + 60_000)  # después de terminar no abre otra
    assert len(g.r.rounds) == 9


def test_unmarked_rounds_do_not_count_as_misses():
    g = Game()
    for i in range(9):
        for j in range(3):
            g.throw(10_000 + i * 60_000 + j * 4000)
    g.r.set_hits(g.r.rounds[0].round_id, 2)
    s = g.snap()
    assert s["finished"]
    assert [(h["hits"], h["darts"]) for h in s["summary"]["hits"]] == [(2, 3), (0, 0), (0, 0)]


def test_unseen_darts_do_not_count_as_misses():
    g = Game()
    for i in range(9):
        t = 10_000 + i * 60_000
        for j in range(3):
            g.throw(t + j * 4000)
        g.dart(i, t + 8900, ("T20", "25", "S1")[i // 3])
    s = g.snap()
    assert [(h["hits"], h["darts"]) for h in s["summary"]["hits"]] == [(3, 3), (3, 3), (0, 3)]


def test_free_mode_has_no_target_and_never_ends():
    g = Game("free")
    for i in range(12):
        g.round_(10_000 + i * 60_000)
    s = g.snap()
    assert (s["round_number"], s["rounds_total"], s["target"], s["next_target"], s["finished"]) == (12, None, None, None, False)
    assert s["unmarked"] == [] and s["hits"] is None
