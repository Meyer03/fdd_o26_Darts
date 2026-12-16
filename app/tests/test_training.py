"""Rutina de 27 tiros, tiro libre y resumen."""

import pytest

from dartapp.training import TARGETS, Training


def metrics(duration=300.0):
    return {"throw_duration_ms": duration, "elbow_min_angle_deg": 40.0}


def routine():
    t = Training()
    t.start("routine")
    return t


def test_nothing_started():
    s = Training().snapshot()
    assert (s["mode"], s["target"], s["pending_round_id"], s["finished"], s["summary"]) == (None, None, None, False, None)


def test_full_routine():
    t = routine()
    assert TARGETS == ("T20",) * 3 + ("BULL",) * 3 + ("D20", "D16", "D8")
    for n, hits in enumerate((1, 0, 2, 0, 1, 0, 3, 0, 1)):
        s = t.snapshot()
        assert (s["round_number"], s["rounds_total"], s["target"], s["finished"]) == (n + 1, 9, TARGETS[n], False)
        t.add_round(f"r{n}", [metrics(290.0), metrics(300.0), metrics(310.0)])
        t.set_hits(f"r{n}", hits)
    s = t.snapshot()
    assert s["finished"] and s["target"] is None and s["pending_round_id"] is None
    assert s["summary"]["hits"] == [
        {"label": "T20", "hits": 3, "darts": 9},
        {"label": "Bull", "hits": 1, "darts": 9},
        {"label": "Dobles", "hits": 4, "darts": 9},
    ]
    duration = s["summary"]["metrics"]["throw_duration_ms"]
    assert duration == {"median": 300.0, "spread": pytest.approx(14.826), "n": 27}


def test_target_advances_only_after_hits():
    t = routine()
    t.add_round("a", [metrics()] * 3)
    assert (t.snapshot()["round_number"], t.snapshot()["pending_round_id"]) == (1, "a")
    t.set_hits("a", 0)
    assert (t.snapshot()["round_number"], t.snapshot()["pending_round_id"]) == (2, None)


def test_new_clip_replaces_pending_round():
    t = routine()
    t.add_round("a", [metrics(999.0)] * 3)
    t.add_round("b", [metrics(300.0)] * 3)
    assert (t.snapshot()["round_number"], t.snapshot()["pending_round_id"]) == (1, "b")
    t.set_hits("b", 1)
    for n in range(8):
        t.add_round(f"r{n}", [])
        t.set_hits(f"r{n}", 0)
    assert t.snapshot()["summary"]["metrics"]["throw_duration_ms"] == {"median": 300.0, "spread": 0.0, "n": 3}


def test_round_without_throws_counts():
    t = routine()
    for n in range(9):
        t.add_round(f"r{n}", [None, None])
        t.set_hits(f"r{n}", 0)
    s = t.snapshot()
    assert s["finished"] and s["summary"]["metrics"] == {}


@pytest.mark.parametrize("hits", [-1, 4, 1.5, "2", None, True])
def test_hits_rejects_bad_values(hits):
    t = routine()
    t.add_round("a", [])
    with pytest.raises(ValueError):
        t.set_hits("a", hits)
    assert t.snapshot()["pending_round_id"] == "a"


def test_hits_rejects_old_round():
    t = routine()
    t.add_round("a", [])
    t.set_hits("a", 1)
    with pytest.raises(ValueError):
        t.set_hits("a", 2)


def test_free_mode():
    t = Training()
    t.start("free")
    for n in range(2):
        t.add_round(f"r{n}", [metrics()])
    s = t.snapshot()
    assert (s["mode"], s["round_number"], s["rounds_total"], s["target"], s["pending_round_id"]) == (
        "free", 2, None, None, None,
    )
    assert not s["finished"]
    with pytest.raises(ValueError):
        t.set_hits("r1", 1)


def test_add_round_needs_a_mode_and_an_open_routine():
    with pytest.raises(ValueError):
        Training().add_round("a", [])
    t = routine()
    for n in range(9):
        t.add_round(f"r{n}", [])
        t.set_hits(f"r{n}", 0)
    with pytest.raises(ValueError):
        t.add_round("extra", [])


def test_start_resets():
    t = routine()
    t.add_round("a", [metrics()])
    t.start("routine")
    s = t.snapshot()
    assert (s["round_number"], s["pending_round_id"]) == (1, None)
    with pytest.raises(ValueError):
        t.start("otra cosa")
