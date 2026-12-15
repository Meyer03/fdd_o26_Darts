from dataclasses import replace

import pytest

from dartscore.board import parse_hit
from dartscore.game501 import new_game
from dartscore.pipeline import record_dart, undo, undone_record


def rec(state, label, seq=1, **kw):
    args = dict(session_id="sid", throw_seq=seq, origin="manual", confidence=None, board_xy_mm=None, t_mono_ns=0)
    args.update(kw)
    return record_dart(state, parse_hit(label), **args)


def test_record_manual_dart():
    s, r = rec(new_game(["jugador_1"]), "T20", seq=7)
    assert r["throw_id"] == "sid-0007"
    assert r["player"] == "jugador_1" and r["turn"] == 1 and r["dart_number"] == 1
    assert r["sector"] == "T20" and r["segment"] == 20 and r["multiplier"] == 3 and r["points"] == 60
    assert r["remaining_after"] == 441 and s.remaining == (441,)
    assert r["origin"] == "manual" and r["confidence"] is None
    assert r["bust"] is False and r["checkout"] is False and r["turn_over"] is False


def test_typed_dart_gets_segment_center():
    _, r = rec(new_game(["jugador_1"]), "T20")
    assert r["position_source"] == "segment_center"
    assert (r["board_x_mm"], r["board_y_mm"]) == (0.0, 103.0)


def test_typed_miss_has_no_position():
    _, r = rec(new_game(["jugador_1"]), "0")
    assert r["position_source"] == "none"
    assert r["board_x_mm"] is None and r["board_y_mm"] is None


def test_record_auto_dart_keeps_coordinates():
    _, r = rec(new_game(["jugador_1"]), "S5", origin="auto", confidence=0.8, board_xy_mm=(-20.5, 60.25))
    assert r["origin"] == "auto" and r["confidence"] == 0.8
    assert (r["board_x_mm"], r["board_y_mm"]) == (-20.5, 60.25)
    assert r["position_source"] == "detected"


def test_manual_click_is_clicked():
    _, r = rec(new_game(["jugador_1"]), "S5", board_xy_mm=(-20.0, 60.0))
    assert r["position_source"] == "clicked"


def test_undone_record():
    _, r = rec(new_game(["jugador_1"]), "T20", seq=3)
    u = undone_record(r)
    assert u == {"throw_id": "sid-0003", "player": "jugador_1", "turn": 1, "dart_number": 1}


def test_record_rejects_bad_origin():
    with pytest.raises(ValueError):
        rec(new_game(["jugador_1"]), "T20", origin="robot")


def test_undo_after_bust_restores_previous():
    s0 = replace(new_game(["jugador_1", "jugador_2"]), remaining=(40, 501), turn_start=40)
    history = [s0]
    s1, _ = rec(s0, "S20")
    history.append(s1)
    s2, r = rec(s1, "T20")
    history.append(s2)
    assert r["bust"]
    assert undo(history) == s1
    assert history == [s0, s1]


def test_undo_across_turn_change():
    history = [new_game(["jugador_1", "jugador_2"])]
    for label in ["1", "2", "3"]:
        history.append(rec(history[-1], label)[0])
    assert history[-1].current == 1
    prev = undo(history)
    assert prev.current == 0 and len(prev.darts) == 2 and prev.remaining == (498, 501)


def test_undo_with_single_state_is_noop():
    s = new_game(["jugador_1"])
    history = [s]
    assert undo(history) == s and history == [s]


# --- replay (día 2) ------------------------------------------------------------------------
from dartscore.pipeline import DartInput, replay  # noqa: E402


def din(label, origin="auto", conf=0.9, t=1_000_000_000):
    return DartInput(parse_hit(label), origin, conf if origin == "auto" else None, None, t)


def test_replay_matches_sequential_record():
    g = new_game(["jugador_1"])
    states, recs = replay(g, [din("T20"), din("S5"), din("D1")], session_id="sid", first_seq=1)
    s, expected = g, []
    for i, label in enumerate(["T20", "S5", "D1"]):
        s, r = rec(s, label, seq=i + 1, origin="auto", confidence=0.9, t_mono_ns=1_000_000_000)
        expected.append(r)
    assert recs == expected and states[-1] == s and len(states) == 3


def test_replay_recomputes_bust():
    g = replace(new_game(["jugador_1", "jugador_2"]), remaining=(40, 501), turn_start=40)
    states, recs = replay(g, [din("T20"), din("S10"), din("S5")], session_id="sid", first_seq=4)
    # Revisión final (hallazgo 2): tras el bust los dardos 2 y 3 del mismo jugador no cuentan;
    # no pasan al siguiente jugador.
    assert recs[0]["bust"] is True and recs[0]["turn_over"] is True
    assert len(recs) == 1 and states[-1].remaining == (40, 501) and states[-1].current == 1
    assert recs[0]["throw_id"] == "sid-0004"


def test_replay_stops_at_turn_end_after_third_dart():
    g = new_game(["jugador_1", "jugador_2"])
    _, recs = replay(g, [din("S1"), din("S1"), din("S1"), din("0")], session_id="sid", first_seq=1)
    assert len(recs) == 3 and {r["player"] for r in recs} == {"jugador_1"}


def test_replay_keeps_detected_time_and_origin():
    _, recs = replay(new_game(["jugador_1"]), [din("T20", t=5_000_000_000)], session_id="sid", first_seq=1)
    assert recs[0]["origin"] == "auto" and recs[0]["confidence"] == 0.9
    assert recs[0]["detected_t_mono_ms"] == 5000


def test_replay_stops_after_checkout():
    g = replace(new_game(["jugador_1"]), remaining=(32,), turn_start=32)
    states, recs = replay(g, [din("D16"), din("S1")], session_id="sid", first_seq=1)
    assert len(recs) == 1 and recs[0]["checkout"] is True and len(states) == 1
