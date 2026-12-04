from dataclasses import replace

import pytest

from dartscore.board import parse_hit
from dartscore.game501 import GameOverError, apply_dart, new_game


def throw(state, *labels):
    outcome = None
    for label in labels:
        state, outcome = apply_dart(state, parse_hit(label))
    return state, outcome


def at(state, remaining):
    """Pone al jugador actual con `remaining` puntos al inicio de su turno."""
    rem = list(state.remaining)
    rem[state.current] = remaining
    return replace(state, remaining=tuple(rem), turn_start=remaining)


def test_new_game():
    s = new_game(["jugador_1", "jugador_2"])
    assert s.remaining == (501, 501) and s.current == 0 and s.turn == 1 and s.darts == ()


def test_new_game_needs_players():
    with pytest.raises(ValueError):
        new_game([])


def test_three_darts_then_next_player():
    s, out = throw(new_game(["jugador_1", "jugador_2"]), "T20", "T20", "T20")
    assert s.remaining == (321, 501) and s.current == 1 and s.turn == 1 and s.darts == ()
    assert out.turn_over and out.dart_number == 3 and out.remaining_after == 321


def test_dart_numbers_within_turn():
    s = new_game(["jugador_1"])
    s, o1 = apply_dart(s, parse_hit("5"))
    s, o2 = apply_dart(s, parse_hit("5"))
    assert (o1.dart_number, o2.dart_number) == (1, 2)
    assert not o2.turn_over and len(s.darts) == 2


def test_round_increments_after_last_player():
    s, _ = throw(new_game(["jugador_1", "jugador_2"]), *["1"] * 6)
    assert s.current == 0 and s.turn == 2


def test_single_player_turns():
    s, _ = throw(new_game(["jugador_1"]), "1", "1", "1")
    assert s.current == 0 and s.turn == 2


def test_bust_over_zero_reverts():
    s = at(new_game(["jugador_1", "jugador_2"]), 40)
    s, out = throw(s, "S20", "T20")
    assert out.bust and out.turn_over and out.remaining_after == 40
    assert s.remaining == (40, 501) and s.current == 1


def test_bust_on_one():
    s, out = throw(at(new_game(["jugador_1"]), 3), "S2")
    assert out.bust and s.remaining == (3,)


def test_bust_zero_without_double():
    s, out = throw(at(new_game(["jugador_1"]), 20), "S20")
    assert out.bust and s.remaining == (20,) and s.winner is None


def test_checkout_double():
    s, out = throw(at(new_game(["jugador_1", "jugador_2"]), 32), "D16")
    assert out.checkout and out.turn_over and s.winner == "jugador_1" and s.remaining[0] == 0


def test_checkout_bull_50():
    s, out = throw(at(new_game(["jugador_1"]), 50), "50")
    assert out.checkout and s.winner == "jugador_1"


def test_25_does_not_checkout():
    s, out = throw(at(new_game(["jugador_1"]), 25), "25")
    assert out.bust and s.winner is None


def test_checkout_on_third_dart_after_partial():
    s, out = throw(at(new_game(["jugador_1"]), 100), "T20", "S8", "D16")
    assert out.checkout and out.dart_number == 3


def test_dart_after_win_raises():
    s, _ = throw(at(new_game(["jugador_1"]), 2), "D1")
    with pytest.raises(GameOverError):
        apply_dart(s, parse_hit("5"))


def test_miss_counts_as_dart():
    s, out = throw(new_game(["jugador_1"]), "0", "M", "0")
    assert out.turn_over and s.remaining == (501,)
