"""Reglas de 501 como funciones puras: 3 dardos por turno, bust y cierre con doble."""

from __future__ import annotations

from dataclasses import dataclass, replace

from dartscore.board import Hit

START_SCORE = 501
DARTS_PER_TURN = 3


class GameOverError(Exception):
    """Se intentó anotar un dardo en una partida que ya tiene ganador."""


@dataclass(frozen=True)
class GameState:
    players: tuple[str, ...]
    remaining: tuple[int, ...]
    current: int  # índice del jugador en turno
    turn: int  # ronda, empieza en 1 y sube cuando termina el último jugador
    darts: tuple[Hit, ...]  # dardos del turno en curso
    turn_start: int  # puntos del jugador actual al empezar su turno
    winner: str | None = None


@dataclass(frozen=True)
class DartOutcome:
    player: str
    turn: int
    dart_number: int
    points: int
    remaining_after: int
    bust: bool
    checkout: bool
    turn_over: bool


def new_game(players: list[str], start: int = START_SCORE) -> GameState:
    if not players:
        raise ValueError("La partida necesita al menos un jugador")
    return GameState(tuple(players), (start,) * len(players), 0, 1, (), start)


def _with_remaining(state: GameState, value: int) -> tuple[int, ...]:
    rem = list(state.remaining)
    rem[state.current] = value
    return tuple(rem)


def _next_turn(state: GameState, remaining: tuple[int, ...]) -> GameState:
    nxt = (state.current + 1) % len(state.players)
    turn = state.turn + 1 if nxt == 0 else state.turn
    return replace(state, remaining=remaining, current=nxt, turn=turn, darts=(), turn_start=remaining[nxt])


def apply_dart(state: GameState, hit: Hit) -> tuple[GameState, DartOutcome]:
    if state.winner is not None:
        raise GameOverError(f"La partida ya terminó: ganó {state.winner}")
    player = state.players[state.current]
    dart_number = len(state.darts) + 1
    after = state.remaining[state.current] - hit.points

    bust = after < 0 or after == 1 or (after == 0 and not hit.is_double)
    checkout = after == 0 and not bust

    if bust:
        remaining_after = state.turn_start
        new_state = _next_turn(state, _with_remaining(state, remaining_after))
        turn_over = True
    elif checkout:
        remaining_after = 0
        new_state = replace(state, remaining=_with_remaining(state, 0), darts=state.darts + (hit,), winner=player)
        turn_over = True
    else:
        remaining_after = after
        turn_over = dart_number == DARTS_PER_TURN
        rem = _with_remaining(state, after)
        new_state = _next_turn(state, rem) if turn_over else replace(state, remaining=rem, darts=state.darts + (hit,))

    outcome = DartOutcome(player, state.turn, dart_number, hit.points, remaining_after, bust, checkout, turn_over)
    return new_state, outcome
