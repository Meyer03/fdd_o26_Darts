"""Tubería única de dardos: todo dardo (teclado hoy, detección mañana) entra por aquí.

record_dart aplica el dardo a la partida y arma el registro de dominio `dart_scored`
(sin los campos comunes, que agrega EventLog).
"""

from __future__ import annotations

from dartscore.board import Hit, segment_center_mm
from dartscore.game501 import GameState, apply_dart

ORIGINS = ("auto", "manual")
COORD_DECIMALS = 2  # centésimas de mm: más que suficiente para puntuar


def make_throw_id(session_id: str, throw_seq: int) -> str:
    # Provisional hasta acordar el formato con coach/ (ver plan del día 1).
    return f"{session_id}-{throw_seq:04d}"


def record_dart(
    state: GameState,
    hit: Hit,
    *,
    session_id: str,
    throw_seq: int,
    origin: str,
    confidence: float | None,
    board_xy_mm: tuple[float, float] | None,
    t_mono_ns: int,
) -> tuple[GameState, dict]:
    if origin not in ORIGINS:
        raise ValueError(f"origin debe ser uno de {ORIGINS}, llegó {origin!r}")
    new_state, out = apply_dart(state, hit)
    if board_xy_mm is not None:
        (x, y), position_source = board_xy_mm, ("detected" if origin == "auto" else "clicked")
    elif (center := segment_center_mm(hit)) is not None:
        (x, y), position_source = center, "segment_center"
    else:
        x, y, position_source = None, None, "none"
    if x is not None:
        x, y = round(float(x), COORD_DECIMALS) + 0.0, round(float(y), COORD_DECIMALS) + 0.0  # +0.0 quita "-0.0"
    record = {
        "throw_id": make_throw_id(session_id, throw_seq),
        "player": out.player,
        "turn": out.turn,
        "dart_number": out.dart_number,
        "board_x_mm": x,
        "board_y_mm": y,
        "position_source": position_source,
        "sector": hit.label,
        "segment": hit.segment,
        "multiplier": hit.multiplier,
        "points": out.points,
        "remaining_after": out.remaining_after,
        "bust": out.bust,
        "checkout": out.checkout,
        "turn_over": out.turn_over,
        "confidence": confidence,
        "origin": origin,
        "detected_t_mono_ms": t_mono_ns // 1_000_000,
    }
    return new_state, record


def undone_record(record: dict) -> dict:
    """Campos del evento `dart_undone` a partir del registro `dart_scored` que se deshace."""
    return {k: record[k] for k in ("throw_id", "player", "turn", "dart_number")}


def undo(history: list[GameState]) -> GameState:
    """Quita el último estado de la pila y devuelve el anterior. Con uno solo, no cambia."""
    if len(history) > 1:
        history.pop()
    return history[-1]
