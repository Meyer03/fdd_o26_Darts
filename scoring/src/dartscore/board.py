"""Geometría de la diana y puntaje de un punto o de un texto tecleado.

Coordenadas de la diana en mm, origen en el centro del bull, x a la derecha, y hacia
arriba; ángulos en grados, 0° = derecha, sentido antihorario.
Medidas: reglamento BDO/WDF (radios a los bordes de los anillos).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

R_BULL_INNER_MM = 6.35  # bull 50 (diámetro 12.7 mm)
R_BULL_OUTER_MM = 15.9  # bull 25 (diámetro 31.8 mm)
R_TREBLE_INNER_MM = 99.0
R_TREBLE_OUTER_MM = 107.0
R_DOUBLE_INNER_MM = 162.0
R_DOUBLE_OUTER_MM = 170.0

# Sectores en sentido horario empezando por el de arriba.
SECTOR_ORDER = (20, 1, 18, 4, 13, 6, 10, 15, 2, 17, 3, 19, 7, 16, 8, 11, 14, 9, 12, 5)
SECTOR_WIDTH_DEG = 18.0
TOP_DEG = 90.0  # el 20 está centrado arriba

BULL_SEGMENT = 25
MISS = 0

# Cruces del borde exterior del doble usados para calibrar (DeepDarts §4.2), en este orden:
# 20/5, 13/6, 17/3, 8/11.
CALIBRATION_ANGLES_DEG = (99.0, 9.0, -81.0, 189.0)
CALIBRATION_LABELS = ("20/5", "13/6", "17/3", "8/11")
CALIBRATION_POINTS_MM = tuple(
    (R_DOUBLE_OUTER_MM * math.cos(math.radians(a)), R_DOUBLE_OUTER_MM * math.sin(math.radians(a)))
    for a in CALIBRATION_ANGLES_DEG
)


@dataclass(frozen=True)
class Hit:
    """Resultado de un dardo. segment: 0 (fallo), 1–20 o 25 (bull). multiplier: 0–3."""

    segment: int
    multiplier: int

    @property
    def points(self) -> int:
        return self.segment * self.multiplier

    @property
    def is_double(self) -> bool:
        return self.multiplier == 2

    @property
    def label(self) -> str:
        if self.segment == MISS:
            return "0"
        if self.segment == BULL_SEGMENT:
            return "50" if self.multiplier == 2 else "25"
        return f"{'SDT'[self.multiplier - 1]}{self.segment}"


MISS_HIT = Hit(MISS, 0)


def sector_at(angle_deg: float) -> int:
    """Número del sector en un ángulo dado."""
    index = int(((TOP_DEG - angle_deg + SECTOR_WIDTH_DEG / 2) % 360) // SECTOR_WIDTH_DEG)
    return SECTOR_ORDER[index]


def score_point(x_mm: float, y_mm: float) -> Hit:
    r = math.hypot(x_mm, y_mm)
    if r <= R_BULL_INNER_MM:
        return Hit(BULL_SEGMENT, 2)
    if r <= R_BULL_OUTER_MM:
        return Hit(BULL_SEGMENT, 1)
    if r > R_DOUBLE_OUTER_MM:
        return MISS_HIT
    segment = sector_at(math.degrees(math.atan2(y_mm, x_mm)))
    if R_TREBLE_INNER_MM <= r <= R_TREBLE_OUTER_MM:
        return Hit(segment, 3)
    if r >= R_DOUBLE_INNER_MM:
        return Hit(segment, 2)
    return Hit(segment, 1)


def segment_center_mm(hit: Hit) -> tuple[float, float] | None:
    """Punto representativo de un segmento (para dardos tecleados, sin posición exacta).

    Centro del área: radio medio del anillo y ángulo central del sector. Sencillo = el
    sencillo interior (entre el bull y el triple). Fallo → None.
    """
    if hit.segment == MISS:
        return None
    if hit.segment == BULL_SEGMENT:
        return (0.0, 0.0) if hit.multiplier == 2 else (0.0, (R_BULL_INNER_MM + R_BULL_OUTER_MM) / 2)
    r = {
        1: (R_BULL_OUTER_MM + R_TREBLE_INNER_MM) / 2,
        2: (R_DOUBLE_INNER_MM + R_DOUBLE_OUTER_MM) / 2,
        3: (R_TREBLE_INNER_MM + R_TREBLE_OUTER_MM) / 2,
    }[hit.multiplier]
    angle = math.radians(TOP_DEG - SECTOR_ORDER.index(hit.segment) * SECTOR_WIDTH_DEG)
    return r * math.cos(angle), r * math.sin(angle)


_PREFIX_MULTIPLIER ={"S": 1, "D": 2, "T": 3}
_SPECIAL = {"0": MISS_HIT, "M": MISS_HIT, "25": Hit(BULL_SEGMENT, 1), "B": Hit(BULL_SEGMENT, 1),
            "50": Hit(BULL_SEGMENT, 2), "DB": Hit(BULL_SEGMENT, 2)}
HELP_TEXT = "Usa T20, D16, S5 o 5, 25/B, 50/DB, 0/M"


def parse_hit(text: str) -> Hit:
    """Convierte lo tecleado por el jugador en un Hit. ValueError si no es válido."""
    t = text.strip().upper()
    if t in _SPECIAL:
        return _SPECIAL[t]
    multiplier = 1
    if t[:1] in _PREFIX_MULTIPLIER:
        multiplier = _PREFIX_MULTIPLIER[t[0]]
        t = t[1:]
    if t.isdigit() and 1 <= int(t) <= 20:
        return Hit(int(t), multiplier)
    raise ValueError(f"'{text.strip()}' no es un dardo válido. {HELP_TEXT}")
