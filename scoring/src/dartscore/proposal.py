"""Propuesta de un dardo detectado: el puntaje sale de image_to_board → score_point (S3).

La confianza y la alternativa del borde se calculan puntuando puntos alrededor de la punta,
a la distancia de la incertidumbre esperada en la imagen.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np

from dartscore.board import Hit, score_point
from dartscore.calibration import image_to_board

CONFIDENCE_DECIMALS = 2


@dataclass(frozen=True)
class Proposal:
    hit: Hit
    board_xy_mm: tuple[float, float]
    confidence: float
    alternative: Hit | None
    tip_px: tuple[float, float]
    method: str


def propose(tip_px: tuple[float, float], H: np.ndarray, uncertainty_px: float, quality: float = 1.0,
            method: str = "heuristic_v0", samples: int = 16) -> Proposal:
    u, v = tip_px
    xy = image_to_board(H, u, v)
    hit = score_point(*xy)
    around = []
    for k in range(samples):
        a = 2 * math.pi * k / samples
        around.append(score_point(*image_to_board(H, u + uncertainty_px * math.cos(a),
                                                  v + uncertainty_px * math.sin(a))))
    agree = (1 + sum(h == hit for h in around)) / (1 + samples)
    others = Counter(h for h in around if h != hit)
    alternative = others.most_common(1)[0][0] if others else None
    return Proposal(hit, xy, round(agree * quality, CONFIDENCE_DECIMALS), alternative, (u, v), method)
