"""Fusión de dos cámaras (día 3): pistas en mm de la diana y la regla de cada método.

Cada cámara da su punta y, si se vio el eje del dardo, una línea sobre la diana: la imagen del eje
llevada a mm con la homografía de esa cámara. Esa línea pasa por la punta real aunque la punta no se
vea, así que el cruce de las dos líneas puede recuperar una punta que las dos detecciones dejaron atrás.
Todo es geometría pura en mm: aquí no se decide ningún punto ni regla (S3); eso lo hace score_point.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from dartscore.calibration import image_to_board

BoardLine = tuple[tuple[float, float], tuple[float, float]]  # punto en mm, dirección unitaria en mm
MIN_LINE_ANGLE_DEG = 0.5  # por debajo, las líneas se toman como paralelas


def board_line(H: np.ndarray, center_px, dir_px, half_len_px: float = 20.0) -> BoardLine:
    """La línea del eje visto en la imagen (center ± half_len·dir) llevada a la diana."""
    cx, cy = center_px
    dx, dy = dir_px
    a = np.array(image_to_board(H, cx - half_len_px * dx, cy - half_len_px * dy))
    b = np.array(image_to_board(H, cx + half_len_px * dx, cy + half_len_px * dy))
    d = b - a
    d = d / np.linalg.norm(d)
    p = image_to_board(H, cx, cy)
    return (float(p[0]), float(p[1])), (float(d[0]), float(d[1]))


def intersect(a: BoardLine, b: BoardLine) -> tuple[tuple[float, float], float] | None:
    """Cruce de dos líneas y el ángulo entre ellas en [0, 90]; None si son casi paralelas."""
    (p, d), (q, e) = a, b
    cosang = min(1.0, abs(d[0] * e[0] + d[1] * e[1]))
    ang = math.degrees(math.acos(cosang))
    if ang < MIN_LINE_ANGLE_DEG:
        return None
    den = d[0] * e[1] - d[1] * e[0]
    t = ((q[0] - p[0]) * e[1] - (q[1] - p[1]) * e[0]) / den
    return (p[0] + t * d[0], p[1] + t * d[1]), ang


@dataclass(frozen=True)
class ViewTip:
    tip_mm: tuple[float, float]
    line: BoardLine | None
    quality: float


def view_tip(result, H: np.ndarray) -> ViewTip | None:
    """La pista de una cámara a partir de su ChangeResult; None si no vio un dardo."""
    if result is None or result.kind != "dart" or result.tip_px is None:
        return None
    x, y = image_to_board(H, *result.tip_px)
    line = None
    if result.axis_px is not None:
        center, axis = result.axis_px
        line = board_line(H, center, axis)
    return ViewTip((float(x), float(y)), line, float(result.quality))


@dataclass(frozen=True)
class Fused:
    board_xy_mm: tuple[float, float]
    source: str  # "cam1", "cam2", "mean" o "cross"
    spread_mm: float | None  # distancia entre las dos puntas
    cross_deg: float | None
    candidates: dict


def fuse(v1: ViewTip | None, v2: ViewTip | None, cfg) -> Fused | None:
    """La regla de cfg.method (cam1 | best | mean | mean_agree | cross | cross_checked) sobre las dos pistas.

    mean_agree promedia solo si las dos puntas están a ≤ cfg.mean_max_spread_mm; si no, se queda con la
    cámara 1 (una cámara 2 muy equivocada no arrastra el promedio).
    """
    if v1 is None and v2 is None:
        return None
    if v1 is None or v2 is None:
        v, name = (v1, "cam1") if v1 is not None else (v2, "cam2")
        return Fused(v.tip_mm, name, None, None, {name: v.tip_mm, "best": v.tip_mm})
    best_name, best = ("cam1", v1) if v1.quality >= v2.quality else ("cam2", v2)
    mean = ((v1.tip_mm[0] + v2.tip_mm[0]) / 2, (v1.tip_mm[1] + v2.tip_mm[1]) / 2)
    cand = {"cam1": v1.tip_mm, "cam2": v2.tip_mm, "best": best.tip_mm, "mean": mean}
    cross = intersect(v1.line, v2.line) if v1.line is not None and v2.line is not None else None
    cross_deg = None
    if cross is not None:
        cand["cross"], cross_deg = cross
    spread = math.dist(v1.tip_mm, v2.tip_mm)

    def out(xy, source):
        return Fused((float(xy[0]), float(xy[1])), source, spread, cross_deg, cand)

    m = cfg.method
    if m == "cam1":
        return out(v1.tip_mm, "cam1")
    if m == "mean":
        return out(mean, "mean")
    if m == "mean_agree":
        return out(mean, "mean") if spread <= cfg.mean_max_spread_mm else out(v1.tip_mm, "cam1")
    if m in ("cross", "cross_checked") and cross is not None and cross_deg >= cfg.min_cross_deg:
        xy = cand["cross"]
        near = all(math.dist(xy, v.tip_mm) <= cfg.max_cross_shift_mm for v in (v1, v2))
        if m == "cross" or near:
            return out(xy, "cross")
    return out(best.tip_mm, best_name)
