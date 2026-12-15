"""Punta del dardo en la región que cambió. Solo localiza un píxel: nunca decide puntos (S3).

Regla v0, "extremo angosto": el eje principal (PCA) del componente une la punta con la
aleta; la aleta es ancha, así que la punta es el extremo con menos ancho medio.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

END_BAND_FRAC = 0.2  # fracción del largo, en cada extremo, donde se mide el ancho
EXTREME_PX = 1.0  # píxeles a esta distancia del extremo se promedian para la punta


@dataclass(frozen=True)
class TipEstimate:
    u: float
    v: float
    elongation: float  # largo / ancho medio
    area_px: int
    axis: tuple[float, float] = (1.0, 0.0)  # eje unitario, de la aleta hacia la punta (día 3)
    center: tuple[float, float] = (0.0, 0.0)  # media de los píxeles del componente


def locate_tip(component: np.ndarray) -> TipEstimate | None:
    ys, xs = np.nonzero(component)
    area = len(xs)
    if area == 0:
        return None
    pts = np.column_stack([xs, ys]).astype(np.float64)
    mean = pts.mean(axis=0)
    if area < 2:
        return TipEstimate(float(mean[0]), float(mean[1]), 1.0, area, center=(float(mean[0]), float(mean[1])))
    _, vecs = np.linalg.eigh(np.cov((pts - mean).T))
    axis = vecs[:, -1]
    t = (pts - mean) @ axis
    tmin, tmax = t.min(), t.max()
    length = max(tmax - tmin, 1.0)
    band = END_BAND_FRAC * length
    width_low = np.count_nonzero(t <= tmin + band) / band
    width_high = np.count_nonzero(t >= tmax - band) / band
    if width_low <= width_high:
        sel = pts[t <= tmin + EXTREME_PX]
        toward_tip = -axis
    else:
        sel = pts[t >= tmax - EXTREME_PX]
        toward_tip = axis
    u, v = sel.mean(axis=0)
    return TipEstimate(float(u), float(v), float(length * length / area), area,
                       (float(toward_tip[0]), float(toward_tip[1])), (float(mean[0]), float(mean[1])))
