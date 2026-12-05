"""Referencia personal: qué lanzamientos del jugador sirven de comparación (spec §9.2, §14).

Función pura y determinista: sin E/S, sin reloj. Orden de selección: impactos (los más cercanos al
objetivo), marcas `G`, tiro típico (todo el historial) o nada. Del conjunto elegido salen la mediana
y la escala robusta de cada métrica, y la pose clave mediana para dibujar.
"""

import math

import numpy as np

from coach.impacts import distance_to_target, usable_for_reference
from coach.metrics import MAD_TO_SIGMA, METRIC_NAMES
from coach.types import PoseKey, Reference, ThrowRecord

LABEL_IMPACTS = "tus mejores tiros"
LABEL_MARKED = "tus tiros marcados como buenos"
LABEL_TYPICAL = "tu tiro típico"
# Holgura para que `floor(0.3 × n)` no pierda una unidad por el redondeo binario (0.3 × 10 = 2.9999…).
_FLOOR_EPS = 1e-9


def is_finite_number(x: object) -> bool:
    """Número real finito; bool no cuenta. Lo comparte `coach.feedback`."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def noise_floor_of(noise_floor: dict[str, float], metric: str) -> float:
    """Piso de ruido de la métrica; ausente, no finito o negativo cuenta como 0. Lo comparte `coach.feedback`."""
    floor = noise_floor.get(metric, 0.0)
    return float(floor) if is_finite_number(floor) and floor > 0 else 0.0


def _counts_for_selection(record: ThrowRecord, sources: list[str]) -> bool:
    impact = record.impact
    return impact is not None and (usable_for_reference(impact, sources) or impact.position_source == "none")


def _distance(record: ThrowRecord, target: str) -> float:
    d = distance_to_target(record.impact, target)
    return math.inf if d is None else d  # fuera de la diana (o sin posición): el más lejano


def _median_pose(records: list[ThrowRecord]) -> PoseKey | None:
    poses = [r.pose_key for r in records if r.pose_key is not None]
    if not poses:
        return None
    parts = []
    for name in ("aim", "backswing", "release"):
        stack = np.stack([np.asarray(getattr(p, name), dtype=np.float64) for p in poses])
        out = np.full(stack.shape[1:], np.nan)
        valid = np.isfinite(stack).any(axis=0)
        if valid.any():  # solo coordenadas con algún valor: np.nanmedian avisa ante una columna toda NaN
            out[valid] = np.nanmedian(stack[:, valid], axis=0)
        parts.append(out)
    return PoseKey(*parts)


def _build(kind: str, label: str, records: list[ThrowRecord], noise_floor: dict[str, float],
           impacts: tuple[tuple[float, float], ...] = ()) -> Reference:
    median: dict[str, float] = {}
    scale: dict[str, float] = {}
    for m in METRIC_NAMES:
        finite = [float(r.metrics[m]) for r in records if is_finite_number(r.metrics.get(m))]
        values = np.array(finite, dtype=np.float64)
        if values.size:
            center = float(np.median(values))
            mad = float(np.median(np.abs(values - center)))
        else:
            center, mad = math.nan, 0.0
        median[m] = center
        scale[m] = max(MAD_TO_SIGMA * mad, noise_floor_of(noise_floor, m))
    return Reference(kind, label, tuple(r.throw_id for r in records), median, scale, _median_pose(records), impacts)


def select_reference(
    history: list[ThrowRecord], target: str, noise_floor: dict[str, float], cfg: dict
) -> Reference:
    """Referencia del jugador; `history` son sus lanzamientos evaluados en orden cronológico."""
    rc = cfg["reference"]
    sources = cfg["impacts"]["usable_position_sources"]

    with_impact = [r for r in history if _counts_for_selection(r, sources)]
    n = len(with_impact)
    if n >= rc["min_impacts"]:
        k = min(n, max(rc["min_impacts"], math.floor(rc["top_fraction"] * n + _FLOOR_EPS)))
        chosen = sorted(with_impact, key=lambda r: _distance(r, target))[:k]  # sorted es estable: empates en orden
        points = tuple(
            (r.impact.board_x_mm, r.impact.board_y_mm)
            for r in chosen
            if r.impact.position_source != "none"
            and r.impact.board_x_mm is not None
            and r.impact.board_y_mm is not None
        )
        return _build("impacts", LABEL_IMPACTS, chosen, noise_floor, points)

    marked = [r for r in history if r.marked_good]
    if len(marked) >= rc["min_marked"]:
        return _build("marked", LABEL_MARKED, marked, noise_floor)

    if len(history) >= rc["min_history"]:
        return _build("typical", LABEL_TYPICAL, list(history), noise_floor)

    return Reference("none", "", (), {}, {}, None, ())
