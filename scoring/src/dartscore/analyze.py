"""Qué cambió entre la referencia quieta y el cuadro quieto actual: dardo, nada, tapado o grande.

Función pura: la usan igual la app (a través de watcher) y los casos fijos (evaluate).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from dartscore.detection_config import DetectionConfig
from dartscore.tip import locate_tip
from dartscore.vision import (BoardGeometry, brightened_mask, change_mask, clean_mask, disk_mask, relative_change,
                              ring_mask)

MAX_DART_COMPONENTS = 3  # más componentes de tamaño de dardo a la vez = proyección o escena nueva


@dataclass(frozen=True)
class ChangeResult:
    kind: str  # "dart" | "none" | "occluded" | "too_big" | "projection" | "removed" (lo pone el vigilante)
    tip_px: tuple[float, float] | None  # px del cuadro completo
    area_mm2: float
    changed_frac: float
    elongation: float | None
    quality: float
    component: np.ndarray | None = field(default=None, compare=False, repr=False)  # máscara del dardo (recorte)
    # Eje del dardo (día 3): (centro en px del cuadro completo, dirección unitaria de la aleta a la punta).
    axis_px: tuple[tuple[float, float], tuple[float, float]] | None = None


def _changes(ref_gray, cur_gray, geom: BoardGeometry, cfg: DetectionConfig):
    sigma = cfg.illum_sigma_mm * geom.px_per_mm
    mask = disk_mask(geom, cfg.mask_radius_mm)
    cm = change_mask(ref_gray, cur_gray, mask, cfg.diff_threshold, sigma)
    return cm, float(cm.sum()) / max(1, int(mask.sum()))


def sentinel_fraction(ref_gray: np.ndarray, cur_gray: np.ndarray, geom: BoardGeometry,
                      cfg: DetectionConfig) -> float:
    """Fracción del anillo centinela (fuera de la diana) que se aclaró (H4).

    Luz nueva ahí es la proyección (p. ej. la marca de agua que entra por el borde), nunca un
    dardo. Solo cuenta lo que se aclaró: la aleta oscura de un dardo cerca del borde sobresale
    hasta el anillo por la perspectiva, y el canto de la diana cae en él con la cámara de lado.
    """
    ring = ring_mask(geom, cfg.sentinel_inner_mm, cfg.sentinel_outer_mm)
    n = int(ring.sum())
    if n == 0:
        return 0.0
    sigma = cfg.illum_sigma_mm * geom.px_per_mm
    return float(brightened_mask(ref_gray, cur_gray, ring, cfg.diff_threshold, sigma).sum()) / n


def analyze_change(ref_gray: np.ndarray, cur_gray: np.ndarray, geom: BoardGeometry,
                   cfg: DetectionConfig) -> ChangeResult:
    """Clasifica el cambio. Regla extra (Tarea 3): más de 3 componentes de tamaño de dardo
    a la vez se toman como `too_big` (texto o figuras proyectadas), nunca como dardo."""
    rel = relative_change(ref_gray, cur_gray, cfg.diff_threshold, cfg.illum_sigma_mm * geom.px_per_mm)
    disk = disk_mask(geom, cfg.mask_radius_mm)
    cm = clean_mask((np.abs(rel) > cfg.diff_threshold) & disk)
    frac = float(cm.sum()) / max(1, int(disk.sum()))
    if frac > cfg.occlusion_frac:
        return ChangeResult("occluded", None, 0.0, frac, None, 0.0)
    ring = ring_mask(geom, cfg.sentinel_inner_mm, cfg.sentinel_outer_mm)
    lit = clean_mask((rel > cfg.diff_threshold) & ring)
    if float(lit.sum()) / max(1, int(ring.sum())) > cfg.sentinel_max_frac:
        return ChangeResult("projection", None, 0.0, frac, None, 0.0)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cm.astype(np.uint8), connectivity=8)
    if n <= 1:
        return ChangeResult("none", None, 0.0, frac, None, 0.0)
    mm2_per_px = 1.0 / geom.px_per_mm ** 2
    areas = stats[1:, cv2.CC_STAT_AREA] * mm2_per_px
    biggest = int(np.argmax(areas)) + 1
    area = float(areas[biggest - 1])
    if int(np.count_nonzero(areas >= cfg.min_dart_area_mm2)) > MAX_DART_COMPONENTS:
        return ChangeResult("too_big", None, area, frac, None, 0.0)
    if area < cfg.min_dart_area_mm2:
        return ChangeResult("none", None, area, frac, None, 0.0)
    if area > cfg.max_dart_area_mm2:
        return ChangeResult("too_big", None, area, frac, None, 0.0)
    tip = locate_tip(labels == biggest)
    quality = float(np.clip((tip.elongation - 1) / (cfg.min_elongation - 1), 0.0, 1.0))
    x0, y0 = geom.roi[:2]
    axis = ((tip.center[0] + x0, tip.center[1] + y0), tip.axis)
    return ChangeResult("dart", (tip.u + x0, tip.v + y0), area, frac, tip.elongation, quality, labels == biggest,
                        axis)


def matches_before(before_gray: np.ndarray, cur_gray: np.ndarray, region: np.ndarray, geom: BoardGeometry,
                   cfg: DetectionConfig) -> bool:
    """¿La región de un dardo conocido volvió a verse como antes de que llegara? (= lo retiraron)."""
    n = int(region.sum())
    if n == 0:
        return False
    sigma = cfg.illum_sigma_mm * geom.px_per_mm
    cm = change_mask(before_gray, cur_gray, region, cfg.diff_threshold, sigma)
    return cm.sum() / n <= cfg.removed_max_changed_frac


def is_empty_board(empty_gray: np.ndarray, cur_gray: np.ndarray, geom: BoardGeometry,
                   cfg: DetectionConfig) -> tuple[bool, float]:
    _, frac = _changes(empty_gray, cur_gray, geom, cfg)
    return frac <= cfg.takeout_residual_frac, frac
