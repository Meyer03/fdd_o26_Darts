"""Región de la diana, normalización de la luz y mapas de cambio. Funciones puras sobre imágenes.

Se compara el cambio relativo log(actual) − log(referencia) y se le resta su parte de baja
frecuencia: los cambios de luz suaves (luz difusa del proyector, autoexposición del iPhone,
sombra suave del jugador) se cancelan; un dardo, pequeño y nítido, sobrevive (decisión D3 del
plan del día 2). La luz de fondo se estima en dos pasadas, excluyendo en la segunda lo que ya
cambió: si no, un dardo claro sobre un sector oscuro levanta el desenfoque y deja un halo.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from dartscore.board import R_DOUBLE_OUTER_MM
from dartscore.calibration import board_to_image, viewing_geometry
from dartscore.detection_config import DetectionConfig

CIRCLE_SAMPLES = 120  # vértices del polígono que aproxima cada círculo proyectado
OPEN_KERNEL = np.ones((3, 3), np.uint8)  # apertura morfológica: quita píxeles sueltos de ruido


@dataclass(frozen=True)
class BoardGeometry:
    H: np.ndarray
    roi: tuple[int, int, int, int]  # x0, y0, x1, y1 en px del cuadro
    px_per_mm: float


def _circle_px(H: np.ndarray, r_mm: float) -> np.ndarray:
    return np.array([board_to_image(H, r_mm * math.cos(a), r_mm * math.sin(a))
                     for a in np.linspace(0, 2 * math.pi, CIRCLE_SAMPLES, endpoint=False)])


def board_geometry(H: np.ndarray, frame_size: tuple[int, int], cfg: DetectionConfig) -> BoardGeometry:
    w, h = frame_size
    pts = _circle_px(H, cfg.sentinel_outer_mm)
    x0, y0 = np.floor(pts.min(axis=0)).astype(int)
    x1, y1 = np.ceil(pts.max(axis=0)).astype(int)
    roi = (max(0, int(x0)), max(0, int(y0)), min(w, int(x1)), min(h, int(y1)))
    _, _, minor = viewing_geometry(H)
    return BoardGeometry(H, roi, minor / (2 * R_DOUBLE_OUTER_MM))


def _scaled_size(geom: BoardGeometry, scale: float) -> tuple[int, int]:
    x0, y0, x1, y1 = geom.roi
    return max(1, int(round((x1 - x0) * scale))), max(1, int(round((y1 - y0) * scale)))


def crop_bgr(frame_bgr: np.ndarray, geom: BoardGeometry) -> np.ndarray:
    x0, y0, x1, y1 = geom.roi
    return frame_bgr[y0:y1, x0:x1]


def crop_gray(frame_bgr: np.ndarray, geom: BoardGeometry, scale: float = 1.0) -> np.ndarray:
    gray = cv2.cvtColor(crop_bgr(frame_bgr, geom), cv2.COLOR_BGR2GRAY)
    if scale != 1.0:
        gray = cv2.resize(gray, _scaled_size(geom, scale), interpolation=cv2.INTER_AREA)
    return gray


def disk_mask(geom: BoardGeometry, r_mm: float, scale: float = 1.0) -> np.ndarray:
    w, h = _scaled_size(geom, scale)
    pts = (_circle_px(geom.H, r_mm) - np.array(geom.roi[:2])) * scale
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    return m.astype(bool)


def ring_mask(geom: BoardGeometry, r_in_mm: float, r_out_mm: float, scale: float = 1.0) -> np.ndarray:
    return disk_mask(geom, r_out_mm, scale) & ~disk_mask(geom, r_in_mm, scale)


EPS = 1e-6
EXCLUDE_DILATE = np.ones((5, 5), np.uint8)  # margen alrededor de lo cambiado al reestimar la luz


BLUR_PX_AT_LOW_RES = 4.0  # el desenfoque grande se calcula a la escala donde sigma mide esto


def _blur(img: np.ndarray, sigma_px: float) -> np.ndarray:
    """Desenfoque gaussiano grande, calculado a escala reducida (la luz de fondo es suave)."""
    k = sigma_px / BLUR_PX_AT_LOW_RES
    if k <= 1.5:
        return cv2.GaussianBlur(img, (0, 0), sigma_px)
    h, w = img.shape
    small = cv2.resize(img, (max(1, round(w / k)), max(1, round(h / k))), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), BLUR_PX_AT_LOW_RES)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def relative_change(ref_gray: np.ndarray, cur_gray: np.ndarray, threshold: float,
                     sigma_px: float) -> np.ndarray:
    """log(actual) − log(referencia) menos la luz de fondo: > 0 se aclaró, < 0 se oscureció."""
    d = np.log1p(cur_gray.astype(np.float32)) - np.log1p(ref_gray.astype(np.float32))
    first = np.abs(d - _blur(d, sigma_px)) > threshold
    w = 1.0 - cv2.dilate(first.astype(np.uint8), EXCLUDE_DILATE).astype(np.float32)
    background = _blur(d * w, sigma_px) / (_blur(w, sigma_px) + EPS)
    return d - background


def clean_mask(raw: np.ndarray) -> np.ndarray:
    return cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_OPEN, OPEN_KERNEL).astype(bool)


def change_mask(ref_gray: np.ndarray, cur_gray: np.ndarray, mask: np.ndarray, threshold: float,
                sigma_px: float) -> np.ndarray:
    r = relative_change(ref_gray, cur_gray, threshold, sigma_px)
    return clean_mask((np.abs(r) > threshold) & mask)


def brightened_mask(ref_gray: np.ndarray, cur_gray: np.ndarray, mask: np.ndarray, threshold: float,
                    sigma_px: float) -> np.ndarray:
    """Solo lo que se aclaró: luz proyectada que llega (H4), no un dardo oscuro que la tapa."""
    r = relative_change(ref_gray, cur_gray, threshold, sigma_px)
    return clean_mask((r > threshold) & mask)


def motion_fraction(prev_gray: np.ndarray, cur_gray: np.ndarray, mask: np.ndarray,
                    threshold: float, sigma_px: float) -> float:
    n = int(mask.sum())
    if n == 0:
        return 0.0
    return float(change_mask(prev_gray, cur_gray, mask, threshold, sigma_px).sum()) / n
