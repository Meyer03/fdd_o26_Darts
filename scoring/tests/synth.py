"""Imágenes sintéticas para probar la detección sin cámara ni archivos.

Cuadro de 800×700 con la diana centrada en (400, 350) a 1 px/mm (eje y invertido).
"""

from __future__ import annotations

import math
import tomllib
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from dartscore.board import CALIBRATION_POINTS_MM
from dartscore.calibration import compute_homography
from dartscore.detection_config import load_detection_config

FRAME_SIZE = (800, 700)
CENTER = (400.0, 350.0)
H = compute_homography([(CENTER[0] + x, CENTER[1] - y) for x, y in CALIBRATION_POINTS_MM])
CONFIG = Path(__file__).resolve().parents[1] / "config.toml"


def cfg(**overrides):
    base = tomllib.loads(CONFIG.read_text())
    c, _ = load_detection_config(base, {"detection": overrides})
    return c


@lru_cache(maxsize=None)
def _sectors() -> np.ndarray:
    w, h = FRAME_SIZE
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ang = np.degrees(np.arctan2(CENTER[1] - yy, xx - CENTER[0]))
    return ((((90 - ang + 9) % 360) // 18).astype(int) % 2) == 0


def board_frame(seed: int = 0, dark: int = 40, light: int = 120, noise: float = 2.0) -> np.ndarray:
    """Cuadro en gris (uint8) con sectores claros y oscuros alternos y ruido gaussiano."""
    img = np.where(_sectors(), dark, light).astype(np.float32)
    rng = np.random.default_rng(seed)
    img += rng.normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def to_bgr(gray: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def draw_dart(img: np.ndarray, tip: tuple[float, float], angle_deg: float, length: int = 50,
              width: int = 5, flight: int = 30, value: int = 220) -> np.ndarray:
    """Dibuja un dardo: barra angosta desde la punta y una aleta triangular ancha al final.

    angle_deg: dirección de la punta hacia la aleta, en la imagen (0° = derecha, antihorario).
    """
    out = img.copy()
    a = math.radians(angle_deg)
    d = np.array([math.cos(a), -math.sin(a)])
    n = np.array([-d[1], d[0]])
    p0 = np.array(tip, dtype=float)
    p1 = p0 + d * length
    color = (value,) * 3 if out.ndim == 3 else value
    cv2.line(out, tuple(np.round(p0).astype(int)), tuple(np.round(p1).astype(int)), color, width, cv2.LINE_8)
    tri = np.array([p1 - n * 2, p1 + d * 25 + n * flight / 2, p1 + d * 25 - n * flight / 2])
    cv2.fillConvexPoly(out, np.round(tri).astype(np.int32), color)
    return out
