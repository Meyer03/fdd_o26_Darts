"""Calibración por 4 clics: homografía imagen (px) → diana (mm). Idea de DeepDarts §4.2.

Los 4 puntos se clican en el borde exterior del doble, en los cruces 20/5, 13/6, 17/3 y
8/11, en ese orden (board.CALIBRATION_POINTS_MM).
"""

from __future__ import annotations

import math
import tomllib
from datetime import datetime
from pathlib import Path

import numpy as np

from dartscore.board import CALIBRATION_POINTS_MM, R_DOUBLE_OUTER_MM

Point = tuple[float, float]


def compute_homography(image_pts: list[Point]) -> np.ndarray:
    if len(image_pts) != 4:
        raise ValueError(f"Se necesitan 4 puntos de calibración, llegaron {len(image_pts)}")
    # Transformación lineal directa con h33 = 1: 8 ecuaciones, 8 incógnitas, en float64.
    # (cv2.getPerspectiveTransform/findHomography redondean a float32: error ~1e-5 mm.)
    A, b = [], []
    for (u, v), (x, y) in zip(image_pts, CALIBRATION_POINTS_MM):
        A.append([u, v, 1, 0, 0, 0, -u * x, -v * x])
        b.append(x)
        A.append([0, 0, 0, u, v, 1, -u * y, -v * y])
        b.append(y)
    A = np.array(A, dtype=np.float64)
    if np.linalg.matrix_rank(A) < 8:
        raise ValueError("Los 4 puntos no forman un cuadrilátero válido (¿clics repetidos o alineados?)")
    h = np.linalg.solve(A, np.array(b, dtype=np.float64))
    return np.append(h, 1.0).reshape(3, 3)


def _apply(M: np.ndarray, a: float, b: float) -> Point:
    x, y, w = M @ np.array([a, b, 1.0])
    return float(x / w), float(y / w)


def image_to_board(H: np.ndarray, u: float, v: float) -> Point:
    return _apply(H, u, v)


def board_to_image(H: np.ndarray, x_mm: float, y_mm: float) -> Point:
    return _apply(np.linalg.inv(H), x_mm, y_mm)


def board_diameter_px(image_pts: list[Point]) -> float:
    """Diámetro del aro de dobles en píxeles: promedio de los dos pares de puntos opuestos."""
    (a, b, c, d) = image_pts
    return (math.dist(a, c) + math.dist(b, d)) / 2


VIEW_SAMPLES = 180  # direcciones para medir el óvalo


def viewing_geometry(H: np.ndarray) -> tuple[float, float, float]:
    """Qué tan de lado ve la cámara la diana: (ángulo_deg, diámetro_mayor_px, diámetro_menor_px).

    Proyecta el borde exterior del doble a la imagen y mide sus diámetros en muchas
    direcciones. De frente es un círculo (0°); inclinada, un óvalo con menor = mayor·cos(ángulo).
    El diámetro menor es la resolución útil: con él se distinguen los anillos delgados.
    """
    diameters = []
    for a in np.linspace(0, math.pi, VIEW_SAMPLES, endpoint=False):
        dx, dy = R_DOUBLE_OUTER_MM * math.cos(a), R_DOUBLE_OUTER_MM * math.sin(a)
        diameters.append(math.dist(board_to_image(H, dx, dy), board_to_image(H, -dx, -dy)))
    major, minor = max(diameters), min(diameters)
    angle = math.degrees(math.acos(min(1.0, minor / major)))
    return angle, major, minor


def view_azimuth_deg(H: np.ndarray) -> float:
    """Dirección (sobre la diana, en [0, 180)) desde donde mira la cámara (día 3).

    Es la dirección del diámetro proyectado más corto del aro de dobles: la diana se ve encogida
    en la dirección hacia la cámara. Grados con x a la derecha y y hacia arriba, antihorario desde +x.
    """
    best_a, best_d = 0.0, math.inf
    for a in np.linspace(0, math.pi, VIEW_SAMPLES, endpoint=False):
        dx, dy = R_DOUBLE_OUTER_MM * math.cos(a), R_DOUBLE_OUTER_MM * math.sin(a)
        d = math.dist(board_to_image(H, dx, dy), board_to_image(H, -dx, -dy))
        if d < best_d:
            best_a, best_d = float(a), d
    return math.degrees(best_a) % 180.0


def _area_scale(H: np.ndarray, x: float, y: float, e: float = 1.0) -> float:
    """Píxeles² que ocupa 1 mm² de la diana alrededor de (x, y)."""
    p = np.array(board_to_image(H, x, y))
    a = np.array(board_to_image(H, x + e, y)) - p
    b = np.array(board_to_image(H, x, y + e)) - p
    return abs(float(a[0] * b[1] - a[1] * b[0]))


def camera_direction_deg(H: np.ndarray) -> float:
    """De qué lado de la diana está la cámara, en [0, 360) (día 3).

    Por perspectiva, la parte de la diana más cercana a la cámara se ve más grande: la dirección en
    que crece la escala de área apunta hacia la cámara. Grados en mm de la diana: 0 = lado del 6,
    90 = lado del 20, antihorario. A diferencia de view_azimuth_deg, distingue izquierda de derecha.
    """
    r = R_DOUBLE_OUTER_MM / 2
    gx = _area_scale(H, r, 0) - _area_scale(H, -r, 0)
    gy = _area_scale(H, 0, r) - _area_scale(H, 0, -r)
    return math.degrees(math.atan2(gy, gx)) % 360.0


def camera_separation_deg(H1: np.ndarray, H2: np.ndarray) -> float:
    """Ángulo real en [0, 180] entre los lados desde donde miran dos cámaras (día 3).

    A las 9 y a las 3 da ~180; a las 10 y a las 2, ~120; del mismo lado, cerca de 0.
    """
    d = abs(camera_direction_deg(H1) - camera_direction_deg(H2)) % 360.0
    return min(d, 360.0 - d)


def dart_lines_angle_deg(H1: np.ndarray, H2: np.ndarray) -> float:
    """Ángulo en [0, 90] entre las líneas del eje del dardo que ve cada cámara sobre la diana (día 3).

    Cada cámara ve el dardo como una línea que sale de la punta en su propia dirección de vista;
    con cámaras enfrentadas las dos líneas son casi paralelas (cerca de 0) y su cruce es impreciso.
    """
    d = abs(view_azimuth_deg(H1) - view_azimuth_deg(H2)) % 180.0
    return min(d, 180.0 - d)


# --- Guardar / leer en settings.local.toml -------------------------------------------------

def _toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    raise TypeError(f"Tipo no soportado en TOML: {type(v).__name__}")


def _dump_toml(data: dict) -> str:
    """Escritor mínimo: secciones de un nivel con escalares y listas."""
    out = []
    for section, values in data.items():
        out.append(f"[{section}]")
        out.extend(f"{k} = {_toml_value(v)}" for k, v in values.items())
        out.append("")
    return "\n".join(out)


def save_calibration(path: Path, image_pts: list[Point], frame_w: int, frame_h: int,
                     section: str = "calibration") -> None:
    """Guarda la calibración de una cámara; `calibration_2` es la cámara 2. Las otras secciones se conservan."""
    path = Path(path)
    data = tomllib.loads(path.read_text()) if path.exists() else {}
    data[section] = {
        "points_px": [[float(u), float(v)] for u, v in image_pts],
        "frame_width_px": int(frame_w),
        "frame_height_px": int(frame_h),
        "saved_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    path.write_text("# Archivo local del salón (ignorado por Git). Lo escribe la app.\n" + _dump_toml(data))


def load_calibration(path: Path, section: str = "calibration") -> list[Point] | None:
    path = Path(path)
    if not path.exists():
        return None
    pts = tomllib.loads(path.read_text()).get(section, {}).get("points_px")
    if not pts or len(pts) != 4:
        return None
    return [(float(u), float(v)) for u, v in pts]
