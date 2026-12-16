# Copiado de coach/src/coach/kinematics.py (2026-12-15). Los cambios de fórmula se hacen primero allá.
"""Cinemática pura: píxeles, ángulos, velocidades y suavizado One Euro.

Todo se mide en píxeles tras `to_pixels` (corrige la relación de aspecto, spec §7).
Sin I/O, sin reloj, sin estado global: el tiempo llega siempre en `t_ms`.
"""

from collections.abc import Sequence

import numpy as np

from dartapp.types import FrameSample

# Cutoff fijo (Hz) del filtro de la derivada, valor sugerido por el artículo.
D_CUTOFF_HZ = 1.0

# Hombro, codo y muñeca de cada brazo (índices de MediaPipe Pose), en ese orden.
ARM_LANDMARKS = {"right": (12, 14, 16), "left": (11, 13, 15)}

# Cadera del mismo lado que el brazo de tiro, y pares de hombros y caderas (izquierda, derecha)
# para los puntos medios del tronco.
HIP_LANDMARKS = {"right": 24, "left": 23}
SHOULDER_LANDMARKS = (11, 12)
HIPS = (23, 24)

# Columna de visibility en los landmarks (x, y, z, visibility, presence).
VISIBILITY = 3


def to_pixels(lm: np.ndarray, w: int, h: int) -> np.ndarray:
    """(..., 33, C>=2) normalizado -> (..., 33, 2) float64 en píxeles. No muta la entrada."""
    lm = np.asarray(lm, dtype=np.float64)
    return lm[..., :2] * np.array([w, h], dtype=np.float64)


def angle_deg(a, b, c) -> float:
    """Ángulo interior en `b` (grados, [0, 180]) de puntos 2-D. NaN si es degenerado."""
    a, b, c = (np.asarray(p, dtype=np.float64)[:2] for p in (a, b, c))
    u, v = a - b, c - b
    nu, nv = np.hypot(*u), np.hypot(*v)
    if not (np.isfinite(nu) and np.isfinite(nv)) or nu == 0.0 or nv == 0.0:
        return float("nan")
    cos = np.clip(float(np.dot(u, v)) / (nu * nv), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)))


def speeds(points: np.ndarray, t_ms: np.ndarray) -> np.ndarray:
    """Rapidez en px/s por diferencia hacia atrás; `[0]` = 0. NaN si dt <= 0 o punto NaN."""
    p = np.asarray(points, dtype=np.float64)
    t = np.asarray(t_ms, dtype=np.float64)
    out = np.zeros(len(p))
    if len(p) < 2:
        return out
    dt = np.diff(t) / 1000.0
    dist = np.hypot(*np.diff(p, axis=0).T)
    ok = dt > 0
    out[1:] = np.where(ok, dist / np.where(ok, dt, 1.0), np.nan)
    return out


def _alpha(cutoff: np.ndarray, dt_s: np.ndarray) -> np.ndarray:
    """Coeficiente de suavizado del paso bajo: 1 / (1 + tau/dt), con tau = 1/(2*pi*cutoff)."""
    tau = 1.0 / (2.0 * np.pi * cutoff)
    return 1.0 / (1.0 + tau / dt_s)


class OneEuro:
    """Filtro One Euro (Casiez, Roussel y Vogel, CHI 2012), reimplementado del artículo.

    Paso bajo adaptable: el cutoff sube con la rapidez, `min_cutoff + beta * |dx|`.
    Opera elemento a elemento sobre arreglos de cualquier forma, con estado por elemento.
    `beta` se expresa en unidades de la señal (aquí px/s), no normalizadas.
    """

    def __init__(self, min_cutoff: float, beta: float):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.reset()

    def reset(self) -> None:
        """Vuelve al estado recién construido: olvida valores, tiempos y la forma de `x`.

        Es la única manera legítima de cambiar la forma de `x` entre llamadas.
        """
        self._x = None  # último valor filtrado
        self._dx = None  # última derivada filtrada
        self._t = None  # t_ms de la última muestra válida, por elemento
        self._seen = None  # elementos ya inicializados

    def filter(self, x: np.ndarray, t_ms: float) -> np.ndarray:
        """Filtra una muestra; `x` en las unidades de la señal (píxeles), `t_ms` en milisegundos.

        Devuelve un arreglo nuevo float64 de la forma de `x`. La primera muestra de cada
        elemento se devuelve sin cambio. Un elemento NaN da NaN y no altera su estado (retoma
        desde su última muestra válida). Con dt <= 0 el elemento devuelve su valor filtrado
        previo sin actualizar el estado. Lanza `ValueError` si la forma de `x` cambia
        respecto a la vista desde la construcción o el último `reset()`.
        """
        x = np.asarray(x, dtype=np.float64)
        if self._x is None:
            self._x = np.zeros(x.shape)
            self._dx = np.zeros(x.shape)
            self._t = np.zeros(x.shape)
            self._seen = np.zeros(x.shape, dtype=bool)
        elif self._x.shape != x.shape:
            raise ValueError(
                f"OneEuro: la forma de x cambió de {self._x.shape} a {x.shape}; usa reset() para cambiarla"
            )
        valid = ~np.isnan(x)
        dt = (float(t_ms) - self._t) / 1000.0
        first = valid & ~self._seen
        step = valid & self._seen & (dt > 0)
        safe_dt = np.where(step, dt, 1.0)
        xs = np.where(valid, x, 0.0)
        with np.errstate(all="ignore"):
            dx = (xs - self._x) / safe_dt
            a_d = _alpha(np.full(x.shape, D_CUTOFF_HZ), safe_dt)
            dx_hat = a_d * dx + (1.0 - a_d) * self._dx
            cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
            a = _alpha(cutoff, safe_dt)
            x_hat = a * xs + (1.0 - a) * self._x
        out = np.where(
            step,
            x_hat,  # paso normal: muestra válida con dt > 0
            np.where(
                first,
                x,  # primera muestra válida del elemento: sin cambio
                np.where(self._seen, self._x, np.nan),  # dt <= 0 con estado: valor previo; sin estado: NaN
            ),
        )
        out = np.where(valid, out, np.nan)  # elemento NaN: NaN, estado intacto
        # Estado: solo avanzan los elementos válidos con dt > 0 (o primera muestra).
        upd = step | first
        self._x = np.where(upd, out, self._x)
        self._dx = np.where(step, dx_hat, self._dx)
        self._t = np.where(upd, float(t_ms), self._t)
        self._seen = self._seen | first
        return out.copy()


def smooth_window(frames: Sequence[FrameSample], cfg: dict) -> np.ndarray:
    """(T, 33, 2) en píxeles suavizados; filtro nuevo en cada llamada (coach/AGENTS.md C2)."""
    f = OneEuro(cfg["smoothing"]["min_cutoff"], cfg["smoothing"]["beta"])
    out = np.empty((len(frames), 33, 2))
    for i, fr in enumerate(frames):
        out[i] = f.filter(to_pixels(fr.landmarks, fr.width, fr.height), fr.t_capture_ms)
    return out
