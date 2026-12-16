"""Generador de secuencias sintéticas de pose vistas de lado, para las pruebas (copiado de coach/tests/synthetic.py).

Devuelve listas de `FrameSample` (1280×720, 30 fps por defecto) con landmarks normalizados como
los de MediaPipe: `x = px / ancho`, `y = px / alto`, `z = 0`, visibility y presence fijas. Todo es
determinista: el ruido opcional (`jitter_px`) sale de un generador con semilla.

Geometría (en píxeles, `y` crece hacia abajo): el hombro del brazo de tiro está en `shoulder`;
el brazo superior mide `upper_arm_px` y forma `upper_arm_deg` con la horizontal (positivo = hacia
arriba, hacia la diana); el antebrazo mide `forearm_px` y el ángulo interior del codo es `elbow_deg`
(0 = doblado del todo, 180 = extendido). Para el brazo derecho la diana queda a la derecha de la
imagen (+x); para el izquierdo, a la izquierda (espejo). El resto del cuerpo acompaña al hombro.

Funciones:
- `synthetic_throw(...)`: un lanzamiento completo (apuntado quieto con la muñeca sobre el codo,
  retroceso que dobla el codo, aceleración rápida con un pico claro de rapidez de muñeca y
  acompañamiento que extiende el codo) y la verdad de referencia en un `SyntheticThrow`.
- `aim_then_lower(...)`: apuntar y bajar el brazo sin lanzar (el codo se abre sin doblarse antes).
- `idle_sequence(...)`: brazo colgando casi quieto (muñeca bajo el codo).
- `walking_sequence(...)`: caminar con el brazo balanceándose rápido bajo el codo, con mínimos
  del ángulo del codo y rapidez de muñeca por encima del umbral de lanzamiento.
- `arm_frames(...)`: el generador de bajo nivel con perfiles arbitrarios (funciones del tiempo).
- `frame_times(...)` y `cosine_profile(...)`: utilidades para construir perfiles propios.
"""

from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np

from dartapp.kinematics import ARM_LANDMARKS
from dartapp.types import FrameSample

WIDTH, HEIGHT = 1280, 720
FPS = 30.0
UPPER_ARM_PX = 230.0
FOREARM_PX = 200.0
SHOULDER_XY = (560.0, 360.0)  # lanzamiento: brazo arriba
HANGING_SHOULDER_XY = (560.0, 250.0)  # brazo colgando: la muñeca queda dentro del cuadro
VISIBILITY = 0.95
PRESENCE = 0.99
# Índices de MediaPipe Pose usados para el resto del cuerpo.
NOSE = 0
HIPS = (23, 24)
OTHER_ARM = {"right": (11, 13, 15), "left": (12, 14, 16)}

Profile = Callable[[float], float]
Point = Callable[[float], tuple[float, float]]


class SyntheticThrow(NamedTuple):
    """Lanzamiento sintético y su verdad de referencia (tiempos en la base de `t_capture_ms`)."""

    frames: list[FrameSample]
    peak_t_ms: float  # instante real (continuo, sin ruido) del máximo de rapidez de la muñeca
    peak_index: int  # índice en `frames` del frame más cercano a `peak_t_ms`
    aim_end_t_ms: float  # fin del apuntado quieto (empieza el retroceso)
    backswing_end_t_ms: float  # llega al mínimo del ángulo del codo (sin espera, empieza la aceleración)
    follow_end_t_ms: float  # extensión máxima del codo (fin del acompañamiento)


def frame_times(n: int, t0_ms: int = 0, fps: float = FPS) -> list[int]:
    """`n` tiempos de captura enteros (ms) a `fps`, desde `t0_ms`."""
    return [t0_ms + round(i * 1000.0 / fps) for i in range(n)]


def cosine_profile(start: float, segments: Sequence[tuple[float, float]], t0_ms: float) -> Profile:
    """Perfil por tramos: cada tramo `(duración_s, objetivo)` va del valor anterior al objetivo.

    La transición es un paso coseno `(1 − cos(πu)) / 2`: velocidad nula en los extremos y máxima a
    mitad del tramo. Un tramo con objetivo igual al valor anterior es una espera. Antes de `t0_ms`
    vale `start`; después del último tramo, el último objetivo.
    """
    knots = []
    t, v = float(t0_ms), float(start)
    for dur_s, target in segments:
        knots.append((t, t + dur_s * 1000.0, v, float(target)))
        t, v = t + dur_s * 1000.0, float(target)

    def f(t_ms: float) -> float:
        if t_ms < t0_ms:
            return float(start)
        for a, b, v0, v1 in knots:
            if t_ms < b:
                u = (t_ms - a) / (b - a) if b > a else 1.0
                return v0 + (v1 - v0) * (1.0 - np.cos(np.pi * u)) / 2.0
        return v

    return f


def _arm_points(t_ms, shoulder: Point, upper_deg: Profile, elbow_deg: Profile, side, upper_arm_px, forearm_px):
    """(hombro, codo, muñeca) en píxeles para un instante, sin ruido."""
    d = 1.0 if side == "right" else -1.0
    sx, sy = shoulder(t_ms)
    a = np.radians(upper_deg(t_ms))
    ex, ey = sx + d * upper_arm_px * np.cos(a), sy - upper_arm_px * np.sin(a)
    # El antebrazo gira desde "apuntando al hombro" (codo 0°) hacia arriba y hacia la diana.
    b = a + np.pi - np.radians(elbow_deg(t_ms))
    wx, wy = ex + d * forearm_px * np.cos(b), ey - forearm_px * np.sin(b)
    return np.array([[sx, sy], [ex, ey], [wx, wy]])


def arm_frames(
    times_ms: Sequence[int],
    *,
    shoulder: Point,
    upper_deg: Profile,
    elbow_deg: Profile,
    side: str = "right",
    upper_arm_px: float = UPPER_ARM_PX,
    forearm_px: float = FOREARM_PX,
    visibility: float = VISIBILITY,
    jitter_px: float = 0.0,
    seed: int = 0,
    width: int = WIDTH,
    height: int = HEIGHT,
) -> list[FrameSample]:
    """Un `FrameSample` por tiempo, con el brazo de `side` según los perfiles (funciones de t en ms).

    `jitter_px` añade ruido gaussiano (desviación en píxeles) a todos los landmarks, con `seed`.
    """
    rng = np.random.default_rng(seed)
    d = 1.0 if side == "right" else -1.0
    arm = ARM_LANDMARKS[side]
    other = OTHER_ARM[side]
    out = []
    for t in times_ms:
        pts = _arm_points(t, shoulder, upper_deg, elbow_deg, side, upper_arm_px, forearm_px)
        sx, sy = pts[0]
        px = np.empty((33, 2))
        px[:] = (sx, sy + 150.0)  # torso por defecto
        px[NOSE] = (sx + d * 40.0, sy - 110.0)
        px[list(HIPS)] = (sx, sy + 280.0)
        px[other[0]] = (sx - d * 10.0, sy)
        px[other[1]] = (sx - d * 10.0, sy + 120.0)
        px[other[2]] = (sx - d * 5.0, sy + 230.0)
        px[list(arm)] = pts
        if jitter_px > 0:
            px = px + rng.normal(0.0, jitter_px, px.shape)
        lm = np.zeros((33, 5))
        lm[:, 0] = px[:, 0] / width
        lm[:, 1] = px[:, 1] / height
        lm[:, 3] = visibility
        lm[:, 4] = PRESENCE
        out.append(FrameSample(int(t), width, height, lm))
    return out


def synthetic_throw(
    *,
    side: str = "right",
    t0_ms: int = 0,
    fps: float = FPS,
    aim_s: float = 1.0,
    backswing_s: float = 0.30,
    backswing_hold_s: float = 0.0,
    forward_s: float = 0.24,
    hold_after_s: float = 1.6,
    aim_elbow_deg: float = 90.0,
    backswing_elbow_deg: float = 45.0,
    end_elbow_deg: float = 175.0,
    upper_arm_deg: float = 10.0,
    upper_arm_drop_deg: float = 0.0,
    double_peak_ms: float | None = None,
    first_stroke_fraction: float = 0.5,
    shoulder_xy: tuple[float, float] = SHOULDER_XY,
    upper_arm_px: float = UPPER_ARM_PX,
    forearm_px: float = FOREARM_PX,
    visibility: float = VISIBILITY,
    jitter_px: float = 0.0,
    seed: int = 0,
) -> SyntheticThrow:
    """Un lanzamiento de lado con su verdad de referencia.

    Tramos del ángulo del codo (pasos coseno): apuntado quieto `aim_s` en `aim_elbow_deg` →
    retroceso `backswing_s` hasta `backswing_elbow_deg` (mínimo) → espera opcional `backswing_hold_s`
    con el codo doblado → aceleración `forward_s` hasta
    `end_elbow_deg` (pico de rapidez de muñeca a mitad del tramo) → espera `hold_after_s` en el
    acompañamiento. Durante todo el gesto la muñeca queda por encima del codo. El brazo superior
    puede bajar `upper_arm_drop_deg` durante la aceleración.

    `double_peak_ms`: la aceleración se parte en dos golpes cuyos picos de rapidez quedan a esa
    distancia; el primero recorre `first_stroke_fraction` del ángulo (0,5 → picos iguales, < 0,5 →
    el segundo es más alto). `peak_t_ms` es el máximo real, calculado sin ruido en una malla de 1 ms.
    """
    forward_total = end_elbow_deg - backswing_elbow_deg
    if double_peak_ms is None:
        forward = [(forward_s, end_elbow_deg)]
    else:
        gap_s = double_peak_ms / 1000.0 - forward_s
        if gap_s < 0:
            raise ValueError("double_peak_ms debe ser >= forward_s")
        mid = backswing_elbow_deg + first_stroke_fraction * forward_total
        forward = [(forward_s, mid), (gap_s, mid), (forward_s, end_elbow_deg)]
    elbow_segments = [
        (aim_s, aim_elbow_deg),
        (backswing_s, backswing_elbow_deg),
        (backswing_hold_s, backswing_elbow_deg),
        *forward,
        (hold_after_s, end_elbow_deg),
    ]
    elbow = cosine_profile(aim_elbow_deg, elbow_segments, t0_ms)
    forward_dur_s = sum(d for d, _ in forward)
    upper = cosine_profile(
        upper_arm_deg,
        [(aim_s + backswing_s + backswing_hold_s, upper_arm_deg), (forward_dur_s, upper_arm_deg - upper_arm_drop_deg)],
        t0_ms,
    )

    def shoulder(t_ms):
        return shoulder_xy

    total_s = sum(d for d, _ in elbow_segments)
    times = frame_times(int(total_s * fps) + 1, t0_ms, fps)
    frames = arm_frames(
        times,
        shoulder=shoulder,
        upper_deg=upper,
        elbow_deg=elbow,
        side=side,
        upper_arm_px=upper_arm_px,
        forearm_px=forearm_px,
        visibility=visibility,
        jitter_px=jitter_px,
        seed=seed,
    )

    # Verdad de referencia: rapidez de la muñeca sin ruido en una malla de 1 ms.
    dense = np.arange(t0_ms, t0_ms + total_s * 1000.0, 1.0)
    wrist = np.array([_arm_points(t, shoulder, upper, elbow, side, upper_arm_px, forearm_px)[2] for t in dense])
    speed = np.hypot(*np.gradient(wrist, dense, axis=0).T)
    peak_t = float(dense[int(np.argmax(speed))])
    peak_index = int(np.argmin([abs(t - peak_t) for t in times]))
    aim_end = t0_ms + aim_s * 1000.0
    return SyntheticThrow(
        frames=frames,
        peak_t_ms=peak_t,
        peak_index=peak_index,
        aim_end_t_ms=aim_end,
        backswing_end_t_ms=aim_end + backswing_s * 1000.0,
        follow_end_t_ms=aim_end + (backswing_s + backswing_hold_s + forward_dur_s) * 1000.0,
    )


def aim_then_lower(
    lower_s: float,
    *,
    side: str = "right",
    t0_ms: int = 0,
    fps: float = FPS,
    aim_s: float = 1.0,
    hold_s: float = 1.0,
    jitter_px: float = 0.0,
    seed: int = 0,
) -> list[FrameSample]:
    """Apunta quieto `aim_s` (codo a 90°, muñeca sobre el codo) y baja el brazo hasta colgar en `lower_s`.

    Al bajar, el codo se ABRE (90° → 165°) sin haberse doblado antes y la muñeca acaba bajo el codo;
    con `lower_s` corto la muñeca va rápida. No es un lanzamiento: el detector no debe dispararse.
    Después espera `hold_s` colgando.
    """
    total_s = aim_s + lower_s + hold_s
    times = frame_times(int(total_s * fps) + 1, t0_ms, fps)
    sy = cosine_profile(SHOULDER_XY[1], [(aim_s, SHOULDER_XY[1]), (lower_s, HANGING_SHOULDER_XY[1])], t0_ms)
    return arm_frames(
        times,
        shoulder=lambda t: (SHOULDER_XY[0], sy(t)),
        upper_deg=cosine_profile(10.0, [(aim_s, 10.0), (lower_s, -90.0)], t0_ms),
        elbow_deg=cosine_profile(90.0, [(aim_s, 90.0), (lower_s, 165.0)], t0_ms),
        side=side,
        jitter_px=jitter_px,
        seed=seed,
    )


def idle_sequence(
    duration_s: float,
    *,
    side: str = "right",
    t0_ms: int = 0,
    fps: float = FPS,
    sway_deg: float = 2.0,
    jitter_px: float = 0.0,
    seed: int = 0,
    visibility: float = VISIBILITY,
) -> list[FrameSample]:
    """Brazo colgando casi quieto (muñeca bajo el codo), con un leve balanceo lento."""
    times = frame_times(int(duration_s * fps) + 1, t0_ms, fps)
    return arm_frames(
        times,
        shoulder=lambda t: HANGING_SHOULDER_XY,
        upper_deg=lambda t: -90.0 + sway_deg * np.sin(2 * np.pi * 0.3 * (t - t0_ms) / 1000.0),
        elbow_deg=lambda t: 165.0,
        side=side,
        visibility=visibility,
        jitter_px=jitter_px,
        seed=seed,
    )


def walking_sequence(
    duration_s: float,
    *,
    side: str = "right",
    t0_ms: int = 0,
    fps: float = FPS,
    swing_deg: float = 35.0,
    swing_hz: float = 1.5,
    elbow_deg: float = 150.0,
    elbow_swing_deg: float = 15.0,
    walk_px_s: float = 120.0,
    jitter_px: float = 0.0,
    seed: int = 0,
) -> list[FrameSample]:
    """Caminar de lado: el brazo se balancea rápido colgando (muñeca siempre bajo el codo).

    El ángulo del codo oscila (`elbow_swing_deg`), así que pasa por mínimos, y la rapidez de la
    muñeca supera de sobra el umbral de lanzamiento; solo la condición "muñeca sobre el codo"
    distingue esto de un lanzamiento.
    """
    d = 1.0 if side == "right" else -1.0
    times = frame_times(int(duration_s * fps) + 1, t0_ms, fps)
    w = 2 * np.pi * swing_hz

    def shoulder(t):
        s = (t - t0_ms) / 1000.0
        return (WIDTH / 2 + d * walk_px_s * (s - duration_s / 2), HANGING_SHOULDER_XY[1] + 8.0 * np.sin(2 * w * s))

    return arm_frames(
        times,
        shoulder=shoulder,
        upper_deg=lambda t: -90.0 + swing_deg * np.sin(w * (t - t0_ms) / 1000.0),
        elbow_deg=lambda t: elbow_deg + elbow_swing_deg * np.sin(w * (t - t0_ms) / 1000.0 + np.pi / 2),
        side=side,
        jitter_px=jitter_px,
        seed=seed,
    )
