# Copiado de coach/src/coach/metrics.py (2026-12-15). Los cambios de fórmula se hacen primero allá.
"""Métricas escalares, pose clave y piso de ruido de un lanzamiento (spec §8).

Todo son funciones puras y deterministas sobre los frames de UNA ventana (coach/AGENTS.md C2):
sin I/O, sin reloj, sin estado global. Las unidades son píxeles tras `to_pixels` (el origen del
suavizado), y toda longitud es la mediana de su segmento en la ventana, ignorando frames NaN.
Un valor que no se puede calcular (articulación NaN en el frame necesario, longitud cero) es `nan`,
nunca una cifra inventada (C3); ninguna función de este módulo lanza por eso.
"""

from collections.abc import Sequence

import numpy as np

from dartapp.kinematics import smooth_window
from dartapp.phases import arm_points, elbow_angles, quality_gate, shoulder_midpoints, trunk_length, upper_arm_length
from dartapp.types import FrameSample, Phases, PoseKey, ThrowWindow

METRIC_NAMES = (
    "elbow_drift",
    "trunk_drift",
    "elbow_min_angle_deg",
    "follow_through_angle_deg",
    "throw_duration_ms",
    "elbow_drop",
)
# Factor que convierte la MAD en una desviación estándar equivalente (distribución normal).
MAD_TO_SIGMA = 1.4826
# Mínimo de ventanas utilizables para dar un piso de ruido.
MIN_NOISE_WINDOWS = 3
# Métricas cuyo valor verdadero con el brazo quieto es cero: su piso se mide respecto a 0.
_ZERO_AT_REST = ("elbow_drift", "trunk_drift", "elbow_drop")
_ANGLE_METRICS = ("elbow_min_angle_deg", "follow_through_angle_deg")
# Una seudo-ventana con menos frames no permite fases ordenadas y se omite.
MIN_WINDOW_FRAMES = 4
# `throw_duration_ms` es la diferencia de dos instantes, cada uno cuantizado a un frame: su piso es este
# número de intervalos entre frames.
DURATION_FLOOR_INTERVALS = 2
# La cola final de la grabación solo cuenta como ventana si le faltan a lo sumo estos intervalos entre frames.
TAIL_TOLERANCE_FRAMES = 1.5


def ratio(num: float, den: float) -> float:
    """num / den como float, o nan si falta alguno o `den` no es positivo."""
    if not (np.isfinite(num) and np.isfinite(den)) or den <= 0.0:
        return float("nan")
    return float(num / den)


def _extremum(values: np.ndarray, fn) -> float:
    """`fn` (min o max) de los valores finitos, o nan si no hay ninguno."""
    v = values[np.isfinite(values)]
    return float(fn(v)) if v.size else float("nan")


def compute_metrics(window: ThrowWindow, phases: Phases, smoothed: np.ndarray, side: str) -> dict[str, float]:
    """Las seis métricas de la spec §8 (floats de Python, sin redondear; `nan` si no se pueden calcular).

    Las cuatro métricas de intervalo miden SOLO el golpe hacia adelante, de `backswing_end` (inicio de la
    extensión, definido igual en todos los estilos) a `release` o `follow_end`. Partir de `aim_end` no
    serviría: `aim_end` es el último instante quieto, que con una pausa abajo queda pegado a
    `backswing_end` y sin pausa queda al final del apuntado, y la misma tirada daría números distintos
    según el estilo (una falsa "inconsistencia"). Desde `backswing_end` significan lo mismo para un
    apuntado doblado y quieto que para uno clásico.

    - `elbow_drift`: |codo(release) − codo(backswing_end)| / brazo superior.
    - `trunk_drift`: |medio de hombros(release) − medio de hombros(backswing_end)| / tronco.
    - `elbow_min_angle_deg`: mínimo del ángulo del codo en los frames `aim_end..release` (grados, NaN saltados).
    - `follow_through_angle_deg`: máximo del ángulo del codo en `release..fin de la ventana` (grados, NaN
      saltados). Ambos son extremos verdaderos, no el ángulo en el índice de la fase (que con la
      tolerancia de `find_phases` puede estar algo lejos del extremo).
    - `throw_duration_ms`: `t_capture_ms(follow_end) − t_capture_ms(backswing_end)`.
    - `elbow_drop`: (y_codo(release) − y_codo(backswing_end)) / brazo superior; positivo si el codo baja
      en la imagen (`y` crece hacia abajo).
    """
    smoothed = np.asarray(smoothed, dtype=np.float64)
    side_pts = arm_points(smoothed, side)
    elbow = side_pts[1]
    upper = upper_arm_length(smoothed, side)
    trunk = trunk_length(smoothed)
    mid = shoulder_midpoints(smoothed)
    a, b, r = phases.aim_end, phases.backswing_end, phases.release
    frames = window.frames
    angles = elbow_angles(smoothed, side)
    with np.errstate(invalid="ignore"):
        elbow_move = elbow[r] - elbow[b]
        mid_move = mid[r] - mid[b]
        drift = float(np.hypot(*elbow_move))
        trunk_move = float(np.hypot(*mid_move))
        drop = float(elbow_move[1])
    return {
        "elbow_drift": ratio(drift, upper),
        "trunk_drift": ratio(trunk_move, trunk),
        "elbow_min_angle_deg": _extremum(angles[a : r + 1], np.min),
        "follow_through_angle_deg": _extremum(angles[r:], np.max),
        "throw_duration_ms": float(frames[phases.follow_end].t_capture_ms - frames[b].t_capture_ms),
        "elbow_drop": ratio(drop, upper),
    }


def pose_key(smoothed: np.ndarray, phases: Phases, side: str) -> PoseKey:
    """Hombro, codo y muñeca en `aim_end`, `backswing_end` y `release`, listos para dibujar.

    Cada pose es (3, 2): se traslada para que el hombro de ese instante quede en (0, 0) y se divide por
    la longitud del brazo superior (la MISMA mediana de la ventana que usan las métricas), así las tres
    comparten una escala. No hay espejo: `y` sigue creciendo hacia abajo. Si la longitud no existe o
    hay articulaciones NaN, las posiciones afectadas son NaN.
    """
    smoothed = np.asarray(smoothed, dtype=np.float64)
    upper = upper_arm_length(smoothed, side)
    scale = upper if np.isfinite(upper) and upper > 0.0 else float("nan")
    s, e, w = arm_points(smoothed, side)

    def at(i: int) -> np.ndarray:
        pose = np.stack([s[i], e[i], w[i]]) - s[i]
        return pose / scale

    with np.errstate(invalid="ignore"):
        return PoseKey(aim=at(phases.aim_end), backswing=at(phases.backswing_end), release=at(phases.release))


def noise_floors_from_values(values: dict[str, list[float]], interval_ms: float) -> dict[str, float]:
    """Piso de cada métrica a partir de sus valores por ventana (función pura).

    Piso = 1,4826 × mediana(|v − c|), con c = 0 para `elbow_drift`, `trunk_drift` y `elbow_drop` y
    c = mediana(v) para los dos ángulos; `throw_duration_ms` = `DURATION_FLOOR_INTERVALS` (2) × `interval_ms`
    (es la resta de dos instantes cuantizados a un frame).
    """
    floors: dict[str, float] = {}
    for k in METRIC_NAMES:
        if k == "throw_duration_ms":
            floors[k] = float(DURATION_FLOOR_INTERVALS * interval_ms)
            continue
        v = np.asarray(values[k], dtype=np.float64)
        center = float(np.median(v)) if k in _ANGLE_METRICS else 0.0
        floors[k] = float(MAD_TO_SIGMA * np.median(np.abs(v - center)))
    return floors


def noise_floor_from_frames(frames: Sequence[FrameSample], cfg: dict) -> tuple[dict[str, float], dict]:
    """Piso de ruido de cada métrica a partir de una grabación con el brazo QUIETO.

    La grabación no tiene lanzamiento, así que no hay fases reales. Definición operativa: se parte en
    seudo-ventanas consecutivas sin solape de `window_before_s + window_after_s` (por marcas de
    tiempo); la cola incompleta se descarta. En cada una de `N` frames se usan las seudo-fases fijas
    `aim_end=N//4, backswing_end=N//2, release=3N//4, follow_end=N−1` (el frame 0 es la primera muestra
    sin filtrar de One Euro y no se usa), el suavizado `smooth_window` (filtro nuevo por ventana) y
    `compute_metrics`. Se omite la ventana cuya compuerta de calidad falla o que
    da alguna métrica NaN.

    Los dos ángulos son los extremos de `compute_metrics` (mínimo en `aim_end..release`, máximo en
    `release..fin`). Piso = 1,4826 × mediana(|v − c|) sobre las ventanas, con c = 0 para `elbow_drift`,
    `trunk_drift` y `elbow_drop` (su valor verdadero en reposo es cero) y c = mediana(v) para los dos
    ángulos. El piso de
    `throw_duration_ms` es 2 × la mediana del intervalo entre frames (resolución temporal de una resta).

    Devuelve `(pisos, info)`; `info` trae `windows_total`, `windows_used`, `windows_skipped`, `frames`,
    `duration_s` y `frame_interval_ms`. Lanza `ValueError` (en español) con menos de 3 ventanas útiles.
    """
    side = cfg["arm"]["side"]
    span_ms = (cfg["detector"]["window_before_s"] + cfg["detector"]["window_after_s"]) * 1000.0
    min_vis = cfg["quality"]["min_visibility"]
    min_frac = cfg["quality"]["min_frame_fraction"]
    n_frames = len(frames)
    t = np.array([f.t_capture_ms for f in frames], dtype=np.float64)
    interval = float(np.median(np.diff(t))) if n_frames >= 2 else float("nan")
    duration_s = float((t[-1] - t[0]) / 1000.0) if n_frames >= 2 else 0.0

    # Grupos consecutivos por tiempo; el último solo cuenta si cubre casi toda la duración.
    groups: list[list[FrameSample]] = []
    start = 0
    while start < n_frames:
        end = start
        while end < n_frames and t[end] - t[start] < span_ms:
            end += 1
        if end < n_frames or t[end - 1] - t[start] >= span_ms - TAIL_TOLERANCE_FRAMES * interval:
            groups.append(list(frames[start:end]))
        start = end

    values: dict[str, list[float]] = {k: [] for k in METRIC_NAMES}
    used = 0
    for group in groups:
        n = len(group)
        if n < MIN_WINDOW_FRAMES:
            continue
        phases = Phases(aim_end=n // 4, backswing_end=n // 2, release=3 * n // 4, follow_end=n - 1)
        window = ThrowWindow(tuple(group), phases.release, "manual")
        ok, _ = quality_gate(window, phases, side, min_vis, min_frame_fraction=min_frac)
        if not ok:
            continue
        m = compute_metrics(window, phases, smooth_window(group, cfg), side)
        if any(np.isnan(v) for v in m.values()):
            continue
        for k in METRIC_NAMES:
            values[k].append(m[k])
        used += 1

    info = {
        "windows_total": len(groups),
        "windows_used": used,
        "windows_skipped": len(groups) - used,
        "frames": n_frames,
        "duration_s": duration_s,
        "frame_interval_ms": interval,
    }
    if used < MIN_NOISE_WINDOWS:
        raise ValueError(
            f"Grabación demasiado corta o brazo no visible: se necesitan al menos {MIN_NOISE_WINDOWS} "
            f"ventanas utilizables de {span_ms / 1000.0:g} s y solo hubo {used}."
        )

    return noise_floors_from_values(values, interval), info
