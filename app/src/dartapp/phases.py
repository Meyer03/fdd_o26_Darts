# Copiado de coach/src/coach/phases.py (2026-12-15). Los cambios de fórmula se hacen primero allá.
"""Fases del lanzamiento y compuerta de calidad (spec §7 y §8).

Funciones puras y deterministas: sin I/O, sin reloj, sin estado global. Los tiempos salen de
`t_capture_ms` de los frames de la ventana. También aloja la geometría de segmentos compartida con
`metrics.py` (longitud = mediana en la ventana, ignorando frames NaN).
"""

import numpy as np

from dartapp.kinematics import ARM_LANDMARKS, HIP_LANDMARKS, HIPS, SHOULDER_LANDMARKS, angle_deg, speeds
from dartapp.types import Phases, ThrowWindow


def _median_finite(values: np.ndarray) -> float:
    v = values[np.isfinite(values)]
    return float(np.median(v)) if v.size else float("nan")


def _distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.hypot(*(a - b).T)


def arm_points(smoothed: np.ndarray, side: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(hombro, codo, muñeca), cada uno (T, 2) en píxeles."""
    s, e, w = ARM_LANDMARKS[side]
    return smoothed[:, s], smoothed[:, e], smoothed[:, w]


def elbow_angles(smoothed: np.ndarray, side: str) -> np.ndarray:
    """Ángulo del codo por frame (grados); NaN donde alguna articulación es NaN."""
    s, e, w = arm_points(smoothed, side)
    return np.array([angle_deg(s[i], e[i], w[i]) for i in range(len(s))], dtype=np.float64)


def upper_arm_length(smoothed: np.ndarray, side: str) -> float:
    """Longitud del brazo superior: mediana de |hombro − codo| en la ventana (px)."""
    s, e, _ = arm_points(smoothed, side)
    return _median_finite(_distances(s, e))


def forearm_length(smoothed: np.ndarray, side: str) -> float:
    """Longitud del antebrazo: mediana de |codo − muñeca| en la ventana (px)."""
    _, e, w = arm_points(smoothed, side)
    return _median_finite(_distances(e, w))


def shoulder_midpoints(smoothed: np.ndarray) -> np.ndarray:
    """Punto medio de los hombros por frame, (T, 2)."""
    return smoothed[:, list(SHOULDER_LANDMARKS)].mean(axis=1)


def trunk_length(smoothed: np.ndarray) -> float:
    """Longitud del tronco: mediana de |medio de hombros − medio de caderas| (px)."""
    hips = smoothed[:, list(HIPS)].mean(axis=1)
    return _median_finite(_distances(shoulder_midpoints(smoothed), hips))


def find_phases(window: ThrowWindow, smoothed: np.ndarray, cfg: dict) -> Phases | None:
    """Índices (en la ventana) de `aim_end`, `backswing_end`, `release` y `follow_end`, o `None`.

    - `release` = `window.peak_index` (pico de rapidez de la muñeca).
    - `backswing_end` = el ÚLTIMO frame `i < release` con `t_i >= t_release − elbow_min_lookback_s` cuyo
      ángulo del codo es `<= mínimo + phases.backswing_end_tolerance_deg`, con el mínimo tomado en ese mismo
      intervalo `[t_release − lookback, t_release]`. Es el inicio de la extensión hacia adelante: si el
      codo se queda doblado y quieto antes de lanzar, el argmin caería en cualquier punto de esa meseta.
    - `aim_end` = el ÚLTIMO frame `i` con `1 <= i < backswing_end`, `t_i >= t_backswing_end −
      elbow_min_lookback_s` y rapidez de muñeca (antebrazos/s) MEDIDA y `< aim_wrist_speed_max`. Es el
      último instante quieto antes de que el brazo acelere hacia adelante, sea doblado (jugador que dobla
      el codo sin pausa y espera) o extendido (estilo clásico). El frame 0 no tiene rapidez medida
      (`speeds()[0] = 0` es convención) y nunca cuenta; NaN tampoco.
    - `follow_end` = el PRIMER frame ESTRICTAMENTE posterior a `release` con ángulo del codo
      `>= máximo(ángulo[release:]) − phases.follow_end_tolerance_deg`; el simple argmax cae en cualquier
      punto de la meseta cuando el brazo se queda extendido.

    Los frames NaN se saltan en toda búsqueda. Devuelve `None` si alguna fase no existe, si no se
    cumple el orden estricto `aim_end < backswing_end < release < follow_end`, o si el codo no se
    extiende al menos `detector.elbow_min_rise_deg` entre el mínimo del retroceso y el máximo tras la
    suelta (sin extensión no hay lanzamiento: no se inventan fases). Nunca lanza por NaN,
    ventanas cortas o vacías. Lado del brazo: `cfg["arm"]["side"]`.
    """
    side = cfg["arm"]["side"]
    det = cfg["detector"]
    lookback_ms = det["elbow_min_lookback_s"] * 1000.0
    n = len(window.frames)
    smoothed = np.asarray(smoothed, dtype=np.float64)
    release = window.peak_index
    if n == 0 or smoothed.shape[0] != n or not 0 <= release < n:
        return None
    t = np.array([f.t_capture_ms for f in window.frames], dtype=np.float64)
    angles = elbow_angles(smoothed, side)
    forearm = forearm_length(smoothed, side)
    if not (np.isfinite(forearm) and forearm > 0.0):
        return None
    wrist = arm_points(smoothed, side)[2]
    wrist_speed = speeds(wrist, t) / forearm
    # El primer frame no tiene rapidez medida. Los frames sin muñeca ya salen NaN de `speeds()`
    # (diferencia hacia atrás con un punto NaN), igual que el frame siguiente a un hueco.
    wrist_speed[0] = np.nan

    # Retroceso: último frame doblado (cerca del mínimo) antes de la suelta, dentro del lookback.
    idx = np.arange(n)
    cand = np.flatnonzero((t >= t[release] - lookback_ms) & (idx <= release) & np.isfinite(angles))
    if cand.size == 0:
        return None
    limit = angles[cand].min() + cfg["phases"]["backswing_end_tolerance_deg"]
    folded = cand[(cand < release) & (angles[cand] <= limit)]
    if folded.size == 0:
        return None
    backswing_end = int(folded[-1])

    # Apuntado: último frame quieto (rapidez medida) antes del retroceso, dentro del lookback.
    with np.errstate(invalid="ignore"):
        ok = (
            (idx < backswing_end)
            & (t >= t[backswing_end] - lookback_ms)
            & (wrist_speed < det["aim_wrist_speed_max"])
        )
    aim = np.flatnonzero(ok)
    if aim.size == 0:
        return None
    aim_end = int(aim[-1])

    # Acompañamiento: primer frame cerca de la extensión máxima tras la suelta.
    after = np.flatnonzero(np.isfinite(angles[release:])) + release  # el máximo incluye `release`
    if after.size == 0:
        return None
    top = float(np.max(angles[after]))
    # Un lanzamiento es una extensión del codo: sin ella (brazo quieto, lado equivocado, disparo manual
    # sin lanzar) no hay fases que medir.
    if top - float(angles[cand].min()) < det["elbow_min_rise_deg"]:
        return None
    later = after[after > release]
    qualifying = later[angles[later] >= top - cfg["phases"]["follow_end_tolerance_deg"]]
    if qualifying.size == 0:
        return None
    follow_end = int(qualifying[0])

    if not aim_end < backswing_end < release < follow_end:
        return None
    return Phases(aim_end=aim_end, backswing_end=backswing_end, release=release, follow_end=follow_end)


# Razones de la compuerta, en el orden de desempate (a igual fracción visible gana la primera).
_GATE_JOINTS = (
    ("no veo tu codo", 1),
    ("no veo tu hombro", 0),
    ("no veo tu muñeca", 2),
    ("no veo tu cadera", None),
)


def quality_gate(
    window: ThrowWindow, phases: Phases | None, side: str, min_vis: float, *, min_frame_fraction: float
) -> tuple[bool, str | None]:
    """¿Se ve el brazo? `(True, None)` o `(False, motivo)` con la articulación peor vista.

    En los frames `aim_end..follow_end` (inclusive; toda la ventana si `phases` es `None`), hombro,
    codo, muñeca y cadera del mismo lado deben tener `visibility >= min_vis` (columna 3 de los
    landmarks CRUDOS; NaN cuenta como no visible) en al menos `min_frame_fraction` de los frames.
    El motivo es el de la articulación con menor fracción visible; empates: codo, hombro, muñeca,
    cadera. Un intervalo vacío falla con el motivo del codo.
    """
    n = len(window.frames)
    lo, hi = (0, n - 1) if phases is None else (max(phases.aim_end, 0), min(phases.follow_end, n - 1))
    frames = window.frames[lo : hi + 1] if hi >= lo else ()
    if not frames:
        return False, _GATE_JOINTS[0][0]
    vis = np.array([f.landmarks[:, 3] for f in frames], dtype=np.float64)
    shoulder, elbow, wrist = ARM_LANDMARKS[side]
    index = {0: shoulder, 1: elbow, 2: wrist, None: HIP_LANDMARKS[side]}
    counts = []
    with np.errstate(invalid="ignore"):
        for reason, key in _GATE_JOINTS:
            counts.append((int(np.count_nonzero(vis[:, index[key]] >= min_vis)), reason))
    worst_count, worst_reason = min(counts, key=lambda c: c[0])  # min estable: gana el primero en empate
    if worst_count / len(frames) >= min_frame_fraction:
        return True, None
    return False, worst_reason
