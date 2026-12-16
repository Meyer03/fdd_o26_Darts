"""Encontrar los tiros de un clip ya completo (funciones puras, sin video ni reloj).

Con el clip entero no hace falta el detector en vivo de coach/: basta buscar los picos de rapidez de la
muñeca y quedarse con los que tienen forma de lanzamiento. Los umbrales están en `[search]` de config.toml.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from dartapp.kinematics import smooth_window, speeds
from dartapp.metrics import compute_metrics
from dartapp.phases import arm_points, find_phases, forearm_length, quality_gate
from dartapp.types import FrameSample, Phases, ThrowWindow


@dataclass(frozen=True)
class FoundThrow:
    window: ThrowWindow
    smoothed: np.ndarray  # (T, 33, 2) en píxeles, con filtro propio de la ventana
    phases: Phases
    metrics: dict[str, float]
    gate: tuple[bool, str | None]  # ¿se vio bien el brazo?, y si no, el motivo


def _wrist_speeds(smoothed: np.ndarray, t_ms: np.ndarray, side: str) -> np.ndarray:
    """Rapidez de la muñeca en antebrazos/s; lo que no se puede medir vale 0."""
    with np.errstate(invalid="ignore", divide="ignore"):
        v = speeds(arm_points(smoothed, side)[2], t_ms) / forearm_length(smoothed, side)
    return np.where(np.isfinite(v), v, 0.0)


def _candidate(frames: Sequence[FrameSample], t: np.ndarray, i: int, cfg: dict) -> FoundThrow | None:
    """El tiro cuyo pico está cerca del frame `i`, o `None` si el gesto no tiene forma de tiro."""
    side, search, det = cfg["arm"]["side"], cfg["search"], cfg["detector"]
    lo = int(np.searchsorted(t, t[i] - det["window_before_s"] * 1000.0))
    hi = int(np.searchsorted(t, t[i] + det["window_after_s"] * 1000.0, side="right"))
    frames = tuple(frames[lo:hi])
    smoothed = smooth_window(frames, cfg)
    speed = _wrist_speeds(smoothed, t[lo:hi], side)
    near = search["refine_frames"]
    first = max(1, i - lo - near)
    peak = first + int(np.argmax(speed[first : i - lo + near + 1]))
    window = ThrowWindow(frames, peak, "auto")
    phases = None
    for still in (det["aim_wrist_speed_max"], *search["fluid_wrist_speeds"]):
        # Un tiro fluido casi no tiene pausa antes de lanzar; si la cámara se la salta, se acepta menos quietud.
        phases = find_phases(window, smoothed, {**cfg, "detector": {**det, "aim_wrist_speed_max": still}})
        if phases is not None:
            break
    if phases is None:
        return None
    metrics = compute_metrics(window, phases, smoothed, side)
    if not metrics["elbow_min_angle_deg"] <= search["max_elbow_min_deg"]:
        return None
    if not metrics["throw_duration_ms"] <= search["max_duration_ms"]:
        return None
    # Al soltar, la muñeca está sobre el codo (y crece hacia abajo). Es lo que distingue bajar el brazo.
    _, elbow, wrist = arm_points(smoothed, side)
    if not wrist[phases.release][1] < elbow[phases.release][1]:
        return None
    q = cfg["quality"]
    gate = quality_gate(window, phases, side, q["min_visibility"], min_frame_fraction=q["min_frame_fraction"])
    return FoundThrow(window, smoothed, phases, metrics, gate)


def find_throws(frames: Sequence[FrameSample], cfg: dict, max_throws: int | None = None) -> list[FoundThrow]:
    """Los tiros del clip en orden de tiempo; con `max_throws`, solo los más rápidos."""
    if len(frames) < 3:
        return []
    search = cfg["search"]
    t = np.array([f.t_capture_ms for f in frames], dtype=np.float64)
    speed = _wrist_speeds(smooth_window(frames, cfg), t, cfg["arm"]["side"])
    mid = speed[1:-1]
    is_peak = (mid >= search["min_wrist_speed"]) & (mid >= speed[:-2]) & (mid >= speed[2:])
    peaks = np.flatnonzero(is_peak) + 1
    found: list[tuple[int, FoundThrow]] = []
    for i in sorted(peaks.tolist(), key=lambda i: -speed[i]):  # del más rápido al más lento
        if len(found) == max_throws:
            break
        if any(abs(t[i] - t[j]) < search["min_separation_s"] * 1000.0 for j, _ in found):
            continue
        throw = _candidate(frames, t, i, cfg)
        if throw is not None:
            found.append((i, throw))
    return [throw for _, throw in sorted(found, key=lambda pair: pair[0])]
