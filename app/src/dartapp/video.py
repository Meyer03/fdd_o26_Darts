"""Archivo de video → frames con pose. Los tiempos salen del video, no del reloj."""

from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from dartapp.pose import N_LANDMARKS
from dartapp.types import FrameSample

N_COLUMNS = 5  # x, y, z, visibility, presence


class ClipProblem(Exception):
    """El clip no sirve; el texto se le muestra tal cual al jugador."""


_UNREADABLE = "No pude leer ese archivo. Elige un video."


def shrink(image: np.ndarray, max_side: int) -> np.ndarray:
    """La imagen con su lado mayor en `max_side`, o igual si ya es más chica."""
    h, w = image.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1.0:
        return image
    return cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def read_clip(
    path: Path, pose, cfg: dict, on_progress: Callable[[float], None] = lambda p: None
) -> list[FrameSample]:
    """Lee el clip completo y calcula la pose de cada frame conservado.

    Se reduce a `max_side_px` y a ~30 fps (`min_frame_interval_ms`), como las grabaciones con las que se
    probaron las fórmulas. OpenCV ya entrega el frame girado como se ve en el iPhone. Un frame sin persona
    queda con landmarks NaN. `pose` es cualquier objeto con `detect(frame_bgr, t_ms)`.
    """
    video = cfg["video"]
    too_long = ClipProblem(f"El clip dura más de {video['max_seconds']:g} s. Graba una ronda a la vez.")
    cap = cv2.VideoCapture(str(path))
    try:
        fps, count = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not cap.isOpened():
            raise ClipProblem(_UNREADABLE)
        if fps > 0 and count / fps > video["max_seconds"]:
            raise too_long
        frames: list[FrameSample] = []
        people = read = 0
        shown = 0.0
        last_ms = None
        while True:
            ok, image = cap.read()
            if not ok:
                break
            read += 1
            t_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            if last_ms is not None and t_ms - last_ms < video["min_frame_interval_ms"]:
                continue
            if t_ms > video["max_seconds"] * 1000.0:
                raise too_long
            last_ms = t_ms
            image = shrink(image, video["max_side_px"])
            h, w = image.shape[:2]
            landmarks = pose.detect(image, round(t_ms))
            if landmarks is None:
                landmarks = np.full((N_LANDMARKS, N_COLUMNS), np.nan)
            else:
                people += 1
            frames.append(FrameSample(round(t_ms), w, h, landmarks))
            progress = min(read / count, 1.0) if count > 0 else 0.0
            if progress - shown >= 0.01:
                shown = progress
                on_progress(progress)
    finally:
        cap.release()
    if len(frames) < 2:  # una foto también "abre" como video de un frame
        raise ClipProblem(_UNREADABLE)
    if people == 0:
        raise ClipProblem("No te veo en el video. Pon el iPhone de lado, de la cabeza a la cadera.")
    return frames
