# Copiado de coach/src/coach/pose.py (2026-12-15). Los cambios de fórmula se hacen primero allá.
"""PoseLandmarker de MediaPipe (Tasks API, CPU, modo VIDEO) desde archivo local."""

from pathlib import Path

import cv2
import numpy as np

import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

N_LANDMARKS = 33


class PoseEstimator:
    def __init__(self, model_path: Path, *, landmarker=None):
        model_path = Path(model_path)
        if landmarker is None:
            if not model_path.is_file():
                raise FileNotFoundError(f"No existe el modelo de pose: {model_path}")
            options = vision.PoseLandmarkerOptions(
                base_options=BaseOptions(
                    model_asset_path=str(model_path),
                    delegate=BaseOptions.Delegate.CPU,
                ),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1,
            )
            landmarker = vision.PoseLandmarker.create_from_options(options)
        self._landmarker = landmarker
        self._last_ts: int | None = None

    def detect(self, frame_bgr: np.ndarray, t_ms: int) -> np.ndarray | None:
        """Devuelve (33, 5) con x, y, z, visibility, presence crudos, o None sin pose."""
        if self._landmarker is None:
            raise RuntimeError("PoseEstimator ya está cerrado")
        t = int(t_ms)
        if self._last_ts is not None and t <= self._last_ts:
            t = self._last_ts + 1
        self._last_ts = t
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, t)
        if not result.pose_landmarks:
            return None
        pose = result.pose_landmarks[0]
        return np.array(
            [[lm.x, lm.y, lm.z, lm.visibility, lm.presence] for lm in pose],
            dtype=np.float64,
        )

    def close(self) -> None:
        lm, self._landmarker = self._landmarker, None
        if lm is not None:
            lm.close()
