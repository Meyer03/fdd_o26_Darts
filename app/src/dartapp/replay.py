"""La repetición de cada tiro: los últimos segundos de la cámara del brazo, solo en memoria.

Los cuadros se guardan comprimidos. El recorte (la persona en vertical, como la pizarra del proyector) lo hace la
página: aquí solo se dice dónde está.
"""

import base64
from collections import OrderedDict, deque

import cv2
import numpy as np

ASPECT = 0.86  # ancho / alto del recuadro en el proyector
MARGIN = 0.14  # aire alrededor de la persona
NOSE, HIPS = 0, (23, 24)
QUALITY = 78


class Replays:
    def __init__(self, keep_s: float, margin_ms: int, keep: int, arm: list[int], min_visibility: float):
        self._keep_ms, self._margin_ms, self._keep = keep_s * 1000, margin_ms, keep
        self._arm, self._min_visibility = arm, min_visibility
        self._frames: deque = deque()  # (hora, jpeg, puntos, (ancho, alto))
        self._clips: OrderedDict[str, dict] = OrderedDict()

    def add(self, t_ms: int, image: np.ndarray, landmarks: np.ndarray) -> None:
        ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
        if ok:
            self._frames.append((t_ms, data.tobytes(), landmarks, image.shape[1::-1]))
        while self._frames and t_ms - self._frames[0][0] > self._keep_ms:
            self._frames.popleft()

    def cut(self, throw_id: str, start_ms: int, end_ms: int) -> None:
        """Aparta los cuadros de ese tiro; olvida los más viejos."""
        frames = [f for f in self._frames if start_ms - self._margin_ms <= f[0] <= end_ms + self._margin_ms]
        if not frames:
            return
        self._clips[throw_id] = {"frames": frames, "start_ms": start_ms, "end_ms": end_ms}
        while len(self._clips) > self._keep:
            self._clips.popitem(last=False)

    def has(self, throw_id: str | None) -> bool:
        return throw_id in self._clips

    def get(self, throw_id: str) -> dict | None:
        """Lo que pide la página, desde el hilo del servidor: los apartados ya no cambian."""
        clip = self._clips.get(throw_id)
        if clip is None:
            return None
        t0 = clip["frames"][0][0]
        return {
            "start_ms": clip["start_ms"] - t0,
            "end_ms": clip["end_ms"] - t0,
            "box": self._box(clip["frames"]),
            "frames": [
                {"t": t - t0, "arm": self._points(points), "jpg": base64.b64encode(jpg).decode()}
                for t, jpg, points, _ in clip["frames"]
            ],
        }

    def clear(self) -> None:
        self._frames.clear()
        self._clips = OrderedDict()

    # --- por dentro ---

    def _points(self, landmarks: np.ndarray) -> list | None:
        """Hombro, codo y muñeca entre 0 y 1; `None` si no se ven bien."""
        arm = landmarks[self._arm]
        if not np.isfinite(arm[:, :2]).all() or (arm[:, 3] < self._min_visibility).any():
            return None
        return np.round(arm[:, :2], 4).tolist()

    def _box(self, frames: list) -> list[float]:
        """[x, y, ancho, alto] entre 0 y 1: de la cabeza a la cadera y todo el recorrido del brazo."""
        w, h = frames[0][3]
        points = np.concatenate([f[2][[NOSE, *HIPS, *self._arm], :2] for f in frames]) * (w, h)
        points = points[np.isfinite(points).all(axis=1)]
        if not len(points):
            return [0.0, 0.0, 1.0, 1.0]
        (x0, y0), (x1, y1) = points.min(axis=0), points.max(axis=0)
        pad = MARGIN * max(x1 - x0, y1 - y0)
        x0, y0, x1, y1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
        height = min(max(y1 - y0, (x1 - x0) / ASPECT), h, w / ASPECT)
        width = height * ASPECT
        left = min(max((x0 + x1 - width) / 2, 0), w - width)
        top = min(max((y0 + y1 - height) / 2, 0), h - height)
        return [round(float(v), 4) for v in (left / w, top / h, width / w, height / h)]
