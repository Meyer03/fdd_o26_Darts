"""Hilo de captura: solo lee la cámara y deja el cuadro más reciente en un buzón de 1.

Principio común 6: el tiempo se toma con time.monotonic_ns() al recibir el cuadro.
Los cambios de estado (abierta, perdida, recuperada) se encolan y el hilo principal
los saca con drain_events() para escribirlos en diagnostics (EventLog no es multihilo).
"""

from __future__ import annotations

import threading
import time

import cv2
import numpy as np

MAX_FAILED_READS = 30  # lecturas fallidas seguidas antes de dar la cámara por perdida


class CameraThread:
    def __init__(self, index: int, width: int, height: int, reconnect_interval_s: float) -> None:
        self.index = index
        self.width = width
        self.height = height
        self.reconnect_interval_s = reconnect_interval_s
        self._lock = threading.Lock()
        self._latest: tuple[np.ndarray, int] | None = None
        self._events: list[tuple[str, dict]] = []
        self._status = "off"
        self._actual_size: tuple[int, int] | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)

    # --- API para el hilo principal -------------------------------------------------------
    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3)

    def latest(self) -> tuple[np.ndarray, int] | None:
        with self._lock:
            return self._latest

    @property
    def status(self) -> str:
        with self._lock:
            return self._status

    @property
    def actual_size(self) -> tuple[int, int] | None:
        with self._lock:
            return self._actual_size

    def drain_events(self) -> list[tuple[str, dict]]:
        with self._lock:
            events, self._events = self._events, []
        return events

    # --- Hilo de captura ------------------------------------------------------------------
    def _set(self, status: str, event: str | None = None, **fields) -> None:
        with self._lock:
            self._status = status
            if status != "ok":
                self._latest = None
            if event:
                self._events.append((event, {"camera_index": self.index, **fields}))

    def _open(self) -> cv2.VideoCapture | None:
        cap = cv2.VideoCapture(self.index, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        return cap

    def _run(self) -> None:
        was_ok = False
        while not self._stop.is_set():
            cap = self._open()
            if cap is None:
                self._set("lost", "camera_open_failed" if not was_ok else None)
                self._stop.wait(self.reconnect_interval_s)
                continue
            failed = 0
            first = True
            while not self._stop.is_set():
                ok, frame = cap.read()
                t_ns = time.monotonic_ns()
                if not ok or frame is None:
                    failed += 1
                    if failed >= MAX_FAILED_READS:
                        break
                    continue
                failed = 0
                if first:
                    h, w = frame.shape[:2]
                    with self._lock:
                        self._actual_size = (w, h)
                    self._set("ok", "camera_recovered" if was_ok else "camera_opened",
                              actual_width_px=w, actual_height_px=h,
                              requested_width_px=self.width, requested_height_px=self.height)
                    first = False
                    was_ok = True
                with self._lock:
                    self._latest = (frame, t_ns)
            cap.release()
            if not self._stop.is_set():
                self._set("lost", "camera_lost", failed_reads=failed)
                self._stop.wait(self.reconnect_interval_s)
        self._set("off")
