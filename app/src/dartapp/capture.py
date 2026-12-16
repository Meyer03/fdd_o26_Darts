# Copiado de coach/src/coach/capture.py (2026-12-15). Los cambios se hacen primero allá.
"""Captura de cámara en un hilo propio con buzón de un solo elemento.

El hilo solo lee la cámara y deja el frame más reciente junto con su
`t_capture_ms` (`time.monotonic_ns() // 1_000_000`, tomado al recibir el frame).
Nada más se comparte con el hilo principal (principios §6).
"""

import threading
import time
from collections.abc import Callable

import cv2
import numpy as np


def _default_factory(width: int, height: int) -> Callable[[int], object]:
    def factory(index: int):
        cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        return cap

    return factory


class Capture:
    def __init__(
        self,
        index: int,
        width: int,
        height: int,
        *,
        lost_after_failed_reads: int = 30,
        reopen_interval_s: float = 1.0,
        capture_factory: Callable[[int], object] | None = None,
    ):
        self._index = index
        self._width = width
        self._height = height
        self._lost_after = lost_after_failed_reads
        self._reopen_interval_s = reopen_interval_s
        self._factory = capture_factory or _default_factory(width, height)

        self._lock = threading.Lock()
        self._mailbox: tuple[np.ndarray, int] | None = None
        self._alive = False
        self._failed = 0
        self._failed_total = 0
        self._last_error: str | None = None
        self._info = self._empty_info()

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    # --- interfaz pública (hilo principal) ---

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="capture", daemon=True)
        self._thread.start()

    def latest(self) -> tuple[np.ndarray, int] | None:
        """Devuelve (frame, t_capture_ms) del frame más reciente y vacía el buzón."""
        with self._lock:
            item, self._mailbox = self._mailbox, None
        return item

    def alive(self) -> bool:
        """True solo tras recibir un frame bueno del dispositivo abierto actualmente."""
        with self._lock:
            return self._alive

    def info(self) -> dict:
        """Parámetros pedidos y los que reporta el dispositivo (None si no está abierto).

        Incluye `failed_reads_total` y `last_error` (repr corto de la última excepción
        o motivo de fallo de apertura/lectura/liberación) para que quien llama lo registre.
        """
        with self._lock:
            info = dict(self._info)
            info["failed_reads_total"] = self._failed_total
            info["last_error"] = self._last_error
            return info

    def stop(self) -> None:
        """Detiene el hilo y libera la cámara. Idempotente."""
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=3.0)
        with self._lock:
            self._alive = False

    # --- ayudas de prueba ---

    def _mailbox_size(self) -> int:
        with self._lock:
            return 0 if self._mailbox is None else 1

    def _failed_reads(self) -> int:
        with self._lock:
            return self._failed

    # --- hilo de captura ---

    def _empty_info(self) -> dict:
        return {
            "index": self._index,
            "requested_width": self._width,
            "requested_height": self._height,
            "actual_width": None,
            "actual_height": None,
            "reported_fps": None,
        }

    def _open(self):
        """Abre el dispositivo; devuelve None si no se pudo (nunca lanza)."""
        try:
            dev = self._factory(self._index)
        except Exception as e:
            self._record_error(e)
            return None
        try:
            if not dev.isOpened():
                self._record_error("dispositivo no abierto")
                self._release(dev)
                return None
            info = self._empty_info()
            info["actual_width"] = int(dev.get(cv2.CAP_PROP_FRAME_WIDTH))
            info["actual_height"] = int(dev.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(dev.get(cv2.CAP_PROP_FPS))
            info["reported_fps"] = fps if fps > 0 else None
        except Exception as e:
            self._record_error(e)
            self._release(dev)
            return None
        with self._lock:
            self._info = info
        return dev

    def _record_error(self, err) -> None:
        text = err if isinstance(err, str) else repr(err)
        with self._lock:
            self._last_error = text[:200]

    def _release(self, dev) -> None:
        try:
            dev.release()
        except Exception as e:
            self._record_error(e)

    def _set_alive(self, value: bool) -> None:
        with self._lock:
            self._alive = value

    def _run(self) -> None:
        dev = None
        while not self._stop_event.is_set():
            if dev is None:
                dev = self._open()
                if dev is None:
                    self._set_alive(False)
                    self._stop_event.wait(self._reopen_interval_s)
                    continue
                if self._stop_event.is_set():
                    self._release(dev)
                    dev = None
                    break
                with self._lock:
                    self._failed = 0  # alive solo lo activa el primer frame bueno
            try:
                ok, frame = dev.read()
            except Exception as e:
                self._record_error(e)
                ok, frame = False, None
            if ok and frame is not None:
                t_ms = time.monotonic_ns() // 1_000_000
                with self._lock:
                    self._mailbox = (frame, t_ms)
                    self._failed = 0
                    self._alive = not self._stop_event.is_set()
                continue
            with self._lock:
                self._failed += 1
                self._failed_total += 1
                lost = self._failed >= self._lost_after
            if lost:
                self._set_alive(False)
                self._release(dev)
                dev = None
                with self._lock:
                    self._info = self._empty_info()
                self._stop_event.wait(self._reopen_interval_s)
            else:
                # Evita un bucle ocupado si la cámara falla sin bloquear en read().
                self._stop_event.wait(0.001)
        if dev is not None:
            self._release(dev)
