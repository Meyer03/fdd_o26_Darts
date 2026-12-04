"""Pruebas de Capture con un VideoCapture falso (nunca se abre una cámara real)."""

import threading
import time

import numpy as np

from coach.capture import Capture


def _wait(cond, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(0.002)
    return cond()


class FakeCap:
    """Imita cv2.VideoCapture. `script` es una función n -> (ok, frame) por lectura."""

    def __init__(self, script, opened=True):
        self.script = script
        self.opened = opened
        self.n = 0
        self.released = False

    def isOpened(self):
        return self.opened and not self.released

    def read(self):
        self.n += 1
        return self.script(self.n)

    def set(self, prop, value):
        return True

    def get(self, prop):
        return 30.0

    def release(self):
        self.released = True


def _frame(v):
    return np.full((4, 4, 3), v, dtype=np.uint8)


def test_mailbox_keeps_only_latest():
    produced = threading.Event()
    limit = 5

    def script(n):
        if n <= limit:
            if n == limit:
                produced.set()
            return True, _frame(n)
        time.sleep(0.005)
        return False, None

    cap = Capture(0, 4, 4, capture_factory=lambda i: FakeCap(script), lost_after_failed_reads=10_000)
    cap.start()
    try:
        assert produced.wait(2.0)
        assert _wait(lambda: cap._mailbox_size() == 1)
        time.sleep(0.02)
        got = cap.latest()
        assert got is not None
        frame, t_ms = got
        assert int(frame[0, 0, 0]) == limit  # el más nuevo; los demás se descartaron
        assert isinstance(t_ms, int)
        assert cap.latest() is None  # el buzón se consumió
    finally:
        cap.stop()


def test_camera_lost_then_recovers():
    lost = 3
    opens = []
    allow_reopen = threading.Event()

    def factory(index):
        opens.append(index)
        n_open = len(opens)
        if n_open >= 2:
            allow_reopen.wait(2.0)  # el test libera la reapertura tras ver alive() False

        def script(n):
            if n_open == 1:
                if n == 1:
                    return True, _frame(1)
                if n <= 1 + lost:
                    raise RuntimeError("cámara desconectada")  # excepción = lectura fallida
                return False, None
            return True, _frame(9)

        return FakeCap(script)

    cap = Capture(
        0, 4, 4, lost_after_failed_reads=lost, reopen_interval_s=0.01, capture_factory=factory
    )
    cap.start()
    try:
        assert _wait(cap.alive)  # primer frame bueno
        assert cap.latest() is not None
        assert _wait(lambda: not cap.alive())
        assert "cámara desconectada" in cap.info()["last_error"]
        assert cap.info()["failed_reads_total"] >= lost
        allow_reopen.set()
        assert _wait(cap.alive)
        assert _wait(lambda: (g := cap.latest()) is not None and int(g[0][0, 0, 0]) == 9)
        assert len(opens) >= 2  # se reabrió el dispositivo
        assert cap._thread.is_alive()  # el hilo nunca murió
    finally:
        allow_reopen.set()
        cap.stop()


def test_lost_with_30_failed_reads_default():
    """Con el umbral por defecto (30), 29 fallos tras un frame bueno no bastan y 30 sí."""
    gate = threading.Event()

    def script(n):
        if n == 1:
            return True, _frame(1)
        if n <= 30:  # lecturas 2..30 = 29 fallos
            return False, None
        gate.wait(2.0)
        return False, None  # lectura 31 = fallo número 30

    cap = Capture(0, 4, 4, reopen_interval_s=0.01, capture_factory=lambda i: FakeCap(script))
    assert not cap.alive()
    cap.start()
    try:
        assert _wait(lambda: cap._failed_reads() >= 29)
        assert cap.alive()
        gate.set()
        assert _wait(lambda: not cap.alive())
    finally:
        gate.set()
        cap.stop()


def test_opens_but_never_delivers_frame_is_never_alive():
    opens = []
    seen_alive = []

    def factory(index):
        opens.append(1)
        return FakeCap(lambda n: (False, None))

    cap = Capture(
        0, 4, 4, lost_after_failed_reads=3, reopen_interval_s=0.01, capture_factory=factory
    )
    seen_alive.append(cap.alive())
    cap.start()
    seen_alive.append(cap.alive())  # justo tras start(), antes de cualquier frame
    try:
        assert _wait(lambda: len(opens) >= 3)  # reintenta tras el umbral
        seen_alive.append(cap.alive())
        assert cap.latest() is None
    finally:
        cap.stop()
    assert seen_alive == [False, False, False]
    assert cap.info()["failed_reads_total"] >= 6


def test_alive_false_right_after_start_before_first_frame():
    gate = threading.Event()

    def script(n):
        gate.wait(2.0)
        return True, _frame(1)

    cap = Capture(0, 4, 4, capture_factory=lambda i: FakeCap(script))
    cap.start()
    try:
        assert not cap.alive()
        gate.set()
        assert _wait(cap.alive)
    finally:
        gate.set()
        cap.stop()


def test_stop_during_slow_open_never_alive():
    opening = threading.Event()
    release_open = threading.Event()

    def factory(index):
        opening.set()
        release_open.wait(2.0)
        return FakeCap(lambda n: (True, _frame(1)))

    cap = Capture(0, 4, 4, capture_factory=factory)
    cap.start()
    assert opening.wait(2.0)
    threading.Timer(0.05, release_open.set).start()
    cap.stop()
    assert not cap.alive()
    assert cap.latest() is None


def test_initial_open_failure_not_alive_then_recovers():
    calls = []

    def factory(index):
        calls.append(1)
        if len(calls) == 1:
            return FakeCap(lambda n: (False, None), opened=False)
        return FakeCap(lambda n: (True, _frame(7)))

    cap = Capture(0, 4, 4, reopen_interval_s=0.01, capture_factory=factory)
    cap.start()
    try:
        assert _wait(lambda: len(calls) >= 2)
        assert _wait(cap.alive)
        assert _wait(lambda: cap.latest() is not None)
    finally:
        cap.stop()


def test_stop_is_idempotent_and_releases():
    fake = FakeCap(lambda n: (True, _frame(1)))
    cap = Capture(0, 4, 4, capture_factory=lambda i: fake)
    cap.start()
    assert _wait(lambda: cap.latest() is not None)
    cap.stop()
    cap.stop()
    assert fake.released
    assert not cap.alive()


def test_info_reports_device_values():
    cap = Capture(2, 1280, 720, capture_factory=lambda i: FakeCap(lambda n: (True, _frame(1))))
    assert cap.info()["actual_width"] is None  # sin abrir
    cap.start()
    try:
        assert _wait(lambda: cap.latest() is not None)
        info = cap.info()
        assert info["index"] == 2
        assert info["requested_width"] == 1280 and info["requested_height"] == 720
        assert info["reported_fps"] == 30.0
        assert info["actual_width"] == 30  # el falso devuelve 30.0 para todo
    finally:
        cap.stop()
