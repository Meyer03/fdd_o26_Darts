"""El proceso de la ventana de `scoring/`: `python -m dartapp.scoring_window <cámara 1> [cámara 2]`.

`scoring/` abre las cámaras por número, y ese número cambia cuando un iPhone se conecta o se va. Aquí corre tal cual,
pero cada vez que pide su cámara 0 o 1 recibe la que se eligió en la app, o ninguna si no está conectada. Y cada letra
que la app escribe en la entrada de este proceso le llega como una tecla pulsada en su ventana.
"""

import runpy
import sys
import threading
import time
from collections import deque
from collections.abc import Callable

import cv2

from dartapp import devices

WAIT_S = 5.0  # una cámara puede tardar en aparecer en un proceso nuevo
SETTLE_S = 2.0  # desde que todas dan imagen: Iriun cambia de resolución al arrancar
GIVE_UP_S = 20.0  # si una cámara no da imagen, se calibra la que sí


class Keys:
    """Las teclas que manda la app. `k` espera a que las cámaras den imagen: antes no hay qué calibrar."""

    def __init__(self, slots: int, clock: Callable[[], float] = time.monotonic):
        self._slots, self._clock, self._started = slots, clock, clock()
        self._waiting: deque[str] = deque()
        self._seen: dict[int, float] = {}

    def push(self, key: str) -> None:
        if key == "\x1b":  # deja la calibración: si aún no empezaba, que ya no empiece
            self._waiting = deque(k for k in self._waiting if k != "k")
        self._waiting.append(key)

    def saw(self, slot: int) -> None:
        self._seen.setdefault(slot, self._clock())

    def next(self) -> str | None:
        if not self._waiting or (self._waiting[0] == "k" and not self._ready()):
            return None
        return self._waiting.popleft()

    def _ready(self) -> bool:
        now = self._clock()
        if len(self._seen) == self._slots:
            return now - max(self._seen.values()) >= SETTLE_S
        return bool(self._seen) and now - self._started >= GIVE_UP_S


class _Seen:
    """Una cámara que avisa cuándo da su primera imagen."""

    def __init__(self, camera, saw: Callable[[], None]):
        self._camera, self._saw = camera, saw

    def read(self, *args):
        ok, image = self._camera.read(*args)
        if ok:
            self._saw()
        return ok, image

    def __getattr__(self, name):
        return getattr(self._camera, name)


def by_identity(ids: list[str], real: Callable, saw: Callable[[int], None] = lambda slot: None) -> Callable:
    """Sustituye a `cv2.VideoCapture`: el número que recibe es el lugar en `ids`."""

    def capture(slot: int, *args):
        now = [c.id for c in devices.list_cameras()]
        camera = real(now.index(ids[slot]), *args) if ids[slot] in now else real()
        return _Seen(camera, lambda: saw(slot))

    return capture


def with_keys(real: Callable, keys: Keys, to_front: Callable[[], None]) -> Callable:
    """Sustituye a `cv2.waitKey`: si nadie pulsó nada, entrega la siguiente tecla de la app."""

    def wait_key(*args):
        pressed = real(*args)
        if pressed >= 0:
            return pressed
        key = keys.next()
        if key is None:
            return pressed
        if key == "k":
            to_front()  # los clics de la calibración son en esta ventana
        return ord(key)

    return wait_key


def _listen(keys: Keys) -> None:
    while letter := sys.stdin.read(1):
        keys.push(letter)


def main(ids: list[str]) -> None:
    keys = Keys(len(ids))
    threading.Thread(target=_listen, args=(keys,), name="teclas", daemon=True).start()
    end = time.monotonic() + WAIT_S
    while not set(ids) <= {c.id for c in devices.refresh()} and time.monotonic() < end:
        time.sleep(0.1)
    cv2.VideoCapture = by_identity(ids, cv2.VideoCapture, keys.saw)
    cv2.waitKey = with_keys(cv2.waitKey, keys, devices.to_front)
    sys.argv = ["dartscore", "--camera", "0", *(["--camera2", "1"] if len(ids) > 1 else [])]
    runpy.run_module("dartscore", run_name="__main__")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except KeyboardInterrupt:  # así la cierra la app
        pass
