"""Abre y cierra la ventana de `scoring/`, le manda teclas y recuerda con qué cámara se calibró cada lado.

Corre en otro proceso, sin cambiarle ni importarle nada. Las teclas le llegan como si se pulsaran en su
ventana. De su `settings.local.toml` solo se lee cuándo se guardó cada calibración: los puntos valen para la cámara con la que se marcaron, y `scoring/` no sabe cuál era.
"""

import json
import os
import signal
import subprocess
import sys
import time
import tomllib
from collections.abc import Callable
from pathlib import Path

SECTIONS = ("calibration", "calibration_2")  # cámara 1 y cámara 2 de la diana
# Esc deja una calibración a medias, que no anota dardos. Dos seguidos la cerrarían: siempre va otra tecla detrás.
CALIBRATE = "k"
CANCEL = "\x1bx"  # la x no hace nada
EMPTY = "\x1bnrr"  # partida nueva, y R dos veces: lo que ve ahora es la diana vacía
STUCK = "\x1bn"  # partida nueva y vuelve a mirar; puede haber dardos clavados
TAKEN_OUT = "\x1brr"  # cierra su turno y vuelve a mirar, con la diana vacía
RESUME = "\x1br"  # lo mismo si ya estaba en pausa: alguien pulsó R en su ventana
CLOSE_S = 5.0  # lo que se espera a que suelte las cámaras antes de forzarlo
SRC_DIR = Path(__file__).resolve().parents[1]


def launch_window(folder: Path, ids: list[str]) -> subprocess.Popen:
    """Otra sesión de terminal: el Ctrl+C de la app no le llega dos veces."""
    path = os.pathsep.join([str(SRC_DIR), str(folder / "src")])
    return subprocess.Popen(
        [sys.executable, "-m", "dartapp.scoring_window", *ids],
        cwd=folder,
        env={**os.environ, "PYTHONPATH": path},
        stdin=subprocess.PIPE,
        start_new_session=True,
    )


class Board:
    """Solo del hilo principal."""

    def __init__(
        self,
        folder: Path,
        memory: Path,
        log: Callable,
        *,
        launch: Callable = launch_window,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._folder, self._memory, self._log = Path(folder), Path(memory), log
        self._launch, self._clock = launch, clock
        self._process = None
        self._closing_s: float | None = None
        self.arm: str | None = None  # la última cámara del brazo
        self._cameras, self._calibrated = self._load()
        self._seen: list[str | None] = []
        self._before: list[str | None] | None = None  # calibrando: lo guardado al empezar
        self.message: str | None = None

    def open(self, ids: list[str]) -> None:
        if not isinstance(ids, list) or not 1 <= len(ids) <= 2 or len(set(map(str, ids))) != len(ids):
            raise ValueError(f"cámaras no válidas: {ids!r}")
        if not all(isinstance(i, str) and i for i in ids):
            raise ValueError(f"cámaras no válidas: {ids!r}")
        self.poll()
        if self._process is not None:
            self.message = None if self._closing_s is None else "El puntaje se está cerrando. Intenta otra vez."
            return
        self.message = None
        self._seen = self._saved_at()
        try:
            self._process = self._launch(self._folder, ids)
        except OSError as exc:
            self.message = "No pude abrir el puntaje."
            self._log("board_failed", reason=repr(exc))
            return
        self._closing_s = None
        self._cameras = ids
        self._save()
        self._log("board_opened", cameras=ids)
        if any(self._calibration(n, self._seen) != "ready" for n in range(len(ids))):
            self.press(CALIBRATE)

    def press(self, keys: str) -> None:
        """Teclas para la ventana que abrió la app; sin ella no pasa nada."""
        if self._process is None or self._closing_s is not None:
            return
        if keys == CALIBRATE:
            self._before = self._saved_at()
        elif "\x1b" in keys:
            self._before = None
        try:
            self._process.stdin.write(keys.encode())
            self._process.stdin.flush()
        except (OSError, ValueError) as exc:  # se cerró justo ahora
            self._log("board_keys_failed", keys=keys, reason=repr(exc))

    def remember_arm(self, camera: str) -> None:
        if camera and camera != self.arm:
            self.arm = camera
            self._save()

    def close(self, wait: bool = False) -> None:
        if self._process is None:
            return
        if self._closing_s is None:
            self._closing_s = self._clock()
            self._process.send_signal(signal.SIGINT)  # como Ctrl+C: guarda lo suyo y suelta las cámaras
        if wait:
            try:
                self._process.wait(CLOSE_S)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
            self.poll()

    def poll(self) -> None:
        """Si se cerró o se calibró. Se llama cada segundo."""
        if self._process is None:
            return
        self._watch_calibration()
        code = self._process.poll()
        if code is None:
            if self._closing_s is not None and self._clock() - self._closing_s > CLOSE_S:
                self._process.kill()
            return
        expected = self._closing_s is not None or code == 0
        self._process = self._closing_s = self._before = None
        if not expected:
            self.message = "El puntaje se cerró por un error. La Terminal de la app dice cuál."
        self._log("board_closed", code=code, expected=expected)

    def in_use(self) -> list[str]:
        """Las cámaras que tiene abiertas."""
        return self._cameras if self._process is not None else []

    def view(self) -> dict:
        status = "off" if self._process is None else "open" if self._closing_s is None else "closing"
        saved = self._saved_at()
        return {
            "status": status,
            "cameras": self._cameras,
            "calibration": [self._calibration(n, saved) for n in range(len(self._cameras))],
            "calibrating": self._before is not None,
            "message": self.message,
        }

    # --- por dentro ---

    def _calibration(self, n: int, saved: list[str | None]) -> str:
        if saved[n] is None:
            return "missing"
        return "ready" if self._calibrated.get(SECTIONS[n]) == [self._cameras[n], saved[n]] else "unknown"

    def _watch_calibration(self) -> None:
        saved = self._saved_at()
        for n, camera in enumerate(self._cameras):
            if saved[n] is not None and saved[n] != self._seen[n]:
                self._calibrated[SECTIONS[n]] = [camera, saved[n]]
                self._save()
                self._log("board_calibrated", slot=n + 1, camera=camera)
        self._seen = saved
        if self._before and all(saved[n] not in (None, self._before[n]) for n in range(len(self._cameras))):
            self._before = None

    def _saved_at(self) -> list[str | None]:
        try:
            data = tomllib.loads((self._folder / "settings.local.toml").read_text(encoding="utf-8"))
        except (OSError, ValueError):  # no existe o se está escribiendo
            return [None] * len(SECTIONS)
        found = [data.get(s) for s in SECTIONS]
        return [str(f.get("saved_at", "")) if isinstance(f, dict) and f.get("points_px") else None for f in found]

    def _load(self) -> tuple[list[str], dict]:
        try:
            data = json.loads(self._memory.read_text(encoding="utf-8"))
            cameras, calibrated = data["cameras"], data["calibrated"]
        except (OSError, ValueError, KeyError, TypeError):
            return [], {}
        self.arm = data.get("arm") if isinstance(data.get("arm"), str) else None
        ok = isinstance(cameras, list) and len(cameras) <= len(SECTIONS) and all(isinstance(c, str) for c in cameras)
        return (cameras, calibrated) if ok and isinstance(calibrated, dict) else ([], {})

    def _save(self) -> None:
        try:
            self._memory.parent.mkdir(parents=True, exist_ok=True)
            data = {"arm": self.arm, "cameras": self._cameras, "calibrated": self._calibrated}
            self._memory.write_text(json.dumps(data), encoding="utf-8")
        except OSError as exc:  # sin esto solo se vuelve a preguntar
            self._log("board_memory_failed", reason=repr(exc))
