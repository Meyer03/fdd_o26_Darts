"""Modo grabación de desarrollo: landmarks crudos de todos los frames en `recording.jsonl`.

Sirve para ajustar y reproducir sin conexión el detector de lanzamientos (coach/AGENTS.md C1/C2).
Nunca se guarda video ni imágenes, y solo alias de jugador (jamás nombres reales).

Líneas del stream `recording` (además de los campos comunes del logger):
- `recording_start`: `player_id`.
- `frames`: `width`, `height`, `frames` = lista de `{"t_capture_ms", "landmarks"}` (33x5), un bloque
  de ~1 s de capturas por línea; nunca una escritura por frame (principios §1).
- `throw_mark`: `t_capture_ms` (tecla `L`: "acabo de lanzar").
- `recording_stop`: `frames`, `marks` de ese tramo de grabación.

Precisión: float32, la precisión nativa de MediaPipe. Cada valor se escribe con la representación
decimal más corta que vuelve exactamente al mismo float32 (p. ej. `0.1`, no `0.10000000149011612`),
así 5 min a 30 fps caben en un fixture razonable. `load_recording` reconstruye exactamente lo vivo:
`cargado == original.astype(float32).astype(float64)`. Los valores no finitos (`inf`) se escriben
como `null` y vuelven como NaN (las salidas de MediaPipe son finitas).

Una marca `throw_mark` es el `t_capture_ms` del último frame procesado cuando se atendió `L`: queda
a la altura de la suelta o después. Con un operador solo (el mismo jugador lanza y pulsa `L`) se
observó un retraso de 1–2 s (grabación 20261204-104827). Quien la use para el detector debe
comparar con una ventana asimétrica, nunca por igualdad (ver `replay.py`: pico en
[marca − max_lag, marca + tolerancia]). La marca se
escribe de inmediato y los frames van en búfer, así que en el archivo puede aparecer ANTES del bloque
`frames` que contiene su instante; `load_recording` lo maneja.

Un archivo = una grabación continua; para varias, un archivo por grabación.
"""

import gzip
import json
from pathlib import Path

import numpy as np

from coach.types import FrameSample

BLOCK_MS = 1000  # duración de capturas de un bloque `frames`
N_LANDMARKS = 33
N_COLUMNS = 5  # x, y, z, visibility, presence


def _compact(landmarks: np.ndarray) -> list[list[float]]:
    """Copia (33,5) como float32 → listas de float cuyo repr es el más corto que redondea a float32."""
    flat = np.asarray(landmarks, dtype=np.float32).ravel()
    values = [float(str(v)) for v in flat]  # 'nan' → NaN; el logger lo escribe como null
    return [values[i : i + N_COLUMNS] for i in range(0, len(values), N_COLUMNS)]


class Recorder:
    """Acumula frames en memoria y los emite en bloques de ~1 s al stream `recording`."""

    def __init__(self, session):
        self._session = session
        self._recording = False
        self._pending: list[dict] = []
        self._pending_size: tuple[int, int] | None = None
        self.frames_recorded = 0  # del tramo actual (o del último, tras apagar)
        self.marks_recorded = 0

    @property
    def recording(self) -> bool:
        return self._recording

    def toggle(self, *, player_id: str | None = None) -> bool:
        """Enciende o apaga; devuelve el nuevo estado. Apagar emite el bloque pendiente primero."""
        if not self._recording:
            self._recording = True
            self.frames_recorded = 0
            self.marks_recorded = 0
            self._session.emit("recording", "recording_start", player_id=player_id)
            return True
        self.flush()
        self._recording = False
        self._session.emit("recording", "recording_stop", frames=self.frames_recorded, marks=self.marks_recorded)
        return False

    def add(self, s: FrameSample) -> None:
        """Guarda una copia del frame; sin efecto si no se graba."""
        if not self._recording:
            return
        size = (s.width, s.height)
        if self._pending:
            too_long = s.t_capture_ms - self._pending[0]["t_capture_ms"] >= BLOCK_MS
            if too_long or size != self._pending_size:
                self.flush()
        self._pending_size = size
        self._pending.append({"t_capture_ms": int(s.t_capture_ms), "landmarks": _compact(s.landmarks)})
        self.frames_recorded += 1

    def mark(self, t_capture_ms: int) -> None:
        """Marca de lanzamiento en la base de tiempo de captura; sin efecto si no se graba."""
        if not self._recording:
            return
        self._session.emit("recording", "throw_mark", t_capture_ms=int(t_capture_ms))
        self.marks_recorded += 1

    def flush(self) -> None:
        """Emite ya el bloque pendiente (una sola línea); no hace nada si está vacío."""
        if not self._pending:
            return
        width, height = self._pending_size
        frames, self._pending, self._pending_size = self._pending, [], None
        self._session.emit("recording", "frames", width=width, height=height, frames=frames)


def _open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def _parse_block(rec: dict) -> list[FrameSample]:
    width, height = int(rec["width"]), int(rec["height"])
    out = []
    for f in rec["frames"]:
        lm = np.array(f["landmarks"], dtype=np.float32)  # null → NaN
        if lm.shape != (N_LANDMARKS, N_COLUMNS):
            raise ValueError(f"landmarks con forma {lm.shape}, se esperaba {(N_LANDMARKS, N_COLUMNS)}")
        out.append(FrameSample(int(f["t_capture_ms"]), width, height, lm.astype(np.float64)))
    return out


def load_recording(path: Path) -> tuple[list[FrameSample], list[int]]:
    """Lee un `recording.jsonl` (o `.jsonl.gz`): (frames en orden, marcas `L` en orden).

    Ignora otros eventos. Una línea mal formada lanza ValueError con su número de línea, y un
    segundo `recording_start` también (un archivo = una grabación continua; sin ninguno, carga igual).
    """
    path = Path(path)
    frames: list[FrameSample] = []
    marks: list[int] = []
    started = False
    with _open_text(path) as f:
        for n, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if not isinstance(rec, dict):
                    raise ValueError("la línea no es un objeto JSON")
                event = rec.get("event")
                if event == "recording_start":
                    if started:
                        raise ValueError("segundo recording_start: un archivo debe tener una sola grabación")
                    started = True
                elif event == "frames":
                    frames.extend(_parse_block(rec))
                elif event == "throw_mark":
                    marks.append(int(rec["t_capture_ms"]))
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path.name}: línea {n} mal formada: {exc!r}") from exc
    return frames, marks
