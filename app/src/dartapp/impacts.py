# Copiado de coach/src/coach/impacts.py (2026-12-15), solo el lector. Los cambios se hacen primero allá.
"""Dardos de `scoring/`: lector del `darts.jsonl` (formato: docs/2026-12-03-formato-eventos-dardos.md).

La única unión con `scoring/` son esos archivos; aquí no se importa nada de esa carpeta. `DartFeed` sigue el
archivo como un `tail -f`, sin bloquear nunca y sin lanzar por el estado de los archivos. No escribe logs.
"""

import json
import math
import os
import time
from collections.abc import Callable
from pathlib import Path

from dartapp.types import Impact

SCHEMA_VERSION = 1
POSITION_SOURCES = ("detected", "clicked", "segment_center", "none")

STATE_NO_POINTER = "no_pointer"
STATE_NO_FILE = "no_file"
STATE_FOLLOWING = "following"


def _monotonic_ms() -> int:
    return time.monotonic_ns() // 1_000_000


def _is_number(v) -> bool:
    """Número finito (JSON admite NaN e Infinity, que no valen); bool no cuenta."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    try:
        return math.isfinite(v)
    except OverflowError:  # entero demasiado grande para float
        return False


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _impact_from(obj: dict) -> Impact | str:
    """El `Impact` de un `dart_scored` válido, o el motivo (campo que falla) si no lo es."""
    for name, ok in (("throw_id", isinstance(obj.get("throw_id"), str)), ("player", isinstance(obj.get("player"), str)),
                     ("detected_t_mono_ms", _is_int(obj.get("detected_t_mono_ms"))),
                     ("position_source", obj.get("position_source") in POSITION_SOURCES),
                     ("sector", isinstance(obj.get("sector"), str)), ("points", _is_int(obj.get("points")))):
        if not ok:
            return f"campo {name} ausente o inválido"
    for name in ("board_x_mm", "board_y_mm", "confidence"):
        v = obj.get(name)  # una clave ausente cuenta como fallo: el contrato las trae siempre
        if name not in obj or not (v is None or _is_number(v)):
            return f"campo {name} ausente o inválido"
    return Impact(
        throw_id=obj["throw_id"],
        player=obj["player"],
        detected_t_mono_ms=obj["detected_t_mono_ms"],
        board_x_mm=None if obj["board_x_mm"] is None else float(obj["board_x_mm"]),
        board_y_mm=None if obj["board_y_mm"] is None else float(obj["board_y_mm"]),
        position_source=obj["position_source"],
        sector=obj["sector"],
        points=obj["points"],
        confidence=None if obj["confidence"] is None else float(obj["confidence"]),
    )


class DartFeed:
    """Sigue `darts.jsonl` de la sesión que indica el puntero; `poll()` nunca bloquea ni lanza por archivos."""

    def __init__(
        self,
        pointer_path: Path,
        *,
        pointer_poll_ms: int = 1000,
        clock: Callable[[], int] = _monotonic_ms,
    ):
        self._pointer_path = Path(pointer_path)
        self._pointer_poll_ms = pointer_poll_ms
        self._clock = clock
        self._last_pointer_ms: int | None = None
        self._darts_path: Path | None = None
        self._offset = 0
        self._lineno = 0
        self._pointer_error: str | None = None  # último motivo informado (se informa una vez por texto)
        self._file_error: str | None = None
        self._followed = False  # el archivo de la sesión actual ya se pudo leer alguna vez
        self.state = STATE_NO_POINTER
        self.session_id: str | None = None
        self.session_changes: list[dict] = []

    def poll(self) -> tuple[list[Impact], list[str], list[str]]:
        """(dardos nuevos, `throw_id` deshechos, motivos de rechazo) desde la llamada anterior."""
        self.session_changes = []
        impacts: list[Impact] = []
        undone: list[str] = []
        reasons: list[str] = []
        now = self._clock()
        if self._last_pointer_ms is None or now - self._last_pointer_ms >= self._pointer_poll_ms:
            self._last_pointer_ms = now
            self._read_pointer(reasons)
        if self._darts_path is not None:
            self._read_new_lines(impacts, undone, reasons)
        return impacts, undone, reasons

    def _report_once(self, attr: str, reason: str, reasons: list[str]) -> None:
        if getattr(self, attr) != reason:
            setattr(self, attr, reason)
            reasons.append(reason)

    def _read_pointer(self, reasons: list[str]) -> None:
        try:
            raw = self._pointer_path.read_bytes()
        except FileNotFoundError:
            if self._darts_path is None:
                self.state = STATE_NO_POINTER
            return  # ya siguiendo: se mantiene la sesión hasta que aparezca otro puntero
        except OSError as e:
            self._report_once("_pointer_error", f"puntero ilegible: {type(e).__name__}", reasons)
            return
        try:
            obj = json.loads(raw.decode("utf-8"))
            if not isinstance(obj, dict):
                raise ValueError("no es un objeto")
            if obj.get("schema_version") != SCHEMA_VERSION or not _is_int(obj.get("schema_version")):
                raise ValueError("schema_version distinto de 1")
            sid, darts_path = obj.get("session_id"), obj.get("darts_path")
            if not isinstance(sid, str) or not isinstance(darts_path, str) or not sid or not darts_path:
                raise ValueError("faltan session_id o darts_path")
        except ValueError as e:  # incluye JSONDecodeError y UnicodeDecodeError
            self._report_once("_pointer_error", f"puntero inválido: {e}", reasons)
            return
        self._pointer_error = None
        if sid != self.session_id:
            self.session_changes.append({"from": self.session_id, "to": sid, "darts_path": darts_path})
            self.session_id = sid
            self._darts_path = Path(darts_path)
            self._offset = 0
            self._lineno = 0
            self._file_error = None
            self._followed = False
            self.state = STATE_NO_FILE

    def _read_new_lines(self, impacts: list, undone: list, reasons: list) -> None:
        try:
            with open(self._darts_path, "rb") as f:
                size = os.fstat(f.fileno()).st_size
                if size < self._offset:
                    self._offset, self._lineno = 0, 0
                    reasons.append("archivo de dardos truncado o recreado: se relee desde el inicio")
                f.seek(self._offset)
                data = f.read()
        except (OSError, ValueError) as e:  # ValueError: ruta con byte nulo
            self.state = STATE_NO_FILE
            if self._followed or not isinstance(e, FileNotFoundError):
                # Que aún no exista es normal; que desaparezca o no se pueda leer, se informa una vez.
                self._report_once("_file_error", f"darts.jsonl ilegible: {type(e).__name__}", reasons)
            return
        self._file_error = None
        self._followed = True
        self.state = STATE_FOLLOWING
        end = data.rfind(b"\n")
        if end < 0:
            return  # ninguna línea completa todavía
        self._offset += end + 1
        for raw in data[: end + 1].split(b"\n")[:-1]:
            self._lineno += 1
            if not raw.strip():
                continue
            try:
                self._parse_line(raw, impacts, undone, reasons)
            except Exception as e:  # una línea patológica nunca debe costar las demás del bloque
                reasons.append(f"línea {self._lineno}: no se pudo interpretar ({type(e).__name__})")

    def _parse_line(self, raw: bytes, impacts: list, undone: list, reasons: list) -> None:
        where = f"línea {self._lineno}"
        try:
            obj = json.loads(raw.decode("utf-8"))
        except ValueError:  # UnicodeDecodeError y JSONDecodeError
            reasons.append(f"{where}: no es JSON UTF-8 válido")
            return
        if not isinstance(obj, dict):
            reasons.append(f"{where}: no es un objeto JSON")
            return
        if not _is_int(obj.get("schema_version")) or obj["schema_version"] != SCHEMA_VERSION:
            reasons.append(f"{where}: schema_version distinto de {SCHEMA_VERSION}")
            return
        event = obj.get("event")
        if event == "dart_scored":
            result = _impact_from(obj)
            if isinstance(result, str):
                reasons.append(f"{where}: {result}")
            else:
                impacts.append(result)
        elif event == "dart_undone":
            if isinstance(obj.get("throw_id"), str):
                undone.append(obj["throw_id"])
            else:
                reasons.append(f"{where}: campo throw_id ausente o inválido")
        # cualquier otro `event` se ignora (el formato puede crecer)
