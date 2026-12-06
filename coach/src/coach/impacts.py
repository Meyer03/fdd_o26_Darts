"""Dardos de `scoring/`: lector del `darts.jsonl`, emparejamiento por tiempo y geometría (spec §14).

La única unión con `scoring/` son los archivos de `docs/2026-12-03-formato-eventos-dardos.md`;
aquí no se importa nada de esa carpeta.

- `DartFeed` sigue el archivo como un `tail -f` sin bloquear nunca y sin lanzar por el estado de los
  archivos; no escribe logs (los registra la app) ni empareja.
- `match_impact`, `usable_for_reference` y `distance_to_target` son funciones puras.
- `ImpactMatcher` empareja lanzamientos con dardos por `detected_t_mono_ms`, sin E/S ni reloj propio.
"""

import json
import math
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from coach.types import Impact

SCHEMA_VERSION = 1
POSITION_SOURCES = ("detected", "clicked", "segment_center", "none")
TRIPLE_RADIUS_MM = 103.0  # radio medio del anillo del triple desde el centro del bull
# Números de la diana en sentido horario desde arriba, vista de frente.
SEGMENTS = [20, 1, 18, 4, 13, 6, 10, 15, 2, 17, 3, 19, 7, 16, 8, 11, 14, 9, 12, 5]
SEGMENT_ANGLE_DEG = 18.0
TARGETS = ("bull", "T20", "T19")

STATE_NO_POINTER = "no_pointer"
STATE_NO_FILE = "no_file"
STATE_FOLLOWING = "following"


def _monotonic_ms() -> int:
    return time.monotonic_ns() // 1_000_000


# --- geometría y emparejamiento (puras) ---


def match_impact(t_release_ms: int, pending: list[Impact], used: set[str], min_ms: int, max_ms: int) -> Impact | None:
    """Primer dardo de `pending` no usado con `detected_t_mono_ms` en `[t + min_ms, t + max_ms]` (incluidos)."""
    for impact in pending:
        if impact.throw_id in used:
            continue
        if t_release_ms + min_ms <= impact.detected_t_mono_ms <= t_release_ms + max_ms:
            return impact
    return None


def usable_for_reference(impact: Impact, sources: list[str]) -> bool:
    return impact.position_source in sources


def _target_xy(target: str) -> tuple[float, float]:
    if target == "bull":
        return (0.0, 0.0)
    if target in TARGETS:  # "T20", "T19"
        angle = math.radians(90.0 - SEGMENT_ANGLE_DEG * SEGMENTS.index(int(target[1:])))
        return (TRIPLE_RADIUS_MM * math.cos(angle), TRIPLE_RADIUS_MM * math.sin(angle))
    raise ValueError(f"objetivo desconocido: {target!r}")


def distance_to_target(impact: Impact, target: Literal["bull", "T20", "T19"]) -> float | None:
    """Distancia en mm del impacto al centro del objetivo; None si el dardo no tiene posición."""
    tx, ty = _target_xy(target)
    if impact.board_x_mm is None or impact.board_y_mm is None:
        return None
    return math.hypot(impact.board_x_mm - tx, impact.board_y_mm - ty)


# --- lector ---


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


# --- emparejador ---


@dataclass(frozen=True)
class ImpactEvent:
    """Resultado de `ImpactMatcher.resolve`; `kind` dice qué campos importan.

    - "matched": `throw_id`, `impact`, `dt_ms`, `usable`, `distance_mm`, `draw`, `player_mismatch`, `player_id`.
    - "no_impact": `throw_id` y `reason` ("window_expired" | "undone").
    - "unmatched": `impact` y `age_ms` (dardo sin lanzamiento).
    - "undone": `impact_id` (el de scoring), `matched` y, si lo estaba, `throw_id`.
    """

    kind: Literal["matched", "no_impact", "unmatched", "undone"]
    throw_id: str | None = None
    impact: Impact | None = None
    impact_id: str | None = None
    dt_ms: int | None = None
    usable: bool | None = None
    distance_mm: float | None = None
    draw: bool = False
    player_mismatch: bool = False
    player_id: str | None = None
    reason: str | None = None
    age_ms: int | None = None
    matched: bool = False


class _Throw:
    def __init__(self, throw_id: str, player_id: str, t_release_ms: int):
        self.throw_id = throw_id
        self.player_id = player_id
        self.t_release_ms = t_release_ms
        self.impact: Impact | None = None
        self.drawn = False  # ya se le dibujó un impacto (como mucho uno por lanzamiento)
        self.reported = False  # ya salió algún resultado para él


class ImpactMatcher:
    """Empareja lanzamientos con dardos de `scoring/` por `detected_t_mono_ms`. Sin E/S ni reloj propio."""

    def __init__(self, *, min_ms: int, max_ms: int, usable_sources: list[str], target: str):
        _target_xy(target)  # falla pronto con un objetivo desconocido
        self._min_ms = min_ms
        self._max_ms = max_ms
        self._sources = list(usable_sources)
        self._target = target
        self._throws: list[_Throw] = []
        self._pending: list[Impact] = []
        self._seen: set[str] = set()
        self._undone: set[str] = set()  # ya deshechos: una relectura no los repite
        self._used: set[str] = set()
        self._queued: list[ImpactEvent] = []

    def set_target(self, target: str) -> None:
        """Cambia el objetivo de `distance_mm` (tecla T); lo valida como el constructor (`ValueError`)."""
        _target_xy(target)  # un objetivo desconocido no cambia el que había
        self._target = target

    def add_throw(self, throw_id: str, player_id: str, t_release_ms: int) -> None:
        self._throws.append(_Throw(throw_id, player_id, t_release_ms))

    def add_darts(self, impacts: list[Impact]) -> None:
        for impact in impacts:
            if impact.throw_id not in self._seen:
                self._seen.add(impact.throw_id)
                self._pending.append(impact)

    def undo(self, scoring_throw_ids: list[str]) -> None:
        for sid in scoring_throw_ids:
            if sid not in self._seen or sid in self._undone:
                continue
            self._undone.add(sid)
            owner = next((t for t in self._throws if t.impact is not None and t.impact.throw_id == sid), None)
            if owner is not None:
                owner.impact = None
                owner.reported = True  # el resultado "undone" ya informa que no tiene impacto
                self._used.discard(sid)
                self._queued.append(ImpactEvent("undone", impact_id=sid, matched=True, throw_id=owner.throw_id))
                self._queued.append(ImpactEvent("no_impact", throw_id=owner.throw_id, reason="undone"))
            else:
                self._pending = [i for i in self._pending if i.throw_id != sid]
                self._queued.append(ImpactEvent("undone", impact_id=sid, matched=False))

    def open_throws(self) -> list[str]:
        """Lanzamientos que aún no han emitido ningún resultado."""
        return [t.throw_id for t in self._throws if not t.reported]

    def resolve(self, now_ms: int) -> list[ImpactEvent]:
        events, self._queued = self._queued, []
        last = self._throws[-1] if self._throws else None
        for t in sorted((t for t in self._throws if t.impact is None), key=lambda t: t.t_release_ms):
            impact = match_impact(t.t_release_ms, self._pending, self._used, self._min_ms, self._max_ms)
            if impact is None:
                continue
            self._pending.remove(impact)
            self._used.add(impact.throw_id)
            t.impact = impact
            t.reported = True
            usable = usable_for_reference(impact, self._sources)
            draw = t is last and usable and now_ms <= t.t_release_ms + self._max_ms and not t.drawn
            t.drawn = t.drawn or draw
            events.append(
                ImpactEvent(
                    "matched",
                    throw_id=t.throw_id,
                    impact=impact,
                    dt_ms=impact.detected_t_mono_ms - t.t_release_ms,
                    usable=usable,
                    distance_mm=distance_to_target(impact, self._target),
                    draw=draw,
                    player_mismatch=impact.player != t.player_id,
                    player_id=t.player_id,
                )
            )
        for t in self._throws:
            if t.impact is None and not t.reported and now_ms > t.t_release_ms + self._max_ms:
                t.reported = True
                events.append(ImpactEvent("no_impact", throw_id=t.throw_id, reason="window_expired"))
        for impact in [i for i in self._pending if now_ms - i.detected_t_mono_ms > self._max_ms]:
            self._pending.remove(impact)
            events.append(ImpactEvent("unmatched", impact=impact, age_ms=now_ms - impact.detected_t_mono_ms))
        return events
