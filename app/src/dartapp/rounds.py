"""Rondas en vivo: junta cada tiro (cámara del brazo) con su dardo (`scoring/`). Sin cámara, archivos ni reloj.

Una ronda tiene tres lugares. Cada lugar puede tener el tiro, el dardo o los dos: si una cámara no vio algo,
la ronda sigue. Los tiempos son del reloj monotónico, el mismo en los dos programas.
"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

from dartapp.analyze import ThrowView
from dartapp.training import DARTS_PER_ROUND, TARGETS, summarize
from dartapp.types import Impact

_BULL = ("25", "50")
ARM_NOT_SEEN = "No vi tu brazo"


def is_hit(target: str | None, sector: str) -> bool:
    return sector in _BULL if target == "BULL" else sector == target


def is_filler(dart: Impact) -> bool:
    """Un "fuera" sin posición: `scoring/` lo anota solo al sacar los dardos, para cerrar su turno de 501.

    Puede ser un dardo que no vio o uno que nadie lanzó, así que no prueba nada por sí mismo.
    """
    return dart.position_source == "none"


def totals(rounds: Sequence[Sequence[Impact]]) -> dict:
    """Lo que el resumen dice de los dardos: cuántos, dónde cayeron y los números más repetidos."""
    darts = [d for r in rounds for d in r]
    numbers = Counter(d.sector.lstrip("SDT") for d in darts if d.sector != "0")
    return {
        "rounds": len(rounds),
        "darts": len(darts),
        "points": sum(d.points for d in darts),
        "remaining": None,
        "won": False,
        "top": ["Bull" if n in _BULL else n for n, _ in numbers.most_common(3)],
        "heat": [[d.board_x_mm, d.board_y_mm] for d in darts if d.board_x_mm is not None],
    }


@dataclass(eq=False)
class Slot:
    throw_id: str | None = None
    view: ThrowView | None = None
    t_release_ms: int | None = None
    dart: Impact | None = None

    @property
    def used(self) -> bool:
        return self.view is not None or self.dart is not None


@dataclass(eq=False)
class Round:
    round_id: str
    number: int
    target: str | None
    all_slots: list[Slot] = field(default_factory=list)  # incluye los que una corrección dejó vacíos
    marked: int | None = None  # aciertos puestos a mano

    @property
    def slots(self) -> list[Slot]:
        return [s for s in self.all_slots if s.used]

    @property
    def complete(self) -> bool:
        return len(self.slots) >= DARTS_PER_ROUND

    @property
    def _seen(self) -> list[Impact]:
        return [s.dart for s in self.slots if s.dart is not None and not is_filler(s.dart)]

    @property
    def uncertain(self) -> bool:
        """Hay algún dardo que nadie vio caer: los aciertos se preguntan."""
        return len(self._seen) < len(self.slots)

    @property
    def darts_known(self) -> int:
        """De cuántos dardos hablan los aciertos: los vistos, o todos si se marcó a mano."""
        return DARTS_PER_ROUND if self.uncertain and self.marked is not None else len(self._seen)

    @property
    def hits(self) -> int | None:
        """Lo marcado a mano si algún dardo no se vio; si no, los sectores. `None` si no hay cómo saberlo."""
        if self.target is None:
            return None
        if self.uncertain and self.marked is not None:
            return self.marked
        return sum(is_hit(self.target, d.sector) for d in self._seen) if self._seen else None


@dataclass(frozen=True)
class Pairing:
    round_id: str | None  # None: el dardo no cuenta
    throw_id: str | None  # None: el brazo no se vio
    impact: Impact
    how: str  # "time" | "late" | "corrected" | "ignored"
    dt_ms: int | None  # de soltar a detectar


class LiveRounds:
    def __init__(self, mode: str, live_cfg: dict, prefix: str = "r"):
        if mode not in ("routine", "free"):
            raise ValueError(f"modo desconocido: {mode!r}")
        self.mode, self._cfg, self._prefix = mode, live_cfg, prefix
        self.rounds: list[Round] = []
        self._waiting: list[Impact] = []  # dardos que aún no son de ningún lugar
        self._vacated: dict[int, Slot] = {}  # hora de detección de un dardo deshecho -> su lugar
        self._changed_ms = 0
        self._ended = False

    # --- lo que pasa ---

    def add_throw(self, throw_id: str, view: ThrowView, t_release_ms: int, now: int) -> Round | None:
        """Pone el tiro en la ronda y la devuelve. `None` si la rutina ya no admite más."""
        current = self._open_round()
        if current is None:
            return None
        current.all_slots.append(Slot(throw_id, view, t_release_ms))
        self._changed_ms = now
        return current

    def add_darts(self, impacts: Sequence[Impact], now: int) -> None:
        self._waiting.extend(impacts)

    def undo(self, ids: Sequence[str], now: int) -> None:
        for dart_id in ids:
            self._waiting = [d for d in self._waiting if d.throw_id != dart_id]
            for slot in (s for r in self.rounds for s in r.all_slots):
                if slot.dart is not None and slot.dart.throw_id == dart_id:
                    self._vacated[slot.dart.detected_t_mono_ms] = slot
                    slot.dart = None
                    self._changed_ms = now

    def tick(self, now: int) -> list[Pairing]:
        """Coloca los dardos que ya se puedan colocar."""
        placed = []
        for dart in sorted(self._waiting, key=lambda d: d.detected_t_mono_ms):
            slot, how = self._place_for(dart, now)
            if how == "ignored":
                self._waiting.remove(dart)
                placed.append(Pairing(None, None, dart, how, None))
                continue
            if slot is None:
                continue
            slot.dart = dart
            self._waiting.remove(dart)
            self._changed_ms = now
            owner = next(r for r in self.rounds if slot in r.all_slots)
            dt = None if slot.t_release_ms is None else dart.detected_t_mono_ms - slot.t_release_ms
            placed.append(Pairing(owner.round_id, slot.throw_id, dart, how, dt))
        return placed

    def drop(self, throw_id: str, now: int) -> bool:
        """Quita un tiro que no lo era; `False` si ya no está. Si tiene dardo, el dardo se queda."""
        for r in self.rounds:
            for slot in r.slots:
                if slot.view is not None and slot.throw_id == throw_id:
                    slot.throw_id = slot.view = slot.t_release_ms = None
                    r.marked = None  # se marcaron contando ese tiro
                    self._changed_ms = now
                    return True
        return False

    def finish(self, now: int) -> None:
        self._ended = True

    def set_hits(self, round_id: str, hits: int) -> None:
        r = self._find(round_id)
        if r.target is None or not r.complete or not r.uncertain:
            raise ValueError("esa ronda no espera aciertos")
        if type(hits) is not int or not 0 <= hits <= DARTS_PER_ROUND:
            raise ValueError(f"aciertos fuera de 0 a {DARTS_PER_ROUND}")
        r.marked = hits

    # --- lo que se ve ---

    def hits_of(self, round_id: str) -> int | None:
        return self._find(round_id).hits

    def shown_views(self, now: int = 0) -> list[ThrowView]:
        shown = self._shown()
        return [s.view for s in shown.slots if s.view is not None] if shown else []

    def all_views(self) -> list[ThrowView]:
        return [s.view for r in self.rounds for s in r.slots if s.view is not None]

    def finished(self, now: int) -> bool:
        """Con la última ronda completa y tiempo para alcanzar a ver el último dardo."""
        done = self.mode == "routine" and len(self.rounds) == len(TARGETS) and self.rounds[-1].complete
        return self._ended or done and now - self._changed_ms > self._cfg["summary_delay_s"] * 1000

    def snapshot(self, now: int) -> dict:
        shown, finished = self._shown(), self.finished(now)
        routine = self.mode == "routine"
        number = shown.number if shown else 1
        complete = shown is not None and shown.complete
        more = routine and complete and number < len(TARGETS)
        return {
            "mode": self.mode,
            "by_darts": False,
            "can_add": False,
            "points": None,
            "remaining": None,
            "outcome": None,
            "round_id": shown.round_id if shown else None,
            "round_number": number,
            "rounds_total": len(TARGETS) if routine else None,
            "target": TARGETS[number - 1] if routine else None,
            "next_target": TARGETS[number] if more else None,
            "complete": complete,
            "hits": shown.hits if shown else None,
            "darts_known": shown.darts_known if shown else 0,
            "slots": [self._slot(s, shown.target, now) for s in shown.slots] if shown else [],
            "unmarked": [
                {"round_id": r.round_id, "round_number": r.number, "target": r.target}
                for r in self.rounds
                if r.target and r.complete and r.marked is None and r.uncertain and self._settled(r, now)
            ],
            "finished": finished,
            "summary": self._summary() if finished else None,
        }

    def _slot(self, s: Slot, target: str | None, now: int) -> dict:
        v, d = s.view, s.dart
        return {
            "throw_id": s.throw_id,
            "ok": v is not None and v.ok,
            "reason": ARM_NOT_SEEN if v is None else v.reason,
            "metrics": v.metrics if v else None,
            "figure": v.figure if v else None,
            "dart": None
            if d is None
            else {"id": d.throw_id, "unsure": is_filler(d), "sector": d.sector, "x": d.board_x_mm, "y": d.board_y_mm, "hit": is_hit(target, d.sector)},
            "dart_missing": d is None and self._expired(s, now),
        }

    def _summary(self) -> dict:
        rows = [(r.target, [s.view.metrics for s in r.slots if s.view], r.hits or 0, r.darts_known) for r in self.rounds]
        return {**summarize(rows), **totals([[s.dart for s in r.slots if s.dart] for r in self.rounds if r.slots])}

    # --- por dentro ---

    def _find(self, round_id: str) -> Round:
        found = next((r for r in self.rounds if r.round_id == round_id), None)
        if found is None:
            raise ValueError("no conozco esa ronda")
        return found

    def _shown(self) -> Round | None:
        """La última ronda con algo; una que se quedó vacía por una corrección no se muestra."""
        return next((r for r in reversed(self.rounds) if r.slots), None)

    def _open_round(self) -> Round | None:
        """La ronda que recibe lo siguiente; crea otra si la última está llena."""
        if self._ended:
            return None
        if self.rounds and not self.rounds[-1].complete:
            return self.rounds[-1]
        if self.mode == "routine" and len(self.rounds) == len(TARGETS):
            return None
        number = len(self.rounds) + 1
        target = TARGETS[number - 1] if self.mode == "routine" else None
        self.rounds.append(Round(f"{self._prefix}-{number}", number, target))
        return self.rounds[-1]

    def _expired(self, s: Slot, now: int) -> bool:
        """Ya pasó el tiempo en que podía llegar el dardo de ese tiro."""
        return s.t_release_ms is None or now > s.t_release_ms + self._cfg["pair_max_ms"]

    def _settled(self, r: Round, now: int) -> bool:
        return all(s.dart is not None or self._expired(s, now) for s in r.slots)

    def _place_for(self, dart: Impact, now: int) -> tuple[Slot | None, str]:
        t = dart.detected_t_mono_ms
        vacated = self._vacated.get(t)
        if vacated is not None and vacated.dart is None:
            del self._vacated[t]
            return vacated, "corrected"
        lo, hi = self._cfg["pair_min_ms"], self._cfg["pair_max_ms"]
        possible = [
            s
            for r in self.rounds[-2:]
            for s in r.slots
            if s.dart is None and s.t_release_ms is not None and lo <= t - s.t_release_ms <= hi
        ]
        if possible:
            return max(possible, key=lambda s: s.t_release_ms), "time"
        if now - t < self._cfg["hold_ms"]:
            return None, ""  # su tiro puede estar por anunciarse
        # Uno que vio la cámara es de ahora; uno anotado después también puede ser de la ronda que acaba de cerrar.
        within = self.rounds[-1:] if dart.position_source == "detected" else self.rounds[:-3:-1]
        for r in within:
            for s in r.slots:
                if s.dart is None and self._expired(s, now):
                    return s, "late"
        if is_filler(dart):
            return None, "ignored"
        if self.rounds and self.rounds[-1].complete and any(s.dart is None for s in self.rounds[-1].slots):
            return None, ""  # el único lugar libre espera su propio dardo
        current = self._open_round()
        if current is None:
            return None, ""
        current.all_slots.append(Slot())
        return current.all_slots[-1], "late"
