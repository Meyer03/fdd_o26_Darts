"""Rondas cuando el puntaje está abierto: las marcan los dardos, no los gestos.

Un tiro del brazo solo se muestra si es de un dardo; los demás movimientos no cuentan. La ronda se llena con tres
dardos (o al pasarse o cerrar en 501). Desde ahí no entra ninguno hasta que se sacan o se pasa a la siguiente en la
página de control: la mano que los saca a veces parece otro dardo. Sin cámara, archivos ni reloj, como `rounds.py`.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from dartapp.analyze import ThrowView
from dartapp.dartboard import START_SCORE, points_of, sector_at, turn_501
from dartapp.rounds import ARM_NOT_SEEN, Pairing, is_filler, is_hit, totals
from dartapp.training import DARTS_PER_ROUND, TARGETS, summarize
from dartapp.types import Impact, Refused

MODES = ("routine", "free", "501")
KEEP_THROWS_MS = 10_000  # un dardo puede tardar en anotarse: su tiro lo espera
FAR_MM = 400
NEVER = -(10**12)


@dataclass(eq=False)
class Slot:
    dart: Impact | None  # None: `scoring/` lo deshizo y puede volver a anotarlo
    throw_id: str | None = None
    view: ThrowView | None = None
    t_release_ms: int | None = None
    told: bool = False  # ya se anunció de qué tiro es
    corrected: bool = False  # `scoring/` lo volvió a anotar
    seen: Impact | None = None  # como lo anotó `scoring/`
    fixed: dict | None = None  # lo que se corrigió en la página


@dataclass(eq=False)
class Round:
    round_id: str
    number: int
    target: str | None
    all_slots: list[Slot] = field(default_factory=list)
    closed_ms: int | None = None
    start: int = START_SCORE  # 501: lo que quedaba al empezar
    left: int = START_SCORE
    outcome: str | None = None  # "bust" | "checkout"

    @property
    def slots(self) -> list[Slot]:
        return [s for s in self.all_slots if s.dart is not None]

    @property
    def complete(self) -> bool:
        return len(self.slots) >= DARTS_PER_ROUND or (self.outcome is not None and bool(self.slots))

    @property
    def hits(self) -> int | None:
        return None if self.target is None else sum(is_hit(self.target, s.dart.sector) for s in self.slots)


class DartRounds:
    def __init__(self, mode: str, live_cfg: dict, prefix: str = "r"):
        if mode not in MODES:
            raise ValueError(f"modo desconocido: {mode!r}")
        self.mode, self._cfg, self._prefix = mode, live_cfg, prefix
        self.rounds: list[Round] = []
        self._throws: list[Slot] = []  # tiros del brazo que aún no son de ningún dardo
        self._vacated: dict[int, list[Slot]] = {}  # hora de detección de un dardo deshecho -> sus lugares
        self._ignored: list[Impact] = []  # por anunciar
        self._extra = 0  # dardos que llegaron con la ronda llena
        self._changed_ms = 0
        self._ended = False
        self._held = False  # se volvió a la última ronda para corregirla: no se va sola
        self._touched_ms = NEVER  # cuándo se corrigió la última ronda desde la página
        self._removed: list[Impact] = []  # quitados en la página, como los anotó `scoring/`
        self._added = 0

    # --- lo que pasa ---

    def add_throw(self, throw_id: str, view: ThrowView, t_release_ms: int, now: int) -> None:
        """El dardo pudo verse antes que el tiro: entonces se une ya. Si no, el tiro espera."""
        throw = Slot(None, throw_id, view, t_release_ms)
        for slot in (s for r in self.rounds[-2:] for s in r.slots):
            if slot.view is None and not slot.told and self._fits(throw, slot.dart):
                self._join(slot, throw)
                self._changed_ms = now
                return
        self._throws = [t for t in self._throws if now - t.t_release_ms <= KEEP_THROWS_MS] + [throw]

    def add_darts(self, impacts: Sequence[Impact], now: int) -> None:
        for dart in sorted(impacts, key=lambda d: d.detected_t_mono_ms):
            self._add_dart(dart, now)
            self._score()  # en 501, pasarse cierra la ronda antes del siguiente dardo

    def undo(self, ids: Sequence[str], now: int) -> None:
        for slot in (s for r in self.rounds for s in r.slots):
            if slot.dart.throw_id in ids:
                self._vacated.setdefault(slot.dart.detected_t_mono_ms, []).append(slot)
                slot.dart = None
                self._changed_ms = now
        self._score()

    def takeout(self, t_ms: int, now: int) -> None:
        """Se sacaron los dardos. Uno que cayó después ya es de la ronda que sigue."""
        last = self.rounds[-1] if self.rounds else None
        if last and last.closed_ms is None and last.slots and last.slots[0].dart.detected_t_mono_ms <= t_ms:
            last.closed_ms = now

    def next_round(self, now: int) -> bool:
        """Cierra la ronda y muestra ya la que sigue; `False` si no hay nada que cerrar."""
        last = self.rounds[-1] if self.rounds else None
        if last is None or self._shown(now) is None or self._done:
            return False
        last.closed_ms = min(last.closed_ms or now, now - self._review_ms)
        self._held, self._touched_ms = False, NEVER
        return True

    def finish(self, now: int) -> None:
        self._ended, self._held = True, False

    def reopen(self, now: int) -> None:
        """Vuelve del resumen a la última ronda, que se queda a la vista hasta que se corrija o se siga."""
        self._ended, self._held = False, True

    def tick(self, now: int) -> list[Pairing]:
        """Los dardos que ya tienen tiro, o que ya esperaron bastante por él."""
        told = [Pairing(None, None, d, "ignored", None) for d in self._ignored]
        self._ignored = []
        for r in self.rounds[-2:]:
            for s in r.slots:
                t = s.dart.detected_t_mono_ms
                if s.told or (s.view is None and now - t < self._cfg["hold_ms"]):
                    continue
                s.told = True
                dt = None if s.t_release_ms is None else t - s.t_release_ms
                how = "corrected" if s.corrected else "time" if s.view else "late"
                told.append(Pairing(r.round_id, s.throw_id, s.dart, how, dt))
        return told

    # --- corregir desde la página ---

    def fix(self, dart_id: str, x: float | None, y: float | None, now: int) -> Impact:
        """Ese dardo cayó en otro lado; sin posición = fuera."""
        slot, slot_fixed = self._find(dart_id), _placed(x, y)
        slot.dart, slot.fixed = replace(slot.dart, **slot_fixed), slot_fixed
        self._touch(slot, now)
        return slot.dart

    def add(self, x: float | None, y: float | None, now: int, round_id: str | None = None) -> Impact:
        """Un dardo que la cámara no vio, en esa ronda o en la que está a la vista."""
        shown = self._shown(now)
        if round_id is not None:
            shown = next((r for r in self.rounds if r.round_id == round_id), None)
            if shown is None:
                raise Refused("Esa ronda ya no está.")
        if shown is not None and shown.complete:
            raise Refused("Esa ronda ya tiene sus 3 dardos.")
        if self._done:
            raise Refused("La práctica ya terminó.")
        self._added += 1
        dart = Impact(f"{self._prefix}-a{self._added}", "jugador_1", now, confidence=None, **_placed(x, y))
        slot = Slot(dart, told=True)
        (shown or self._open_round()).all_slots.append(slot)
        self._touch(slot, now)
        return dart

    def remove(self, dart_id: str, now: int) -> None:
        """Eso no era un dardo."""
        slot = self._find(dart_id)
        if slot.seen is not None:
            self._removed.append(slot.seen)
        slot.dart = None
        self._touch(slot, now)

    # --- lo que se ve ---

    @property
    def _review_ms(self) -> int:
        return int(self._cfg["review_s"] * 1000)

    @property
    def over(self) -> bool:
        return self._done

    @property
    def open(self) -> bool:
        """La última ronda tiene dardos y nadie ha dicho que se sacaron."""
        return bool(self.rounds and self.rounds[-1].slots and self.rounds[-1].closed_ms is None)

    @property
    def _done(self) -> bool:
        """Ya no entran más dardos."""
        last = self.rounds[-1] if self.rounds else None
        if self._ended or last is None:
            return self._ended
        if self.mode == "501":
            return any(r.outcome == "checkout" for r in self.rounds)
        return self.mode == "routine" and len(self.rounds) == len(TARGETS) and (last.complete or last.closed_ms is not None)

    def finished(self, now: int) -> bool:
        """Terminar es inmediato; al acabar solo, hay tiempo para ver el último dardo y corregirlo."""
        waited = now - self._changed_ms > self._cfg["summary_delay_s"] * 1000
        return self._ended or (self._done and waited and not self._held)

    def shown_views(self, now: int) -> list[ThrowView]:
        shown = self._shown(now)
        return [s.view for s in shown.slots if s.view] if shown else []

    def all_views(self) -> list[ThrowView]:
        return [s.view for r in self.rounds for s in r.slots if s.view]

    def snapshot(self, now: int) -> dict:
        shown, finished, routine = self._shown(now), self.finished(now), self.mode == "routine"
        last = self.rounds[-1] if self.rounds else None
        reused = last is not None and not last.slots  # se quedó sin dardos: el siguiente entra ahí
        number = shown.number if shown else len(self.rounds) + (0 if reused else 1)
        if routine:
            number = min(number, len(TARGETS))
        complete = shown is not None and (shown.complete or shown.closed_ms is not None)
        return {
            "mode": self.mode,
            "by_darts": True,
            "round_id": shown.round_id if shown else None,
            "round_number": number,
            "rounds_total": len(TARGETS) if routine else None,
            "target": TARGETS[number - 1] if routine else None,
            "next_target": TARGETS[number] if routine and complete and number < len(TARGETS) else None,
            "complete": complete,
            "can_add": not self._done and not (shown and shown.complete),
            "extra": self._extra if complete and shown.closed_ms is None else 0,
            "hits": shown.hits if shown else None,
            "darts_known": len(shown.slots) if shown else 0,
            "points": sum(s.dart.points for s in shown.slots) if shown else 0,
            "remaining": (shown.left if shown else last.left if last else START_SCORE) if self.mode == "501" else None,
            "outcome": shown.outcome if shown else None,
            "slots": [self._slot(s, shown.target) for s in shown.slots] if shown else [],
            "unmarked": [],
            "over": self._done,
            "finished": finished,
            "summary": self._summary() if finished else None,
        }

    def _slot(self, s: Slot, target: str | None) -> dict:
        v, d = s.view, s.dart
        return {
            "throw_id": s.throw_id,
            "ok": v is not None and v.ok,
            "reason": ARM_NOT_SEEN if v is None else v.reason,
            "metrics": v.metrics if v else None,
            "figure": v.figure if v else None,
            "dart": {
                "id": d.throw_id,
                "sector": d.sector,
                "x": d.board_x_mm,
                "y": d.board_y_mm,
                "hit": is_hit(target, d.sector),
                "unsure": is_filler(d),
            },
            "dart_missing": False,
        }

    def _summary(self) -> dict:
        played = [r for r in self.rounds if r.slots]
        rows = [(r.target, [s.view.metrics for s in r.slots if s.view], r.hits or 0, len(r.slots)) for r in played]
        return {
            **summarize(rows),
            **totals([[s.dart for s in r.slots] for r in played]),
            "remaining": played[-1].left if self.mode == "501" and played else None,
            "won": any(r.outcome == "checkout" for r in played),
        }

    # --- por dentro ---

    def _touch(self, slot: Slot, now: int) -> None:
        """Se corrigió algo desde la página. Si fue en la última ronda, se queda un momento más a la vista."""
        self._changed_ms = now
        if slot in self.rounds[-1].slots:
            self._touched_ms = now
        self._held = False
        self._score()

    def _fits(self, throw: Slot, dart: Impact) -> bool:
        return self._cfg["pair_min_ms"] <= dart.detected_t_mono_ms - throw.t_release_ms <= self._cfg["pair_max_ms"]

    def _join(self, slot: Slot, throw: Slot) -> None:
        slot.throw_id, slot.view, slot.t_release_ms = throw.throw_id, throw.view, throw.t_release_ms

    def _add_dart(self, dart: Impact, now: int) -> None:
        if places := self._vacated.get(dart.detected_t_mono_ms):  # se corrigió en la ventana de `scoring/`
            self._put_back(places.pop(0), dart)
            self._changed_ms = now
            return
        if any(d.detected_t_mono_ms == dart.detected_t_mono_ms and _same(d, dart) for d in self._removed):
            self._ignored.append(dart)  # corregir otro en `scoring/` vuelve a anotar este, que ya se quitó aquí
            return
        if is_filler(dart):
            # Lo anota `scoring/` al sacar los dardos: completa la ronda que se acaba de cerrar, nunca abre otra.
            last = self.rounds[-1] if self.rounds else None
            if last is not None and last.slots and not last.complete and not self._done:
                last.all_slots.append(Slot(dart, seen=dart))
                self._changed_ms = now
            else:
                self._ignored.append(dart)
            return
        if self._done or self._full:
            self._ignored.append(dart)
            self._extra += 1
            return
        self._extra, self._held = 0, False
        slot = Slot(dart, seen=dart)
        fitting = [t for t in self._throws if self._fits(t, dart)]
        if fitting:
            throw = max(fitting, key=lambda t: t.t_release_ms)
            self._throws.remove(throw)
            self._join(slot, throw)
        self._open_round().all_slots.append(slot)
        self._changed_ms = now

    @property
    def _full(self) -> bool:
        """Con sus dardos, y siguen clavados."""
        last = self.rounds[-1] if self.rounds else None
        return last is not None and last.complete and last.closed_ms is None

    def _put_back(self, slot: Slot, dart: Impact) -> None:
        """Corregir uno en `scoring/` vuelve a anotar también los que siguen: esos conservan lo corregido aquí."""
        if slot.seen is None or not _same(slot.seen, dart):
            slot.fixed = None
        slot.seen, slot.corrected, slot.told = dart, True, False
        slot.dart = replace(dart, **slot.fixed) if slot.fixed else dart

    def _open_round(self) -> Round:
        """La ronda que recibe el siguiente dardo."""
        last = self.rounds[-1] if self.rounds else None
        if last is not None and not last.complete and last.closed_ms is None:
            return last
        if last is not None and not last.slots:  # se quedó vacía al quitar sus dardos: se vuelve a usar
            last.closed_ms = None
            return last
        number = len(self.rounds) + 1
        target = TARGETS[number - 1] if self.mode == "routine" else None
        self.rounds.append(Round(f"{self._prefix}-{number}", number, target))
        return self.rounds[-1]

    def _score(self) -> None:
        """Corregir un dardo cambia su ronda y todas las que siguen."""
        if self.mode != "501":
            return
        left = START_SCORE
        for r in self.rounds:
            r.start = left
            r.left, r.outcome = turn_501(left, [s.dart.sector for s in r.slots])
            left = r.left

    def _shown(self, now: int) -> Round | None:
        """La última ronda, hasta un momento después de sacar los dardos. `None`: la que sigue aún no tiene dardos."""
        last = next((r for r in reversed(self.rounds) if r.slots), None)
        if last is None or self._done or self._held or last.closed_ms is None:
            return last
        return last if now - max(last.closed_ms, self._touched_ms) < self._review_ms else None

    def _find(self, dart_id: str) -> Slot:
        found = next((s for r in self.rounds for s in r.slots if s.dart.throw_id == dart_id), None)
        if found is None:
            raise Refused("Ese dardo ya no está.")
        return found


def _same(a: Impact, b: Impact) -> bool:
    return (a.sector, a.board_x_mm, a.board_y_mm) == (b.sector, b.board_x_mm, b.board_y_mm)


def _placed(x: float | None, y: float | None) -> dict:
    if x is None and y is None:
        sector, source = "0", "clicked"
    else:
        for v in (x, y):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not abs(v) <= FAR_MM:
                raise ValueError(f"posición no válida: {v!r}")
        x, y = float(x), float(y)
        sector, source = sector_at(x, y), "clicked"
    return {"board_x_mm": x, "board_y_mm": y, "position_source": source, "sector": sector, "points": points_of(sector)}
