"""Rutina de entrenamiento en memoria: qué toca, aciertos y resumen. Sin red, video ni reloj."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from dartapp.metrics import MAD_TO_SIGMA, METRIC_NAMES

DARTS_PER_ROUND = 3
TARGETS = ("T20", "T20", "T20", "BULL", "BULL", "BULL", "D20", "D16", "D8")
GROUPS = (("T20", ("T20",)), ("Bull", ("BULL",)), ("Dobles", ("D20", "D16", "D8")))


def summarize(rounds: Sequence[tuple[str, Sequence[dict[str, float] | None], int, int]]) -> dict:
    """Aciertos por grupo y cuánto varió cada medida. Cada ronda es (objetivo, medidas, aciertos, de cuántos dardos).

    Un dardo que nadie vio ni marcó no se suma: no es lo mismo no saber que fallar.
    """
    hits = []
    for label, targets in GROUPS:
        known = [(h, n) for target, _, h, n in rounds if target in targets]
        hits.append({"label": label, "hits": sum(h for h, _ in known), "darts": sum(n for _, n in known)})
    metrics = {}
    throws = [t for _, round_throws, _, _ in rounds for t in round_throws if t is not None]
    for name in METRIC_NAMES:
        values = np.array([t[name] for t in throws if np.isfinite(t.get(name, np.nan))])
        if values.size:
            median = float(np.median(values))
            spread = float(MAD_TO_SIGMA * np.median(np.abs(values - median)))
            metrics[name] = {"median": median, "spread": spread, "n": int(values.size)}
    return {"hits": hits, "metrics": metrics}


@dataclass
class _Round:
    round_id: str
    throws: list[dict[str, float] | None]  # medidas de cada tiro; None = no evaluado
    hits: int | None = None


class Training:
    def __init__(self):
        self._mode: str | None = None
        self._rounds: list[_Round] = []

    def start(self, mode: Literal["routine", "free"]) -> None:
        if mode not in ("routine", "free"):
            raise ValueError(f"modo desconocido: {mode!r}")
        self._mode, self._rounds = mode, []

    @property
    def _pending(self) -> _Round | None:
        """La ronda que espera sus aciertos (solo en la rutina)."""
        if self._mode == "routine" and self._rounds and self._rounds[-1].hits is None:
            return self._rounds[-1]
        return None

    @property
    def _finished(self) -> bool:
        return self._mode == "routine" and len(self._rounds) == len(TARGETS) and self._pending is None

    def add_round(self, round_id: str, throws: Sequence[dict[str, float] | None]) -> None:
        """Agrega la ronda. Si la anterior aún no tiene aciertos, la reemplaza: es el mismo objetivo."""
        if self._mode is None:
            raise ValueError("no se eligió rutina ni tiro libre")
        if self._finished:
            raise ValueError("la rutina ya terminó")
        if self._pending:
            self._rounds.pop()
        self._rounds.append(_Round(round_id, list(throws)))

    def set_hits(self, round_id: str, hits: int) -> None:
        pending = self._pending
        if pending is None or pending.round_id != round_id:
            raise ValueError("esa ronda no espera aciertos")
        if type(hits) is not int or not 0 <= hits <= DARTS_PER_ROUND:
            raise ValueError(f"aciertos fuera de 0 a {DARTS_PER_ROUND}")
        pending.hits = hits

    def snapshot(self) -> dict:
        routine = self._mode == "routine"
        pending, finished = self._pending, self._finished
        if not routine:
            number = len(self._rounds)
        else:
            number = min(len(self._rounds) + (pending is None), len(TARGETS))
        return {
            "mode": self._mode,
            "round_number": number,
            "rounds_total": len(TARGETS) if routine else None,
            "target": TARGETS[number - 1] if routine and not finished else None,
            "pending_round_id": pending.round_id if pending else None,
            "finished": finished,
            "summary": self._summary() if finished else None,
        }

    def _summary(self) -> dict:
        return summarize([(t, r.throws, r.hits, DARTS_PER_ROUND) for r, t in zip(self._rounds, TARGETS)])
