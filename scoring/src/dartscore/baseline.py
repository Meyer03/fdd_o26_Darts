"""Línea base (S5): % de dardos que hubo que corregir a mano por partida, desde darts.jsonl.

Uso (desde scoring/):  PYTHONPATH=src .venv/bin/python -m dartscore.baseline logs/<sesión>/darts.jsonl
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

PCT_DECIMALS = 1


@dataclass(frozen=True)
class GameStats:
    game_index: int
    darts: int
    auto: int
    manual: int
    manual_pct: float


def manual_rate(events: list[dict]) -> list[GameStats]:
    """Dardos netos por partida: los dart_scored cuyo throw_id no se deshizo después."""
    games: list[list[dict]] = []
    undone: set[str] = set()
    for e in events:
        if e.get("event") == "game_started":
            games.append([])
        elif e.get("event") == "dart_scored" and games:
            games[-1].append(e)
        elif e.get("event") == "dart_undone":
            undone.add(e["throw_id"])
    out = []
    for i, darts in enumerate(games, start=1):
        net = [d for d in darts if d["throw_id"] not in undone]
        manual = sum(d["origin"] == "manual" for d in net)
        pct = round(100 * manual / len(net), PCT_DECIMALS) if net else 0.0
        out.append(GameStats(i, len(net), len(net) - manual, manual, pct))
    return out


def main(argv: list[str]) -> int:
    total = [0, 0]
    for path in argv:
        events = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
        print(f"{path}")
        print("  partida  dardos  auto  manual  % manual")
        for g in manual_rate(events):
            print(f"  {g.game_index:7d}  {g.darts:6d}  {g.auto:4d}  {g.manual:6d}  {g.manual_pct:8.1f}")
            total[0] += g.darts
            total[1] += g.manual
    if total[0]:
        print(f"Total: {total[0]} dardos, {total[1]} a mano = {100 * total[1] / total[0]:.1f} %")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
