"""Dardos falsos para probar la lectura de `scoring/` sin la app de `scoring/` (formato: docs/2026-12-03-formato-eventos-dardos.md).

Uso (con la app de `scoring/` apagada; esa carpeta está en `.gitignore`):
    cd coach && PYTHONPATH=src .venv/bin/python scripts/fake_darts.py ../scoring/logs

Escribe `<dir>/current_session.json` (atómico) y `<dir>/<sesión>/darts.jsonl`. Teclas (una pulsación):
    t  T20 cerca del centro del triple     s  S20 lejos del triple      m  fuera de la diana
    u  deshace el último dardo             n  sesión nueva              q  salir
Si stdin no es una terminal lee caracteres de la entrada (p. ej. `printf 'tsmu' | ...`).

Es el "otro lado" del contrato: no importa nada de `scoring/` ni de `coach.impacts`.
"""

import json
import os
import random
import sys
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path

START_SCORE = 501
PLAYER = "jugador_1"
TRIPLE_20_MM = (0.0, 103.0)
SINGLE_20_MM = (0.0, 140.0)
POSITION_SIGMA_MM = 3.0


def monotonic_ms() -> int:
    return time.monotonic_ns() // 1_000_000


class FakeScoring:
    """Escribe sesiones y dardos con reloj y RNG inyectables."""

    def __init__(
        self,
        out_dir: Path,
        *,
        clock: Callable[[], int] = monotonic_ms,
        rng: random.Random | None = None,
        now: Callable[[], datetime] = lambda: datetime.now().astimezone(),
    ):
        self.out_dir = Path(out_dir)
        self._clock = clock
        self._rng = rng or random.Random()
        self._now = now
        self.session_id: str | None = None
        self._last_stamp: datetime | None = None
        self.darts_path: Path | None = None
        self._count = 0
        self._remaining = START_SCORE
        self._last_dart: dict | None = None  # último dardo anotado y no deshecho

    # --- escritura ---

    def _common(self, event: str) -> dict:
        return {
            "schema_version": 1,
            "session_id": self.session_id,
            "ts": self._now().isoformat(timespec="milliseconds"),
            "t_mono_ms": self._clock(),
            "event": event,
        }

    def _append(self, record: dict) -> None:
        with open(self.darts_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()

    def new_session(self) -> str:
        """Sesión nueva (id distinto del anterior) con su `game_started`; el puntero se reemplaza atómicamente."""
        stamp = self._now().replace(microsecond=0)
        if self._last_stamp is not None:
            stamp = max(stamp, self._last_stamp + timedelta(seconds=1))
        self._last_stamp = stamp
        self.session_id = stamp.strftime("%Y%m%d-%H%M%S")
        session_dir = (self.out_dir / self.session_id).resolve()
        session_dir.mkdir(parents=True, exist_ok=True)
        self.darts_path = session_dir / "darts.jsonl"
        self.darts_path.touch()
        self._count, self._remaining, self._last_dart = 0, START_SCORE, None
        self._append({**self._common("game_started"), "players": [PLAYER], "start_score": START_SCORE})
        pointer = {
            "schema_version": 1,
            "session_id": self.session_id,
            "darts_path": str(self.darts_path),
            "started_at": stamp.isoformat(),
        }
        tmp = self.out_dir / "current_session.json.tmp"
        tmp.write_text(json.dumps(pointer), encoding="utf-8")
        os.replace(tmp, self.out_dir / "current_session.json")
        return self.session_id

    def dart(self, kind: str) -> dict:
        """Anota un dardo de tipo "t" (T20), "s" (S20) o "m" (fuera) y devuelve la línea escrita."""
        if self.session_id is None:
            self.new_session()
        if kind == "t":
            x, y = (round(c + self._rng.gauss(0, POSITION_SIGMA_MM), 2) for c in TRIPLE_20_MM)
            spec = ("T20", 20, 3, "detected", "auto", round(self._rng.uniform(0.85, 0.95), 2))
        elif kind == "s":
            x, y = (round(c + self._rng.gauss(0, POSITION_SIGMA_MM), 2) for c in SINGLE_20_MM)
            spec = ("S20", 20, 1, "detected", "auto", round(self._rng.uniform(0.85, 0.95), 2))
        elif kind == "m":
            x = y = None
            spec = ("0", 0, 0, "none", "manual", None)
        else:
            raise ValueError(f"tipo de dardo desconocido: {kind!r}")
        sector, segment, multiplier, source, origin, confidence = spec
        points = segment * multiplier
        self._count += 1
        bust = points > self._remaining
        if not bust:
            self._remaining -= points
        n = self._count
        record = {
            **self._common("dart_scored"),
            "throw_id": f"{self.session_id}-{n:04d}",
            "player": PLAYER,
            "turn": (n - 1) // 3 + 1,
            "dart_number": (n - 1) % 3 + 1,
            "board_x_mm": x,
            "board_y_mm": y,
            "position_source": source,
            "sector": sector,
            "segment": segment,
            "multiplier": multiplier,
            "points": points,
            "remaining_after": self._remaining,
            "bust": bust,
            "checkout": self._remaining == 0,
            "turn_over": n % 3 == 0,
            "confidence": confidence,
            "origin": origin,
            "detected_t_mono_ms": self._clock(),
        }
        self._append(record)
        self._last_dart = record
        return record

    def undo(self) -> dict | None:
        """Deshace el último dardo anotado; None si no hay ninguno."""
        last = self._last_dart
        if last is None:
            return None
        record = {
            **self._common("dart_undone"),
            "throw_id": last["throw_id"],
            "player": last["player"],
            "turn": last["turn"],
            "dart_number": last["dart_number"],
        }
        self._append(record)
        self._last_dart = None
        return record


def run_keys(fake: FakeScoring, keys, out=print) -> None:
    """Procesa teclas hasta `q` o el fin de la entrada; una línea por acción."""
    for key in keys:
        if key == "q":
            return
        if key == "n":
            out(f"sesión nueva {fake.new_session()}")
        elif key in "tsm":
            r = fake.dart(key)
            out(f"dardo {r['throw_id']} {r['sector']} fuente={r['position_source']} pos=({r['board_x_mm']}, {r['board_y_mm']})")
        elif key == "u":
            r = fake.undo()
            out(f"deshecho {r['throw_id']}" if r else "nada que deshacer")
        # cualquier otra tecla (saltos de línea incluidos) se ignora


def _tty_keys():
    import termios
    import tty

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while True:
            ch = sys.stdin.read(1)
            if not ch:
                return
            yield ch
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def _pipe_keys():
    while True:
        ch = sys.stdin.read(1)
        if not ch:
            return
        yield ch


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("uso: fake_darts.py <carpeta>", file=sys.stderr)
        return 2
    fake = FakeScoring(Path(argv[1]))
    print(f"[fake_darts] {fake.out_dir}: t=T20  s=S20  m=fuera  u=deshacer  n=sesión nueva  q=salir", flush=True)
    print(f"sesión {fake.new_session()}", flush=True)
    keys = _tty_keys() if sys.stdin.isatty() else _pipe_keys()
    try:
        run_keys(fake, keys, out=lambda s: print(s, flush=True))
    except KeyboardInterrupt:
        print("\n[fake_darts] interrumpido", flush=True)
        return 130
    finally:
        keys.close()  # ejecuta el `finally` del generador: restaura la terminal (termios)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
