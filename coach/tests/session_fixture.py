"""Sesión sintética escrita por la app con los fakes: la usa `replay throws` (Tarea 13) y `acceptance.py` (Tarea 14).

- `build_session(work_dir) -> Path`: copia `coach/config.toml` y `coach/rules.toml` a `work_dir`
  (`snapshot_sources(work_dir)` da sus rutas), arma la app con los fakes de `test_app_smoke`,
  `test_app_impacts` y `test_app_evaluate`, pasa 11 lanzamientos sintéticos por la misma ruta que en vivo,
  cierra la sesión y devuelve su carpeta (`work_dir/logs/<session_id>`).
- `SessionRig`: la app armada, para que una prueba guionice su propia sesión.
- `python tests/session_fixture.py <destino>` (desde `coach/`, con `PYTHONPATH=src:tests`): construye la
  sesión en un temporal del sistema y copia sus archivos, planos, a `<destino>`. Se niega si `<destino>`
  existe y no está vacío. Así se creó `tests/fixtures/session_synthetic/`.

Guion de `build_session` (todo determinista en lo que evalúa el replay: semillas fijas y reloj falso):

| # | jugador   | disparo | lanzamiento                              | se espera                               |
|---|-----------|---------|------------------------------------------|-----------------------------------------|
| 1–3 | jugador_1 | auto  | normales                                 | `collecting`                            |
| 4 | jugador_1 | auto    | normal                                   | referencia `typical`                    |
| 5 | jugador_1 | auto    | baja el codo                             | R1 en modo general (`general_rule`)     |
| 6 | jugador_1 | Espacio | normal                                   | referencia `impacts` (5 dardos 1–5)     |
| 7 | jugador_1 | Espacio | articulaciones poco visibles             | `no_eval` por la compuerta, sin métricas|
| 8–10 | jugador_2 | auto | bajan el codo, cada uno marcado con `G`  | `rule` (R1 `general_rule`) + `throw_marked` |
| 11 | jugador_2 | auto   | baja el codo                             | R1 en conflicto → `experiment`          |

Los dardos de los tiros 1–5 llegan por `FakeFeed` (líneas `throw_impact`); los demás se cierran sin
impacto al apagar. Los resúmenes `perf_summary` de `diagnostics.jsonl` salen solos cada 5 s de reloj.
"""

import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # pygame nunca abre una ventana real
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from coach.app import App  # noqa: E402
from coach.config import load_config  # noqa: E402
from coach.logs import Session  # noqa: E402
from coach.rules import load_rules  # noqa: E402
from synthetic import synthetic_throw  # noqa: E402
from test_app_evaluate import FLOOR, PEAK_OFFSET_MS, THROW_GAP_MS  # noqa: E402
from test_app_impacts import FakeFeed, dart  # noqa: E402
from test_app_smoke import CONFIG_PATH, RULES_PATH, FakeCapture, FakeClock, FakeDisplay, FakePose, feed  # noqa: E402

MANUAL_PRESS_AFTER_PEAK_MS = 300  # Espacio antes de que el detector entregue el pico (post_peak_s = 0,5 s)
OCCLUDED_PRESS_MS = 1700  # Espacio en un lanzamiento que el detector no ve (desde su t0)


def snapshot_sources(work_dir: Path) -> tuple[Path, Path]:
    """Rutas de las copias de `config.toml` y `rules.toml` que usa la sesión de `work_dir`."""
    return Path(work_dir) / "config.toml", Path(work_dir) / "rules.toml"


class SessionRig:
    """App con captura, pose, panel, reloj y lector de dardos falsos, y una Session real en `work_dir/logs`."""

    def __init__(self, work_dir: Path):
        work_dir = Path(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        self.config_path, self.rules_path = snapshot_sources(work_dir)
        shutil.copyfile(CONFIG_PATH, self.config_path)
        shutil.copyfile(RULES_PATH, self.rules_path)
        self.cfg = load_config(self.config_path)
        self.clock = FakeClock(0)
        self.session = Session(work_dir / "logs", self.config_path, self.rules_path)
        self.capture, self.pose = FakeCapture(), FakePose(self.clock)
        self.display, self.feed = FakeDisplay([], self.clock), FakeFeed()
        self.app = App(
            self.cfg,
            session=self.session,
            capture=self.capture,
            pose=self.pose,
            display=self.display,
            clock=self.clock,
            sleep=lambda s: None,
            dart_feed=self.feed,
            rules=load_rules(self.rules_path),
            noise_floor=FLOOR,  # piso de ruido inyectado: las reglas se evalúan
        )
        self.dir = self.session.dir
        self.app.start()

    def frame_step(self, t: int) -> bool:
        """Un frame capturado en `t` (el reloj salta a `t`); la pose sale del guion de `feed`."""
        self.clock.t = t
        self.capture.frames.append((np.zeros((720, 1280, 3), dtype=np.uint8), t))
        return self.app.step()

    def press(self, key: str) -> None:
        """Una tecla 10 ms después del último instante, sin frame nuevo."""
        self.display.keys.append(key)
        self.clock.t += 10
        self.app.step()

    def throw(self, k: int, **kw):
        """Lanzamiento sintético número k (t0 = k × THROW_GAP_MS), por el detector automático."""
        st = synthetic_throw(t0_ms=k * THROW_GAP_MS, **kw)
        feed(self, st.frames)
        return st

    def manual_throw(self, k: int, *, press_at_ms: int | None = None, **kw):
        """Como `throw`, pero con Espacio en `t0 + press_at_ms` (por defecto, 300 ms después del pico)."""
        t0 = k * THROW_GAP_MS
        st = synthetic_throw(t0_ms=t0, **kw)
        offset = PEAK_OFFSET_MS + MANUAL_PRESS_AFTER_PEAK_MS if press_at_ms is None else press_at_ms
        t_press = t0 + offset
        feed(self, st.frames, until_t=t_press - 1)
        self.clock.t = t_press
        self.display.keys.append("space")
        self.app.step()
        feed(self, [f for f in st.frames if f.t_capture_ms >= t_press])
        return st

    def close(self) -> Path:
        """Apaga la app (cierra la sesión) y devuelve la carpeta de la sesión."""
        self.app.shutdown("fixture")
        self.session.close()
        return self.dir


def build_session(work_dir: Path) -> Path:
    """Escribe la sesión sintética del guion del módulo en `work_dir/logs/` y devuelve su carpeta."""
    rig = SessionRig(work_dir)
    # Dardos de los tiros 1–5 (jugador_1): llegan 500 ms después de cada pico; el emparejador los guarda.
    peaks = [k * THROW_GAP_MS + PEAK_OFFSET_MS for k in range(5)]
    rig.feed.next = ([dart(f"s-{k + 1}", t=p + 500, y=103.0 + k) for k, p in enumerate(peaks)], [], [])
    for k in range(4):
        rig.throw(k, jitter_px=1.0, seed=20 + k)  # 1–3 collecting, 4 typical
    rig.throw(4, upper_arm_drop_deg=20.0, jitter_px=1.0, seed=24)  # R1 general
    rig.manual_throw(5, jitter_px=1.0, seed=25)  # Espacio, referencia impacts
    rig.manual_throw(6, press_at_ms=OCCLUDED_PRESS_MS, visibility=0.1, seed=26)  # no_eval por la compuerta
    rig.press("2")
    for k in range(7, 10):
        rig.throw(k, upper_arm_drop_deg=20.0, jitter_px=1.0, seed=30 + k)
        rig.press("g")
    rig.throw(10, upper_arm_drop_deg=20.0, jitter_px=1.0, seed=40)  # R1 en conflicto con los marcados
    return rig.close()


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("uso: python tests/session_fixture.py <destino>", file=sys.stderr)
        return 2
    dest = Path(argv[0])
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        print(f"[session_fixture] {dest} ya existe y no está vacío: no escribo nada", file=sys.stderr)
        return 1
    with tempfile.TemporaryDirectory() as tmp:
        session_dir = build_session(Path(tmp))
        dest.mkdir(parents=True, exist_ok=True)
        for f in sorted(session_dir.iterdir()):
            shutil.copyfile(f, dest / f.name)
    print(f"[session_fixture] sesión copiada a {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
