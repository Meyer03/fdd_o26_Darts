"""Sonda del panel: lista las pantallas y muestra una tarjeta de prueba fija.

Uso: cd coach && PYTHONPATH=src .venv/bin/python scripts/display_probe.py [--display N] [--seconds S]
Sale con Q (o al cerrar la ventana) o cuando pasan S segundos.
"""

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pygame  # noqa: E402

from coach.config import load_config  # noqa: E402
from coach.display import KEY_Q, Display  # noqa: E402

COACH_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = COACH_DIR / "config.toml"
CALIBRATION_PATH = COACH_DIR / "calibration.local.toml"
POLL_INTERVAL_S = 0.02


def main() -> int:
    ap = argparse.ArgumentParser(description="Lista las pantallas y abre el panel con una tarjeta de prueba.")
    ap.add_argument("--display", type=int, default=None, help="índice de pantalla (por defecto, el proyector)")
    ap.add_argument("--seconds", type=float, default=None, help="cerrar solo tras S segundos (por defecto, con Q)")
    args = ap.parse_args()

    cfg = load_config(CONFIG_PATH)
    pygame.display.init()
    sizes = pygame.display.get_desktop_sizes()
    print(f"Pantallas que ve pygame: {pygame.display.get_num_displays()}")
    for i, (w, h) in enumerate(sizes):
        print(f"  [{i}] {w}x{h}")

    display = Display(cfg, CALIBRATION_PATH, display_index=args.display)
    try:
        info = display.info()
        mode = "ventana (respaldo)" if info["fallback"] else "pantalla completa"
        print(f"Panel abierto en la pantalla {info['display_index']} ({mode}), tamaño {info['screen_size']}")
        if info["fallback"]:
            print(f"  Motivo: {info['fallback_reason']}")
        disp = cfg["display"]
        display.show_test_card(
            f"Prueba del panel · pantalla {info['display_index']} · Q para salir",
            f"Texto grande {disp['font_px']} px",
            f"Texto pequeño {disp['small_font_px']} px",
        )
        start = time.monotonic()
        while True:
            if KEY_Q in display.poll_keys():
                break
            if args.seconds is not None and time.monotonic() - start >= args.seconds:
                break
            time.sleep(POLL_INTERVAL_S)
    finally:
        display.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
