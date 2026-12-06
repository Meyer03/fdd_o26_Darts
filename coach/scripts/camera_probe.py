"""Sonda de cámara: abre la cámara con Capture y mide fps reales.

Uso: cd coach && PYTHONPATH=src .venv/bin/python scripts/camera_probe.py [--index N]
"""

import argparse
import sys
import time
from pathlib import Path

from coach.capture import Capture
from coach.config import load_config

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.toml"


def main() -> int:
    cfg = load_config(CONFIG_PATH)["camera"]
    ap = argparse.ArgumentParser(description="Abre la cámara y mide resolución y fps reales.")
    ap.add_argument("--index", type=int, default=cfg["index"], help="índice de la cámara")
    ap.add_argument("--seconds", type=float, default=5.0, help="duración de la medición (s)")
    ap.add_argument("--width", type=int, default=cfg["width"])
    ap.add_argument("--height", type=int, default=cfg["height"])
    args = ap.parse_args()

    cap = Capture(
        args.index,
        args.width,
        args.height,
        lost_after_failed_reads=cfg["lost_after_failed_reads"],
        reopen_interval_s=cfg["reopen_interval_s"],
    )
    cap.start()
    try:
        # Espera hasta 5 s a que llegue el primer frame.
        deadline = time.monotonic() + 5.0
        first = None
        while first is None and time.monotonic() < deadline:
            first = cap.latest()
            time.sleep(0.005)
        if first is None:
            info = cap.info()
            if info["actual_width"] is None:
                print(
                    f"No se pudo abrir la cámara con índice {args.index}. Revisa que el iPhone "
                    "esté conectado por Continuity Camera y que la terminal tenga permiso "
                    "de cámara.",
                    file=sys.stderr,
                )
            else:
                print(
                    f"La cámara {args.index} se abrió pero no envió frames. Desbloquea o "
                    "despierta el iPhone y acércalo a la laptop.",
                    file=sys.stderr,
                )
            if info["last_error"]:
                print(f"Último error: {info['last_error']}", file=sys.stderr)
            return 1

        frames = 1
        first_t = last_t = first[1]
        t0 = time.monotonic_ns()
        end = t0 + int(args.seconds * 1e9)
        while time.monotonic_ns() < end:
            item = cap.latest()
            if item is None:
                time.sleep(0.001)
                continue
            frames += 1
            last_t = item[1]
        elapsed = (last_t - first_t) / 1000
        info = cap.info()
        shape = first[0].shape
        print(f"Cámara índice {info['index']}")
        print(f"  resolución pedida:   {info['requested_width']}x{info['requested_height']}")
        print(f"  resolución real:     {info['actual_width']}x{info['actual_height']} "
              f"(frame recibido: {shape[1]}x{shape[0]})")
        print(f"  fps reportados:      {info['reported_fps']}")
        if frames > 1 and elapsed > 0:
            print(f"  fps medidos:         {(frames - 1) / elapsed:.1f} "
                  f"({frames} frames en {elapsed:.1f} s según t_capture_ms)")
        else:
            print(f"  fps medidos:         n/d ({frames} frame)")
        return 0
    finally:
        cap.stop()


if __name__ == "__main__":
    sys.exit(main())
