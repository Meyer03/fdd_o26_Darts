"""Punto de entrada: cd coach && PYTHONPATH=src .venv/bin/python -m coach [--config RUTA]."""

import argparse
from pathlib import Path

from coach import KEYS_HELP

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config.toml"  # coach/config.toml


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="coach", description="Coach de dardos: cámara, pose y panel proyectado.", epilog=KEYS_HELP)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="ruta de config.toml")
    args = ap.parse_args(argv)

    from coach.app import run  # import tardío: --help no carga MediaPipe ni pygame

    run(args.config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
