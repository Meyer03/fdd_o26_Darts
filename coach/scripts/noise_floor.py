"""Piso de ruido de las métricas: a partir de una grabación con el brazo QUIETO (spec §8).

Uso:
    cd coach && PYTHONPATH=src .venv/bin/python scripts/noise_floor.py <recording> \\
        [--config PATH] [--out PATH] [--force]

Graba el brazo quieto unos 30 s: con 10 s el piso varía 30-45 % entre grabaciones y con 30 s, 15-22 %
(se avisa si se pudieron usar menos de 12 ventanas de 1,5 s).

Lee un `recording.jsonl` (o `.jsonl.gz`) del modo grabación, calcula el piso de cada métrica con
`coach.metrics.noise_floor_from_frames` y lo guarda como `{metrica: piso}` (claves ordenadas, sangría 2)
en `coach/baselines/noise_floor.json` (carpeta de datos locales, ignorada por git). Si el archivo de
salida ya existe y no se pasa `--force`, muestra los valores viejos y los nuevos, no escribe nada y
termina con código 1. Los problemas de entrada o de salida (archivo ausente, grabación corta, salida
no escribible) dan un mensaje de una línea en stderr y código 2.
"""

import argparse
import json
import sys
from pathlib import Path

from coach.config import load_config
from coach.metrics import METRIC_NAMES, noise_floor_from_frames
from coach.recording import load_recording

COACH_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = COACH_DIR / "config.toml"
DEFAULT_OUT = COACH_DIR / "baselines" / "noise_floor.json"
RECOMMENDED_WINDOWS = 12  # ventanas utilizables mínimas para un piso estable (unos 30 s de grabación)


def _fail(message: str) -> int:
    print(message, file=sys.stderr)
    return 2


def _show(title: str, floors: dict) -> None:
    print(title)
    for k in sorted(floors):
        print(f"  {k:<26} {floors[k]!r}")


def _warn_if_short(info: dict) -> None:
    if info["windows_used"] < RECOMMENDED_WINDOWS:
        print(
            f"Aviso: solo {info['windows_used']} ventanas utilizables (se recomiendan {RECOMMENDED_WINDOWS}); "
            "graba el brazo quieto unos 30 s para un piso más estable.",
            file=sys.stderr,
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Calcula el piso de ruido de las métricas con una grabación del brazo quieto (unos 30 s)."
    )
    ap.add_argument("recording", type=Path, help="recording.jsonl o recording.jsonl.gz")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="config.toml (por defecto coach/config.toml)")
    ap.add_argument(
        "--out", type=Path, default=DEFAULT_OUT, help="archivo de salida (por defecto coach/baselines/noise_floor.json)"
    )
    ap.add_argument("--force", action="store_true", help="sobrescribe el archivo de salida si existe")
    args = ap.parse_args(argv)

    try:
        cfg = load_config(args.config)
    except (OSError, ValueError) as exc:
        return _fail(f"No pude leer la configuración {args.config}: {exc}")
    try:
        frames, _ = load_recording(args.recording)
    except FileNotFoundError:
        return _fail(f"No encuentro la grabación {args.recording}.")
    except (OSError, ValueError) as exc:
        return _fail(f"No pude leer la grabación {args.recording}: {exc}")
    try:
        floors, info = noise_floor_from_frames(frames, cfg)
    except ValueError as exc:
        return _fail(f"{args.recording}: {exc}")

    print(
        f"Grabación: {info['frames']} frames, {info['duration_s']:.1f} s; ventanas utilizadas "
        f"{info['windows_used']}, omitidas {info['windows_skipped']} (de {info['windows_total']})."
    )
    _show("Piso de ruido:", floors)
    if args.out.is_dir():
        return _fail(f"No puedo escribir en {args.out}: es una carpeta.")
    if args.out.exists() and not args.force:
        try:
            old = json.loads(args.out.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            old = {}
        _show(f"Ya existe {args.out}; valores actuales:", old if isinstance(old, dict) else {})
        print("No se escribió nada. Usa --force para sobrescribir.")
        _warn_if_short(info)
        return 1

    payload = {k: floors[k] for k in sorted(METRIC_NAMES)}
    try:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        return _fail(f"No pude escribir {args.out}: {exc.strerror or exc}")
    print(f"Guardado en {args.out}")
    _warn_if_short(info)
    return 0


if __name__ == "__main__":
    sys.exit(main())
