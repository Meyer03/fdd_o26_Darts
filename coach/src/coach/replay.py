"""Replay sin conexión: cd coach && PYTHONPATH=src .venv/bin/python -m coach.replay <subcomando> ...

Subcomandos:
- `detector <recording.jsonl|.jsonl.gz> [más archivos…] [--config RUTA] [--max-lag-ms 3000]
  [--tolerance-ms 300]`: pasa un detector nuevo por todos los frames de cada grabación y compara sus
  picos con las marcas `L` (criterios 3 y 4 de la spec §13). Solo lee: no escribe nada en disco.

La lógica es pura (`run_detector`, `score_detections`); la CLI solo interpreta argumentos e imprime.
Los fallos de entrada (archivo o config ilegibles, config sin una clave, grabación sin frames) se
explican en una línea en stderr y dan código de salida 1, sin traza.
"""

import argparse
import statistics
import sys
import tomllib
from collections.abc import Sequence
from pathlib import Path

from coach.config import load_config
from coach.detector import Detector
from coach.recording import load_recording
from coach.types import FrameSample

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config.toml"  # coach/config.toml
# Ventana de acierto: pico en [marca − max_lag, marca + tolerancia]. Con un operador solo, la marca L
# llega 1–2 s después de la suelta (grabación 20261204-104827); el pico casi nunca va después.
DEFAULT_MAX_LAG_MS = 3000
DEFAULT_TOLERANCE_MS = 300


def run_detector(frames: Sequence[FrameSample], cfg: dict) -> list[int]:
    """Picos (`t_capture_ms`) que da un detector nuevo sobre `frames` en orden."""
    det = Detector(cfg, cfg["arm"]["side"])
    peaks = []
    for f in frames:
        p = det.update(f)
        if p is not None:
            peaks.append(p)
    return peaks


def score_detections(
    peaks: Sequence[int], marks: Sequence[int], *, max_lag_ms: float, tolerance_ms: float
) -> dict:
    """Empareja uno a uno marcas `L` y picos: acierto si `marca − max_lag_ms ≤ pico ≤ marca + tolerance_ms`.

    Las marcas se recorren en orden de tiempo y cada una toma el pico AÚN LIBRE más temprano dentro
    de su ventana (con ventanas de igual longitud este voraz es óptimo, y la suelta precede a
    cualquier movimiento posterior). Marcas sin pico = omitidas; picos sin marca = falsos positivos.
    Las entradas pueden venir desordenadas.

    Protocolo que supone: lanzamientos separados ≥ 4 s y una sola `L` por lanzamiento, pulsada
    antes de la siguiente suelta. El criterio 4 (falsos positivos) se mide solo en archivos sin
    marcas: en un archivo de lanzamientos, una detección espuria cerca de una marca puede contarse
    como acierto.

    Devuelve `detected`, `marks`, `hits`, `misses`, `false_positives`, `pairs` [(marca, pico)] y
    `lags_ms` (marca − pico de cada acierto), ambos en orden de marca, y `median_lag_ms` (None sin
    aciertos).
    """
    free = sorted(peaks)
    pairs = []
    for m in sorted(marks):
        for k, p in enumerate(free):
            if m - max_lag_ms <= p <= m + tolerance_ms:
                pairs.append((m, p))
                del free[k]
                break
    lags = [m - p for m, p in pairs]
    return {
        "detected": len(peaks),
        "marks": len(marks),
        "hits": len(pairs),
        "misses": len(marks) - len(pairs),
        "false_positives": len(peaks) - len(pairs),
        "pairs": pairs,
        "lags_ms": lags,
        "median_lag_ms": statistics.median(lags) if lags else None,
    }


def _format_block(title: str, n_frames: int, duration_s: float, s: dict) -> str:
    lags = ", ".join(f"{lag:+g}" for lag in s["lags_ms"]) or "—"
    if s["median_lag_ms"] is not None:
        lags += f" · mediana {s['median_lag_ms']:+g}"
    return "\n".join(
        [
            title,
            f"  frames: {n_frames} · duración: {duration_s:.1f} s",
            f"  detectados: {s['detected']} · marcas: {s['marks']}",
            f"  aciertos: {s['hits']} · omitidas (marcas sin detección): {s['misses']}"
            f" · falsos positivos: {s['false_positives']}",
            f"  retrasos marca − pico (ms): {lags}",
        ]
    )


def _fail(msg: str) -> None:
    print(f"[replay] {msg}", file=sys.stderr, flush=True)


def _load_detector_config(path: Path) -> dict | None:
    """Config legible y con todo lo que usa el detector; si no, una línea en stderr y None."""
    try:
        cfg = load_config(path)
    except OSError as exc:
        _fail(f"no pude leer la config {path}: {exc.strerror or exc}")
        return None
    except tomllib.TOMLDecodeError as exc:
        _fail(f"config {path} mal formada: {exc}")
        return None
    try:
        Detector(cfg, cfg["arm"]["side"])  # comprueba las claves que usa el detector
    except KeyError as exc:
        _fail(f"a la config {path} le falta la clave {exc} (¿snapshot de una sesión antigua?)")
        return None
    return cfg


def _cmd_detector(args) -> int:
    cfg = _load_detector_config(args.config)
    if cfg is None:
        return 1
    window = f"pico en [marca − {args.max_lag_ms:g}, marca + {args.tolerance_ms:g}] ms"
    rc = 0
    n_ok, n_frames, duration = 0, 0, 0.0
    agg = {"detected": 0, "marks": 0, "hits": 0, "misses": 0, "false_positives": 0, "lags_ms": []}
    for path in args.recordings:
        try:
            frames, marks = load_recording(path)
        except OSError as exc:
            _fail(f"no pude leer {path}: {exc.strerror or exc}")
            rc = 1
            continue
        except ValueError as exc:
            _fail(f"no pude leer {path}: {exc}")
            rc = 1
            continue
        if not frames:
            # Un archivo vacío no puede aprobar el criterio 4 por "0 falsos positivos".
            _fail(f"{path} no tiene frames: grabación sin frames, no cuenta como evaluada")
            rc = 1
            continue
        peaks = run_detector(frames, cfg)
        s = score_detections(peaks, marks, max_lag_ms=args.max_lag_ms, tolerance_ms=args.tolerance_ms)
        duration_s = (frames[-1].t_capture_ms - frames[0].t_capture_ms) / 1000.0
        print(_format_block(f"{path} ({window})", len(frames), duration_s, s), flush=True)
        n_ok += 1
        n_frames += len(frames)
        duration += duration_s
        for k in ("detected", "marks", "hits", "misses", "false_positives"):
            agg[k] += s[k]
        agg["lags_ms"] += s["lags_ms"]
    if n_ok > 1:
        agg["median_lag_ms"] = statistics.median(agg["lags_ms"]) if agg["lags_ms"] else None
        print(_format_block(f"total de {n_ok} archivos ({window})", n_frames, duration, agg), flush=True)
    return rc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="coach.replay", description="Replay sin conexión de coach/.")
    sub = ap.add_subparsers(dest="command", required=True)
    det = sub.add_parser("detector", help="detector automático sobre grabaciones con marcas L")
    det.add_argument("recordings", nargs="+", type=Path, help="recording.jsonl o .jsonl.gz")
    det.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="ruta de config.toml")
    det.add_argument(
        "--max-lag-ms", type=float, default=DEFAULT_MAX_LAG_MS, help="máximo de pico ANTES de la marca (ms)"
    )
    det.add_argument(
        "--tolerance-ms", type=float, default=DEFAULT_TOLERANCE_MS, help="máximo de pico DESPUÉS de la marca (ms)"
    )
    det.set_defaults(func=_cmd_detector)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
