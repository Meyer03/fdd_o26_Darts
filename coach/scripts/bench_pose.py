"""Benchmark de PoseEstimator: fps, latencia p50/p95 y fracción con pose, por modelo.

Uso: cd coach && PYTHONPATH=src .venv/bin/python scripts/bench_pose.py [--synthetic]
Durante la corrida: `lsof -a -i -P -p <pid>` en otra terminal (no debe haber sockets).
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

from coach.capture import Capture
from coach.config import load_config
from coach.pose import PoseEstimator

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config.toml"


def bench_model(name: str, seconds: float, get_frame) -> dict | None:
    path = ROOT / "models" / f"pose_landmarker_{name}.task"
    est = PoseEstimator(path)
    lat_ms: list[float] = []
    detected = 0
    try:
        t0 = time.monotonic_ns()
        end = t0 + int(seconds * 1e9)
        while time.monotonic_ns() < end:
            item = get_frame()
            if item is None:
                time.sleep(0.001)
                continue
            frame, t_ms = item
            a = time.monotonic_ns()
            out = est.detect(frame, t_ms)
            lat_ms.append((time.monotonic_ns() - a) / 1e6)
            detected += out is not None
        elapsed = (time.monotonic_ns() - t0) / 1e9
    finally:
        est.close()
    if not lat_ms:
        return None
    return {
        "model": name,
        "frames": len(lat_ms),
        "fps": len(lat_ms) / elapsed,
        "p50": float(np.percentile(lat_ms, 50)),
        "p95": float(np.percentile(lat_ms, 95)),
        "detected": detected / len(lat_ms),
    }


def main() -> int:
    cam = load_config(CONFIG_PATH)["camera"]
    ap = argparse.ArgumentParser(description="Mide fps y latencia de la pose por modelo.")
    ap.add_argument("--models", nargs="+", default=["full", "lite"], help="p. ej. full lite")
    ap.add_argument("--seconds", type=float, default=30.0, help="segundos por modelo")
    ap.add_argument("--index", type=int, default=cam["index"], help="índice de la cámara")
    ap.add_argument("--synthetic", action="store_true",
                    help="sin cámara: usa un frame sintético fijo")
    args = ap.parse_args()

    print(f"PID: {os.getpid()}  (lsof -a -i -P -p {os.getpid()})", flush=True)

    capture = None
    if args.synthetic:
        frame = np.zeros((cam["height"], cam["width"], 3), dtype=np.uint8)

        def get_frame():
            return frame, time.monotonic_ns() // 1_000_000
    else:
        capture = Capture(
            args.index,
            cam["width"],
            cam["height"],
            lost_after_failed_reads=cam["lost_after_failed_reads"],
            reopen_interval_s=cam["reopen_interval_s"],
        )
        capture.start()
        # No esperar para siempre: sin primer frame en 5 s se aborta.
        deadline = time.monotonic() + 5.0
        first = None
        while first is None and time.monotonic() < deadline:
            first = capture.latest()
            time.sleep(0.005)
        if first is None:
            info = capture.info()
            capture.stop()
            print(
                f"La cámara {args.index} no entregó ningún frame en 5 s "
                "(no abre, o el iPhone está dormido o fuera de alcance).",
                file=sys.stderr,
            )
            if info["last_error"]:
                print(f"Último error: {info['last_error']}", file=sys.stderr)
            return 1
        pending = [first]

        def get_frame():
            return pending.pop() if pending else capture.latest()

    results = []
    try:
        for name in args.models:
            print(f"Midiendo '{name}' durante {args.seconds:g} s...", flush=True)
            try:
                res = bench_model(name, args.seconds, get_frame)
            except FileNotFoundError as e:
                print(f"  {e}", file=sys.stderr)
                continue
            if res is None:
                print("  sin frames (¿cámara perdida?)", file=sys.stderr)
                continue
            results.append(res)
    finally:
        if capture is not None:
            capture.stop()

    if not results:
        return 1
    print()
    print("| modelo | frames | fps | p50 ms | p95 ms | con pose |")
    print("|---|---|---|---|---|---|")
    for r in results:
        print(f"| {r['model']} | {r['frames']} | {r['fps']:.1f} | {r['p50']:.1f} | "
              f"{r['p95']:.1f} | {r['detected'] * 100:.0f}% |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
