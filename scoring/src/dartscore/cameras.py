"""Qué número (índice) tiene cada cámara: abre los índices 0..N, dice cuáles responden y guarda una foto.

Iriun Webcam y Continuity Camera aparecen con un índice que puede cambiar al reconectar. La foto
de cada índice (en logs/cameras/, que no se sube) sirve para reconocer cuál es cuál.

Uso (desde scoring/):  PYTHONPATH=src .venv/bin/python -m dartscore.cameras [--max-index 5]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

LOGS_DIR = Path(__file__).resolve().parents[2] / "logs"
REQUESTED_SIZE = (1920, 1080)
WARMUP_READS = 5  # el primer cuadro de algunas cámaras sale negro

Opener = Callable[[int], tuple[bool, np.ndarray | None]]


@dataclass(frozen=True)
class CameraProbe:
    index: int
    ok: bool
    width: int | None
    height: int | None


def _open_and_read(index: int) -> tuple[bool, np.ndarray | None]:
    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    try:
        if not cap.isOpened():
            return False, None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, REQUESTED_SIZE[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, REQUESTED_SIZE[1])
        ok, frame = False, None
        for _ in range(WARMUP_READS):
            ok, frame = cap.read()
        return (True, frame) if ok and frame is not None else (False, None)
    finally:
        cap.release()


def probe(max_index: int = 5, opener: Opener | None = None) -> list[tuple[CameraProbe, np.ndarray | None]]:
    opener = opener or _open_and_read
    out = []
    for i in range(max_index + 1):
        ok, frame = opener(i)
        if ok and frame is not None:
            h, w = frame.shape[:2]
            out.append((CameraProbe(i, True, w, h), frame))
        else:
            out.append((CameraProbe(i, False, None, None), None))
    return out


def format_table(probes: list[CameraProbe]) -> str:
    lines = ["indice  resolucion"]
    for p in probes:
        lines.append(f"{p.index:<7d} {f'{p.width}x{p.height}' if p.ok else 'no responde'}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="dartscore.cameras", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-index", type=int, default=5)
    args = ap.parse_args(argv)
    found = probe(args.max_index)
    print(format_table([p for p, _ in found]))
    out_dir = LOGS_DIR / "cameras"
    saved = []
    for p, frame in found:
        if frame is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            path = out_dir / f"{p.index}.jpg"
            cv2.imwrite(str(path), frame)
            saved.append(str(path))
    if saved:
        print("Fotos para reconocer cada camara:", ", ".join(saved))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
