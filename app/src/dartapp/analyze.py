"""Frames de una ronda → tiros, medidas y un solo consejo (funciones puras), más el comando de terminal.

Uso:
    cd app && PYTHONPATH=src .venv/bin/python -m dartapp.analyze <video> [--floor]
"""

import argparse
import json
import os
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from dartapp.config import load_config, resolve_path
from dartapp.kinematics import ARM_LANDMARKS
from dartapp.metrics import METRIC_NAMES, noise_floor_from_frames
from dartapp.phases import arm_points, upper_arm_length
from dartapp.pose import PoseEstimator
from dartapp.rules import evaluate_rules, load_rules
from dartapp.throws import FoundThrow, find_throws
from dartapp.types import FrameSample, RuleResult, RuleSet
from dartapp.video import ClipProblem, read_clip

APP_DIR = Path(__file__).resolve().parents[2]
CONFIG_PATH = APP_DIR / "config.toml"
DATA_DIR = Path(os.environ.get("DARTAPP_DATA") or APP_DIR)  # logs, mediciones y clave; en Docker, un volumen
FIGURE_POSES = 10  # cuántas posiciones del brazo se dibujan, del fondo a la extensión
FLOOR_PATH = DATA_DIR / "baselines" / "noise_floor.json"


@dataclass(frozen=True)
class ThrowView:
    ok: bool
    reason: str | None  # por qué no se evaluó: "no veo tu codo", …
    metrics: dict[str, float] | None  # None si `ok` es False: nunca se muestran medidas dudosas
    rules: tuple[RuleResult, ...]
    start_ms: int  # fin del apuntado y fin del acompañamiento, en tiempo del video
    end_ms: int
    figure: dict | None  # en largos de brazo superior: {"arm": [hombro, codo, muñeca], "wrist_path": [...], "poses": [...]}
    found: FoundThrow | None


@dataclass(frozen=True)
class Advice:
    kind: Literal["rule", "none", "no_floor", "insufficient"]
    observation: str
    suggestion: str
    rule_id: str | None


@dataclass(frozen=True)
class RoundAnalysis:
    throws: tuple[ThrowView, ...]
    advice: Advice
    trace: list[list]  # por frame: [t_ms, hombro x, y, codo x, y, muñeca x, y] normalizado, o [t_ms] sin pose


def _figure(found: FoundThrow, side: str) -> dict:
    """Brazo al soltar y camino de la muñeca, con el hombro de la suelta en (0, 0) y el brazo superior = 1."""
    pts = arm_points(found.smoothed, side)
    ph = found.phases
    origin = pts[0][ph.release]
    scale = upper_arm_length(found.smoothed, side)
    path = pts[2][ph.backswing_end : ph.follow_end + 1]
    path = path[np.isfinite(path).all(axis=1)]
    steps = np.unique(np.linspace(ph.backswing_end, ph.follow_end, FIGURE_POSES).round().astype(int))
    poses = [np.array([pts[1][i], pts[2][i]]) - pts[0][i] for i in steps]  # con el hombro quieto
    return {
        "arm": [((p[ph.release] - origin) / scale).tolist() for p in pts],
        "wrist_path": ((path - origin) / scale).tolist(),
        "poses": [(p / scale).tolist() for p in poses if np.isfinite(p).all()],
    }


def view_throw(found: FoundThrow, cfg: dict, rules: RuleSet, floor: dict | None) -> ThrowView:
    ok, reason = found.gate
    frames = found.window.frames
    return ThrowView(
        ok=ok,
        reason=reason,
        metrics=found.metrics if ok else None,
        rules=evaluate_rules(found.metrics, rules, floor or {}, cfg["metrics"]["noise_floor_multiplier"]) if ok else (),
        start_ms=frames[found.phases.aim_end].t_capture_ms,
        end_ms=frames[found.phases.follow_end].t_capture_ms,
        figure=_figure(found, cfg["arm"]["side"]) if ok else None,
        found=found,
    )


def throw_record(t: ThrowView) -> dict:
    """Lo que se registra de un tiro: puntos del cuerpo y medidas, nunca imágenes."""
    frames = t.found.window.frames
    return {
        "width": frames[0].width,
        "height": frames[0].height,
        "frames": [{"t_capture_ms": f.t_capture_ms, "landmarks": f.landmarks} for f in frames],
        "peak_index": t.found.window.peak_index,
        "phases": t.found.phases,
        "gate": t.found.gate,
        "metrics": t.found.metrics,
        "rules": t.rules,
    }


def round_advice(throws: Sequence[ThrowView], rules: RuleSet, floor: dict | None, min_throws: int) -> Advice:
    """Un solo consejo: la regla que se repite en al menos `min_throws` tiros y más se pasa de su umbral."""
    if floor is None:
        return Advice("no_floor", "Para darte consejos, primero mide tu brazo quieto.", "", None)
    evaluated = [t for t in throws if t.ok]
    if len(evaluated) < min_throws:
        text = f"Necesito al menos {min_throws} tiros bien vistos para darte un consejo."
        return Advice("insufficient", text, "", None)
    best, best_excess = None, 0.0
    for rule in rules.rules:
        fired = [r for t in evaluated for r in t.rules if r.rule_id == rule.id and r.fired]
        if len(fired) < min_throws:
            continue
        excess = float(np.median([r.value / r.threshold for r in fired]))
        if excess > best_excess:
            best, best_excess = rule, excess
    if best is None:
        return Advice("none", "Nada que destacar en esta ronda.", "", None)
    return Advice("rule", best.observation, best.suggestion, best.id)


def throw_note(throw: ThrowView, rules: RuleSet) -> str | None:
    """La frase de un solo tiro: la regla que más se pasó de su umbral. `None` si no falló ninguna."""
    fired = {r.rule_id: r.value / r.threshold for r in throw.rules if r.fired}
    return next((r.observation for r in rules.rules if fired and r.id == max(fired, key=fired.get)), None)


def _trace(frames: Sequence[FrameSample], side: str) -> list[list]:
    rows = []
    for f in frames:
        points = f.landmarks[list(ARM_LANDMARKS[side]), :2].ravel()
        rows.append([f.t_capture_ms, *np.round(points, 4).tolist()] if np.isfinite(points).all() else [f.t_capture_ms])
    return rows


def analyze_frames(frames: Sequence[FrameSample], cfg: dict, rules: RuleSet, floor: dict | None) -> RoundAnalysis:
    found = find_throws(frames, cfg, cfg["search"]["max_throws"])
    throws = tuple(view_throw(f, cfg, rules, floor) for f in found)
    advice = round_advice(throws, rules, floor, cfg["advice"]["min_throws"])
    return RoundAnalysis(throws, advice, _trace(frames, cfg["arm"]["side"]))


def measure_floor(frames: Sequence[FrameSample], cfg: dict) -> dict[str, float]:
    """Piso de ruido de cada medida con el brazo quieto; `ClipProblem` si el clip no sirve."""
    problem = ClipProblem("Necesito 30 s con el brazo quieto. Intenta de nuevo.")
    if find_throws(frames, cfg, 1):
        raise problem
    try:
        floor, info = noise_floor_from_frames(frames, cfg)
    except ValueError as exc:
        raise problem from exc
    if info["windows_used"] < cfg["metrics"]["min_noise_windows"]:
        raise problem
    return floor


def load_floor(path: Path) -> dict | None:
    """El piso guardado, o `None` si no existe o no se puede usar (entonces se vuelve a medir)."""
    try:
        floor = json.loads(Path(path).read_text(encoding="utf-8"))
        return {name: float(floor[name]) for name in METRIC_NAMES}
    except (OSError, ValueError, KeyError, TypeError):
        return None


def save_floor(path: Path, floor: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(floor, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m dartapp.analyze", description="Analiza un clip en la terminal.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--floor", action="store_true", help="mide el piso de ruido (no lo guarda)")
    args = parser.parse_args(argv)
    cfg = load_config(CONFIG_PATH)
    pose = PoseEstimator(resolve_path(CONFIG_PATH, cfg["coach"]["model"]))
    start = time.monotonic_ns()
    try:
        frames = read_clip(args.video, pose, cfg)
        seconds = (time.monotonic_ns() - start) / 1e9
        size = f"{frames[0].width}×{frames[0].height}"
        length = (frames[-1].t_capture_ms - frames[0].t_capture_ms) / 1000
        print(f"{len(frames)} frames de {size}, {length:.1f} s de video, analizado en {seconds:.1f} s")
        if args.floor:
            for name, value in measure_floor(frames, cfg).items():
                print(f"  {name}: {value:.4f}")
            return 0
        rules = load_rules(resolve_path(CONFIG_PATH, cfg["coach"]["rules"]))
        result = analyze_frames(frames, cfg, rules, load_floor(FLOOR_PATH))
    except ClipProblem as exc:
        print(exc, file=sys.stderr)
        return 1
    finally:
        pose.close()
    print(f"{len(result.throws)} tiros")
    for n, t in enumerate(result.throws, start=1):
        peak = t.found.window.frames[t.found.window.peak_index].t_capture_ms / 1000
        values = ", ".join(f"{k}={v:.3g}" for k, v in t.found.metrics.items())
        print(f"  {n}. segundo {peak:.2f}: {'bien' if t.ok else t.reason} · {values}")
    print(f"Consejo: {result.advice.observation} {result.advice.suggestion}".rstrip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
