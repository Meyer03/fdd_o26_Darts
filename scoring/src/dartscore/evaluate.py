"""Evaluación repetible sobre los casos fijos (S5/S6): mismas funciones puras que la app.

Uso (desde scoring/):  PYTHONPATH=src .venv/bin/python -m dartscore.evaluate tests/fixtures [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

from dartscore.analyze import analyze_change, is_empty_board
from dartscore.detection_config import DetectionConfig, load_detection_config
from dartscore.fixtures import Case, list_cases, load_case
from dartscore.proposal import propose
from dartscore.vision import board_geometry, crop_gray

PCT_DECIMALS = 1
CONFIG_PATH = Path(__file__).resolve().parents[2] / "config.toml"


@dataclass(frozen=True)
class CaseResult:
    name: str
    passed: bool
    got_sector: str | None
    tip_error_px: float | None
    kind_got: str
    kind: str
    expected_sector: str | None


def run_case(case: Case, cfg: DetectionConfig) -> CaseResult:
    h, w = case.before.shape[:2]
    geom = board_geometry(case.H, (w, h), cfg)
    before, after = crop_gray(case.before, geom), crop_gray(case.after, geom)
    if case.kind == "takeout":
        ok, _ = is_empty_board(before, after, geom, cfg)
        return CaseResult(case.name, ok, None, None, "takeout" if ok else "not_empty", case.kind, None)
    r = analyze_change(before, after, geom, cfg)
    got, err = None, None
    if r.kind == "dart":
        got = propose(r.tip_px, case.H, cfg.tip_uncertainty_px, r.quality).hit.label
        if case.expected_tip_px is not None:
            err = round(math.dist(r.tip_px, case.expected_tip_px), 2)
    passed = (got == case.expected_sector) if case.kind == "dart" else (r.kind != "dart")
    return CaseResult(case.name, passed, got, err, r.kind, case.kind, case.expected_sector)


def _pct(num: int, den: int) -> float | None:
    return round(100 * num / den, PCT_DECIMALS) if den else None


def summarize(results: list[CaseResult]) -> dict:
    darts = [r for r in results if r.kind == "dart"]
    td = [r for r in darts if (r.expected_sector or "")[:1] in ("T", "D") or r.expected_sector == "50"]
    neg = [r for r in results if r.kind == "no_dart"]
    errs = [r.tip_error_px for r in darts if r.tip_error_px is not None]
    return {
        "n": len(results),
        "accuracy_pct": _pct(sum(r.passed for r in darts), len(darts)),
        "accuracy_td_pct": _pct(sum(r.passed for r in td), len(td)),
        "false_dart_pct": _pct(sum(not r.passed for r in neg), len(neg)),
        "takeout_ok_pct": _pct(sum(r.passed for r in results if r.kind == "takeout"),
                               sum(r.kind == "takeout" for r in results)),
        "tip_error_px_median": round(statistics.median(errs), 2) if errs else None,
    }


def evaluate_dir(root: Path, cfg: DetectionConfig) -> tuple[list[CaseResult], dict]:
    results = [run_case(load_case(d), cfg) for d in list_cases(root)]
    return results, summarize(results)


def default_config() -> DetectionConfig:
    cfg, _ = load_detection_config(tomllib.loads(CONFIG_PATH.read_text()), {})
    return cfg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="dartscore.evaluate")
    ap.add_argument("root", type=Path)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args(argv)
    results, summary = evaluate_dir(args.root, default_config())
    print(f"{'caso':30s} {'tipo':8s} {'esperado':8s} {'obtenido':8s} {'err_px':>7s}  ok")
    for r in results:
        err = f"{r.tip_error_px:7.2f}" if r.tip_error_px is not None else "      -"
        print(f"{r.name:30s} {r.kind:8s} {str(r.expected_sector):8s} {str(r.got_sector or r.kind_got):8s} {err}  "
              f"{'si' if r.passed else 'NO'}")
    print("resumen:", json.dumps(summary, ensure_ascii=False))
    if args.json:
        args.json.write_text(json.dumps({"cases": {r.name: asdict(r) for r in results}, "summary": summary},
                                        ensure_ascii=False, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
