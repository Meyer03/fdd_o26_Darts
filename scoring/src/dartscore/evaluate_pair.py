"""Evaluar pares de dos cámaras con cada método de fusión (día 3, Tarea 6).

Cada par (pair.json + cam1/ + cam2/) se analiza como hoy en cada vista (analyze_change con su
recorte y su H) y luego se fusiona con cada método. Con las puntas reales marcadas
(label_tips --pairs) se mide también el error en mm; la verdad es el promedio de las dos marcas
llevadas a la diana, y label_gap_mm (la distancia entre ellas) dice qué tan fiable es esa verdad.

Uso (desde scoring/):  PYTHONPATH=src .venv/bin/python -m dartscore.evaluate_pair <raíz> [--json out.json]
La raíz puede ser tests/fixtures_pair o logs/<sesión>/captures_pair.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from dartscore.analyze import analyze_change
from dartscore.board import score_point
from dartscore.calibration import image_to_board
from dartscore.detection_config import FUSION_METHODS, load_fusion_config
from dartscore.evaluate import CONFIG_PATH, default_config
from dartscore.fixtures import list_pairs, load_case
from dartscore.fusion import fuse, view_tip
from dartscore.vision import board_geometry, crop_gray

EXTRA_METHODS = ("cam2",)  # solo para comparar: la cámara 2 sola


@dataclass
class PairResult:
    name: str
    expected_sector: str | None
    truth_mm: tuple | None
    label_gap_mm: float | None
    methods: dict = field(default_factory=dict)  # método → (sector obtenido, error en mm)
    spread_mm: float | None = None
    cross_deg: float | None = None


def _view(case_dir: Path, det_cfg):
    """(ViewTip o None, punta real en mm o None) de una vista."""
    if not (case_dir / "case.json").exists():
        return None, None
    case = load_case(case_dir)
    h, w = case.before.shape[:2]
    geom = board_geometry(case.H, (w, h), det_cfg)
    r = analyze_change(crop_gray(case.before, geom), crop_gray(case.after, geom), geom, det_cfg)
    truth = image_to_board(case.H, *case.expected_tip_px) if case.expected_tip_px is not None else None
    return view_tip(r, case.H), (tuple(float(c) for c in truth) if truth is not None else None)


def run_pair(pair_dir: Path, det_cfg, fus_cfg) -> PairResult:
    pair_dir = Path(pair_dir)
    meta = json.loads((pair_dir / "pair.json").read_text())
    v1, t1 = _view(pair_dir / "cam1", det_cfg)
    v2, t2 = _view(pair_dir / "cam2", det_cfg)
    marks = [t for t in (t1, t2) if t is not None]
    truth = tuple(float(np.mean([m[i] for m in marks])) for i in (0, 1)) if marks else None
    gap = math.dist(t1, t2) if t1 is not None and t2 is not None else None
    res = PairResult(pair_dir.name, meta.get("expected_sector"), truth, gap)
    for m in FUSION_METHODS + EXTRA_METHODS:
        if m == "cam2":
            f = fuse(None, v2, fus_cfg)
        else:
            f = fuse(v1, v2, dataclasses.replace(fus_cfg, method=m))
        if f is None:
            res.methods[m] = (None, None)
            continue
        if m == FUSION_METHODS[0]:
            res.spread_mm, res.cross_deg = f.spread_mm, f.cross_deg
        err = round(math.dist(f.board_xy_mm, truth), 2) if truth is not None else None
        res.methods[m] = (score_point(*f.board_xy_mm).label, err)
    return res


def _pct(values, q):
    return round(float(np.percentile(values, q)), 2) if values else None


def summarize(results: list[PairResult]) -> dict:
    out = {}
    for m in FUSION_METHODS + EXTRA_METHODS:
        got = [(r.methods[m][0], r.methods[m][1], r.expected_sector) for r in results if m in r.methods]
        errs = [e for _, e, _ in got if e is not None]
        ok = sum(1 for s, _, exp in got if s is not None and s == exp)
        out[m] = {"n": len(got), "accuracy_pct": round(100 * ok / len(got), 1) if got else None,
                  "err_mm_median": _pct(errs, 50), "err_mm_p90": _pct(errs, 90)}
    gaps = [r.label_gap_mm for r in results if r.label_gap_mm is not None]
    out["label_gap_mm_max"] = round(max(gaps), 2) if gaps else None
    return out


def default_fusion_config():
    cfg, _ = load_fusion_config(tomllib.loads(CONFIG_PATH.read_text()), {})
    return cfg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="dartscore.evaluate_pair")
    ap.add_argument("root", type=Path)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args(argv)
    det_cfg, fus_cfg = default_config(), default_fusion_config()
    results = [run_pair(d, det_cfg, fus_cfg) for d in list_pairs(args.root)]
    methods = FUSION_METHODS + EXTRA_METHODS
    print(f"{'par':6s} {'esperado':8s} {'separ_mm':>8s} {'lineas':>6s}  " + "  ".join(f"{m:>16s}" for m in methods))
    for r in results:
        cells = []
        for m in methods:
            s, e = r.methods.get(m, (None, None))
            mark = "" if s is None else ("" if s == r.expected_sector else "*")
            cells.append(f"{(s or '-') + mark:>9s} {('%5.1f' % e) if e is not None else '    -':>6s}")
        sp = f"{r.spread_mm:8.1f}" if r.spread_mm is not None else "       -"
        cd = f"{r.cross_deg:6.0f}" if r.cross_deg is not None else "     -"
        print(f"{r.name:6s} {str(r.expected_sector):8s} {sp} {cd}  " + "  ".join(cells))
    summary = summarize(results)
    print("\nmétodo           acierto%   err_mm_mediana   err_mm_p90   n")
    for m in methods:
        s = summary[m]
        print(f"{m:16s} {str(s['accuracy_pct']):>8s}   {str(s['err_mm_median']):>14s}   {str(s['err_mm_p90']):>10s}   {s['n']}")
    print("label_gap_mm_max:", summary["label_gap_mm_max"], "   (* = sector distinto del esperado)")
    if args.json:
        args.json.write_text(json.dumps({"pairs": {r.name: dataclasses.asdict(r) for r in results},
                                         "summary": summary}, ensure_ascii=False, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
