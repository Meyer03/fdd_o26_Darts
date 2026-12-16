"""Casos fijos (S5): recorte de la diana antes/después + resultado esperado, y su captura en vivo.

Formato de un caso (carpeta): before.png, after.png (recorte en color, PNG sin pérdida) y
case.json con kind ("dart" | "no_dart" | "takeout"), calibration_points_px (en px del
recorte), expected_sector, expected_tip_px, notes y source_session. Ver tests/fixtures/README.md.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from dartscore.calibration import compute_homography

KINDS = ("dart", "no_dart", "takeout")


@dataclass(frozen=True)
class Case:
    name: str
    before: np.ndarray
    after: np.ndarray
    H: np.ndarray
    kind: str
    expected_sector: str | None
    expected_tip_px: tuple[float, float] | None


def write_case(path: Path, before_bgr, after_bgr, calibration_points_px, kind: str,
               expected_sector: str | None, expected_tip_px, notes: str = "", source_session: str = "",
               extra: dict | None = None) -> Path:
    if kind not in KINDS:
        raise ValueError(f"kind debe ser uno de {KINDS}, llegó {kind!r}")
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path / "before.png"), before_bgr)
    cv2.imwrite(str(path / "after.png"), after_bgr)
    meta = {
        "kind": kind,
        "calibration_points_px": [[float(u), float(v)] for u, v in calibration_points_px],
        "expected_sector": expected_sector,
        "expected_tip_px": [float(c) for c in expected_tip_px] if expected_tip_px is not None else None,
        "notes": notes,
        "source_session": source_session,
        **(extra or {}),
    }
    (path / "case.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    return path


def load_case(path: Path) -> Case:
    path = Path(path)
    meta = json.loads((path / "case.json").read_text())
    before = cv2.imread(str(path / "before.png"), cv2.IMREAD_COLOR)
    after = cv2.imread(str(path / "after.png"), cv2.IMREAD_COLOR)
    if before is None or after is None:
        raise ValueError(f"Faltan before.png o after.png en {path}")
    tip = meta.get("expected_tip_px")
    return Case(path.name, before, after,
                compute_homography([tuple(p) for p in meta["calibration_points_px"]]),
                meta["kind"], meta.get("expected_sector"), tuple(tip) if tip is not None else None)


def list_pairs(root: Path) -> list[Path]:
    """Casos de dos cámaras (día 3): carpetas con pair.json y, dentro, cam1/ y cam2/ (cada una un caso)."""
    root = Path(root)
    return sorted(p for p in root.iterdir() if (p / "pair.json").exists()) if root.exists() else []


def list_cases(root: Path) -> list[Path]:
    root = Path(root)
    return sorted(p for p in root.iterdir() if (p / "case.json").exists()) if root.exists() else []


class CaptureWriter:
    """Guarda recortes de la diana durante la partida (solo con --capture; logs/ no se sube).

    Los casos de dardo esperan al final del turno (finalize) para tomar el sector confirmado
    o corregido; si se corrigió con un clic, ese clic es la punta verdadera.
    """

    def __init__(self, root: Path, session_id: str) -> None:
        self.root = Path(root)
        self.session_id = session_id
        self._seq = 0
        self._pending: list[tuple[Path, int, dict]] = []

    def add(self, kind: str, before_bgr, after_bgr, calib_pts_frame, roi_origin: tuple[int, int],
            record_index: int | None = None, detected_sector: str | None = None,
            tip_px: tuple[float, float] | None = None) -> Path:
        self._seq += 1
        x0, y0 = roi_origin
        pts = [(u - x0, v - y0) for u, v in calib_pts_frame]
        tip = (tip_px[0] - x0, tip_px[1] - y0) if tip_px is not None else None
        d = self.root / f"{self._seq:04d}"
        args = dict(notes="", source_session=self.session_id,
                    extra={"detected_sector": detected_sector, "detected_tip_px": list(tip) if tip else None})
        expected = None if kind != "dart" else detected_sector
        write_case(d, before_bgr, after_bgr, pts, kind, expected, tip, **args)
        if kind == "dart" and record_index is not None:
            self._pending.append((d, record_index, {"roi_origin": (x0, y0)}))
        return d

    def add_pair(self, cam1: tuple, cam2: tuple | None, record_index: int | None, detected_sector: str | None,
                 extra: dict | None = None) -> Path:
        """Las dos vistas de un dardo (día 3): <root>/<nnnn>/pair.json, cam1/ y cam2/.

        cam1 y cam2: (before_bgr, after_bgr, calib_pts del cuadro, roi_origin, tip_px del cuadro o None).
        Sin cámara 2 (None) solo se escribe cam1/.
        """
        self._seq += 1
        d = self.root / f"{self._seq:04d}"
        for name, view in (("cam1", cam1), ("cam2", cam2)):
            if view is None:
                continue
            before, after, calib_pts, (x0, y0), tip_px = view
            pts = [(u - x0, v - y0) for u, v in calib_pts]
            tip = (tip_px[0] - x0, tip_px[1] - y0) if tip_px is not None else None
            # La punta detectada es una pista, no la verdad: expected_tip_px se marca a mano o con el clic.
            write_case(d / name, before, after, pts, "dart", detected_sector, None, source_session=self.session_id,
                       extra={"detected_sector": detected_sector, "detected_tip_px": list(tip) if tip else None})
        meta = {"kind": "dart", "expected_sector": detected_sector, "detected_sector": detected_sector,
                "source_session": self.session_id, "notes": "", **(extra or {})}
        (d / "pair.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
        if record_index is not None:
            self._pending.append((d, record_index, {"pair": True, "roi_origin": cam1[3]}))
        return d

    def _finalize_pair(self, d: Path, idx: int, info: dict, records: list[dict], tips: list) -> None:
        pair = json.loads((d / "pair.json").read_text())
        cams = [c for c in ("cam1", "cam2") if (d / c / "case.json").exists()]
        metas = {c: json.loads((d / c / "case.json").read_text()) for c in cams}
        if idx < len(records):
            pair["expected_sector"] = records[idx]["sector"]
            for m in metas.values():
                m["expected_sector"] = records[idx]["sector"]
            if records[idx].get("position_source") == "clicked" and tips[idx] is not None and "cam1" in metas:
                x0, y0 = info["roi_origin"]
                metas["cam1"]["expected_tip_px"] = [float(tips[idx][0] - x0), float(tips[idx][1] - y0)]
        else:
            pair["notes"] = "dardo deshecho: revisar a mano"
        (d / "pair.json").write_text(json.dumps(pair, ensure_ascii=False, indent=2) + "\n")
        for c, m in metas.items():
            (d / c / "case.json").write_text(json.dumps(m, ensure_ascii=False, indent=2) + "\n")

    def finalize(self, records: list[dict], tips: list) -> None:
        """Pone el sector final (y la punta clicada) en los casos de dardo pendientes."""
        for d, idx, info in self._pending:
            if info.get("pair"):
                self._finalize_pair(d, idx, info, records, tips)
                continue
            meta = json.loads((d / "case.json").read_text())
            if idx < len(records):
                meta["expected_sector"] = records[idx]["sector"]
                if records[idx].get("position_source") == "clicked" and tips[idx] is not None:
                    x0, y0 = info["roi_origin"]
                    meta["expected_tip_px"] = [float(tips[idx][0] - x0), float(tips[idx][1] - y0)]
            else:
                meta["notes"] = "dardo deshecho: revisar a mano"
            (d / "case.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
        self._pending.clear()
