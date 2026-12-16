"""Marcar a mano la punta real de los dardos de los casos fijos (expected_tip_px).

Con la punta real, `evaluate` mide el error de la punta en píxeles (tip_error_px) además del
sector. La persona da un clic donde el dardo entra a la diana; la herramienta no decide nada.

Uso (desde scoring/):  PYTHONPATH=src .venv/bin/python -m dartscore.label_tips tests/fixtures [--all] [--cases a,b]
       Pares (día 3):  ... -m dartscore.label_tips logs/<sesión>/captures_pair --pairs   (se marcan cam1 y cam2)

Teclas: clic = marcar la punta | Enter o Espacio = guardar y seguir | Tab = ver antes/después
        W/A/S/D = mover la ventana
        N = saltar sin guardar | B = volver al anterior | Esc = salir (lo guardado se queda)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from dartscore.analyze import analyze_change
from dartscore.board import score_point
from dartscore.calibration import image_to_board
from dartscore.evaluate import default_config
from dartscore.fixtures import list_cases, list_pairs, load_case
from dartscore.vision import board_geometry, crop_gray

WINDOW = "Punta real"
HALF_PX = 150  # media ventana alrededor del dardo, en px de la imagen
PAN_PX = 50  # cuánto se mueve la ventana con W/A/S/D
ZOOM = 2.5  # cada px de la imagen se ve ZOOM veces más grande en pantalla
KEY_ENTER, KEY_SPACE, KEY_TAB, KEY_ESC = (13, 10), 32, 9, 27
PAN = {"w": (0, -1), "a": (-1, 0), "s": (0, 1), "d": (1, 0)}


def zoom_window(center: tuple[float, float], size: tuple[int, int], half: int) -> tuple[int, int, int, int]:
    """Ventana (x0, y0, x1, y1) de 2*half px alrededor de center, movida para quedar dentro de la imagen."""
    w, h = size
    x0 = int(min(max(round(center[0]) - half, 0), max(w - 2 * half, 0)))
    y0 = int(min(max(round(center[1]) - half, 0), max(h - 2 * half, 0)))
    return x0, y0, min(x0 + 2 * half, w), min(y0 + 2 * half, h)


def view_to_image(pt: tuple[float, float], origin: tuple[int, int], zoom: float) -> tuple[float, float]:
    """Clic en la vista ampliada → coordenada de la imagen (centro de píxel = entero)."""
    return origin[0] + pt[0] / zoom - 0.5, origin[1] + pt[1] / zoom - 0.5


def set_expected_tip(case_dir: Path, tip: tuple[float, float]) -> None:
    path = case_dir / "case.json"
    meta = json.loads(path.read_text())
    meta["expected_tip_px"] = [round(float(tip[0]), 2), round(float(tip[1]), 2)]
    path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")


def _render(img: np.ndarray, win, click, header: str) -> np.ndarray:
    x0, y0, x1, y1 = win
    view = cv2.resize(img[y0:y1, x0:x1], None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_NEAREST)
    if click is not None:
        u, v = int(round((click[0] - x0 + 0.5) * ZOOM)), int(round((click[1] - y0 + 0.5) * ZOOM))
        cv2.drawMarker(view, (u, v), (0, 255, 255), cv2.MARKER_CROSS, 24, 1)
    bar = np.zeros((60, view.shape[1], 3), np.uint8)
    cv2.putText(bar, header, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.putText(bar, "clic punta | Enter guardar | Tab antes/despues | WASD mover | N saltar | B atras | Esc salir",
                (8, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
    return np.vstack([bar, view])


def _dart_center(case_dir: Path) -> tuple[float, float] | None:
    """Centro de lo que cambió (todo el dardo), para que la punta real quede a la vista aunque
    la detección haya tomado la aleta como punta."""
    case, cfg = load_case(case_dir), default_config()
    h, w = case.before.shape[:2]
    geom = board_geometry(case.H, (w, h), cfg)
    r = analyze_change(crop_gray(case.before, geom), crop_gray(case.after, geom), geom, cfg)
    if r.kind != "dart" or r.component is None:
        return None
    ys, xs = np.nonzero(r.component)
    return float(xs.mean()) + geom.roi[0], float(ys.mean()) + geom.roi[1]


def cases_to_label(root: Path, redo: bool, only: set[str] | None = None, pairs: bool = False) -> list:
    """(carpeta, case.json) de los casos a marcar. Con pairs, cam1 y cam2 de cada par, en orden."""
    dirs = ([p / c for p in list_pairs(root) for c in ("cam1", "cam2") if (p / c / "case.json").exists()]
            if pairs else list_cases(root))
    cases = []
    for d in dirs:
        meta = json.loads((d / "case.json").read_text())
        name = d.parent.name if pairs else d.name
        if only is not None:
            if name in only:
                cases.append((d, meta))
        elif meta["kind"] == "dart" and (redo or meta.get("expected_tip_px") is None):
            cases.append((d, meta))
    return cases


def label(root: Path, redo: bool, only: set[str] | None = None, pairs: bool = False) -> int:
    cases = cases_to_label(root, redo, only, pairs)
    state = {"click": None, "win": None}

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and state["win"] is not None:
            state["click"] = view_to_image((x, y - 60), state["win"][:2], ZOOM)

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)
    i, saved = 0, 0
    while 0 <= i < len(cases):
        d, meta = cases[i]
        after, before = cv2.imread(str(d / "after.png")), cv2.imread(str(d / "before.png"))
        h, w = after.shape[:2]
        H = load_case(d).H
        center = _dart_center(d) or meta.get("detected_tip_px") or (w / 2, h / 2)
        state["win"] = zoom_window(center, (w, h), HALF_PX)
        old = meta.get("expected_tip_px")
        state["click"] = tuple(old) if old else None
        show_before, move = False, 0
        while move == 0:
            img = before if show_before else after
            at = score_point(*image_to_board(H, *state["click"])).label if state["click"] is not None else "-"
            name = f"{d.parent.name} camara {d.name[-1]}" if pairs else d.name
            header = (f"{i + 1}/{len(cases)}  {name}  esperado {meta.get('expected_sector')}  clic {at}"
                      f"  ({'ANTES' if show_before else 'despues'})")
            cv2.imshow(WINDOW, _render(img, state["win"], state["click"], header))
            k = cv2.waitKey(30) & 0xFF
            if k in KEY_ENTER or k == KEY_SPACE:
                if state["click"] is not None:
                    set_expected_tip(d, state["click"])
                    meta["expected_tip_px"] = list(state["click"])
                    saved += 1
                    move = 1
            elif k == KEY_TAB:
                show_before = not show_before
            elif chr(k).lower() in PAN:
                dx, dy = PAN[chr(k).lower()]
                x0, y0, x1, y1 = state["win"]
                c = ((x0 + x1) / 2 + dx * PAN_PX, (y0 + y1) / 2 + dy * PAN_PX)
                state["win"] = zoom_window(c, (w, h), HALF_PX)
            elif k in (ord("n"), ord("N")):
                move = 1
            elif k in (ord("b"), ord("B")):
                move = -1 if i > 0 else 0
            elif k == KEY_ESC:
                move = len(cases)
        i += move
    cv2.destroyAllWindows()
    return saved


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--all", action="store_true", help="volver a marcar también los que ya tienen punta")
    ap.add_argument("--cases", help="solo estos casos, separados por coma (p. ej. 20261212-192542-0008,...)")
    ap.add_argument("--pairs", action="store_true", help="la raíz tiene pares de dos cámaras: marcar cam1 y cam2")
    args = ap.parse_args(argv)
    only = set(args.cases.split(",")) if args.cases else None
    print(f"Puntas guardadas: {label(args.root, args.all, only, args.pairs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
