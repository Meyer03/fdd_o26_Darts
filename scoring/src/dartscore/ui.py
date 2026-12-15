"""Dibujo de la ventana: cámara con anillos y sectores a la izquierda, marcador a la derecha.

OpenCV (fuentes Hershey) no dibuja acentos: los textos en pantalla van sin tildes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from dartscore.board import (
    CALIBRATION_LABELS,
    R_BULL_INNER_MM,
    R_BULL_OUTER_MM,
    R_DOUBLE_INNER_MM,
    R_DOUBLE_OUTER_MM,
    R_TREBLE_INNER_MM,
    R_TREBLE_OUTER_MM,
    SECTOR_ORDER,
    SECTOR_WIDTH_DEG,
    TOP_DEG,
)
from dartscore.calibration import board_to_image

PANEL_W = 440
MIN_H = 620
FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE, GRAY, GREEN, RED, YELLOW, CYAN = (255, 255, 255), (150, 150, 150), (80, 220, 80), (60, 60, 240), (0, 220, 255), (255, 220, 0)
ORANGE = (0, 140, 255)
DART_MARK_RADIUS_PX = 9
DEFAULT_CONFIDENCE_LOW = 0.7  # sin config de detección
RING_RADII_MM = (R_BULL_INNER_MM, R_BULL_OUTER_MM, R_TREBLE_INNER_MM, R_TREBLE_OUTER_MM, R_DOUBLE_INNER_MM, R_DOUBLE_OUTER_MM)
RING_SAMPLES = 90
LABEL_RADIUS_MM = 190.0


@dataclass(frozen=True)
class Layout:
    scale: float  # px de pantalla por px del cuadro original
    view_w: int
    view_h: int


def layout(frame_size: tuple[int, int] | None, display_width_px: int) -> Layout:
    view_w = display_width_px - PANEL_W
    if frame_size is None:
        return Layout(1.0, view_w, int(view_w * 9 / 16))
    w, h = frame_size
    scale = view_w / w
    return Layout(scale, view_w, int(round(h * scale)))


def board_overlay(H: np.ndarray) -> dict:
    """Polilíneas (en px del cuadro original) de anillos y bordes de sector, y posición de los números."""
    lines = []
    for r in RING_RADII_MM:
        pts = [board_to_image(H, r * math.cos(a), r * math.sin(a))
               for a in np.linspace(0, 2 * math.pi, RING_SAMPLES, endpoint=False)]
        lines.append((np.array(pts), True))
    for k in range(len(SECTOR_ORDER)):
        a = math.radians(TOP_DEG + SECTOR_WIDTH_DEG / 2 - k * SECTOR_WIDTH_DEG)
        p0 = board_to_image(H, R_BULL_OUTER_MM * math.cos(a), R_BULL_OUTER_MM * math.sin(a))
        p1 = board_to_image(H, R_DOUBLE_OUTER_MM * math.cos(a), R_DOUBLE_OUTER_MM * math.sin(a))
        lines.append((np.array([p0, p1]), False))
    labels = []
    for k, n in enumerate(SECTOR_ORDER):
        a = math.radians(TOP_DEG - k * SECTOR_WIDTH_DEG)
        labels.append((str(n), board_to_image(H, LABEL_RADIUS_MM * math.cos(a), LABEL_RADIUS_MM * math.sin(a))))
    return {"lines": lines, "labels": labels}


def _text(img, s, org, color=WHITE, scale=0.6, thick=1):
    cv2.putText(img, s, (int(org[0]), int(org[1])), FONT, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, (int(org[0]), int(org[1])), FONT, scale, color, thick, cv2.LINE_AA)


def _draw_view(canvas, frame, lay: Layout, ctrl, overlay, camera_status: str) -> None:
    view = canvas[: lay.view_h, : lay.view_w]
    if frame is None:
        view[:] = (40, 40, 40)
        msg = "Sin camara" if camera_status != "ok" else "Esperando cuadro..."
        _text(view, msg, (lay.view_w // 2 - 120, lay.view_h // 2), RED, 1.2, 2)
        _text(view, "Puedes seguir anotando con el teclado", (lay.view_w // 2 - 230, lay.view_h // 2 + 40), WHITE, 0.7)
        return
    view[:] = cv2.resize(frame, (lay.view_w, lay.view_h), interpolation=cv2.INTER_AREA)
    s = lay.scale
    if overlay is not None and ctrl.calibrating is None:
        for pts, closed in overlay["lines"]:
            cv2.polylines(view, [np.round(pts * s).astype(np.int32)], closed, GREEN, 1, cv2.LINE_AA)
        for label, (u, v) in overlay["labels"]:
            _text(view, label, (u * s - 10, v * s + 6), YELLOW, 0.5)
    if ctrl.calibrating is None:
        _draw_darts(view, ctrl, s)
    if ctrl.calibrating is not None:
        for i, (u, v) in enumerate(ctrl.calibrating):
            cv2.drawMarker(view, (int(u * s), int(v * s)), CYAN, cv2.MARKER_CROSS, 24, 2)
            _text(view, CALIBRATION_LABELS[i], (u * s + 8, v * s - 8), CYAN, 0.6)
        n = len(ctrl.calibrating)
        _text(view, f"CALIBRAR: clic en cruce {CALIBRATION_LABELS[n]} ({n + 1}/4)  Esc cancela",
              (12, 30), CYAN, 0.8, 2)


def _draw_darts(view, ctrl, s: float) -> None:
    """Marca cada dardo visible con posición en la imagen: verde (seguro), naranja (revisar), amarillo (seleccionado)."""
    low = ctrl.detection.confidence_low if ctrl.detection else DEFAULT_CONFIDENCE_LOW
    for i in ctrl.visible():
        d = ctrl.inputs[i]
        if d.tip_px is None:
            continue
        selected = i == ctrl.selected
        conf = d.confidence if d.confidence is not None else 1.0
        color = YELLOW if selected else (GREEN if conf >= low else ORANGE)
        c = (int(d.tip_px[0] * s), int(d.tip_px[1] * s))
        cv2.circle(view, c, DART_MARK_RADIUS_PX, color, 3 if selected else 2, cv2.LINE_AA)
        _text(view, ctrl.records[i]["sector"], (c[0] + 12, c[1] - 10), color, 0.6, 2 if selected else 1)


def _draw_panel(canvas, x0: int, ctrl, info: dict) -> None:
    st = ctrl.state
    y = 40
    _text(canvas, f"501  -  Ronda {st.turn}", (x0 + 20, y), WHITE, 0.9, 2)
    y += 50
    for i, (p, r) in enumerate(zip(st.players, st.remaining)):
        current = i == st.current and st.winner is None
        color = YELLOW if current else (GREEN if st.winner == p else WHITE)
        _text(canvas, ("> " if current else "  ") + p, (x0 + 20, y), color, 0.8, 2 if current else 1)
        _text(canvas, str(r), (x0 + PANEL_W - 110, y), color, 0.9, 2)
        y += 38
    y += 15
    darts = [h.label for h in st.darts] + ["_"] * (3 - len(st.darts))
    _text(canvas, "Dardos: " + "  ".join(darts), (x0 + 20, y), WHITE, 0.8)
    y += 45
    _text(canvas, "Escribe: " + ctrl.input_text + "|", (x0 + 20, y), CYAN, 0.9, 2)
    if ctrl.input_text:
        target = (f"reemplaza dardo {ctrl.records[ctrl.selected]['dart_number']}"
                  if ctrl.selected is not None and ctrl.selection_explicit else "dardo nuevo")
        _text(canvas, "-> " + target, (x0 + 250, y), CYAN, 0.5)
    y += 45
    if ctrl.selected is not None:
        d, r = ctrl.inputs[ctrl.selected], ctrl.records[ctrl.selected]
        conf = f" {d.confidence:.0%}" if d.confidence is not None else ""
        alt = f" | A: {d.alternative.label}" if d.alternative else ""
        _text(canvas, f"{'Auto' if d.origin == 'auto' else 'Dardo'}: {r['sector']}{conf}  Enter ok{alt}",
              (x0 + 20, y), YELLOW, 0.55)
        y += 28
    if ctrl.collecting:
        _text(canvas, "RECOLECTANDO - R para reanudar", (x0 + 20, y), YELLOW, 0.55)
        y += 28
    if ctrl.last_turn:
        _text(canvas, "Anterior: " + ctrl.last_turn, (x0 + 20, y), GRAY, 0.55)
    y += 35
    for line in _wrap(ctrl.message, 38):
        _text(canvas, line, (x0 + 20, y), RED if ctrl.message_is_error else GREEN, 0.55)
        y += 24
    yb = MIN_H - 156
    for line in (f"Camara: {info.get('camera', '-')}", f"Diana: {info.get('board', 'sin calibrar')}",
                 "Enter anotar | Borrar: letra o deshacer", "Tab elegir | A alternativa | R recoger",
                 "K calibrar | N nueva | Esc x2 salir"):
        _text(canvas, line, (x0 + 20, yb), GRAY, 0.5)
        yb += 26


def _wrap(text: str, width: int) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width and cur:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    return lines + ([cur] if cur else [])


def render(frame, ctrl, lay: Layout, overlay, camera_status: str, info: dict) -> np.ndarray:
    h = max(lay.view_h, MIN_H)
    canvas = np.zeros((h, lay.view_w + PANEL_W, 3), dtype=np.uint8)
    _draw_view(canvas, frame, lay, ctrl, overlay, camera_status)
    _draw_panel(canvas, lay.view_w, ctrl, info)
    return canvas
