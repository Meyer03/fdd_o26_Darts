"""Dibujo de la ventana: cámara(s) con anillos y sectores a la izquierda, marcador a la derecha.

Con dos cámaras (día 3) se ven las dos a la vez, lado a lado, cada una recortada a la diana.

OpenCV (fuentes Hershey) no dibuja acentos: los textos en pantalla van sin tildes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from dartscore.board import (
    CALIBRATION_LABELS,
    CALIBRATION_POINTS_MM,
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
from dartscore.calibration import board_to_image, image_to_board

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
VIEW_RADIUS_MM = 280.0  # con dos cámaras, cada vista muestra la diana hasta el anillo centinela
VIEW_MARGIN_MM = 20.0
LOUPE_ZOOM = 6  # la lupa de la calibración amplía 6 veces el cuadro original
LOUPE_HALF_PX = 22  # media ventana de la lupa, en px del cuadro original
GUIDE_SIZE = 180  # dibujo de la diana que dice qué cruce toca
GUIDE_NEXT = (0, 220, 255)  # amarillo: el cruce que sigue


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


@dataclass(frozen=True)
class View:
    """Una cámara en la ventana: su rectángulo `src` del cuadro se dibuja en (x0, y0) con tamaño w×h."""
    camera: int
    x0: int
    y0: int
    w: int
    h: int
    src: tuple[int, int, int, int]  # x0, y0, x1, y1 en px del cuadro de esa cámara
    scale: float  # px de pantalla por px del cuadro
    area_w: int = 0  # ancho de toda la zona de cámaras (a su derecha va el marcador); 0 = x0 + w


def view_source(H: np.ndarray | None, frame_size: tuple[int, int],
                margin_mm: float = VIEW_MARGIN_MM) -> tuple[int, int, int, int]:
    """Parte del cuadro que se muestra: todo sin calibración; con ella, la diana hasta 280 mm + margen."""
    w, h = frame_size
    if H is None:
        return 0, 0, w, h
    r = VIEW_RADIUS_MM + margin_mm
    pts = np.array([board_to_image(H, r * math.cos(a), r * math.sin(a))
                    for a in np.linspace(0, 2 * math.pi, RING_SAMPLES, endpoint=False)])
    x0, y0 = np.floor(pts.min(axis=0)).astype(int)
    x1, y1 = np.ceil(pts.max(axis=0)).astype(int)
    x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(w, int(x1)), min(h, int(y1))
    if x1 - x0 < 2 or y1 - y0 < 2:  # calibración fuera del cuadro: mejor ver todo
        return 0, 0, w, h
    return x0, y0, x1, y1


def layout2(frame_sizes: list[tuple[int, int] | None], Hs: list[np.ndarray | None],
            display_width_px: int) -> list[View]:
    """Vistas de las cámaras. Una cámara: como hoy (cuadro completo). Dos: lado a lado, recortadas."""
    if len(frame_sizes) == 1:
        lay = layout(frame_sizes[0], display_width_px)
        size = frame_sizes[0] or (lay.view_w, lay.view_h)
        return [View(1, 0, 0, lay.view_w, lay.view_h, (0, 0, size[0], size[1]), lay.scale, lay.view_w)]
    area = display_width_px - PANEL_W
    box = area // len(frame_sizes)
    views = []
    for i, (size, H) in enumerate(zip(frame_sizes, Hs)):
        bx = i * box
        if size is None:
            views.append(View(i + 1, bx, 0, box, box, (0, 0, box, box), 1.0, area))
            continue
        src = view_source(H, size)
        sw, sh = src[2] - src[0], src[3] - src[1]
        s = min(box / sw, box / sh)
        w, h = max(1, int(sw * s)), max(1, int(sh * s))
        views.append(View(i + 1, bx + (box - w) // 2, (box - h) // 2, w, h, src, s, area))
    return views


def window_to_frame(views: list[View], x: float, y: float) -> tuple[int, float, float] | None:
    """Clic en la ventana → (cámara, u, v) en px del cuadro de esa cámara; None fuera de las vistas."""
    for v in views:
        if v.x0 <= x < v.x0 + v.w and v.y0 <= y < v.y0 + v.h:
            return v.camera, v.src[0] + (x - v.x0) / v.scale, v.src[1] + (y - v.y0) / v.scale
    return None


def dart_point(ctrl, tip_px_cam1: tuple[float, float], camera: int) -> tuple[float, float] | None:
    """Dónde se ve en `camera` un dardo guardado en px de la cámara 1 (se pasa por la diana)."""
    if camera == 1:
        return tip_px_cam1
    if ctrl.H is None or getattr(ctrl, "H2", None) is None:
        return None
    return board_to_image(ctrl.H2, *image_to_board(ctrl.H, *tip_px_cam1))


def display_Hs(ctrl, n_cameras: int) -> list[np.ndarray | None]:
    """Calibración con que se recorta cada vista; la que se está calibrando se ve completa."""
    Hs = [ctrl.H, getattr(ctrl, "H2", None)][:n_cameras]
    if ctrl.calibrating is not None:
        cam = getattr(ctrl, "calibrating_camera", None)
        Hs = [None if cam in (None, i + 1) else H for i, H in enumerate(Hs)]
    return Hs


def screen_views(ctrl, frame_sizes: list, display_width_px: int) -> list[View]:
    """Vistas de la ventana: al calibrar, solo esa cámara, completa y con todo el ancho; si no, layout2."""
    cam = getattr(ctrl, "calibrating_camera", None)
    if ctrl.calibrating is not None and cam is not None and cam <= len(frame_sizes) and frame_sizes[cam - 1]:
        lay = layout(frame_sizes[cam - 1], display_width_px)
        w, h = frame_sizes[cam - 1]
        return [View(cam, 0, 0, lay.view_w, lay.view_h, (0, 0, w, h), lay.scale, lay.view_w)]
    return layout2(frame_sizes, display_Hs(ctrl, len(frame_sizes)), display_width_px)


def guide_point(n: int) -> tuple[float, float]:
    """Dónde cae el cruce n de la calibración en el dibujo guía (20 arriba)."""
    c, r = GUIDE_SIZE / 2, GUIDE_SIZE / 2 - 22
    x, y = CALIBRATION_POINTS_MM[n]
    return c + r * x / R_DOUBLE_OUTER_MM, c - r * y / R_DOUBLE_OUTER_MM


def calibration_guide(n: int) -> np.ndarray:
    """Dibujo pequeño de la diana con los números, los cruces ya dados y el que sigue (n)."""
    g = np.full((GUIDE_SIZE, GUIDE_SIZE, 3), 30, np.uint8)
    c, r = GUIDE_SIZE / 2, GUIDE_SIZE / 2 - 22
    ci = (int(c), int(c))
    for rr in (r, r * R_DOUBLE_INNER_MM / R_DOUBLE_OUTER_MM, r * R_TREBLE_OUTER_MM / R_DOUBLE_OUTER_MM):
        cv2.circle(g, ci, int(rr), GRAY, 1, cv2.LINE_AA)
    for k in range(len(SECTOR_ORDER)):
        a = math.radians(TOP_DEG + SECTOR_WIDTH_DEG / 2 - k * SECTOR_WIDTH_DEG)
        cv2.line(g, ci, (int(c + r * math.cos(a)), int(c - r * math.sin(a))), (90, 90, 90), 1, cv2.LINE_AA)
    for k, num in enumerate(SECTOR_ORDER):
        a = math.radians(TOP_DEG - k * SECTOR_WIDTH_DEG)
        u, v = c + (r + 12) * math.cos(a), c - (r + 12) * math.sin(a)
        cv2.putText(g, str(num), (int(u - 7), int(v + 4)), FONT, 0.32, WHITE, 1, cv2.LINE_AA)
    for i in range(4):
        u, v = guide_point(i)
        if i < n:
            cv2.circle(g, (int(round(u)), int(round(v))), 5, CYAN, -1, cv2.LINE_AA)
    u, v = guide_point(n)
    cv2.circle(g, (int(round(u)), int(round(v))), 11, GUIDE_NEXT, 2, cv2.LINE_AA)
    cv2.circle(g, (int(round(u)), int(round(v))), 5, GUIDE_NEXT, -1)
    return g


def _draw_loupe(img, frame, view: View, cursor_uv, clicked) -> None:
    """Recuadro ampliado alrededor del cursor, con una cruz, para atinar al alambre."""
    u, v = cursor_uv
    fh, fw = frame.shape[:2]
    half = LOUPE_HALF_PX
    cx, cy = int(round(u)), int(round(v))
    x0, y0 = cx - half, cy - half
    patch = np.zeros((2 * half + 1, 2 * half + 1, 3), np.uint8)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(fw, cx + half + 1), min(fh, cy + half + 1)
    if sx1 > sx0 and sy1 > sy0:
        patch[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = frame[sy0:sy1, sx0:sx1]
    big = cv2.resize(patch, None, fx=LOUPE_ZOOM, fy=LOUPE_ZOOM, interpolation=cv2.INTER_NEAREST)
    side = big.shape[0]
    mid = half * LOUPE_ZOOM + LOUPE_ZOOM // 2
    for p in clicked:
        pu, pv = (p[0] - x0) * LOUPE_ZOOM + LOUPE_ZOOM // 2, (p[1] - y0) * LOUPE_ZOOM + LOUPE_ZOOM // 2
        if 0 <= pu < side and 0 <= pv < side:
            cv2.drawMarker(big, (int(pu), int(pv)), CYAN, cv2.MARKER_CROSS, 30, 2)
    cv2.line(big, (mid, 0), (mid, mid - 8), RED, 1)
    cv2.line(big, (mid, mid + 8), (mid, side - 1), RED, 1)
    cv2.line(big, (0, mid), (mid - 8, mid), RED, 1)
    cv2.line(big, (mid + 8, mid), (side - 1, mid), RED, 1)
    cv2.rectangle(big, (0, 0), (side - 1, side - 1), WHITE, 2)
    screen_u = (u - view.src[0]) * view.scale
    lx = 10 if screen_u > view.w / 2 else view.w - side - 10  # del lado contrario al cursor
    ly = 50
    if lx < 0 or ly + side > view.h:
        return
    img[ly:ly + side, lx:lx + side] = big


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


def _draw_view(img, frame, view: View, ctrl, overlay, camera_status: str, cursor=None) -> None:
    """Dibuja una cámara en `img` (el recorte de la ventana que le toca, de view.w×view.h)."""
    small = view.w < 600
    if frame is None:
        img[:] = (40, 40, 40)
        name = "Sin camara" if view.camera == 1 else "Sin camara 2"
        msg = name if camera_status != "ok" else "Esperando cuadro..."
        _text(img, msg, (12, view.h // 2), RED, 0.8 if small else 1.2, 2)
        _text(img, "Puedes seguir anotando con el teclado", (12, view.h // 2 + 34), WHITE, 0.45 if small else 0.7)
        return
    x0, y0, x1, y1 = view.src
    img[:] = cv2.resize(frame[y0:y1, x0:x1], (view.w, view.h), interpolation=cv2.INTER_AREA)
    s, off = view.scale, np.array([x0, y0], dtype=np.float64)

    def at(p):
        return (np.asarray(p, dtype=np.float64) - off) * s

    calibrating_here = ctrl.calibrating is not None and getattr(ctrl, "calibrating_camera", None) in (None, view.camera)
    if overlay is not None and not calibrating_here:
        for pts, closed in overlay["lines"]:
            cv2.polylines(img, [np.round(at(pts)).astype(np.int32)], closed, GREEN, 1, cv2.LINE_AA)
        for label, uv in overlay["labels"]:
            u, v = at(uv)
            _text(img, label, (u - 10, v + 6), YELLOW, 0.5)
    if ctrl.calibrating is None:
        _draw_darts(img, ctrl, view, at)
    elif calibrating_here:
        if getattr(ctrl, "calibrating_camera", None) == view.camera or len(ctrl.calibrating) == 0:
            for i, p in enumerate(ctrl.calibrating):
                u, v = at(p)
                cv2.drawMarker(img, (int(u), int(v)), CYAN, cv2.MARKER_CROSS, 24, 2)
                _text(img, CALIBRATION_LABELS[i], (u + 8, v - 8), CYAN, 0.6)
        n = len(ctrl.calibrating)
        _text(img, f"CALIBRAR CAMARA {view.camera}: clic en cruce {CALIBRATION_LABELS[n]} ({n + 1}/4)"
              + ("" if small else "  Esc cancela"), (12, 30), CYAN, 0.55 if small else 0.8, 2)
        g = calibration_guide(n)
        gy = view.h - GUIDE_SIZE - 10
        if gy > 40 and GUIDE_SIZE + 10 < view.w:
            img[gy:gy + GUIDE_SIZE, 10:10 + GUIDE_SIZE] = g
        if cursor is not None and cursor[0] == view.camera:
            _draw_loupe(img, frame, view, cursor[1:], ctrl.calibrating)


def _draw_darts(img, ctrl, view: View, at) -> None:
    """Marca cada dardo visible con posición en la imagen: verde (seguro), naranja (revisar), amarillo (seleccionado)."""
    low = ctrl.detection.confidence_low if ctrl.detection else DEFAULT_CONFIDENCE_LOW
    for i in ctrl.visible():
        d = ctrl.inputs[i]
        if d.tip_px is None:
            continue
        p = dart_point(ctrl, d.tip_px, view.camera)
        if p is None:
            continue
        selected = i == ctrl.selected
        conf = d.confidence if d.confidence is not None else 1.0
        color = YELLOW if selected else (GREEN if conf >= low else ORANGE)
        u, v = at(p)
        c = (int(u), int(v))
        cv2.circle(img, c, DART_MARK_RADIUS_PX, color, 3 if selected else 2, cv2.LINE_AA)
        _text(img, ctrl.records[i]["sector"], (c[0] + 12, c[1] - 10), color, 0.6, 2 if selected else 1)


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
    cams = [f"Camara: {info.get('camera', '-')}", f"Diana: {info.get('board', 'sin calibrar')}"]
    if "camera2" in info:
        cams = [f"cam 1: {info.get('camera', '-')}", f"  {info.get('board', 'sin calibrar')}",
                f"cam 2: {info['camera2']}", f"  {info.get('board2', 'sin calibrar')}"]
        if info.get("separation"):
            cams.append(f"separacion: {info['separation']}")
    lines = cams + ["Enter anotar | Borrar: letra o deshacer", "Tab elegir | A alternativa | R recoger",
                    "K calibrar | N nueva | Esc x2 salir"]
    yb = MIN_H - 26 * len(lines) + 4
    for line in lines:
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


def render_views(frames: list, ctrl, views: list[View], overlays: list, statuses: list[str],
                 info: dict, cursor: tuple | None = None) -> np.ndarray:
    """Ventana completa con una o dos cámaras (día 3) y el marcador a la derecha."""
    left = max(max(v.area_w, v.x0 + v.w) for v in views)
    h = max(max(v.y0 + v.h for v in views), MIN_H)
    canvas = np.zeros((h, left + PANEL_W, 3), dtype=np.uint8)
    for view in views:  # cada vista toma el cuadro, la guía y el estado de su cámara
        i = view.camera - 1
        _draw_view(canvas[view.y0:view.y0 + view.h, view.x0:view.x0 + view.w], frames[i], view, ctrl,
                   overlays[i] if i < len(overlays) else None, statuses[i], cursor)
    _draw_panel(canvas, left, ctrl, info)
    return canvas


def render(frame, ctrl, lay: Layout, overlay, camera_status: str, info: dict) -> np.ndarray:
    """Una sola cámara, como hasta el día 2."""
    size = (frame.shape[1], frame.shape[0]) if frame is not None else (lay.view_w, lay.view_h)
    view = View(1, 0, 0, lay.view_w, lay.view_h, (0, 0, size[0], size[1]), lay.scale, lay.view_w)
    return render_views([frame], ctrl, [view], [overlay], [camera_status], info)
