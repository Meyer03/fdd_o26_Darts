"""Visor en vivo del operador: segunda ventana con el frame, el brazo y números (tarea 8b).

No se proyecta: es una herramienta de la laptop. Reutiliza el frame y los landmarks que la app ya
procesó (no abre la cámara ni corre la pose otra vez) y se dibuja en el hilo principal. No toca el
panel Coach ni escribe logs: la app registra `viewer_opened` y `viewer_closed`.

La parte pura (`overlay_values`, `overlay_lines`, `viewer_position`, `feedback_highlight`, `viewer_lines`) no
usa pygame y se prueba sin ventana. Tras cada lanzamiento, `draw(feedback=...)` resalta la articulación de la retro
(tarea 11) con el mismo caso y texto que el panel. Los números son los de las métricas (`coach.phases`,
`coach.kinematics`) sobre landmarks CRUDOS de un frame: sin suavizar. El texto visible nunca dice "error",
"bien" ni "mal".
"""

import os
from dataclasses import dataclass
from typing import Literal

import numpy as np

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pygame  # noqa: E402

from coach.kinematics import ARM_LANDMARKS, HIP_LANDMARKS, VISIBILITY, to_pixels  # noqa: E402
from coach.metrics import ratio  # noqa: E402  (mismo criterio que `elbow_drop`: nan si falta algo o el brazo mide 0)
from coach.phases import arm_points, elbow_angles, upper_arm_length  # noqa: E402
from coach.types import Feedback, FrameSample  # noqa: E402

JOINT_NAMES = ("Hombro", "Codo", "Muñeca", "Cadera")  # orden fijo

SEEN_COLOR = (0, 200, 0)
NOT_SEEN_COLOR = (220, 40, 40)
TEXT_COLOR = (255, 255, 255)
NOTE_COLOR = (160, 160, 160)
BONE_COLOR = (230, 230, 230)
BACKGROUND = (0, 0, 0)
TEXT_BACKDROP = (20, 20, 20)
HIGHLIGHT_COLOR = (255, 210, 0)  # articulación de la última retro

VIEWER_TITLE = "coach · visor"
VIEWER_SIZE = (960, 540)
CORNER_POSITION = (40, 60)  # esquina de la pantalla 0, para no nacer encima de la ventana Coach (centrada)
FONT_PX = 30
JOINT_RADIUS = 7
BONE_WIDTH = 3
TEXT_MARGIN = 10
# Anillo de la retro: de dibujo, no es un umbral. Va por fuera del círculo de la articulación, con un hueco
# para que el relleno (verde/rojo = se ve / no se ve) siga a la vista.
RING_WIDTH = 3
RING_GAP = 2
RING_RADIUS = JOINT_RADIUS + RING_GAP + RING_WIDTH

FEEDBACK_HEADER = "Último lanzamiento · {case}"
_FEEDBACK_JOINTS = {"elbow": "Codo", "shoulder": "Hombro"}
_JOINT_KINDS = ("rule", "experiment", "deviation", "corrective")
_RING_COLORS = {"joint": HIGHLIGHT_COLOR, "all": SEEN_COLOR, "no_eval": NOTE_COLOR}  # sin anillo: texto blanco

NO_VALUE = "—"
NO_POSE = "Sin pose"
RAW_NOTE = "Landmarks crudos, sin suavizar"


def _centered_on_display(i: int) -> int:
    """SDL_WINDOWPOS_CENTERED_DISPLAY(i) de SDL2: centra la ventana en la pantalla `i`."""
    return 0x2FFF0000 | i


@dataclass(frozen=True)
class JointView:
    name: str  # uno de JOINT_NAMES
    xy_px: tuple[float, float] | None  # píxeles del frame; None si la posición es NaN
    visibility: float | None  # None si es NaN
    seen: bool  # visibility >= min_visibility (NaN = no se ve), como en quality_gate


@dataclass(frozen=True)
class OverlayValues:
    has_pose: bool  # False si los landmarks son todos NaN (frame sin pose)
    elbow_angle_deg: float  # nan si no se puede calcular
    elbow_height: float  # (y_codo − y_hombro) / brazo superior; + = codo ABAJO del hombro; nan si no se puede
    joints: tuple[JointView, ...]  # hombro, codo, muñeca, cadera del lado `side`


def overlay_values(landmarks: np.ndarray, width: int, height: int, side: str, min_visibility: float) -> OverlayValues:
    """Números en vivo de un frame (landmarks crudos). Nunca lanza por NaN."""
    landmarks = np.asarray(landmarks, dtype=np.float64)
    px = to_pixels(landmarks, width, height)[None]  # una "ventana" de 1 frame: la mediana es ese frame
    angle = float(elbow_angles(px, side)[0])
    upper = upper_arm_length(px, side)
    shoulder, elbow, _ = arm_points(px, side)
    with np.errstate(invalid="ignore"):
        drop = float(elbow[0, 1] - shoulder[0, 1])  # y crece hacia abajo: + = codo abajo, como `elbow_drop`
    indices = (*ARM_LANDMARKS[side], HIP_LANDMARKS[side])
    joints = []
    for name, idx in zip(JOINT_NAMES, indices, strict=True):
        xy = px[0, idx]
        vis = float(landmarks[idx, VISIBILITY])
        has_vis = bool(np.isfinite(vis))
        joints.append(
            JointView(
                name=name,
                xy_px=(float(xy[0]), float(xy[1])) if np.all(np.isfinite(xy)) else None,
                visibility=vis if has_vis else None,
                seen=bool(has_vis and vis >= min_visibility),
            )
        )
    return OverlayValues(
        has_pose=bool(np.isfinite(landmarks[:, :2]).any()),
        elbow_angle_deg=angle,
        elbow_height=ratio(drop, upper),
        joints=tuple(joints),
    )


def overlay_lines(
    values: OverlayValues, fps: float | None, pose_latency_ms: float | None
) -> list[tuple[str, tuple[int, int, int]]]:
    """Líneas de texto del visor con su color, en orden fijo (ver brief 8b)."""
    lines: list[tuple[str, tuple[int, int, int]]] = []
    if not values.has_pose:
        lines.append((NO_POSE, TEXT_COLOR))
    else:
        seen = {j.name: j.seen for j in values.joints}
        # No se muestra un número medido sobre una articulación que no se ve (coach/AGENTS.md C3).
        angle_ok = seen["Hombro"] and seen["Codo"] and seen["Muñeca"] and np.isfinite(values.elbow_angle_deg)
        height_ok = seen["Hombro"] and seen["Codo"] and np.isfinite(values.elbow_height)
        angle = f"{values.elbow_angle_deg:.1f}°" if angle_ok else NO_VALUE
        # `+ 0.0` convierte un -0.0 (valor que redondea a cero) en 0.0: nunca se muestra "-0.00".
        height = f"{round(values.elbow_height, 2) + 0.0:+.2f} brazos (+ = abajo)" if height_ok else NO_VALUE
        lines.append((f"Ángulo del codo: {angle}", TEXT_COLOR))
        lines.append((f"Codo respecto al hombro: {height}", TEXT_COLOR))
        for j in values.joints:
            state = "se ve" if j.seen else "no se ve"
            vis = f" ({j.visibility:.2f})" if j.visibility is not None else ""
            lines.append((f"{j.name}: {state}{vis}", SEEN_COLOR if j.seen else NOT_SEEN_COLOR))
    fps_text = f"{fps:.1f}" if fps is not None else NO_VALUE
    lat_text = f"{pose_latency_ms:.0f}" if pose_latency_ms is not None else NO_VALUE
    lines.append((f"{fps_text} fps · pose {lat_text} ms", NOTE_COLOR))
    lines.append((RAW_NOTE, NOTE_COLOR))
    return lines


@dataclass(frozen=True)
class FeedbackHighlight:
    ring: Literal["joint", "all", "no_eval"] | None  # qué anillo se dibuja
    joint: str | None  # "Codo" u "Hombro" (de JOINT_NAMES) cuando ring == "joint"
    lines: tuple[str, ...]  # texto para el visor


def feedback_highlight(fb: Feedback | None) -> FeedbackHighlight:
    """Qué resaltar tras un lanzamiento (spec §11, "Visor en vivo"). Todo sale del `Feedback`: sin umbrales."""
    if fb is None:
        return FeedbackHighlight(None, None, ())
    lines = (FEEDBACK_HEADER.format(case=fb.case), *(t for t in (fb.label, fb.observation, fb.suggestion) if t))
    if fb.kind in _JOINT_KINDS:
        joint = _FEEDBACK_JOINTS.get(fb.joint)
        return FeedbackHighlight("joint" if joint is not None else None, joint, lines)
    if fb.kind == "consistent":
        return FeedbackHighlight("all", None, lines)
    if fb.kind == "no_eval":
        return FeedbackHighlight("no_eval", None, lines)
    return FeedbackHighlight(None, None, lines)  # collecting, insufficient


def viewer_lines(
    values: OverlayValues, fps: float | None, pose_latency_ms: float | None, highlight: FeedbackHighlight
) -> list[tuple[str, tuple[int, int, int]]]:
    """Texto final del visor: el overlay y, debajo, la retro en el color de su anillo (blanco sin anillo)."""
    color = _RING_COLORS.get(highlight.ring, TEXT_COLOR)
    return overlay_lines(values, fps, pose_latency_ms) + [(text, color) for text in highlight.lines]


def viewer_position(num_displays: int, coach_display_index: int, coach_fullscreen: bool) -> tuple[tuple[int, int], int]:
    """`(position, display_index)` para `pygame.Window(position=...)`.

    Con 2 pantallas o más y Coach en pantalla completa, el visor va centrado en la primera pantalla
    que no es la de Coach; en cualquier otro caso, en la esquina de la pantalla 0.
    """
    if num_displays >= 2 and coach_fullscreen:
        index = next(i for i in range(num_displays) if i != coach_display_index)
        centered = _centered_on_display(index)
        return (centered, centered), index
    return CORNER_POSITION, 0


class Viewer:
    """Segunda ventana del operador. Todo el dibujo ocurre en el hilo que llama a `draw`."""

    def __init__(
        self, cfg: dict, *, num_displays: int = 1, coach_display_index: int = 0, coach_fullscreen: bool = False
    ):
        self._side = cfg["arm"]["side"]
        self._min_visibility = cfg["quality"]["min_visibility"]
        self._max_fps = cfg.get("viewer", {}).get("max_fps", 0)
        self._position, self._display_index = viewer_position(num_displays, coach_display_index, coach_fullscreen)
        self._window: pygame.Window | None = None
        self._font: pygame.font.Font | None = None
        self._next_due_ms: float | None = None  # calendario de `max_fps`; None = dibuja el siguiente frame
        self.frames_drawn = 0

    @property
    def is_open(self) -> bool:
        return self._window is not None

    @property
    def window_id(self) -> int | None:
        return self._window.id if self._window is not None else None

    def open(self) -> dict:
        """Abre la ventana; devuelve los campos de `viewer_opened`."""
        if self._window is not None:
            raise RuntimeError("el visor ya está abierto")
        # Antes de crear la ventana: si falla, `viewer_closed` no arrastra los datos de la apertura anterior.
        self._next_due_ms = None
        self.frames_drawn = 0
        pygame.display.init()
        pygame.font.init()
        window = pygame.Window(VIEWER_TITLE, size=VIEWER_SIZE, position=self._position, resizable=True)
        self._window = window
        self._font = pygame.font.Font(None, FONT_PX)
        return {
            "display_index": self._display_index,
            "size": list(window.size),
            "position": list(window.position),
            "max_fps": self._max_fps,
        }

    def close(self) -> dict | None:
        """Cierra la ventana; `{"frames_drawn": n}` o None si ya estaba cerrada (idempotente)."""
        window = self._window
        if window is None:
            return None
        self._window = None
        self._font = None
        window.destroy()
        return {"frames_drawn": self.frames_drawn}

    def draw(
        self,
        frame: np.ndarray,
        sample: FrameSample,
        *,
        fps: float | None,
        pose_latency_ms: float | None,
        feedback: Feedback | None = None,
    ) -> bool:
        """Dibuja frame, brazo, números y la última retro; False si no dibujó (cerrado o límite de fps)."""
        if self._window is None:
            return False
        t = sample.t_capture_ms
        if self._max_fps > 0 and self._next_due_ms is not None and t < self._next_due_ms:
            return False
        surface = self._window.get_surface()  # en cada llamada: la superficie cambia al redimensionar
        surface.fill(BACKGROUND)
        scale, ox, oy = self._place_frame(surface, frame, sample)
        values = overlay_values(sample.landmarks, sample.width, sample.height, self._side, self._min_visibility)
        self._draw_arm(surface, values, scale, ox, oy)
        highlight = feedback_highlight(feedback)
        self._draw_rings(surface, values, highlight, scale, ox, oy)
        self._draw_text(surface, viewer_lines(values, fps, pose_latency_ms, highlight))
        self._window.flip()
        if self._max_fps > 0:
            # Calendario con fase: el promedio es `max_fps` aunque t_capture_ms sea entero, y tras un hueco
            # largo no hay ráfaga (el calendario no se queda atrasado más de un intervalo).
            interval = 1000.0 / self._max_fps
            due = t if self._next_due_ms is None else self._next_due_ms
            self._next_due_ms = max(due + interval, t - interval)
        self.frames_drawn += 1
        return True

    # --- dibujo ---

    @staticmethod
    def _place_frame(surface: pygame.Surface, frame: np.ndarray, sample: FrameSample) -> tuple[float, int, int]:
        """Dibuja el frame escalado con su proporción; devuelve (escala, x0, y0) para los landmarks."""
        sw, sh = surface.get_size()
        fw, fh = max(1, int(sample.width)), max(1, int(sample.height))
        scale = min(sw / fw, sh / fh)
        w, h = max(1, round(fw * scale)), max(1, round(fh * scale))
        ox, oy = (sw - w) // 2, (sh - h) // 2
        valid = (
            isinstance(frame, np.ndarray)
            and frame.dtype == np.uint8
            and frame.ndim == 3
            and frame.shape[2] == 3
            and frame.size > 0
        )
        if valid:
            data = np.ascontiguousarray(frame)
            image = pygame.image.frombuffer(data, (data.shape[1], data.shape[0]), "BGR")
            surface.blit(pygame.transform.scale(image, (w, h)), (ox, oy))
        return scale, ox, oy

    @staticmethod
    def _joint_positions(
        values: OverlayValues, scale: float, ox: int, oy: int
    ) -> dict[str, tuple[float, float] | None]:
        return {
            j.name: (ox + j.xy_px[0] * scale, oy + j.xy_px[1] * scale) if j.xy_px is not None else None
            for j in values.joints
        }

    @staticmethod
    def _draw_arm(surface: pygame.Surface, values: OverlayValues, scale: float, ox: int, oy: int) -> None:
        pos = Viewer._joint_positions(values, scale, ox, oy)
        for a, b in (("Hombro", "Codo"), ("Codo", "Muñeca"), ("Hombro", "Cadera")):
            if pos[a] is not None and pos[b] is not None:
                pygame.draw.line(surface, BONE_COLOR, pos[a], pos[b], BONE_WIDTH)
        for j in values.joints:
            if pos[j.name] is not None:
                color = SEEN_COLOR if j.seen else NOT_SEEN_COLOR
                pygame.draw.circle(surface, color, pos[j.name], JOINT_RADIUS)

    @staticmethod
    def _draw_rings(
        surface: pygame.Surface, values: OverlayValues, highlight: FeedbackHighlight, scale: float, ox: int, oy: int
    ) -> None:
        """Anillo alrededor de las articulaciones de la retro; el relleno (visibilidad) no se toca."""
        if highlight.ring is None:
            return
        names = (highlight.joint,) if highlight.ring == "joint" else JOINT_NAMES
        pos = Viewer._joint_positions(values, scale, ox, oy)
        for name in names:
            if pos.get(name) is not None:  # sin posición en este frame: sin anillo
                pygame.draw.circle(surface, _RING_COLORS[highlight.ring], pos[name], RING_RADIUS, RING_WIDTH)

    def _draw_text(self, surface: pygame.Surface, lines: list[tuple[str, tuple[int, int, int]]]) -> None:
        font = self._font
        rendered = [font.render(text, True, color) for text, color in lines]
        width = max(r.get_width() for r in rendered) + 2 * TEXT_MARGIN
        height = sum(font.get_linesize() for _ in rendered) + 2 * TEXT_MARGIN
        backdrop = pygame.Surface((width, height))
        backdrop.set_alpha(200)
        backdrop.fill(TEXT_BACKDROP)
        surface.blit(backdrop, (0, 0))
        y = TEXT_MARGIN
        for r in rendered:
            surface.blit(r, (TEXT_MARGIN, y))
            y += font.get_linesize()
