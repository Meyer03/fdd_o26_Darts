"""Panel proyectado con pygame (spec §11, coach/AGENTS.md C4).

Fondo negro, cabecera en gris tenue y, de arriba abajo: una franja con la figura del brazo (blanco = este
lanzamiento, verde = movimiento recomendado, amarillo = articulación a mirar) y la mini-diana, y debajo la
etiqueta pequeña, la observación grande y la sugerencia pequeña.
Nada se anima: cada llamada dibuja una vez y la imagen queda fija hasta la siguiente. La única excepción
es `add_impact`, que añade UNA vez la cruz del impacto a la mini-diana (C4).
El panel no escribe logs: expone `fallback`/`fallback_reason` e `info()` y la app los registra.
Los fallos internos nunca se muestran en la pared; el texto visible no usa la palabra "error".
"""

import os

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
# Sin esto, SDL puede minimizar el panel en pantalla completa cuando otra ventana (visor, terminal) recibe el foco.
os.environ.setdefault("SDL_VIDEO_MINIMIZE_ON_FOCUS_LOSS", "0")

import math  # noqa: E402
import tomllib  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import NamedTuple  # noqa: E402

import numpy as np  # noqa: E402
import pygame  # noqa: E402

from coach.feedback import STATE_TEXTS as FEEDBACK_TEXTS  # noqa: E402
from coach.types import Feedback, Impact, PoseKey, Reference  # noqa: E402

# Nombres de tecla que devuelve poll_keys(). Añadir una tecla = una línea en _KEY_MAP.
KEY_SPACE = "space"
KEY_Q = "q"
KEY_R = "r"  # grabación on/off
KEY_L = "l"  # marca de lanzamiento durante la grabación
KEY_V = "v"  # visor en vivo (segunda ventana) abierto/cerrado
KEY_G = "g"  # marcar como bueno el último tiro evaluado del jugador actual
KEY_1 = "1"  # jugadores 1, 2 y 3 (fila de números y teclado numérico)
KEY_2 = "2"
KEY_3 = "3"
KEY_T = "t"  # objetivo
KEY_B = "b"  # base (grabar / terminar)
KEY_C = "c"  # calibración del panel
KEY_P = "p"  # pausa
KEY_LEFT = "left"  # flechas: mueven el panel en calibración
KEY_RIGHT = "right"
KEY_UP = "up"
KEY_DOWN = "down"
KEY_PLUS = "plus"  # + escala el panel (también "=", que en muchos teclados es la misma tecla sin Mayús)
KEY_MINUS = "minus"
KEY_CLOSE_VIEWER = "close_viewer"  # el operador cerró la ventana del visor (no es una tecla)
_KEY_MAP = {
    pygame.K_SPACE: KEY_SPACE,
    pygame.K_q: KEY_Q,
    pygame.K_r: KEY_R,
    pygame.K_l: KEY_L,
    pygame.K_v: KEY_V,
    pygame.K_g: KEY_G,
    pygame.K_1: KEY_1,
    pygame.K_KP1: KEY_1,
    pygame.K_2: KEY_2,
    pygame.K_KP2: KEY_2,
    pygame.K_3: KEY_3,
    pygame.K_KP3: KEY_3,
    pygame.K_t: KEY_T,
    pygame.K_b: KEY_B,
    pygame.K_c: KEY_C,
    pygame.K_p: KEY_P,
    pygame.K_LEFT: KEY_LEFT,
    pygame.K_RIGHT: KEY_RIGHT,
    pygame.K_UP: KEY_UP,
    pygame.K_DOWN: KEY_DOWN,
    pygame.K_PLUS: KEY_PLUS,
    pygame.K_EQUALS: KEY_PLUS,
    pygame.K_KP_PLUS: KEY_PLUS,
    pygame.K_MINUS: KEY_MINUS,
    pygame.K_KP_MINUS: KEY_MINUS,
}

# Texto de cada estado: (línea grande, línea pequeña). Sin la palabra "error".
STATE_TEXTS = {
    "ready": ("Listo", ""),
    "camera_lost": ("Sin imagen de la cámara", "Revisa que el iPhone siga conectado"),
    "paused": ("En pausa", "P para continuar"),
    "setup_mismatch": (FEEDBACK_TEXTS["setup_mismatch"], "B graba la base de nuevo"),
    "baseline": ("Grabando base", "B termina la grabación"),
}
NO_IMPACT_TEXT = FEEDBACK_TEXTS["no_impact"]  # leyenda bajo la mini-diana mientras no llega el impacto
CALIBRATION_TITLE = "Calibración"
CALIBRATION_HINT = "Flechas mueven · + y − escalan · C guarda"

PROJECTOR_DISPLAY_INDEX = 1  # pantalla 2 (índice 1): el proyector
FALLBACK_WINDOW_SIZE = (1280, 720)
WINDOW_TITLE = "coach"
BACKGROUND = (0, 0, 0)  # el negro no proyecta luz
HEADER_COLOR = (110, 110, 110)  # gris tenue
TEXT_COLOR = (255, 255, 255)
SMALL_TEXT_COLOR = (200, 200, 200)
BORDER_COLOR = (80, 80, 80)
RECOMMENDED_COLOR = (0, 200, 0)  # pose recomendada y puntos de referencia en la mini-diana
ARROW_COLOR = (255, 210, 0)  # flecha o anillo en la articulación de la retro
NO_EVAL_COLOR = (255, 210, 0)  # observación de "No pude evaluar"
BOARD_COLOR = (110, 110, 110)  # círculo exterior y bull de la mini-diana, en gris tenue
IMPACT_COLOR = (255, 255, 255)  # cruz de este impacto
# Límites de líneas (spec §11): observación máx. 2, sugerencia 1; etiqueta y línea pequeña de estado 1.
MAX_OBSERVATION_LINES = 2
MAX_SMALL_LINES = 1
ELLIPSIS = " …"

# Calibración (spec §11): la escala del panel queda acotada.
MIN_PANEL_SCALE = 0.2
MAX_PANEL_SCALE = 3.0
CALIBRATION_TMP_PREFIX = ".tmp-"  # temporal de save_calibration en la misma carpeta (sigue en `*.local.toml`)

# Figura del brazo (spec §11).
FIGURE_KINDS = ("rule", "experiment", "corrective", "deviation", "consistent")
MIN_ARROW_UPPER_ARMS = 0.05  # por debajo, la flecha sería un punto: se dibuja un anillo
_JOINT_INDEX = {"shoulder": 0, "elbow": 1}
FIGURE_MIN_SPAN = 1.0  # en brazos superiores: evita una escala infinita si la figura es una línea recta
# Mini-diana: su radio representa el borde exterior del doble.
BOARD_RADIUS_MM = 170.0
BULL_RADIUS_MM = 15.9  # bull exterior (25)
# Franja de figura y mini-diana: fracción de la altura del panel.
STRIP_HEIGHT_FRACTION = 0.4
# Tamaños de dibujo en px a escala 1 del panel; se multiplican por la escala (`Display._px`).
BONE_PX = 6  # grosor del brazo blanco
JOINT_PX = 8  # radio de las articulaciones blancas
RECOMMENDED_BONE_PX = 14  # el verde, más grueso, asoma bajo el blanco aunque coincidan
RECOMMENDED_JOINT_PX = 12
ARROW_WIDTH_PX = 5
ARROW_HEAD_PX = 20
RING_RADIUS_PX = 20  # mayor que RECOMMENDED_JOINT_PX para que el anillo rodee el punto verde
RING_WIDTH_PX = 5
FIGURE_PAD_PX = RING_RADIUS_PX + 2  # margen de la caja para que el anillo no se recorte
BOARD_LINE_PX = 2
REF_DOT_PX = 5
IMPACT_CROSS_PX = 12  # media diagonal de la cruz
IMPACT_CROSS_WIDTH_PX = 4


def _read_panel(calibration_path: Path) -> dict:
    """Lee `[panel]` de calibration.local.toml; {} si no existe."""
    path = Path(calibration_path)
    if not path.is_file():
        return {}
    with open(path, "rb") as f:
        return tomllib.load(f).get("panel", {})


class Figure(NamedTuple):
    current: np.ndarray  # (3, 2) blanco: este lanzamiento
    recommended: np.ndarray | None  # (3, 2) verde grueso, o None
    joint: int | None  # 0 hombro, 1 codo: articulación a señalar en amarillo, o None
    arrow: bool  # True = flecha de current[joint] a recommended[joint]; False con joint = anillo en current[joint]


class _Board(NamedTuple):
    """Geometría de la mini-diana dibujada por el último `show_feedback`."""

    rect: tuple[int, int, int, int]  # todo lo de la mini-diana (y la cruz) cae aquí dentro
    center: tuple[int, int]
    radius: int
    legend_rect: tuple[int, int, int, int]


def _finite(pose) -> bool:
    return pose is not None and bool(np.all(np.isfinite(pose)))


def figure_for(fb: Feedback, current: PoseKey | None, ref: Reference | None) -> Figure | None:
    """Qué figura dibujar para esta retro (spec §11); None si no lleva figura.

    Blanco = este lanzamiento; verde = `current.aim` con `own_aim` (regla) o la pose de referencia en el
    instante ligado a la métrica con `reference` (fin del retroceso para `elbow_min_angle_deg`, suelta para
    el resto). Las dos se comparan en el mismo instante.
    """
    if fb.kind not in FIGURE_KINDS or current is None:
        return None
    instant = "backswing" if fb.metric == "elbow_min_angle_deg" else "release"
    white, green = current.release, None
    if fb.target_pose == "own_aim":
        green = current.aim
    elif fb.target_pose == "reference" and ref is not None and ref.pose_key is not None:
        white, green = getattr(current, instant), getattr(ref.pose_key, instant)
    if green is not None and not _finite(green):
        white, green = current.release, None
    if not _finite(white):
        return None
    white = np.asarray(white, dtype=float)
    green = None if green is None else np.asarray(green, dtype=float)
    joint = _JOINT_INDEX.get(fb.joint) if fb.kind != "consistent" and green is not None else None
    arrow = joint is not None and float(np.hypot(*(white[joint] - green[joint]))) >= MIN_ARROW_UPPER_ARMS
    return Figure(white, green, joint, arrow)


def board_point(x_mm: float, y_mm: float, center: tuple[int, int], radius_px: int) -> tuple[int, int]:
    """mm de la diana → píxel de la mini-diana. `y_mm` positivo es arriba en la diana (T20 = (0, 103))."""
    k = radius_px / BOARD_RADIUS_MM
    return int(round(center[0] + x_mm * k)), int(round(center[1] - y_mm * k))


def _clamp_scale(scale: float) -> float:
    """Escala del panel acotada a [MIN_PANEL_SCALE, MAX_PANEL_SCALE]."""
    return min(MAX_PANEL_SCALE, max(MIN_PANEL_SCALE, scale))


def _clip_to_board(x_mm: float, y_mm: float) -> tuple[float, float]:
    """Lleva al borde de la mini-diana un punto que cae fuera de ella."""
    d = math.hypot(x_mm, y_mm)
    if d <= BOARD_RADIUS_MM:
        return x_mm, y_mm
    return x_mm * BOARD_RADIUS_MM / d, y_mm * BOARD_RADIUS_MM / d


def _impact_mm(impact: Impact | None) -> tuple[float, float] | None:
    """(x, y) en mm si el impacto trae coordenadas utilizables; si no, None."""
    if impact is None or impact.board_x_mm is None or impact.board_y_mm is None:
        return None
    x, y = float(impact.board_x_mm), float(impact.board_y_mm)
    return (x, y) if math.isfinite(x) and math.isfinite(y) else None


def _split_word(font: pygame.font.Font, word: str, max_width: int) -> list[str]:
    """Parte una palabra más ancha que `max_width` en trozos que caben (al menos un carácter cada uno)."""
    chunks: list[str] = []
    current = ""
    for ch in word:
        if current and font.size(current + ch)[0] > max_width:
            chunks.append(current)
            current = ch
        else:
            current += ch
    if current:
        chunks.append(current)
    return chunks


def _wrap(font: pygame.font.Font, text: str, max_width: int, max_lines: int | None = None) -> list[str]:
    """Parte `text` en líneas que caben en `max_width` px (por palabras; parte las palabras demasiado anchas).

    Con `max_lines`, se queda con esas líneas y termina la última en "…" ajustada al ancho.
    """
    lines: list[str] = []
    current = ""
    for word in text.split():
        pieces = _split_word(font, word, max_width) if font.size(word)[0] > max_width else [word]
        for piece in pieces:
            candidate = f"{current} {piece}" if current else piece
            if current and font.size(candidate)[0] > max_width:
                lines.append(current)
                current = piece
            else:
                current = candidate
    if current:
        lines.append(current)
    if max_lines is None or len(lines) <= max_lines:
        return lines
    kept = lines[:max_lines]
    last = kept[-1]
    while last and font.size(last + ELLIPSIS)[0] > max_width:
        last = last.rsplit(" ", 1)[0] if " " in last else last[:-1]
    kept[-1] = (last + ELLIPSIS).strip()
    return kept


def _main_window_id() -> int | None:
    """Id SDL de la ventana que creó `set_mode`; con dos ventanas sirve para saber cuál se cerró."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)  # from_display_module está en desuso
            return pygame.Window.from_display_module().id
    except (pygame.error, AttributeError):
        return None


class Display:
    def __init__(self, cfg: dict, calibration_path: Path, *, display_index: int | None = None):
        """Abre el panel en pantalla completa en el proyector o, si no se puede, en una ventana.

        `display_index` fuerza la pantalla (scripts/display_probe.py); si no, se usa
        `[panel].display_index` de la calibración o la pantalla 2.
        """
        panel = _read_panel(calibration_path)
        target = display_index if display_index is not None else int(panel.get("display_index", PROJECTOR_DISPLAY_INDEX))
        scale = _clamp_scale(float(panel.get("scale", 1.0)))  # un archivo editado a mano no deja el panel invisible
        offset = (int(panel.get("x", 0)), int(panel.get("y", 0)))

        pygame.display.init()
        pygame.font.init()
        self._open = True
        self.fallback = False
        self.fallback_reason: str | None = None
        num = pygame.display.get_num_displays()
        self._screen = None
        self._display_index = 0
        if num >= 2 and 0 <= target < num:
            try:
                size = pygame.display.get_desktop_sizes()[target]
                self._screen = pygame.display.set_mode(size, pygame.FULLSCREEN, display=target)
                self._display_index = target
            except (pygame.error, IndexError, ValueError) as exc:
                self.fallback_reason = f"no se pudo abrir la pantalla {target} en pantalla completa: {exc}"
        else:
            self.fallback_reason = f"hay {num} pantalla(s); se pidió la pantalla con índice {target}"
        if self._screen is None:
            self.fallback = True
            self._screen = pygame.display.set_mode(FALLBACK_WINDOW_SIZE, 0, display=0)
        pygame.display.set_caption(WINDOW_TITLE)
        self._main_window_id = _main_window_id()
        pygame.mouse.set_visible(self.fallback)

        self._num_displays = num
        self._requested_index = target
        self._calibration_path = Path(calibration_path)
        self._font_px = cfg["display"]["font_px"]
        self._small_font_px = cfg["display"]["small_font_px"]
        self.panel_rect = (offset[0], offset[1], 0, 0)
        self._apply_scale(scale)
        self._header = ""
        self._board: _Board | None = None  # mini-diana del último show_feedback (None tras cualquier otro dibujo)
        self._board_has_impact = False
        self._figure_box: tuple[int, int, int, int] | None = None  # caja de la figura del último show_feedback

    # --- API pública ---

    def info(self) -> dict:
        return {
            "num_displays": self._num_displays,
            "requested_display_index": self._requested_index,
            "display_index": self._display_index,
            "fullscreen": not self.fallback,
            "fallback": self.fallback,
            "fallback_reason": self.fallback_reason,
            "screen_size": list(self._screen.get_size()),
            "panel_rect": list(self.panel_rect),
        }

    def show_state(self, state: str, header: str, *, text: str | None = None) -> None:
        """Dibuja un estado de STATE_TEXTS con su cabecera; queda fijo hasta la siguiente llamada.

        `text`, si se da, sustituye la línea grande (p. ej. "Grabando base 7/20").
        """
        big, small = STATE_TEXTS[state]
        if text is not None:
            big = text
        self._header = header
        y = self._begin()
        width = self._text_width()
        y = self._draw_lines(self._font, TEXT_COLOR, _wrap(self._font, big, width, MAX_OBSERVATION_LINES), y)
        self._draw_lines(self._small, SMALL_TEXT_COLOR, _wrap(self._small, small, width, MAX_SMALL_LINES), y)
        pygame.display.flip()

    def show_feedback(
        self,
        fb: Feedback,
        current: PoseKey | None,
        ref: Reference | None,
        impact: Impact | None,
        *,
        board: bool = False,
        header: str | None = None,
    ) -> None:
        """Dibuja la retro: cabecera, franja con figura y mini-diana, y el bloque de texto.

        Figura a la izquierda (`figure_for`) y mini-diana a la derecha (solo con `board=True`: `scoring/`
        corriendo); sin ninguna de las dos la franja no se reserva. Debajo: etiqueta pequeña, observación
        grande (máx. 2 líneas; amarilla en `no_eval`) y sugerencia pequeña. `header` sustituye la cabecera
        guardada; con None se usa la última.
        """
        if header is not None:
            self._header = header
        y = self._begin()
        width = self._text_width()
        x = self.panel_rect[0] + self._margin
        no_eval = fb.kind == "no_eval"
        fig = None if no_eval else figure_for(fb, current, ref)
        with_board = board and not no_eval
        area = figure_box = None
        if fig is not None or with_board:
            strip_h = max(1, int(self.panel_rect[3] * STRIP_HEIGHT_FRACTION))
            fig_w = width
            if with_board:
                area = self._board_area(x, y, width, strip_h)
                fig_w = max(1, area.rect[0] - x - self._margin)
                self._draw_board(area, ref, impact)
            if fig is not None:
                figure_box = (x, y, fig_w, strip_h)
                self._draw_figure(fig, figure_box)
            y += strip_h + self._margin // 2
        if fb.label:
            y = self._draw_lines(self._small, SMALL_TEXT_COLOR, _wrap(self._small, fb.label, width, MAX_SMALL_LINES), y)
        obs = _wrap(self._font, fb.observation, width, MAX_OBSERVATION_LINES)
        y = self._draw_lines(self._font, NO_EVAL_COLOR if no_eval else TEXT_COLOR, obs, y)
        if fb.suggestion:
            self._draw_lines(self._small, SMALL_TEXT_COLOR, _wrap(self._small, fb.suggestion, width, MAX_SMALL_LINES), y)
        # La mini-diana solo queda activa (para add_impact) cuando el fotograma está completo.
        self._board, self._figure_box = area, figure_box
        pygame.display.flip()

    def add_impact(self, impact: Impact | None) -> None:
        """Añade UNA vez la cruz del impacto a la mini-diana de la última retro (la única excepción de C4).

        Solo si lo último dibujado fue un `show_feedback` con mini-diana que aún no tiene impacto y este
        trae coordenadas: borra la leyenda, dibuja la cruz y hace un `flip`. En otro caso no hace nada.
        Nunca redibuja la figura ni el texto.
        """
        point = _impact_mm(impact)
        if self._board is None or self._board_has_impact or point is None:
            return
        self._screen.fill(BACKGROUND, pygame.Rect(self._board.legend_rect))
        self._draw_cross(self._board, point)
        pygame.display.flip()

    def nudge_panel(self, dx: int, dy: int) -> None:
        """Mueve el panel `dx`, `dy` píxeles (calibración). No dibuja ni escribe."""
        x, y, w, h = self.panel_rect
        self.panel_rect = (x + int(dx), y + int(dy), w, h)

    def scale_panel(self, factor: float) -> None:
        """Multiplica la escala del panel, acotada a [MIN_PANEL_SCALE, MAX_PANEL_SCALE]. No dibuja ni escribe."""
        self._apply_scale(_clamp_scale(self._scale * factor))

    def save_calibration(self) -> Path:
        """Escribe `[panel]` (x, y, scale, display_index pedido) en el archivo de calibración y devuelve su ruta.

        Lo lee `_read_panel`: un `Display` nuevo con este archivo arranca con el mismo `panel_rect`.
        Atómico: se escribe un temporal en la misma carpeta y se reemplaza con `os.replace`, así que si se
        corta, el archivo anterior queda entero (un TOML a medias impediría arrancar el panel). El temporal
        termina en `.local.toml` para que git lo ignore igual; si quedara de un corte, el siguiente guardado
        lo reutiliza.
        """
        x, y, _, _ = self.panel_rect
        path = self._calibration_path
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(CALIBRATION_TMP_PREFIX + path.name)
        tmp.write_text(
            "# Calibración del panel proyectado (tecla C). Archivo local: no se versiona.\n"
            "[panel]\n"
            f"display_index = {int(self._requested_index)}\n"
            f"x = {int(x)}\n"
            f"y = {int(y)}\n"
            f"scale = {float(self._scale)!r}\n",
            encoding="utf-8",
        )
        os.replace(tmp, path)
        return path

    def show_calibration(self, header: str) -> None:
        """Tarjeta de calibración: borde del panel, "Calibración" y la ayuda de teclas. Un `flip`."""
        self.show_test_card(header, CALIBRATION_TITLE, CALIBRATION_HINT)

    def show_test_card(self, header: str, large_text: str, small_text: str) -> None:
        """Tarjeta de prueba: borde del panel, cabecera y una línea grande y otra pequeña."""
        self._header = header
        y = self._begin()
        pygame.draw.rect(self._screen, BORDER_COLOR, pygame.Rect(self.panel_rect), width=2)
        width = self._text_width()
        y = self._draw_lines(self._font, TEXT_COLOR, _wrap(self._font, large_text, width, MAX_SMALL_LINES), y)
        self._draw_lines(self._small, SMALL_TEXT_COLOR, _wrap(self._small, small_text, width, MAX_SMALL_LINES), y)
        pygame.display.flip()

    def poll_keys(self) -> list[str]:
        """Vacía la cola de eventos de pygame (una sola para todas las ventanas).

        Las teclas valen igual venga el evento de la ventana que venga. Cerrar la ventana principal
        (o `QUIT`) cuenta como `q`; cerrar cualquier otra, como `close_viewer`.
        """
        keys: list[str] = []
        for event in pygame.event.get():
            if event.type == pygame.KEYDOWN:
                name = _KEY_MAP.get(event.key)
                if name is not None:
                    keys.append(name)
            elif event.type == pygame.QUIT:
                keys.append(KEY_Q)
            elif event.type == pygame.WINDOWCLOSE:
                # La ventana principal manda `event.window = None` (comprobado con el driver dummy): cuenta como `q`.
                window_id = getattr(getattr(event, "window", None), "id", None)
                is_other = self._main_window_id is not None and window_id not in (None, self._main_window_id)
                keys.append(KEY_CLOSE_VIEWER if is_other else KEY_Q)
        return keys

    def close(self) -> None:
        if not self._open:
            return
        self._open = False
        pygame.font.quit()
        pygame.display.quit()

    # --- escala ---

    def _apply_scale(self, scale: float) -> None:
        """Fija la escala: tamaño del panel (conserva x, y), fuentes y margen."""
        self._scale = float(scale)
        w, h = self._screen.get_size()
        x, y = self.panel_rect[0], self.panel_rect[1]
        self.panel_rect = (x, y, int(w * self._scale), int(h * self._scale))
        self._font = pygame.font.Font(None, max(1, int(self._font_px * self._scale)))
        self._small = pygame.font.Font(None, max(1, int(self._small_font_px * self._scale)))
        self._margin = max(1, int(self._small_font_px * self._scale))

    def _px(self, size_at_scale_1: float) -> int:
        """Tamaño de dibujo escalado con el panel (al menos 1 px)."""
        return max(1, int(round(size_at_scale_1 * self._scale)))

    @property
    def _board_rect(self) -> tuple[int, int, int, int] | None:
        """Rectángulo de la mini-diana activa, o None (para las pruebas)."""
        return None if self._board is None else self._board.rect

    @property
    def _figure_rect(self) -> tuple[int, int, int, int] | None:
        """Caja de la figura del último show_feedback, o None (para las pruebas)."""
        return self._figure_box

    # --- dibujo ---

    def _text_width(self) -> int:
        return max(1, self.panel_rect[2] - 2 * self._margin)

    def _begin(self) -> int:
        """Borra la pantalla, dibuja la cabecera y devuelve la y donde sigue el texto.

        También deja el panel sin mini-diana activa: solo `show_feedback` la vuelve a fijar.
        """
        self._board = None
        self._board_has_impact = False
        self._figure_box = None
        self._screen.fill(BACKGROUND)
        x, y = self.panel_rect[0] + self._margin, self.panel_rect[1] + self._margin
        if self._header:
            for line in _wrap(self._small, self._header, self._text_width(), MAX_SMALL_LINES):
                self._screen.blit(self._small.render(line, True, HEADER_COLOR), (x, y))
            y += 2 * self._small.get_linesize()
        return y

    def _draw_lines(self, font: pygame.font.Font, color, lines: list[str], y: int) -> int:
        x = self.panel_rect[0] + self._margin
        for line in lines:
            self._screen.blit(font.render(line, True, color), (x, y))
            y += font.get_linesize()
        return y

    # --- figura y mini-diana ---

    def _draw_figure(self, fig: Figure, box: tuple[int, int, int, int]) -> None:
        """Brazo verde (debajo, grueso), brazo blanco encima y flecha o anillo amarillo, dentro de `box`.

        Las dos poses comparten el hombro en el mismo píxel y la misma escala (px por brazo superior),
        elegida para que ambas quepan en la caja.
        """
        bx, by, bw, bh = box
        points = np.vstack([fig.current] + ([fig.recommended] if fig.recommended is not None else []))
        lo, hi = points.min(axis=0), points.max(axis=0)
        span = np.maximum(hi - lo, FIGURE_MIN_SPAN)
        pad = self._px(FIGURE_PAD_PX)
        k = min(max(1, bw - 2 * pad) / span[0], max(1, bh - 2 * pad) / span[1])
        mid = (lo + hi) / 2
        cx, cy = bx + bw / 2, by + bh / 2

        def to_px(p) -> tuple[int, int]:
            return int(round(cx + (p[0] - mid[0]) * k)), int(round(cy + (p[1] - mid[1]) * k))

        self._screen.set_clip(pygame.Rect(box))
        try:
            if fig.recommended is not None:
                self._draw_arm([to_px(p) for p in fig.recommended], RECOMMENDED_COLOR, RECOMMENDED_BONE_PX,
                               RECOMMENDED_JOINT_PX)
            current = [to_px(p) for p in fig.current]
            self._draw_arm(current, TEXT_COLOR, BONE_PX, JOINT_PX)
            if fig.joint is not None and fig.arrow:
                self._draw_arrow(current[fig.joint], to_px(fig.recommended[fig.joint]))
            elif fig.joint is not None:
                pygame.draw.circle(self._screen, ARROW_COLOR, current[fig.joint], self._px(RING_RADIUS_PX),
                                   self._px(RING_WIDTH_PX))
        finally:
            self._screen.set_clip(None)

    def _draw_arm(self, pts: list[tuple[int, int]], color, bone_px: int, joint_px: int) -> None:
        pygame.draw.lines(self._screen, color, False, pts, self._px(bone_px))
        for p in pts:
            pygame.draw.circle(self._screen, color, p, self._px(joint_px))

    def _draw_arrow(self, start: tuple[int, int], end: tuple[int, int]) -> None:
        """Flecha amarilla de `start` (este tiro) a `end` (posición recomendada)."""
        pygame.draw.line(self._screen, ARROW_COLOR, start, end, self._px(ARROW_WIDTH_PX))
        dx, dy = end[0] - start[0], end[1] - start[1]
        length = math.hypot(dx, dy)
        if length == 0:
            return
        ux, uy = dx / length, dy / length
        head = self._px(ARROW_HEAD_PX)
        bx, by = end[0] - ux * head, end[1] - uy * head
        half = head / 2
        pygame.draw.polygon(
            self._screen, ARROW_COLOR, [end, (bx - uy * half, by + ux * half), (bx + uy * half, by - ux * half)]
        )

    def _board_area(self, x: int, y: int, width: int, strip_h: int) -> _Board:
        """Columna derecha de la franja: círculo arriba y, debajo, el renglón de la leyenda."""
        legend_h = self._small.get_linesize()
        diameter = max(1, strip_h - legend_h)
        col_w = min(max(diameter, self._small.size(NO_IMPACT_TEXT)[0]), max(1, width // 2))
        diameter = min(diameter, col_w)
        bx = x + width - col_w
        mark = self._px(IMPACT_CROSS_PX) + self._px(IMPACT_CROSS_WIDTH_PX)  # la cruz en el borde cabe en el rect
        radius = max(1, diameter // 2 - mark)
        return _Board(
            rect=(bx, y, col_w, strip_h),
            center=(bx + col_w // 2, y + diameter // 2),
            radius=radius,
            legend_rect=(bx, y + diameter, col_w, strip_h - diameter),
        )

    def _draw_board(self, area: _Board, ref: Reference | None, impact: Impact | None) -> None:
        """Mini-diana: círculo y bull en gris, puntos verdes de referencia y la cruz o la leyenda."""
        self._screen.set_clip(pygame.Rect(area.rect))
        try:
            pygame.draw.circle(self._screen, BOARD_COLOR, area.center, area.radius, self._px(BOARD_LINE_PX))
            bull = max(1, int(round(BULL_RADIUS_MM / BOARD_RADIUS_MM * area.radius)))
            pygame.draw.circle(self._screen, BOARD_COLOR, area.center, bull)
            for x_mm, y_mm in ref.impacts if ref is not None else ():
                if math.isfinite(x_mm) and math.isfinite(y_mm):
                    p = board_point(*_clip_to_board(x_mm, y_mm), area.center, area.radius)
                    pygame.draw.circle(self._screen, RECOMMENDED_COLOR, p, self._px(REF_DOT_PX))
        finally:
            self._screen.set_clip(None)
        point = _impact_mm(impact)
        if point is not None:
            self._draw_cross(area, point)
            return
        lx, ly, lw, _ = area.legend_rect
        self._screen.set_clip(pygame.Rect(area.legend_rect))  # add_impact borra justo este rectángulo
        try:
            for line in _wrap(self._small, NO_IMPACT_TEXT, lw, MAX_SMALL_LINES):
                surf = self._small.render(line, True, SMALL_TEXT_COLOR)
                self._screen.blit(surf, (lx + (lw - surf.get_width()) // 2, ly))
        finally:
            self._screen.set_clip(None)

    def _draw_cross(self, area: _Board, point: tuple[float, float]) -> None:
        """Cruz blanca del impacto (recortada al borde y al rectángulo de la mini-diana); marca que ya hay una."""
        cx, cy = board_point(*_clip_to_board(*point), area.center, area.radius)
        arm, width = self._px(IMPACT_CROSS_PX), self._px(IMPACT_CROSS_WIDTH_PX)
        self._screen.set_clip(pygame.Rect(area.rect))
        try:
            pygame.draw.line(self._screen, IMPACT_COLOR, (cx - arm, cy - arm), (cx + arm, cy + arm), width)
            pygame.draw.line(self._screen, IMPACT_COLOR, (cx - arm, cy + arm), (cx + arm, cy - arm), width)
        finally:
            self._screen.set_clip(None)
        self._board_has_impact = True
