"""Panel proyectado con pygame (versión mínima; spec §11, coach/AGENTS.md C4).

Fondo negro, cabecera en gris tenue, observación grande y etiqueta/sugerencia pequeñas.
Nada se anima: cada llamada dibuja una vez y la imagen queda fija hasta la siguiente.
El panel no escribe logs: expone `fallback`/`fallback_reason` e `info()` y la app los registra.
Los fallos internos nunca se muestran en la pared; el texto visible no usa la palabra "error".
"""

import os

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
# Sin esto, SDL puede minimizar el panel en pantalla completa cuando otra ventana (visor, terminal) recibe el foco.
os.environ.setdefault("SDL_VIDEO_MINIMIZE_ON_FOCUS_LOSS", "0")

import tomllib  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import pygame  # noqa: E402

from coach.types import Feedback, Impact, PoseKey, Reference  # noqa: E402

# Nombres de tecla que devuelve poll_keys(). Añadir una tecla = una línea en _KEY_MAP.
KEY_SPACE = "space"
KEY_Q = "q"
KEY_R = "r"  # grabación on/off
KEY_L = "l"  # marca de lanzamiento durante la grabación
KEY_V = "v"  # visor en vivo (segunda ventana) abierto/cerrado
KEY_G = "g"  # marcar como bueno el último tiro evaluado del jugador actual
KEY_CLOSE_VIEWER = "close_viewer"  # el operador cerró la ventana del visor (no es una tecla)
_KEY_MAP = {
    pygame.K_SPACE: KEY_SPACE,
    pygame.K_q: KEY_Q,
    pygame.K_r: KEY_R,
    pygame.K_l: KEY_L,
    pygame.K_v: KEY_V,
    pygame.K_g: KEY_G,
}

# Texto de cada estado: (línea grande, línea pequeña). Sin la palabra "error".
STATE_TEXTS = {
    "ready": ("Listo", ""),
    "camera_lost": ("Sin imagen de la cámara", "Revisa que el iPhone siga conectado"),
}

PROJECTOR_DISPLAY_INDEX = 1  # pantalla 2 (índice 1): el proyector
FALLBACK_WINDOW_SIZE = (1280, 720)
WINDOW_TITLE = "coach"
BACKGROUND = (0, 0, 0)  # el negro no proyecta luz
HEADER_COLOR = (110, 110, 110)  # gris tenue
TEXT_COLOR = (255, 255, 255)
SMALL_TEXT_COLOR = (200, 200, 200)
BORDER_COLOR = (80, 80, 80)
# Límites de líneas (spec §11): observación máx. 2, sugerencia 1; etiqueta y línea pequeña de estado 1.
MAX_OBSERVATION_LINES = 2
MAX_SMALL_LINES = 1
ELLIPSIS = " …"


def _read_panel(calibration_path: Path) -> dict:
    """Lee `[panel]` de calibration.local.toml; {} si no existe."""
    path = Path(calibration_path)
    if not path.is_file():
        return {}
    with open(path, "rb") as f:
        return tomllib.load(f).get("panel", {})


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
        scale = float(panel.get("scale", 1.0))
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
        w, h = self._screen.get_size()
        self.panel_rect = (offset[0], offset[1], int(w * scale), int(h * scale))
        self._scale = scale
        disp = cfg["display"]
        self._font = pygame.font.Font(None, max(1, int(disp["font_px"] * scale)))
        self._small = pygame.font.Font(None, max(1, int(disp["small_font_px"] * scale)))
        self._margin = max(1, int(disp["small_font_px"] * scale))
        self._header = ""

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

    def show_state(self, state: str, header: str) -> None:
        """Dibuja un estado de STATE_TEXTS con su cabecera; queda fijo hasta la siguiente llamada."""
        big, small = STATE_TEXTS[state]
        self._header = header
        y = self._begin()
        width = self._text_width()
        y = self._draw_lines(self._font, TEXT_COLOR, _wrap(self._font, big, width, MAX_OBSERVATION_LINES), y)
        self._draw_lines(self._small, SMALL_TEXT_COLOR, _wrap(self._small, small, width, MAX_SMALL_LINES), y)
        pygame.display.flip()

    def show_feedback(
        self, fb: Feedback, current: PoseKey | None, ref: Reference | None, impact: Impact | None
    ) -> None:
        """Dibuja la retro: etiqueta pequeña, observación grande (máx. 2 líneas), sugerencia pequeña.

        `current`, `ref` e `impact` los usa la versión completa del panel (figura y mini-diana).
        """
        y = self._begin()
        width = self._text_width()
        if fb.label:
            y = self._draw_lines(self._small, SMALL_TEXT_COLOR, _wrap(self._small, fb.label, width, MAX_SMALL_LINES), y)
        obs = _wrap(self._font, fb.observation, width, MAX_OBSERVATION_LINES)
        y = self._draw_lines(self._font, TEXT_COLOR, obs, y)
        if fb.suggestion:
            self._draw_lines(self._small, SMALL_TEXT_COLOR, _wrap(self._small, fb.suggestion, width, MAX_SMALL_LINES), y)
        pygame.display.flip()

    def add_impact(self, impact: Impact | None) -> None:
        """Reservado para la mini-diana (Tarea 12); hoy no dibuja nada."""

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

    # --- dibujo ---

    def _text_width(self) -> int:
        return max(1, self.panel_rect[2] - 2 * self._margin)

    def _begin(self) -> int:
        """Borra la pantalla, dibuja la cabecera y devuelve la y donde sigue el texto."""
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
