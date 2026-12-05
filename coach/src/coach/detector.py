"""Detector automático de lanzamientos: máquina de estados pura y determinista (spec §7).

Solo usa los frames que recibe y su `t_capture_ms`: sin reloj, sin azar, sin E/S ni logs. El mismo
orden de frames en un detector nuevo da siempre los mismos picos y los mismos cambios de estado
(su reproducibilidad se comprueba con `recording.jsonl` y `python -m coach.replay detector`).

Señales (en píxeles, con un One Euro propio en streaming sobre hombro, codo y muñeca del brazo de
tiro, solo para detectar; las métricas usan su propio filtro reiniciado por ventana, C2):
- frame válido: las tres articulaciones finitas y con visibility ≥ `[quality] min_visibility`;
- rapidez de muñeca: distancia entre posiciones suavizadas válidas consecutivas / dt, dividida por
  la mediana de la longitud del antebrazo en los últimos frames válidos (antebrazos/s);
- muñeca sobre el codo: `y` de la muñeca menor que la del codo (`y` crece hacia abajo);
- ángulo del codo: `angle_deg(hombro, codo, muñeca)`; "pasó por un mínimo" exige pliegue previo
  (`elbow_min_dip_deg`) y apertura posterior (`elbow_min_rise_deg`) dentro de `elbow_min_lookback_s`.

Estados: "rest" (REPOSO), "aiming" (APUNTANDO), "throwing" (LANZANDO), "cooldown" (ENFRIAMIENTO).
El detector expone sus cambios en `changes`; quien lo usa los registra (`detector_state`).
"""

from collections import deque
from typing import NamedTuple

import numpy as np

from coach.kinematics import ARM_LANDMARKS, OneEuro, angle_deg, to_pixels
from coach.types import FrameSample

REST, AIMING, THROWING, COOLDOWN = "rest", "aiming", "throwing", "cooldown"
# Robustez (no se ajustan con datos):
MAX_FRAME_GAP_MS = 1000  # hueco mayor entre frames = cámara perdida: vuelta a REPOSO y señales reiniciadas
FOREARM_MEDIAN_FRAMES = 60  # frames válidos (~2 s) para la mediana de la longitud del antebrazo
VISIBILITY = 3  # columna de visibility en landmarks (x, y, z, visibility, presence)


class StateChange(NamedTuple):
    from_state: str
    to_state: str
    t_capture_ms: int


class _Signals(NamedTuple):
    speed: float | None  # antebrazos/s; None sin frame válido previo
    elbow_deg: float
    wrist_above: bool


class Detector:
    """Máquina de estados del lanzamiento sobre el flujo de `FrameSample` (umbrales de config)."""

    def __init__(self, cfg: dict, side: str):
        d = cfg["detector"]
        self._aim_still_ms = d["aim_still_s"] * 1000.0
        self._aim_speed_max = d["aim_wrist_speed_max"]
        self._throw_speed_min = d["throw_wrist_speed_min"]
        self._lookback_ms = d["elbow_min_lookback_s"] * 1000.0
        self._elbow_dip_deg = d["elbow_min_dip_deg"]
        self._elbow_rise_deg = d["elbow_min_rise_deg"]
        self._post_peak_ms = d["post_peak_s"] * 1000.0
        self._refractory_ms = d["refractory_s"] * 1000.0
        self._min_vis = cfg["quality"]["min_visibility"]
        self._joints = list(ARM_LANDMARKS[side])
        self._filter = OneEuro(cfg["smoothing"]["min_cutoff"], cfg["smoothing"]["beta"])
        self._steps = {
            REST: self._step_rest,
            AIMING: self._step_aiming,
            THROWING: self._step_throwing,
            COOLDOWN: self._step_cooldown,
        }
        self.state = REST
        self.changes: tuple[StateChange, ...] = ()
        self._pending: list[StateChange] = []
        self._last_t: int | None = None
        self._clear_state_timers()
        self._reset_signals()

    # --- API pública ---

    def update(self, s: FrameSample) -> int | None:
        """Procesa un frame; devuelve el `t_capture_ms` del pico al pasar a "cooldown", si no None."""
        t = int(s.t_capture_ms)
        self._pending = []
        if self._last_t is not None and t - self._last_t > MAX_FRAME_GAP_MS:
            self._reset_signals()
            if self.state != REST:
                self._go(REST, t)
            self._clear_state_timers()
        self._last_t = t
        sig = self._signals(s, t)
        peak = self._steps[self.state](t, sig)
        self.changes = tuple(self._pending)
        return peak

    def manual(self, t_ms: int) -> int | None:
        """Disparo manual (Espacio): None en "cooldown"; si no, entra en "cooldown" en `t_ms` y lo devuelve.

        Cancela cualquier detección automática en curso: un lanzamiento da un solo registro.
        """
        t = int(t_ms)
        self._pending = []
        if self.state == COOLDOWN:
            self.changes = ()
            return None
        self._go(COOLDOWN, t)
        self.changes = tuple(self._pending)
        return t

    # --- señales ---

    def _reset_signals(self) -> None:
        self._filter.reset()
        self._forearms: deque[float] = deque(maxlen=FOREARM_MEDIAN_FRAMES)
        self._prev_wrist: np.ndarray | None = None
        self._prev_t: int | None = None
        self._elbow_hist: deque[tuple[int, float]] = deque()

    def _signals(self, s: FrameSample, t: int) -> _Signals | None:
        """Señales de un frame válido (actualiza filtro e historias); None si el frame no es válido."""
        lm = s.landmarks[self._joints]
        if not (np.all(np.isfinite(lm[:, :2])) and np.all(lm[:, VISIBILITY] >= self._min_vis)):
            return None
        shoulder, elbow, wrist = self._filter.filter(to_pixels(lm, s.width, s.height), t)
        self._forearms.append(float(np.hypot(*(wrist - elbow))))
        forearm = float(np.median(self._forearms))
        speed = None
        if self._prev_wrist is not None and t > self._prev_t and forearm > 0:
            dt_s = (t - self._prev_t) / 1000.0
            speed = float(np.hypot(*(wrist - self._prev_wrist))) / dt_s / forearm
        self._prev_wrist, self._prev_t = wrist, t
        angle = angle_deg(shoulder, elbow, wrist)
        if np.isfinite(angle):
            self._elbow_hist.append((t, angle))
        while self._elbow_hist and self._elbow_hist[0][0] < t - self._lookback_ms:
            self._elbow_hist.popleft()
        return _Signals(speed, angle, bool(wrist[1] < elbow[1]))

    def _elbow_min_passed(self, angle: float) -> bool:
        """El codo pasó por un mínimo real dentro del lookback.

        Con `i` = índice del ángulo mínimo en la ventana: `i > 0`, el codo se cerró antes del mínimo
        al menos `elbow_min_dip_deg` (máximo previo − mínimo) y el ángulo actual supera el mínimo en
        al menos `elbow_min_rise_deg`. Sin el pliegue previo, un brazo que se abre al bajar (o el
        ruido) bastaría para "pasar por un mínimo".
        """
        angles = [a for _, a in self._elbow_hist]
        if len(angles) < 2 or not np.isfinite(angle):
            return False
        i = int(np.argmin(angles))
        return (
            i > 0
            and max(angles[:i]) - angles[i] >= self._elbow_dip_deg
            and angle - angles[i] >= self._elbow_rise_deg
        )

    # --- estados ---

    def _clear_state_timers(self) -> None:
        self._since: int | None = None  # inicio de la racha que cuenta en el estado actual
        self._peak_speed: float | None = None
        self._peak_t: int | None = None
        self._cooldown_t: int | None = None

    def _go(self, to_state: str, t: int) -> None:
        self._pending.append(StateChange(self.state, to_state, t))
        self.state = to_state
        self._clear_state_timers()
        if to_state == COOLDOWN:
            self._cooldown_t = t

    def _streak_reached(self, holds: bool, t: int) -> bool:
        """Cuenta una racha continua; True cuando dura ≥ aim_still_s."""
        if not holds:
            self._since = None
            return False
        if self._since is None:
            self._since = t
        return t - self._since >= self._aim_still_ms

    def _step_rest(self, t: int, sig: _Signals | None) -> None:
        still_up = (
            sig is not None and sig.wrist_above and sig.speed is not None and sig.speed < self._aim_speed_max
        )
        if self._streak_reached(still_up, t):
            self._go(AIMING, t)

    def _step_aiming(self, t: int, sig: _Signals | None) -> None:
        if (
            sig is not None
            and sig.speed is not None
            and sig.speed > self._throw_speed_min
            and self._elbow_min_passed(sig.elbow_deg)
        ):
            self._go(THROWING, t)
            self._peak_speed, self._peak_t = sig.speed, t
            return
        # Vuelta a REPOSO si la muñeca deja de estar sobre el codo (o no se ve) durante aim_still_s.
        lost = sig is None or not sig.wrist_above
        if self._streak_reached(lost, t):
            self._go(REST, t)

    def _step_throwing(self, t: int, sig: _Signals | None) -> int | None:
        if sig is not None and sig.speed is not None and sig.speed > self._peak_speed:
            self._peak_speed, self._peak_t = sig.speed, t  # un pico posterior más alto mueve el pico
        if t - self._peak_t >= self._post_peak_ms:
            peak = self._peak_t
            self._go(COOLDOWN, t)
            return peak
        return None

    def _step_cooldown(self, t: int, sig: _Signals | None) -> None:
        if t - self._cooldown_t >= self._refractory_ms:
            self._go(REST, t)
