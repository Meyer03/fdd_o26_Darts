"""Bucle principal de coach/ (spec §5): cámara → pose → búfer → detector o Espacio → retro → log.

`run(cfg_path)` construye los componentes reales y delega en `App`, que los recibe
inyectados (captura, pose, panel, sesión de logs, reloj y espera) para poder probarlo
sin cámara ni ventana. Los componentes no escriben logs: la app registra sus eventos.
El detector automático y Espacio pasan por la misma ruta (`_register_throw`), marcada con
`trigger` "auto" o "manual" (principios §6). Cada lanzamiento se evalúa con el pipeline puro
`coach.evaluate` contra el historial en memoria del jugador; la línea `throw` lleva todo lo necesario
para repetir la decisión sin ese historial (spec §12). Las reglas (`rules.toml`) y el piso de ruido
(`baselines/noise_floor.json`) se cargan al arrancar en `run()` y llegan inyectados.
Los dardos de `scoring/` llegan por `DartFeed` y se emparejan con `ImpactMatcher`: la app los dibuja,
los registra (`throw_impact` en throws, el resto en diagnostics) y los anota en el historial.
"""

import json
import sys
import time
import tomllib
import traceback
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

import coach
from coach.buffer import RingBuffer
from coach.capture import Capture
from coach.config import config_hash, load_config, resolve_path
from coach.detector import Detector
from coach.display import KEY_CLOSE_VIEWER, KEY_G, KEY_L, KEY_Q, KEY_R, KEY_SPACE, KEY_V, Display
from coach.evaluate import evaluate, reference_metrics
from coach.feedback import STATE_TEXTS as FEEDBACK_TEXTS
from coach.impacts import DartFeed, ImpactEvent, ImpactMatcher
from coach.kinematics import ARM_LANDMARKS, VISIBILITY, smooth_window, speeds
from coach.logs import Session
from coach.pose import N_LANDMARKS, PoseEstimator
from coach.recording import Recorder
from coach.rules import load_rules
from coach.types import Feedback, FrameSample, Impact, Reference, RuleSet, ThrowRecord, ThrowResult, ThrowWindow
from coach.viewer import Viewer

PLAYER_ID = "jugador_1"
PLAYER_LABEL = "JUGADOR 1"
RECORDING_SUFFIX = " · GRABANDO"
IDLE_SLEEP_S = 0.002  # espera cuando no hay frame nuevo (evita el bucle ocupado)
HEALTH_CHECK_INTERVAL_MS = 1000
LIVE_STATS_FRAMES = 30  # ventana de fps y latencia de pose que muestra el visor en vivo
EXCEPTION_LOG_MIN_INTERVAL_MS = 1000  # como máximo una traza por segundo y tipo en el log
MAX_REJECTED_PER_POLL = 20  # líneas rechazadas que se registran por sondeo (el resto, un solo aviso)
IMPACTS_READER_STATE = "off"  # estado del lector de impactos cuando no hay lector (`dart_feed=None`)
HIP_LANDMARK = {"right": 24, "left": 23}  # índices de MediaPipe Pose
# Hombro, codo, muñeca y cadera del lado de tiro: los que cuentan para la baja confianza.
ARM_JOINTS = {side: (*ARM_LANDMARKS[side], HIP_LANDMARK[side]) for side in ARM_LANDMARKS}
NOISE_FLOOR_PATH = Path("baselines") / "noise_floor.json"  # relativo a la carpeta del config (Tarea 8)
EMPTY_RULES = RuleSet(version=0, hash="", rules=())  # sin reglas inyectadas
EMPTY_REFERENCE = Reference("none", "", (), {}, {}, None, ())  # la de `select_reference` sin historial
EVALUATION_FAILED_REASON = "no pude procesarlo"  # motivo visible si `evaluate` lanza (nunca "error")


def load_noise_floor(path: Path) -> dict[str, float] | None:
    """Lee el `{métrica: piso}` que escribe `scripts/noise_floor.py`; None si el archivo no existe.

    Lanza `ValueError` con la causa si no se puede leer, no es UTF-8 o JSON válido, la raíz no es un
    objeto o algún valor no es un número (`bool` no cuenta). Los no finitos (`NaN`, `Infinity`) y las
    claves desconocidas se conservan: las reglas y la referencia ya tratan un piso no finito como "sin piso".
    """
    try:
        data = Path(path).read_bytes()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise ValueError(f"no se puede leer: {exc}") from exc
    try:
        raw = json.loads(data.decode("utf-8"))
    except UnicodeDecodeError as exc:
        raise ValueError(f"no es UTF-8 válido: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"no es JSON válido: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"debe ser un objeto {{métrica: piso}} (llegó {type(raw).__name__})")
    for key, value in raw.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"el piso de '{key}' no es un número (llegó {json.dumps(value)})")
    return raw


def _failed_result() -> ThrowResult:
    """Resultado de emergencia cuando `evaluate` lanza: se arma a mano, sin `make_feedback` (A3)."""
    fb = Feedback(
        kind="no_eval",
        observation=FEEDBACK_TEXTS["no_eval"].format(motivo=EVALUATION_FAILED_REASON),
        suggestion="",
        label="",
        metric=None,
        joint=None,
        target_pose=None,
        z={},
        mode=None,
        case="no_eval",
        rule_id=None,
        rules_evaluated=(),
        conflict=False,
        conflict_rules=(),
    )
    return ThrowResult(None, (False, EVALUATION_FAILED_REASON), None, None, EMPTY_REFERENCE, fb)


def monotonic_ms() -> int:
    return time.monotonic_ns() // 1_000_000


class PerfStats:
    """Contadores de rendimiento de un intervalo de `perf_summary`."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self._frames = 0
        self._latencies_ms: list[int] = []
        self._low_confidence = 0

    def add_frame(self, latency_ms: int, low_confidence: bool) -> None:
        self._frames += 1
        self._latencies_ms.append(latency_ms)
        self._low_confidence += int(low_confidence)

    def summary(self, elapsed_ms: int, impacts_reader: str = IMPACTS_READER_STATE) -> dict:
        """Los cinco campos de `perf_summary`; None donde no hubo frames."""
        lat = np.asarray(self._latencies_ms, dtype=np.float64)
        frames = self._frames
        return {
            "fps": frames * 1000.0 / elapsed_ms if elapsed_ms > 0 else None,
            "pose_latency_ms_p50": float(np.percentile(lat, 50)) if lat.size else None,
            "pose_latency_ms_p95": float(np.percentile(lat, 95)) if lat.size else None,
            "low_confidence_pct": 100.0 * self._low_confidence / frames if frames else None,
            "impacts_reader": impacts_reader,
        }


class LiveStats:
    """fps y latencia de pose sobre los últimos `LIVE_STATS_FRAMES` frames procesados (para el visor)."""

    def __init__(self):
        self._frames: deque[tuple[int, int]] = deque(maxlen=LIVE_STATS_FRAMES)  # (t_capture_ms, latency_ms)

    def add(self, t_capture_ms: int, latency_ms: int) -> None:
        self._frames.append((t_capture_ms, latency_ms))

    def fps(self) -> float | None:
        """`(n − 1) * 1000 / (t_último − t_primero)`; None con menos de 2 frames o intervalo 0."""
        if len(self._frames) < 2:
            return None
        span = self._frames[-1][0] - self._frames[0][0]
        return (len(self._frames) - 1) * 1000.0 / span if span > 0 else None

    def pose_latency_ms(self) -> float | None:
        if not self._frames:
            return None
        return float(np.median([lat for _, lat in self._frames]))


class CameraMonitor:
    """Detecta los cambios de `capture.alive()` y dice qué evento registrar."""

    def __init__(self):
        self.alive = False
        self._seen = False

    def update(self, alive: bool) -> str | None:
        """'camera_info' (primer frame), 'camera_lost', 'camera_recovered' o None si no cambió."""
        if alive == self.alive:
            return None
        self.alive = alive
        if not alive:
            return "camera_lost"
        event = "camera_recovered" if self._seen else "camera_info"
        self._seen = True
        return event


class ExceptionThrottle:
    """Limita las trazas de un tipo de excepción a una por intervalo y cuenta las omitidas."""

    def __init__(self, min_interval_ms: int = EXCEPTION_LOG_MIN_INTERVAL_MS):
        self._min_interval_ms = min_interval_ms
        self._last_ms: int | None = None
        self.total = 0
        self.suppressed = 0  # omitidas desde la última línea escrita

    def should_log(self, now_ms: int) -> int | None:
        """Cuenta una excepción; devuelve cuántas se omitieron antes si toca escribirla, o None."""
        self.total += 1
        if self._last_ms is not None and now_ms - self._last_ms < self._min_interval_ms:
            self.suppressed += 1
            return None
        suppressed, self.suppressed = self.suppressed, 0
        self._last_ms = now_ms
        return suppressed


class App:
    """Estado y bucle principal; todo lo externo llega inyectado."""

    def __init__(
        self,
        cfg: dict,
        *,
        session,
        capture,
        pose,
        display,
        clock: Callable[[], int] = monotonic_ms,
        sleep: Callable[[float], None] = time.sleep,
        viewer: Viewer | None = None,
        dart_feed: DartFeed | None = None,
        rules: RuleSet | None = None,
        noise_floor: dict | None = None,
    ):
        self._session = session
        self._capture = capture
        self._pose = pose
        self._display = display
        self._clock = clock
        self._sleep = sleep
        self._viewer = viewer
        self._dart_feed = dart_feed

        self._cfg = cfg
        self._buffer = RingBuffer(cfg["buffer"]["seconds"])
        self._detector = Detector(cfg, cfg["arm"]["side"])
        self._manual_window_ms = round(cfg["detector"]["manual_window_s"] * 1000)
        self._auto_before_ms = round(cfg["detector"]["window_before_s"] * 1000)
        self._auto_after_ms = round(cfg["detector"]["window_after_s"] * 1000)
        self._wrist = ARM_LANDMARKS[cfg["arm"]["side"]][2]
        self._summary_interval_ms = round(cfg["diagnostics"]["summary_interval_s"] * 1000)
        self._min_visibility = cfg["quality"]["min_visibility"]
        self._arm_joints = list(ARM_JOINTS[cfg["arm"]["side"]])
        self._target = cfg["session"]["target"]
        self._config_hash = config_hash(cfg)
        self._base_header = f"{PLAYER_LABEL} · objetivo: {self._target}"
        self._recorder = Recorder(session)
        self._last_frame_t_ms: int | None = None

        # Evaluación: reglas y piso de ruido (de `run()`), e historial en memoria por jugador.
        self._rules = rules if rules is not None else EMPTY_RULES
        self._rules_by_id = {rule.id: rule for rule in self._rules.rules}
        self._noise_floor = dict(noise_floor) if noise_floor is not None else {}
        self._player_id = PLAYER_ID  # jugador actual (el cambio de jugador llega con la Tarea 12b)
        self._history: dict[str, list[ThrowRecord]] = {}  # lanzamientos evaluados, en orden
        self._record_at: dict[str, tuple[str, int]] = {}  # throw_id → (jugador, posición en su historial)
        self._throw_numbers: dict[str, int] = {}  # throw_id → throw_number (para la confirmación de G)
        self._last_feedback: Feedback | None = None  # la última retro mostrada, para el visor
        self._evaluate_errors = ExceptionThrottle()

        imp = cfg["impacts"]
        self._matcher = ImpactMatcher(
            min_ms=imp["match_min_ms"],
            max_ms=imp["match_max_ms"],
            usable_sources=imp["usable_position_sources"],
            target=self._target,
        )
        self._impact_poll_ms = imp["poll_ms"]
        self._last_impact_poll_ms: int | None = None
        self._impact_errors = ExceptionThrottle()

        self._camera = CameraMonitor()
        self._perf = PerfStats()
        self._frame_errors = ExceptionThrottle()
        self._camera_errors = ExceptionThrottle()
        self._viewer_errors = ExceptionThrottle()
        self._viewer_close_errors = ExceptionThrottle()
        self._live = LiveStats()
        self._last_frame: tuple[np.ndarray, FrameSample, int] | None = None  # (frame, muestra, latencia), sin copiar
        self._frame_pending = False  # hay un frame procesado que el visor aún no dibujó
        self._throw_count = 0
        self._stop_reason: str | None = None
        self._shut_down = False
        self._last_summary_ms = 0
        self._last_health_ms = 0
        self._last_health_errors = 0

    # --- ciclo de vida ---

    def start(self) -> None:
        now = self._clock()
        self._last_summary_ms = now
        self._last_health_ms = now
        self._last_health_errors = self._session.health()["errors"]
        self._session.emit("diagnostics", "display_info", **self._display.info())
        if self._display.fallback:
            self._session.emit(
                "diagnostics", "display_fallback", reason=self._display.fallback_reason, display=self._display.info()
            )
        self._display.show_state("camera_lost", self._header())  # esperando el primer frame
        self._capture.start()
        print(f"[coach] {coach.KEYS_HELP}", flush=True)

    def step(self) -> bool:
        """Una iteración del bucle; devuelve False cuando hay que salir."""
        if self._stop_reason is not None:
            return False
        self._poll_camera()
        item = self._next_frame()
        if item is not None:
            self._handle_frame(*item)
        self._handle_keys()
        self._poll_impacts(self._clock())
        self._periodic(self._clock())
        self._draw_viewer()  # al final: la retro de un lanzamiento y su log salen antes
        if item is None and self._stop_reason is None:
            self._sleep(IDLE_SLEEP_S)
        return self._stop_reason is None

    def run(self, max_iterations: int | None = None) -> None:
        """start + step hasta `Q` (o `max_iterations`); siempre cierra todo al salir."""
        reason = "exception"
        try:
            self.start()
            i = 0
            while max_iterations is None or i < max_iterations:
                i += 1
                if not self.step():
                    break
            reason = self._stop_reason or "max_iterations"
        except KeyboardInterrupt:
            reason = "interrupt"
        except Exception:
            self._session.emit("diagnostics", "app_exception", traceback=traceback.format_exc())
            raise
        finally:
            self.shutdown(reason)

    def shutdown(self, reason: str) -> None:
        """Registra `app_stop`, detiene captura, pose y panel, y cierra la sesión (idempotente)."""
        if self._shut_down:
            return
        self._shut_down = True
        steps = (
            ("viewer", lambda: self._close_viewer("shutdown")),  # antes de `display.close` (pygame.display.quit)
            ("recording", self._stop_recording),
            ("impacts", self._close_impacts),
            ("app_stop", lambda: self._session.emit(
                "diagnostics",
                "app_stop",
                reason=reason,
                throws=self._throw_count,
                frame_exceptions_total=self._frame_errors.total,
                frame_exceptions_suppressed=self._frame_errors.suppressed,
                camera_exceptions_total=self._camera_errors.total,
                camera_exceptions_suppressed=self._camera_errors.suppressed,
                impact_exceptions_total=self._impact_errors.total,
                impact_exceptions_suppressed=self._impact_errors.suppressed,
            )),
            ("capture", self._capture.stop),
            ("pose", self._pose.close),
            ("display", self._display.close),
        )
        for component, fn in steps:
            try:
                fn()
            except Exception:
                self._session.emit(
                    "diagnostics", "shutdown_exception", component=component, traceback=traceback.format_exc()
                )
        self._session.close()  # sin close() el hilo escritor (daemon) perdería las últimas líneas

    # --- cámara ---

    def _poll_camera(self) -> None:
        """Registra y muestra los cambios de estado de la cámara; un fallo aquí no detiene el bucle."""
        try:
            alive = bool(self._capture.alive())
        except Exception:
            self._log_exception(self._camera_errors, "camera_exception")
            alive = False  # si no se puede preguntar, se trata como perdida
        event = self._camera.update(alive)
        if event is None:
            return
        # Primero se dibuja y después se registra; cada paso protegido para que uno no anule al otro.
        try:
            self._display.show_state("ready" if self._camera.alive else "camera_lost", self._header())
        except Exception:
            self._log_exception(self._camera_errors, "camera_exception")
        try:
            info = self._capture.info()
        except Exception:
            self._log_exception(self._camera_errors, "camera_exception")
            info = {}
        try:
            self._session.emit("diagnostics", event, **info)
        except Exception:
            self._log_exception(self._camera_errors, "camera_exception")

    def _next_frame(self) -> tuple[np.ndarray, int] | None:
        try:
            return self._capture.latest()
        except Exception:
            self._log_exception(self._camera_errors, "camera_exception")
            return None

    # --- frames ---

    def _handle_frame(self, frame: np.ndarray, t_capture_ms) -> None:
        t_capture_ms = int(t_capture_ms)
        try:
            self._process_frame(frame, t_capture_ms)
        except Exception:
            self._log_exception(self._frame_errors, "frame_exception", t_capture_ms=t_capture_ms)

    def _process_frame(self, frame: np.ndarray, t_capture_ms: int) -> None:
        t0 = self._clock()
        landmarks = self._pose.detect(frame, t_capture_ms)
        latency_ms = self._clock() - t0
        if landmarks is None:
            # Sin pose: NaN mantiene continua la base de tiempo; el log lo escribe como null.
            landmarks = np.full((N_LANDMARKS, 5), np.nan)
            low_confidence = True
        else:
            landmarks = np.asarray(landmarks, dtype=np.float64)
            vis = landmarks[self._arm_joints, VISIBILITY]
            low_confidence = not bool(np.all(vis >= self._min_visibility))
        height, width = frame.shape[:2]
        sample = FrameSample(t_capture_ms, int(width), int(height), landmarks)
        self._buffer.push(sample)
        self._perf.add_frame(latency_ms, low_confidence)
        self._live.add(t_capture_ms, latency_ms)
        self._last_frame = (frame, sample, latency_ms)
        self._frame_pending = True
        self._last_frame_t_ms = t_capture_ms
        self._recorder.add(sample)
        self._detect(sample)

    def _log_exception(self, throttle: ExceptionThrottle, event: str, **fields) -> None:
        """Llamar dentro de un `except`: escribe la traza si el limitador lo permite."""
        suppressed = throttle.should_log(self._clock())
        if suppressed is not None:
            self._session.emit(
                "diagnostics", event, traceback=traceback.format_exc(), suppressed_count=suppressed, **fields
            )

    # --- teclado ---

    def _handle_keys(self) -> None:
        for key in self._display.poll_keys():
            if key == KEY_Q:
                self._stop_reason = "quit_key"
                break
            if key in (KEY_V, KEY_CLOSE_VIEWER):
                self._handle_viewer_key(key)
            elif key == KEY_SPACE:
                try:
                    self._manual_trigger(self._clock())
                except Exception:
                    self._session.emit("diagnostics", "trigger_exception", traceback=traceback.format_exc())
            elif key == KEY_G:
                try:
                    self._mark_good()
                except Exception:
                    self._session.emit("diagnostics", "mark_good_exception", traceback=traceback.format_exc())
            elif key in (KEY_R, KEY_L):
                try:
                    if key == KEY_R:
                        self._toggle_recording()
                    else:
                        self._mark_throw()
                except Exception:
                    self._session.emit("diagnostics", "recording_exception", traceback=traceback.format_exc())

    # --- visor en vivo (segunda ventana del operador) ---

    def _handle_viewer_key(self, key: str) -> None:
        viewer = self._viewer
        if viewer is None:
            return
        try:
            if viewer.is_open:
                self._close_viewer("key" if key == KEY_V else "window_close")
            elif key == KEY_V:
                fields = viewer.open()
                self._frame_pending = False  # solo se dibujan frames nuevos; el último puede ser de antes de abrir
                self._session.emit("diagnostics", "viewer_opened", **fields)
        except Exception:
            self._viewer_failed()

    def _close_viewer(self, reason: str) -> None:
        """Cierra el visor si estaba abierto y registra `viewer_closed`."""
        if self._viewer is None:
            return
        info = self._viewer.close()
        if info is not None:
            self._session.emit("diagnostics", "viewer_closed", reason=reason, **info)

    def _draw_viewer(self) -> None:
        viewer = self._viewer
        if viewer is None or not viewer.is_open or not self._frame_pending or self._last_frame is None:
            return
        self._frame_pending = False
        frame, sample, _ = self._last_frame
        try:
            viewer.draw(
                frame,
                sample,
                fps=self._live.fps(),
                pose_latency_ms=self._live.pose_latency_ms(),
                feedback=self._last_feedback,
            )
        except Exception:
            self._viewer_failed()

    def _viewer_failed(self) -> None:
        """Llamar dentro de un `except`: registra la traza, cierra el visor y deja seguir la app."""
        self._log_exception(self._viewer_errors, "viewer_exception")
        frames_drawn = self._viewer.frames_drawn
        try:
            self._viewer.close()
        except Exception:
            self._log_exception(self._viewer_close_errors, "viewer_exception")  # el visor queda cerrado igual
        self._session.emit("diagnostics", "viewer_closed", reason="exception", frames_drawn=frames_drawn)

    # --- modo grabación ---

    def _header(self) -> str:
        return self._base_header + (RECORDING_SUFFIX if self._recorder.recording else "")

    def _toggle_recording(self) -> None:
        on = self._recorder.toggle(player_id=PLAYER_ID)
        self._display.show_state("ready" if self._camera.alive else "camera_lost", self._header())
        if on:
            self._session.emit("diagnostics", "recording_started", player_id=PLAYER_ID)
            print("[coach] grabación iniciada (R para detener, L marca un lanzamiento)", flush=True)
        else:
            self._announce_recording_stopped()

    def _announce_recording_stopped(self) -> None:
        frames, marks = self._recorder.frames_recorded, self._recorder.marks_recorded
        self._session.emit("diagnostics", "recording_stopped", frames=frames, marks=marks)
        print(f"[coach] grabación detenida: {frames} frames, {marks} marcas", flush=True)

    def _mark_throw(self) -> None:
        if not self._recorder.recording:
            print("[coach] L ignorada: no se está grabando (R inicia la grabación)", flush=True)
        elif not self._camera.alive:
            # El último frame es de antes de la pérdida: la marca caería segundos antes del gesto.
            print("[coach] L ignorada: la cámara no está activa", flush=True)
        elif self._last_frame_t_ms is None:
            print("[coach] L ignorada: todavía no hay ningún frame", flush=True)
        else:
            self._recorder.mark(self._last_frame_t_ms)
            # El panel no cambia con L (C4): la confirmación va a la terminal, con timbre (\a)
            # para quien lanza sin mirar la pantalla.
            print(f"[coach] marca {self._recorder.marks_recorded} registrada\a", flush=True)

    def _stop_recording(self) -> None:
        """Al salir: vuelca el bloque pendiente y escribe `recording_stop` antes de cerrar la sesión."""
        if self._recorder.recording:
            self._recorder.toggle()
            self._announce_recording_stopped()

    # --- disparos: detector automático y Espacio, por la misma ruta ---

    def _detect(self, sample: FrameSample) -> None:
        peak_ms = self._detector.update(sample)
        try:
            if peak_ms is not None:
                self._auto_trigger(peak_ms)
        finally:
            self._emit_detector_changes()  # después del render: primero se muestra, luego se registra

    def _emit_detector_changes(self) -> None:
        for c in self._detector.changes:
            fields = {"from": c.from_state, "to": c.to_state, "t_capture_ms": c.t_capture_ms}
            self._session.emit("diagnostics", "detector_state", **fields)

    def _auto_trigger(self, peak_ms: int) -> None:
        """Ventana `[pico − window_before_s, pico + window_after_s]`; el pico es uno de sus frames."""
        frames = self._buffer.window(peak_ms, self._auto_before_ms, self._auto_after_ms)
        peak_index = next(i for i, f in enumerate(frames) if f.t_capture_ms == peak_ms)
        self._register_throw(ThrowWindow(frames=frames, peak_index=peak_index, trigger="auto"), t_press_ms=None)

    def _manual_trigger(self, t_press_ms: int) -> None:
        frames = self._buffer.window(t_press_ms, self._manual_window_ms, 0)
        alive = self._camera.alive
        if not frames:
            reason = "no_frames_in_window" if alive else "camera_not_alive"
            self._session.emit(
                "diagnostics",
                "manual_trigger_ignored",
                reason=reason,
                t_press_ms=t_press_ms,
                camera_alive=alive,
            )
            self._display.show_state("ready" if alive else "camera_lost", self._header())
            return
        if self._detector.manual(t_press_ms) is None:
            # Refractario (también tras un disparo automático): el panel no cambia (C4).
            self._session.emit(
                "diagnostics",
                "manual_trigger_ignored",
                reason="refractory",
                t_press_ms=t_press_ms,
                camera_alive=alive,
            )
            return
        try:
            window = ThrowWindow(frames=frames, peak_index=self._wrist_peak_index(frames), trigger="manual")
            self._register_throw(window, t_press_ms=t_press_ms)
        finally:
            self._emit_detector_changes()

    def _wrist_peak_index(self, frames: tuple[FrameSample, ...]) -> int:
        """Frame de máxima rapidez de la muñeca en la ventana manual (suavizada como las métricas).

        Sin ninguna rapidez finita (p. ej. sin pose), el último frame. En empate gana el más reciente.
        """
        sm = smooth_window(frames, self._cfg)
        sp = speeds(sm[:, self._wrist], np.array([f.t_capture_ms for f in frames]))[1:]  # [0] no es medida
        finite = np.flatnonzero(np.isfinite(sp))
        if finite.size == 0:
            return len(frames) - 1
        best = finite[sp[finite] == sp[finite].max()][-1]
        return int(best) + 1

    def _register_throw(self, window: ThrowWindow, *, t_press_ms: int | None) -> None:
        """Ruta común de ambos disparos: evaluar, retro en el panel y después el registro `throw`.

        Orden obligatorio: evaluar → dibujar → medir `release_to_display_ms` → emitir `throw` →
        historial → emparejador de impactos.
        """
        t_release_ms = window.frames[window.peak_index].t_capture_ms
        n = self._throw_count + 1
        player_id = self._player_id
        throw_id = f"{self._session.session_id}-{n:04d}"
        history = self._history.setdefault(player_id, [])
        try:
            result = evaluate(
                window, history, self._target, self._noise_floor, self._rules, self._cfg, throw_number=n
            )
            # `ThrowResult` no trae las `ref_metrics`: se recalculan igual que dentro de `evaluate`. Es correcto
            # solo mientras `history` no cambie entre las dos llamadas (se añade al historial más abajo).
            ref_metrics = reference_metrics(history, result.reference)
            evaluation_exception = False
        except Exception:
            # Fallo de programación: se registra la traza y el lanzamiento cuenta como `no_eval` (A3).
            self._log_exception(self._evaluate_errors, "evaluate_exception", throw_id=throw_id, throw_number=n)
            result, ref_metrics, evaluation_exception = _failed_result(), [], True
        fb = result.feedback
        # Primero se dibuja y después se escribe el log (C1, principios §1).
        self._display.show_feedback(fb, result.pose_key, result.reference, None)
        self._last_feedback = fb
        release_to_display_ms = self._clock() - t_release_ms
        self._throw_count = n
        last = window.frames[-1]
        rule = self._rules_by_id.get(fb.rule_id) if fb.rule_id is not None else None
        self._session.emit(
            "throws",
            "throw",
            throw_id=throw_id,
            throw_number=n,
            player_id=player_id,
            target=self._target,
            trigger=window.trigger,
            config_hash=self._config_hash,
            width=last.width,
            height=last.height,
            t_press_ms=t_press_ms,
            frames=[{"t_capture_ms": f.t_capture_ms, "landmarks": f.landmarks} for f in window.frames],
            peak_index=window.peak_index,
            t_release_ms=t_release_ms,
            release_to_display_ms=release_to_display_ms,
            # evaluación
            phases=result.phases,
            gate={"ok": bool(result.gate[0]), "reason": result.gate[1]},
            metrics=result.metrics,
            pose_key=result.pose_key,
            # referencia usada, completa, y las métricas de sus tiros en el orden de `throw_ids`
            reference=result.reference,
            ref_metrics=ref_metrics,
            # decisión: por qué se mostró esta retro (spec §12)
            mode=fb.mode,
            case=fb.case,
            kind=fb.kind,
            rules_version=self._rules.version,
            rules_hash=self._rules.hash,
            rules_evaluated=fb.rules_evaluated,
            rule_id=fb.rule_id,
            conflict=fb.conflict,
            conflict_rules=fb.conflict_rules,
            evidence_summary=rule.evidence_summary if rule is not None else None,
            source_ids=[src.id for src in rule.sources] if rule is not None else [],  # nunca los títulos
            noise_floor=self._noise_floor,
            evaluation_exception=evaluation_exception,
            # resultado mostrado
            z=fb.z,
            observation=fb.observation,
            suggestion=fb.suggestion,
            label=fb.label,
            metric=fb.metric,
            joint=fb.joint,
            target_pose=fb.target_pose,
        )
        if result.metrics is not None:  # un `no_eval` no entra en el historial
            history.append(ThrowRecord(throw_id, player_id, result.metrics, result.pose_key, None, False))
            self._record_at[throw_id] = (player_id, len(history) - 1)
            self._throw_numbers[throw_id] = n
        self._matcher.add_throw(throw_id, player_id, t_release_ms)

    # --- G: marcar como bueno el último tiro evaluado del jugador actual ---

    def _mark_good(self) -> None:
        player_id = self._player_id
        records = self._history.get(player_id)
        if not records:
            self._session.emit("diagnostics", "mark_good_ignored", reason="no_throws", player_id=player_id)
            return
        last = records[-1]
        if last.marked_good:
            self._session.emit(
                "diagnostics", "mark_good_ignored", reason="already_marked", player_id=player_id, throw_id=last.throw_id
            )
            return
        records[-1] = replace(last, marked_good=True)
        # El panel no cambia con G (C4): la confirmación va a la terminal, con timbre, como L.
        print(f"[coach] tiro {self._throw_numbers[last.throw_id]} marcado como bueno\a", flush=True)
        self._session.emit("throws", "throw_marked", throw_id=last.throw_id, player_id=player_id, marked_good=True)

    def _set_record_impact(self, throw_id: str, impact: Impact | None) -> None:
        """El impacto de la última línea `throw_impact` pasa al `ThrowRecord` (un `no_eval` no tiene)."""
        where = self._record_at.get(throw_id)
        if where is None:
            return
        player_id, i = where
        records = self._history[player_id]
        records[i] = replace(records[i], impact=impact)

    # --- dardos de scoring/ (spec §14) ---

    def _poll_impacts(self, now: int) -> None:
        """Sondea el lector como mucho cada `poll_ms`; un fallo se registra y no detiene el bucle."""
        feed = self._dart_feed
        if feed is None:
            return
        if self._last_impact_poll_ms is not None and now - self._last_impact_poll_ms < self._impact_poll_ms:
            return
        self._last_impact_poll_ms = now
        try:
            impacts, undone, rejected = feed.poll()
            for change in feed.session_changes:
                self._session.emit("diagnostics", "scoring_session_changed", **change)
            for reason in rejected[:MAX_REJECTED_PER_POLL]:
                self._session.emit("diagnostics", "impact_line_rejected", reason=reason)
            if len(rejected) > MAX_REJECTED_PER_POLL:
                self._session.emit(
                    "diagnostics", "impact_lines_rejected_omitted", count=len(rejected) - MAX_REJECTED_PER_POLL
                )
            self._matcher.add_darts(impacts)
            self._matcher.undo(undone)
        except Exception:
            # Un fallo del lector no apaga el emparejador: los `window_expired` siguen saliendo.
            self._log_exception(self._impact_errors, "impacts_exception")
        try:
            events = self._matcher.resolve(now)
        except Exception:
            self._log_exception(self._impact_errors, "impacts_exception")
            return
        for event in events:
            try:
                self._handle_impact_event(event)
            except Exception:
                self._log_exception(self._impact_errors, "impacts_exception")

    def _handle_impact_event(self, ev: ImpactEvent) -> None:
        """Dibuja (si toca) y después registra, como el resto de rutas (principios §1)."""
        if ev.kind == "matched":
            drawn = False
            if ev.draw:
                try:
                    self._display.add_impact(ev.impact)
                    drawn = True
                except Exception:
                    self._log_exception(self._impact_errors, "impacts_exception")
            self._session.emit(
                "throws",
                "throw_impact",
                throw_id=ev.throw_id,
                scoring_throw_id=ev.impact.throw_id,
                impact=asdict(ev.impact),
                dt_ms=ev.dt_ms,
                usable_for_reference=ev.usable,
                distance_to_target_mm=ev.distance_mm,
                drawn=drawn,
                reason=None,
            )
            self._set_record_impact(ev.throw_id, ev.impact)
            if ev.player_mismatch:
                self._session.emit(
                    "diagnostics",
                    "player_mismatch",
                    throw_id=ev.throw_id,
                    scoring_throw_id=ev.impact.throw_id,
                    player_id=ev.player_id,
                    scoring_player=ev.impact.player,
                )
        elif ev.kind == "no_impact":
            self._emit_no_impact(ev.throw_id, ev.reason)
            self._set_record_impact(ev.throw_id, None)  # p. ej. `undone`: el historial ya no usa ese dardo
        elif ev.kind == "unmatched":
            fields = asdict(ev.impact)
            fields["scoring_throw_id"] = fields.pop("throw_id")  # `throw_id` es el de coach en los demás eventos
            self._session.emit("diagnostics", "impact_unmatched", **fields, age_ms=ev.age_ms)
        elif ev.kind == "undone":
            self._session.emit(
                "diagnostics", "impact_undone", scoring_throw_id=ev.impact_id, matched=ev.matched, throw_id=ev.throw_id
            )

    def _emit_no_impact(self, throw_id: str, reason: str) -> None:
        """La última línea `throw_impact` de un `throw_id` es la que vale."""
        self._session.emit(
            "throws",
            "throw_impact",
            throw_id=throw_id,
            scoring_throw_id=None,
            impact=None,
            dt_ms=None,
            usable_for_reference=None,
            distance_to_target_mm=None,
            drawn=False,
            reason=reason,
        )

    def _close_impacts(self) -> None:
        """Al apagar: los lanzamientos que nunca tuvieron resultado quedan cerrados con `shutdown`."""
        for throw_id in self._matcher.open_throws():
            self._emit_no_impact(throw_id, "shutdown")

    # --- tareas periódicas ---

    def _periodic(self, now: int) -> None:
        if now - self._last_summary_ms >= self._summary_interval_ms:
            self._session.emit("diagnostics", "perf_summary", **self._perf.summary(now - self._last_summary_ms, self._impacts_reader()))
            self._last_summary_ms = now
            self._perf.reset()
        if now - self._last_health_ms >= HEALTH_CHECK_INTERVAL_MS:
            self._check_log_health(now)

    def _impacts_reader(self) -> str:
        return self._dart_feed.state if self._dart_feed is not None else IMPACTS_READER_STATE

    def _check_log_health(self, now: int) -> None:
        self._last_health_ms = now
        health = self._session.health()
        if health["errors"] > self._last_health_errors:
            # Fallo interno: a la terminal y a diagnostics, nunca a la pared (principios §6).
            print(
                f"[coach] logs: {health['errors']} fallo(s) de escritura en total; "
                f"último: {health['last_error']}",
                file=sys.stderr,
                flush=True,
            )
            try:
                self._session.emit("diagnostics", "log_writer_health", **health)
            except Exception:
                # Seguro: la línea de stderr ya salió y emit solo lanza ValueError por un fallo de programación.
                pass
        self._last_health_errors = health["errors"]


def run_loop(
    cfg: dict,
    *,
    session,
    capture,
    pose,
    display,
    clock: Callable[[], int] = monotonic_ms,
    sleep: Callable[[float], None] = time.sleep,
    max_iterations: int | None = None,
    viewer: Viewer | None = None,
    dart_feed: DartFeed | None = None,
    rules: RuleSet | None = None,
    noise_floor: dict | None = None,
) -> None:
    """Atajo: construye `App` con los componentes dados y lo ejecuta hasta salir."""
    App(
        cfg,
        session=session,
        capture=capture,
        pose=pose,
        display=display,
        clock=clock,
        sleep=sleep,
        viewer=viewer,
        dart_feed=dart_feed,
        rules=rules,
        noise_floor=noise_floor,
    ).run(max_iterations)


class _RulesInvalid(Exception):
    """`rules.toml` se analiza pero no valida: la app no arranca (Review Focus 6)."""


def _rules_invalid_exit(cause: object) -> SystemExit:
    """Una línea en stderr, sin traza de Python, y la salida con código distinto de 0."""
    reason = " ".join(str(cause).split())
    print(f"[coach] rules.toml no es válido: {reason}", file=sys.stderr, flush=True)
    return SystemExit(1)


def _read_noise_floor(session, path: Path) -> dict:
    """Lee el piso al arrancar y registra `noise_floor_missing`, `noise_floor_invalid` o `noise_floor_loaded`.

    Sin piso utilizable devuelve `{}`: las reglas no se evalúan, pero la app arranca igual.
    """
    try:
        floors = load_noise_floor(path)
    except ValueError as exc:
        session.emit("diagnostics", "noise_floor_invalid", path=str(path), reason=str(exc))
        return {}
    if floors is None:
        session.emit("diagnostics", "noise_floor_missing", path=str(path))
        return {}
    session.emit("diagnostics", "noise_floor_loaded", path=str(path), noise_floor=floors)
    return floors


def _close_startup(session, built: list) -> None:
    """Cierra en orden inverso lo ya construido y después la sesión."""
    for close in reversed(built):
        try:
            close()
        except Exception:
            session.emit("diagnostics", "shutdown_exception", traceback=traceback.format_exc())
    session.close()


def run(cfg_path: Path) -> None:
    """Arranca coach/ con los componentes reales (cámara, MediaPipe y pygame)."""
    cfg_path = Path(cfg_path).resolve()
    cfg = load_config(cfg_path)
    config_dir = cfg_path.parent
    rules_path = config_dir / "rules.toml"
    try:
        session = Session(config_dir / "logs", cfg_path, rules_path)
    except tomllib.TOMLDecodeError as exc:
        # `config.toml` ya se analizó arriba: el TOML roto es `rules.toml`. Sin sesión no hay log
        # donde escribir `rules_invalid` (A2).
        raise _rules_invalid_exit(exc) from None
    built: list = []
    try:
        # Las reglas primero: un archivo inválido no llega a abrir cámara, modelo ni panel.
        try:
            rules = load_rules(rules_path)
        except ValueError as exc:  # incluye tomllib.TOMLDecodeError
            session.emit("diagnostics", "rules_invalid", path=str(rules_path), reason=str(exc))
            raise _RulesInvalid(str(exc)) from None
        noise_floor = _read_noise_floor(session, config_dir / NOISE_FLOOR_PATH)
        cam = cfg["camera"]
        capture = Capture(
            cam["index"],
            cam["width"],
            cam["height"],
            lost_after_failed_reads=cam["lost_after_failed_reads"],
            reopen_interval_s=cam["reopen_interval_s"],
        )
        built.append(capture.stop)
        pose = PoseEstimator(resolve_path(cfg_path, cfg["pose"]["model"]))
        built.append(pose.close)
        display = Display(cfg, config_dir / "calibration.local.toml")
        built.append(display.close)
        info = display.info()
        # El visor no se abre al arrancar: la tecla V lo abre.
        viewer = Viewer(
            cfg,
            num_displays=info["num_displays"],
            coach_display_index=info["display_index"],
            coach_fullscreen=info["fullscreen"],
        )
        # App lee claves del config (p. ej. arm.side): un config mal escrito falla aquí, protegido.
        dart_feed = DartFeed(
            resolve_path(cfg_path, cfg["impacts"]["pointer_path"]), pointer_poll_ms=cfg["impacts"]["pointer_poll_ms"]
        )
        app = App(
            cfg,
            session=session,
            capture=capture,
            pose=pose,
            display=display,
            viewer=viewer,
            dart_feed=dart_feed,
            rules=rules,
            noise_floor=noise_floor,
        )
    except _RulesInvalid as exc:
        _close_startup(session, built)
        raise _rules_invalid_exit(exc) from None
    except Exception:
        session.emit("diagnostics", "startup_exception", traceback=traceback.format_exc())
        _close_startup(session, built)
        raise
    app.run()
