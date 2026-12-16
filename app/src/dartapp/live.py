"""Modo en vivo: la cámara del brazo, los dardos de `scoring/` y la ronda, un paso a la vez.

Todo corre en el hilo principal. Nunca se guardan imágenes: la vista previa y la repetición de los últimos tiros
viven en memoria y se borran al salir.
"""

import json
import time
import traceback
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from dartapp.analyze import ThrowView, measure_floor, round_advice, throw_note, throw_record, view_throw
from dartapp.board import CALIBRATE, CANCEL, EMPTY, RESUME, STUCK, TAKEN_OUT, Board
from dartapp.config import config_hash
from dartapp.dart_rounds import DartRounds
from dartapp.devices import Camera
from dartapp.impacts import DartFeed
from dartapp.kinematics import ARM_LANDMARKS
from dartapp.logs import Session, to_jsonable
from dartapp.pose import N_LANDMARKS
from dartapp.replay import Replays
from dartapp.rounds import LiveRounds, is_filler
from dartapp.takeouts import EventTimes
from dartapp.throws import FoundThrow, find_throws
from dartapp.types import FrameSample, Impact, Refused, RuleSet
from dartapp.video import N_COLUMNS, ClipProblem, shrink

PLAYER_ID = "jugador_1"
DARTS_POLL_MS = 100
DARK_MS = 1500  # lo que tarda el proyector en volver a negro sobre la diana
SETTLE_MS = 300  # y `scoring/` en volver a mirar
PRESS_N = "El puntaje lo abriste fuera de la app: pulsa N en su ventana para que siga anotando dardos."
PREVIEW_SIDE = 640
SCORING_QUIET_S = 25.0  # `scoring/` escribe algo en su carpeta cada 10 s
FAILURE_EVERY_MS = 5000
CAMERAS_EVERY_MS = 1000
CAMERA_ORDER = ("iphone", "mac", "other")  # la primera es la que se elige sola
IDLE_S = 0.002
VISIBILITY = 3  # columna de los puntos del cuerpo


def _monotonic_ms() -> int:
    return time.monotonic_ns() // 1_000_000


def _said_goodbye(log: Path) -> bool:
    """Si `scoring/` se cerró bien: lo último que anota es `shutdown`."""
    try:
        with open(log, "rb") as f:
            f.seek(max(0, f.seek(0, 2) - 1000))
            return b'"event": "shutdown"' in f.read().rstrip().rpartition(b"\n")[2]
    except OSError:
        return False


class LiveFinder:
    """Busca tiros en los últimos segundos con la misma función que usan las grabaciones.

    Un tiro se entrega una sola vez, cuando ya se vio completo (`detector.window_after_s` después de su pico).
    """

    def __init__(self, cfg: dict):
        self._cfg = cfg
        self._window_ms = cfg["live"]["window_s"] * 1000
        self._every = cfg["live"]["every_frames"]
        self._after_ms = cfg["detector"]["window_after_s"] * 1000
        self._separation_ms = cfg["search"]["min_separation_s"] * 1000
        self.frames: list[FrameSample] = []
        self._since = 0
        self._last_peak_ms: int | None = None

    def add(self, frame: FrameSample) -> list[FoundThrow]:
        t = frame.t_capture_ms
        if self.frames and t - self.frames[-1].t_capture_ms > self._after_ms:
            self.frames.clear()  # la cámara se cortó: el brazo reaparece en otro lugar
        self.frames.append(frame)
        while t - self.frames[0].t_capture_ms > self._window_ms:
            self.frames.pop(0)
        self._since += 1
        if self._since < self._every:
            return []
        self._since = 0
        new = []
        for throw in find_throws(self.frames, self._cfg):
            peak = throw.window.frames[throw.window.peak_index].t_capture_ms
            if t - peak < self._after_ms:
                continue
            if self._last_peak_ms is not None and peak - self._last_peak_ms < self._separation_ms:
                continue
            self._last_peak_ms = peak
            new.append(throw)
        return new


class Live:
    """`phase`: None (apagado), "placing" (acomodar la cámara), "measuring" (brazo quieto) o "playing"."""

    def __init__(
        self,
        cfg: dict,
        rules: RuleSet,
        session: Session,
        pointer: Path,
        *,
        make_capture: Callable,
        make_pose: Callable,
        cameras: Callable[[], list[Camera]],
        allowed: Callable[[], bool],
        board: Board,
        clock: Callable[[], int] = _monotonic_ms,
    ):
        self._cfg, self._live_cfg, self._rules, self._session = cfg, cfg["live"], rules, session
        self._pointer = Path(pointer)
        self._make_capture, self._make_pose, self._clock = make_capture, make_pose, clock
        self._list_cameras, self._allowed, self._board = cameras, allowed, board
        self._cameras: list[Camera] = []
        self._cameras_ms: int | None = None
        self._config_hash = config_hash(cfg)
        self._arm = list(ARM_LANDMARKS[cfg["arm"]["side"]])
        self.phase: str | None = None
        self.preview: bytes | None = None
        self.floor: dict | None = None
        self.on_floor: Callable[[dict], None] = lambda floor: None
        self._camera = self._pose = self._game = self._feed = None
        self._camera_id = ""
        self._plays = self._throws = 0
        self._notes: dict[str, str] = {}  # la frase de cada tiro
        c = self._live_cfg
        self._replays = Replays(
            c["replay_s"], c["replay_margin_ms"], c["replay_keep"], self._arm, cfg["quality"]["min_visibility"]
        )
        self._last_failure_ms: int | None = None
        self._scoring_seen = (0, False)
        # Con luz sobre la diana (guía, mapa de calor), `scoring/` ve dardos que no hay: los de esos ratos no cuentan.
        self._lit: list[list[int | None]] = []
        self._reset_ms: int | None = None  # cuándo pedirle que mire otra vez
        self._dart_ms = self._out_ms = -1  # el último dardo y la última vez que se sacaron
        self._paused_ms: int | None = None  # alguien pulsó R en su ventana
        self._renewed_ms = -1

    # --- órdenes ---

    def place(self, camera: str | None) -> None:
        """Abre la cámara (`None`: la que ya está o la más probable) y muestra la vista previa.

        La ronda que haya se conserva.
        """
        if camera is not None and not isinstance(camera, str):
            raise ValueError(f"cámara no válida: {camera!r}")
        self._refresh_cameras(self._clock())
        self._board.poll()
        taken = self._board.in_use()
        if camera is None:
            free = [c.id for c in self._cameras if c.id not in taken]
            first = self._board.arm if self._board.arm in free else next(iter(free), "")
            camera = first if self._camera is None else self._camera_id
        elif camera in taken:
            self._enter("placing", "Esa cámara la usa la diana. Elige otra o cierra el puntaje.")
            return
        else:
            self._board.remember_arm(camera)  # solo la que se elige a mano
        if self._camera is None or camera != self._camera_id:
            self._close_camera()
            self._pose = self._make_pose()
            c = self._live_cfg
            self._camera = self._make_capture(
                camera,
                c["width"],
                c["height"],
                lost_after_failed_reads=c["lost_after_failed_reads"],
                reopen_interval_s=c["reopen_interval_s"],
            )
            self._camera.start()
            self._camera_id = camera
            self._fps: float | None = None
            self._opened_ms, self._frame_ms = self._clock(), None
            self._status, self._arm_seen = "opening", False
            self._perf = _Perf(self._clock())
        self._enter("placing")

    def start(self, mode: str, empty: bool = False) -> None:
        """`empty`: la persona dice que ya no hay dardos en la diana."""
        if self._camera is None:
            raise ValueError("primero elige la cámara")
        now = self._clock()
        with_darts = self._board.view()["status"] == "open" or self._scoring_on(now)
        if mode == "501" and not with_darts:
            raise Refused("Para jugar 501 abre primero las cámaras de la diana.")
        rounds = DartRounds if with_darts else LiveRounds  # con puntaje, la ronda la marcan los dardos
        game = rounds(mode, self._live_cfg, f"{self._session.session_id}-v{self._plays + 1}")
        self._plays += 1
        if empty is True:
            self._out_ms = now
        elif self._darts_in():
            self._dart_ms = now
        self._game, self._since_ms, self._won = game, now, False
        if not (self._lit and self._lit[-1][1] is None):
            self._lit.append([now, None])  # aunque no hubiera luz, `scoring/` empieza otra partida
        self._feed = DartFeed(self._pointer, clock=self._clock)
        self._takeouts = EventTimes(self._pointer, "takeout", "diagnostics.jsonl")
        self._wins = EventTimes(self._pointer, "game_won", "darts.jsonl")
        self._pauses = EventTimes(self._pointer, "collection_started", "diagnostics.jsonl")
        self._unpauses = EventTimes(self._pointer, "collection_ended", "diagnostics.jsonl")
        self._notes.clear()
        self._darts_ms = None
        self._enter("playing", PRESS_N if self._elsewhere(now) else None)
        self._log("training_started", mode=mode, source="live", by_darts=rounds is DartRounds)

    def resume(self) -> None:
        if self._game is None or self.phase != "placing":
            raise ValueError("no hay una ronda que seguir")
        self._enter("playing")

    def measure(self) -> None:
        if self.phase != "placing":
            raise ValueError("primero acomoda la cámara")
        self._enter("measuring")
        self._still: list[FrameSample] = []
        self._measure_ms = self._clock()

    def drop(self, throw_id: str) -> None:
        """Ese "tiro" no lo era. Repetir la orden no borra otro."""
        if self._game is not None and self._game.drop(throw_id, self._clock()):
            self._session.emit("throws", "throw_dropped", throw_id=throw_id)

    def hits(self, round_id: str, hits: int) -> None:
        if self._game is None:
            raise ValueError("no hay ronda")
        self._game.set_hits(round_id, hits)
        target = next(r.target for r in self._game.rounds if r.round_id == round_id)
        self._session.emit("throws", "round_hits", round_id=round_id, player_id=PLAYER_ID, target=target, hits=hits)

    def next_round(self) -> None:
        """Ya sacó los dardos: `scoring/` también cierra su turno."""
        now = self._clock()
        if self._by_darts().next_round(now):
            self._board.press(TAKEN_OUT if self._paused_ms is None else RESUME)
            self._out_ms, self._paused_ms = now, None

    def finish(self) -> None:
        """Termina la práctica y muestra el resumen."""
        if self._game is None:
            raise ValueError("no hay práctica")
        self._game.finish(self._clock())
        self._log("training_finished", mode=self._game.mode)
        if self.phase != "playing":
            self._enter("playing")

    def reopen(self) -> None:
        """Del resumen a la última ronda: el final fue un error, o falta corregir un dardo."""
        self._by_darts().reopen(self._clock())
        self._log("training_reopened")
        if self.phase != "playing":
            self._enter("playing")

    def fix(self, dart_id: str, x: float | None, y: float | None) -> None:
        self._corrected("dart_fixed", self._by_darts().fix(dart_id, x, y, self._clock()))

    def add_dart(self, x: float | None, y: float | None, round_id: str | None = None) -> None:
        self._corrected("dart_added", self._by_darts().add(x, y, self._clock(), round_id))

    def remove_dart(self, dart_id: str) -> None:
        self._by_darts().remove(dart_id, self._clock())
        self._session.emit("throws", "dart_removed", dart_id=dart_id)

    def replay(self, throw_id: str) -> dict | None:
        return self._replays.get(throw_id)

    def calibrate(self) -> None:
        self._board.press(CALIBRATE)

    def cancel_calibration(self) -> None:
        """Se queda la de antes."""
        self._board.press(CANCEL)

    def board_open(self, cameras: list[str]) -> None:
        """Abre la ventana de `scoring/` con esas cámaras de la diana; si no se puede, la página dice por qué."""
        self._board.poll()
        connected = {c.id for c in self._cameras}
        if self._elsewhere(self._clock()):
            return
        if isinstance(cameras, list) and self._camera_id in cameras:
            self._board.message = "Esa cámara ya está viendo tu brazo. Elige otra para la diana."
        elif isinstance(cameras, list) and not all(c in connected for c in cameras):
            self._board.message = "Una de las cámaras de la diana no está conectada."
        else:
            self._board.open(cameras)

    def board_close(self) -> None:
        self._board.close()

    def close(self) -> None:
        """Al cerrar la app: suelta todo y espera a que `scoring/` guarde lo suyo."""
        if self.phase is not None:
            self.stop()
        self._board.close(wait=True)

    def stop(self) -> None:
        self._board.close()
        self._close_camera()
        self._game = self._feed = None
        self._enter(None)

    # --- un paso ---

    def step(self) -> None:
        """Procesa lo que haya: un frame, dardos nuevos y el paso del tiempo. Nunca lanza."""
        try:
            now = self._clock()
            item = self._camera.latest()
            if item is not None:
                self._frame(*item)
            self._watch_camera(now)
            self._watch_light(now)
            if now - self._cameras_ms >= CAMERAS_EVERY_MS:
                self._refresh_cameras(now)
                self._board.poll()
            if self._game is not None:
                self._darts(now)
            if self.phase == "measuring":
                self._finish_measure(now)
            self._log_perf(now)
            if item is None:
                time.sleep(IDLE_S)
        except Exception:
            now = self._clock()
            if self._last_failure_ms is None or now - self._last_failure_ms >= FAILURE_EVERY_MS:
                self._last_failure_ms = now
                self._log("live_failed", phase=self.phase, traceback=traceback.format_exc())

    def view(self) -> dict | None:
        """Lo que ven las páginas."""
        if self.phase is None:
            return None
        now = self._clock()
        game = None
        if self._game is not None:
            game = self._game.snapshot(now)
            game["advice"] = None
            for slot in game["slots"]:
                slot["note"] = self._notes.get(slot["throw_id"])
            game["replays"] = [s["throw_id"] for s in game["slots"] if game["complete"] and self._replays.has(s["throw_id"])]
            least = self._cfg["advice"]["min_throws"]
            if game["finished"]:
                throws = self._game.all_views()
                advice = round_advice(throws, self._rules, self.floor, max(least, -(-sum(t.ok for t in throws) // 3)))
                game["advice"] = advice if advice.kind == "rule" else None  # lo que falló en un tercio de los tiros
            elif game["complete"]:
                game["advice"] = round_advice(self._game.shown_views(now), self._rules, self.floor, least)
        return to_jsonable(
            {
                "phase": self.phase,
                "camera": {
                    "id": self._camera_id,
                    "name": next((c.name for c in self._cameras if c.id == self._camera_id), "Cámara desconectada"),
                    "status": self._status,
                    "arm_seen": self._arm_seen,
                    "fps": self._fps,
                    "allowed": self._camera_allowed,
                },
                "cameras": self._cameras,
                "scoring": self._scoring_on(now),
                "darts_in": self._darts_in(),
                "board": {**self._board.view(), **({"status": "elsewhere"} if self._elsewhere(now) else {})},
                "message": self._message,
                "measuring": self._measuring(now) if self.phase == "measuring" else None,
                "game": game,
            }
        )

    # --- por dentro ---

    def _log(self, event: str, **fields) -> None:
        self._session.emit("diagnostics", event, **fields)

    def _enter(self, phase: str | None, message: str | None = None) -> None:
        self.phase, self._message = phase, message
        self.preview = None
        if phase != "playing":
            self._replays.clear()
        self._finder = LiveFinder(self._cfg)
        self._watch_light(self._clock())
        self._log("live_phase", phase=phase, camera=self._camera_id if self._camera else None)

    def _refresh_cameras(self, now: int) -> None:
        self._cameras_ms = now
        self._cameras = sorted(self._list_cameras(), key=lambda c: CAMERA_ORDER.index(c.kind))
        self._camera_allowed = self._allowed()

    def _close_camera(self) -> None:
        camera, pose, self._camera, self._pose = self._camera, self._pose, None, None
        if camera is not None:
            camera.stop()
        if pose is not None:
            pose.close()

    def _frame(self, image: np.ndarray, t_ms: int) -> None:
        if self._frame_ms is not None and t_ms - self._frame_ms < self._cfg["video"]["min_frame_interval_ms"]:
            return
        image = shrink(image, self._cfg["video"]["max_side_px"])
        self._frame_ms = t_ms
        started = time.monotonic_ns()
        landmarks = self._pose.detect(image, t_ms)
        self._perf.pose_ms.append((time.monotonic_ns() - started) / 1e6)
        seen = landmarks is not None and bool(
            (landmarks[self._arm, VISIBILITY] >= self._cfg["quality"]["min_visibility"]).all()
        )
        self._arm_seen = seen
        self._perf.seen.append(seen)
        if landmarks is None:
            landmarks = np.full((N_LANDMARKS, N_COLUMNS), np.nan)
        h, w = image.shape[:2]
        frame = FrameSample(t_ms, w, h, landmarks)
        if self.phase == "placing":
            self._draw_preview(image, landmarks, seen)
        elif self.phase == "measuring" and self._measuring(t_ms)["stage"] == "still":
            self._still.append(frame)
        elif self.phase == "playing":
            self._replays.add(t_ms, image, landmarks)
            for found in self._finder.add(frame):
                self._add_throw(found)

    def _add_throw(self, found: FoundThrow) -> None:
        view: ThrowView = view_throw(found, self._cfg, self._rules, self.floor)
        release_ms = found.window.frames[found.phases.release].t_capture_ms
        self._throws += 1
        throw_id = f"{self._session.session_id}-v{self._plays}-t{self._throws}"
        now = self._clock()
        self._replays.cut(throw_id, view.start_ms, view.end_ms)
        if note := throw_note(view, self._rules):
            self._notes[throw_id] = note
        owner = self._game.add_throw(throw_id, view, release_ms, now)
        self._session.emit(
            "throws",
            "throw",
            throw_id=throw_id,
            round_id=owner.round_id if owner else None,  # None: ya no hay ronda, o la dirá su dardo
            source="live",
            player_id=PLAYER_ID,
            target=owner.target if owner else None,
            config_hash=self._config_hash,
            rules_hash=self._rules.hash,
            release_t_mono_ms=release_ms,
            shown_after_ms=now - release_ms,
            noise_floor=self.floor,
            **throw_record(view),
        )

    def _watch_light(self, now: int) -> None:
        """La diana está a oscuras mientras se juega; al apagarse la luz, `scoring/` mira otra vez."""
        if self.phase != "playing" or self._game.finished(now):
            self._reset_ms = None
            if not self._lit or self._lit[-1][1] is not None:
                self._lit.append([now, None])
        elif self._lit and self._lit[-1][1] is None:
            self._lit[-1][1] = now + DARK_MS + SETTLE_MS
            self._reset_ms = now + DARK_MS

    def _in_light(self, t_ms: int) -> bool:
        return any(start <= t_ms and (end is None or t_ms <= end) for start, end in self._lit)

    def _darts_in(self) -> bool:
        """Puede haber dardos en la diana: cayó uno, o se agregó, y nadie ha visto que los sacaran."""
        return self._dart_ms > self._out_ms or (isinstance(self._game, DartRounds) and self._game.open)

    def _watch_pauses(self) -> None:
        for t in self._pauses.poll():
            if t > self._renewed_ms:
                self._paused_ms = t
        for t in self._unpauses.poll():
            if self._paused_ms is not None and t >= self._paused_ms:
                self._paused_ms = None

    def _darts(self, now: int) -> None:
        if self._reset_ms is not None and now >= self._reset_ms:
            self._reset_ms = None
            self._board.press(STUCK if self._darts_in() else EMPTY)
            self._renewed_ms, self._paused_ms, self._won = now, None, False
        if self._darts_ms is None or now - self._darts_ms >= DARTS_POLL_MS:
            self._darts_ms = now
            impacts, undone, rejected = self._feed.poll()
            for reason in rejected:
                self._log("dart_rejected", reason=reason)
            # El archivo puede traer dardos de antes: solo cuentan los de esta práctica.
            seen = [i for i in impacts if i.throw_id not in undone and not self._in_light(i.detected_t_mono_ms)]
            self._dart_ms = max([self._dart_ms, *(i.detected_t_mono_ms for i in seen if not is_filler(i))])
            new = [i for i in seen if i.detected_t_mono_ms >= self._since_ms]
            if new and self._message == PRESS_N:
                self._message = None
            if undone:
                self._won = False
            self._watch_pauses()
            self._game.undo(undone, now)  # antes: una corrección deshace el dardo y lo anota otra vez
            if isinstance(self._game, DartRounds):
                for t in self._takeouts.poll():
                    self._out_ms = max(self._out_ms, t)
                    if t < self._since_ms:
                        continue
                    self._game.add_darts([i for i in new if i.detected_t_mono_ms <= t], now)
                    new = [i for i in new if i.detected_t_mono_ms > t]
                    self._game.takeout(t, now)
                if any(t >= self._since_ms for t in self._wins.poll()):
                    self._won = True
            self._game.add_darts(new, now)
            # Su partida se ganó y ya no anota. Si la de aquí también acabó, se espera: aún pueden corregir el último.
            if self._won and not self._game.over:
                self._won = False
                if self._board.in_use():
                    self._board.press("n")  # pueden quedar dardos clavados
                else:
                    self._message = PRESS_N
        for p in self._game.tick(now):
            self._session.emit(
                "throws",
                "dart",
                round_id=p.round_id,
                throw_id=p.throw_id,
                player_id=PLAYER_ID,
                how=p.how,
                release_to_dart_ms=p.dt_ms,
                shown_after_ms=now - p.impact.detected_t_mono_ms,
                impact=p.impact,
            )

    def _by_darts(self) -> DartRounds:
        if not isinstance(self._game, DartRounds):
            raise ValueError("esta práctica no lleva los dardos")
        return self._game

    def _corrected(self, event: str, dart: Impact) -> None:
        self._session.emit("throws", event, dart_id=dart.throw_id, player_id=PLAYER_ID, impact=dart)

    def _elsewhere(self, now: int) -> bool:
        """`scoring/` está abierto, pero no lo abrió esta app."""
        return not self._board.in_use() and self._scoring_on(now)

    def _scoring_on(self, now: int) -> bool:
        """Si `scoring/` está abierto: su carpeta de sesión cambia sola cada 10 s. Se revisa una vez por segundo."""
        checked_ms, on = self._scoring_seen
        if checked_ms and now - checked_ms < 1000:
            return on
        try:
            darts = Path(json.loads(self._pointer.read_text(encoding="utf-8"))["darts_path"])
            newest = max(p.stat().st_mtime for p in darts.parent.iterdir())
            on = time.time() - newest < SCORING_QUIET_S and not _said_goodbye(darts.parent / "diagnostics.jsonl")
        except (OSError, ValueError, KeyError, TypeError):
            on = False
        self._scoring_seen = (now, on)
        return on

    def _watch_camera(self, now: int) -> None:
        if self._frame_ms is None:
            status = "opening" if now - self._opened_ms < self._live_cfg["open_s"] * 1000 else "lost"
        else:
            status = "ok" if now - self._frame_ms < self._live_cfg["lost_s"] * 1000 else "lost"
        if status == self._status:
            return
        before, self._status = self._status, status
        if status == "lost":
            self._arm_seen = False
            self._log("camera_lost", **self._camera.info())
        else:
            self._perf = _Perf(now)  # la velocidad se mide desde que hay imagen
            self._log("camera_back" if before == "lost" else "camera_ready", **self._camera.info())

    def _draw_preview(self, image: np.ndarray, landmarks: np.ndarray, seen: bool) -> None:
        small = shrink(image, PREVIEW_SIDE).copy()
        if seen:
            h, w = small.shape[:2]
            points = np.round(landmarks[self._arm, :2] * (w, h)).astype(np.int32)
            cv2.polylines(small, [points], False, (255, 255, 255), 4, cv2.LINE_AA)
            for x, y in points.tolist():
                cv2.circle(small, (x, y), 7, (107, 194, 53), -1, cv2.LINE_AA)
        ok, data = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])
        self.preview = data.tobytes() if ok else None

    def _measuring(self, now: int) -> dict:
        elapsed = (now - self._measure_ms) / 1000
        lead, length = self._live_cfg["floor_lead_s"], self._live_cfg["floor_s"]
        if elapsed < lead:
            return {"stage": "ready", "seconds_left": int(np.ceil(lead - elapsed))}
        return {"stage": "still", "seconds_left": max(0, int(np.ceil(lead + length - elapsed)))}

    def _finish_measure(self, now: int) -> None:
        if self._measuring(now)["seconds_left"] > 0:
            return
        frames, self._still = self._still, []
        try:
            floor = measure_floor(frames, self._cfg)
        except ClipProblem as exc:
            self._enter("placing", str(exc))
            self._log("floor_failed", source="live", frames=len(frames), reason=str(exc))
            return
        self.on_floor(floor)
        self._enter("placing", "Listo, tu brazo quieto quedó medido.")
        self._log("floor_measured", source="live", frames=len(frames), noise_floor=floor)

    def _log_perf(self, now: int) -> None:
        elapsed = (now - self._perf.since_ms) / 1000
        if elapsed < self._live_cfg["perf_interval_s"]:
            return
        perf, self._perf = self._perf, _Perf(now)
        self._fps = round(len(perf.seen) / elapsed, 1)
        self._log(
            "live_perf",
            phase=self.phase,
            camera_status=self._status,
            fps=self._fps,
            pose_ms_p50=float(np.median(perf.pose_ms)) if perf.pose_ms else None,
            arm_seen_fraction=float(np.mean(perf.seen)) if perf.seen else None,
            scoring=self._scoring_seen[1],
        )


class _Perf:
    def __init__(self, since_ms: int):
        self.since_ms = since_ms
        self.pose_ms: list[float] = []
        self.seen: list[bool] = []
