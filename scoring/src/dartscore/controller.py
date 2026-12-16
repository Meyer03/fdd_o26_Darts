"""Estado de la sesión y reacción a teclas y clics. Sin cámara ni ventana: se prueba solo.

La app (app.py) le pasa las teclas, los clics (en píxeles del cuadro original) y los dardos
que propone la detección, y dibuja lo que este objeto expone. Todo dardo pasa por
pipeline.record_dart (o pipeline.replay, que lo llama) — teclado, clic o detección.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Callable

import numpy as np

from dartscore.board import CALIBRATION_LABELS, HELP_TEXT, MISS_HIT, parse_hit, score_point
from dartscore.calibration import (
    board_diameter_px,
    board_to_image,
    camera_direction_deg,
    camera_separation_deg,
    dart_lines_angle_deg,
    compute_homography,
    image_to_board,
    load_calibration,
    save_calibration,
    viewing_geometry,
)
from dartscore.detection_config import DetectionConfig
from dartscore.eventlog import EventLog
from dartscore.game501 import DARTS_PER_TURN, START_SCORE, GameState, new_game
from dartscore.pipeline import DartInput, record_dart, replay, undo, undone_record
from dartscore.proposal import Proposal

KEY_ENTER = 13
KEY_ENTER_ALT = 10
KEY_BACKSPACE = 8
KEY_DELETE = 127  # macOS manda 127 con la tecla de borrar
KEY_ESC = 27
KEY_TAB = 9
DEFAULT_CLICK_SNAP_PX = 25.0  # sin config de detección (pruebas del día 1)
INPUT_CHARS = set("0123456789TDSBM")
MAX_INPUT_LEN = 4
ESC_CONFIRM_NS = 2_000_000_000  # dos Esc en menos de 2 s para salir


class Controller:
    def __init__(
        self,
        players: list[str],
        session_id: str,
        darts_log: EventLog,
        diag_log: EventLog,
        settings_path: Path,
        clock_ns: Callable[[], int] = time.monotonic_ns,
        max_viewing_angle_deg: float = 40.0,
        detection: DetectionConfig | None = None,
        min_camera_separation_deg: float = 40.0,
    ) -> None:
        self.detection = detection
        self.max_viewing_angle_deg = max_viewing_angle_deg
        self.min_camera_separation_deg = min_camera_separation_deg
        self.view_angle_deg: float | None = None
        self.board_minor_px: float | None = None
        self.players = players
        self.session_id = session_id
        self.darts_log = darts_log
        self.diag_log = diag_log
        self.settings_path = Path(settings_path)
        self._clock_ns = clock_ns

        self.history: list[GameState] = []
        self.records: list[dict] = []  # registros dart_scored, en paralelo a history[1:]
        self.inputs: list[DartInput] = []  # entradas de cada registro, para re-aplicar al corregir
        self.selected: int | None = None  # dardo que Enter confirma y A reemplaza (resaltado)
        self.selection_explicit = False  # el texto tecleado solo reemplaza un dardo elegido con Tab
        self.darts_since_takeout = 0  # dardos nuevos desde el último retiro (para el vigilante)
        self.watch_reset_needed = True  # la app reinicia el vigilante y lo pone en False
        self.watch_reset_empty = True  # ¿la diana está vacía al reiniciar? (False tras N: puede haber dardos)
        self.collecting = False  # recolección (R): la detección se pausa mientras se quitan los dardos
        self.throw_seq = 0
        self.input_text = ""
        self.message = HELP_TEXT
        self.message_is_error = False
        self.last_turn = ""
        self.quit = False
        self._esc_ns: int | None = None

        self.frame_size: tuple[int, int] | None = None  # lo actualiza la app con cada cuadro
        self.calibrating: list[tuple[float, float]] | None = None
        self.calib_pts = load_calibration(self.settings_path)
        self.H: np.ndarray | None = None
        if self.calib_pts:
            try:
                self.H = compute_homography(self.calib_pts)
                self.view_angle_deg, _, self.board_minor_px = viewing_geometry(self.H)
            except ValueError:
                self.calib_pts = None
        # Cámara 2 (día 3): su calibración va en [calibration_2]. El marcador sigue en px de la cámara 1.
        self.frame_size2: tuple[int, int] | None = None  # lo actualiza la app; None = sin cámara 2
        self.calibrating_camera: int | None = None  # la cámara que se está calibrando (una a la vez)
        self._calib_next: list[int] = []  # cámaras que siguen tras la actual (K: 1 → 2)
        self.view_angle_deg2: float | None = None
        self.board_minor_px2: float | None = None
        self.calib_pts2 = load_calibration(self.settings_path, "calibration_2")
        self.H2: np.ndarray | None = None
        if self.calib_pts2:
            try:
                self.H2 = compute_homography(self.calib_pts2)
                self.view_angle_deg2, _, self.board_minor_px2 = viewing_geometry(self.H2)
            except ValueError:
                self.calib_pts2 = None
        self.camera_separation_deg: float | None = (
            camera_separation_deg(self.H, self.H2) if self.H is not None and self.H2 is not None else None)
        self.new_game()
        self.watch_reset_empty = True  # al arrancar se supone la diana vacía

    # --- Estado -------------------------------------------------------------------------------
    @property
    def state(self) -> GameState:
        return self.history[-1]

    def _say(self, text: str, error: bool = False) -> None:
        self.message, self.message_is_error = text, error

    def _before_reset(self, reason: str) -> None:
        """Avisa a la app antes de N, R o K: un dardo que espera a la cámara 2 se resuelve o se descarta."""
        hook = getattr(self, "on_before_reset", None)
        if hook is not None:
            hook(reason)

    def new_game(self) -> None:
        self._before_reset("new_game")
        self.history = [new_game(self.players)]
        self.records = []
        self.inputs = []
        self.selected = None
        self.selection_explicit = False
        self.darts_since_takeout = 0
        self.watch_reset_needed = True
        self.watch_reset_empty = False  # pueden seguir clavados los dardos de la partida anterior
        self.collecting = False
        self.last_turn = ""
        self.input_text = ""
        self.darts_log.emit("game_started", players=list(self.players), start_score=START_SCORE)
        self._say("Partida nueva. " + HELP_TEXT)

    # --- Teclado ------------------------------------------------------------------------------
    def handle_key(self, key: int) -> None:
        if key < 0:
            return
        if key == KEY_ESC:
            self._on_esc()
            return
        self._esc_ns = None
        if key in (KEY_ENTER, KEY_ENTER_ALT):
            if self.input_text:
                self.submit()
            else:
                self.confirm_selected()
        elif key == KEY_TAB:
            self.cycle_selection()
        elif key in (KEY_BACKSPACE, KEY_DELETE):
            if self.input_text:
                self.input_text = self.input_text[:-1]
            else:
                self.undo_last()
        elif self.calibrating is not None and key in (ord("1"), ord("2")):
            self._calibrate_camera(key - ord("0"))
        elif self.calibrating is None and chr(key).upper() in INPUT_CHARS and key < 128:
            if len(self.input_text) < MAX_INPUT_LEN:
                self.input_text += chr(key).upper()
        elif chr(key).lower() == "k" and key < 128:
            self.start_calibration()
        elif chr(key).lower() == "n" and key < 128:
            self.new_game()
        elif chr(key).lower() == "a" and key < 128 and self.calibrating is None:
            self.apply_alternative()
        elif chr(key).lower() == "r" and key < 128 and self.calibrating is None:
            self.toggle_collection()

    def _on_esc(self) -> None:
        if self.calibrating is not None:
            cam = self.calibrating_camera
            self.calibrating, self.calibrating_camera, self._calib_next = None, None, []
            kept = " (lo ya guardado se queda)" if cam == 2 and self.H is not None else ""
            self._say(f"Calibracion de la camara {cam} cancelada{kept}.")
            return
        now = self._clock_ns()
        if self._esc_ns is not None and now - self._esc_ns <= ESC_CONFIRM_NS:
            self.quit = True
        else:
            self._esc_ns = now
            self._say("Pulsa Esc otra vez para salir.")

    def submit(self) -> None:
        text, self.input_text = self.input_text, ""
        if not text:
            return
        if self.state.winner is not None:
            self._say(f"Partida terminada: gano {self.state.winner}. N = nueva partida.", error=True)
            return
        try:
            hit = parse_hit(text)
        except ValueError as e:
            self.diag_log.emit("input_rejected", text=text)
            self._say(str(e), error=True)
            return
        if self.selected is not None and self.selection_explicit:
            old = self.inputs[self.selected]
            self._replace(self.selected, DartInput(hit, "manual", None, None, old.detected_t_ns))
        else:
            self._append(DartInput(hit, "manual", None, None, self._clock_ns()))

    # --- Dardos: anotar, reemplazar, confirmar --------------------------------------------------
    def visible(self) -> list[int]:
        """Índices de los dardos del último turno anotado (siguen visibles tras el retiro)."""
        for i in range(len(self.records) - 1, -1, -1):
            if not self.history[i].darts:
                return list(range(i, len(self.records)))
        return []

    def _log_record(self, prev: GameState, record: dict, hit) -> None:
        self.darts_log.emit("dart_scored", **record)
        msg = f"{record['player']}: {hit.label} ({hit.points})"
        if record["turn_over"]:
            turn_points = 0 if record["bust"] else prev.turn_start - record["remaining_after"]
            darts = [h.label for h in prev.darts] + [hit.label]
            self.darts_log.emit("turn_ended", player=record["player"], turn=record["turn"],
                                turn_points=turn_points, remaining_after=record["remaining_after"],
                                bust=record["bust"])
            self.last_turn = f"{record['player']}: {' '.join(darts)} = {turn_points}" + (" BUST" if record["bust"] else "")
            if record["bust"]:
                msg += " - BUST, vuelve a " + str(record["remaining_after"])
        if record["checkout"]:
            self.darts_log.emit("game_won", player=record["player"], turn=record["turn"])
            msg = f"GANA {record['player']} con {hit.label}! N = nueva partida."
        self._say(msg)

    def _append(self, d: DartInput) -> None:
        prev = self.state
        self.throw_seq += 1
        new_state, record = record_dart(
            prev, d.hit, session_id=self.session_id, throw_seq=self.throw_seq, origin=d.origin,
            confidence=d.confidence, board_xy_mm=d.board_xy_mm, t_mono_ns=d.detected_t_ns,
        )
        self.history.append(new_state)
        self.records.append(record)
        self.inputs.append(d)
        self.darts_since_takeout += 1
        self._log_record(prev, record, d.hit)

    def _replace(self, index: int, new: DartInput) -> None:
        """Reemplaza el dardo `index` y re-aplica los siguientes del turno, todo por la tubería."""
        for record in reversed(self.records[index:]):
            self.darts_log.emit("dart_undone", **undone_record(record))
        rest = self.inputs[index + 1:]
        base = self.history[index]
        del self.history[index + 1:], self.records[index:], self.inputs[index:]
        states, records = replay(base, [new] + rest, session_id=self.session_id, first_seq=self.throw_seq + 1)
        self.throw_seq += len(records)
        for state, record, d in zip(states, records, [new] + rest):
            prev = self.history[-1]
            self.history.append(state)
            self.records.append(record)
            self.inputs.append(d)
            self._log_record(prev, record, d.hit)
        self.selected = None
        self.selection_explicit = False

    def auto_dart(self, p: Proposal, detected_t_ns: int) -> None:
        """Dardo propuesto por la detección: se anota al instante con origin="auto" (decisión D6)."""
        if self.state.winner is not None or self.calibrating is not None:
            return
        self._append(DartInput(p.hit, "auto", p.confidence, p.board_xy_mm, detected_t_ns, p.tip_px, p.alternative))
        if self.input_text:
            return  # se está tecleando una corrección: no se le cambia el dardo destino
        self.selected = len(self.records) - 1
        self.selection_explicit = False
        alt = f" | A: {p.alternative.label}" if p.alternative else ""
        self._say(f"Auto: {p.hit.label} {p.confidence:.0%}. Enter ok{alt} | Tab cambia | clic corrige")

    def confirm_selected(self) -> None:
        if self.selected is None:
            return
        record = self.records[self.selected]
        self.diag_log.emit("dart_confirmed", throw_id=record["throw_id"], sector=record["sector"],
                           confidence=record["confidence"], origin=record["origin"])
        self._say(f"Confirmado: {record['sector']}.")
        self.selected = None
        self.selection_explicit = False

    def cycle_selection(self) -> None:
        vis = self.visible()
        if not vis:
            self.selected = None
            return
        if self.selected not in vis:
            self.selected = vis[-1]
        elif self.selection_explicit:
            self.selected = vis[(vis.index(self.selected) + 1) % len(vis)]
        self.selection_explicit = True
        self._say(f"Seleccionado: dardo {vis.index(self.selected) + 1} ({self.records[self.selected]['sector']}).")

    def apply_alternative(self) -> None:
        if self.selected is None or self.inputs[self.selected].alternative is None:
            self._say("Este dardo no tiene alternativa.", error=True)
            return
        old = self.inputs[self.selected]
        self._replace(self.selected, DartInput(old.alternative, "manual", None, None, old.detected_t_ns, old.tip_px))

    def takeout(self, t_ns: int, origin: str) -> int:
        """Retiro de dardos: completa con fallos un turno empezado (rebotes o dardos no vistos)."""
        filled = 0
        st = self.state
        if st.winner is None and 0 < len(st.darts) < DARTS_PER_TURN:
            conf = (self.detection.miss_fill_confidence if self.detection else None) if origin == "auto" else None
            for _ in range(DARTS_PER_TURN - len(st.darts)):
                self._append(DartInput(MISS_HIT, origin, conf, None, t_ns))
                filled += 1
        self.darts_since_takeout = 0
        self.selected = None
        self.selection_explicit = False
        self.diag_log.emit("takeout", origin=origin, filled=filled)
        if filled:
            self._say(f"Retiro: {filled} fallo(s) anotados. Corrige si hubo dardo.")
        return filled

    def toggle_collection(self) -> None:
        """R: el primero cierra el turno y pausa la detección; el segundo la reanuda.

        Al reanudar, lo que ve la cámara se toma como diana vacía. El reinicio se pide desde el
        primer R; la app lo aplica cuando termina la recolección.
        """
        if not self.collecting:
            self._before_reset("collection")  # el dardo pendiente entra en este turno, antes del retiro
        self.watch_reset_needed = True
        self.watch_reset_empty = True
        if not self.collecting:
            self.takeout(self._clock_ns(), "manual")
            self.collecting = True
            self.diag_log.emit("collection_started")
            if not self.message_is_error and not self.message.startswith("Retiro"):
                self._say("Recolectando: deteccion en pausa. Pulsa R al terminar.")
        else:
            self.collecting = False
            self.diag_log.emit("collection_ended")
            self._say("Deteccion reanudada con la diana vacia.")

    def undo_last(self) -> None:
        if not self.records:
            self._say("No hay dardos que deshacer.")
            return
        record = self.records.pop()
        self.inputs.pop()
        self.selected = None
        self.selection_explicit = False
        self.darts_since_takeout = max(0, self.darts_since_takeout - 1)
        undo(self.history)
        self.darts_log.emit("dart_undone", **undone_record(record))
        self._say(f"Deshecho: {record['sector']} de {record['player']}.")

    # --- Calibración --------------------------------------------------------------------------
    def start_calibration(self) -> None:
        if self.frame_size is None and self.frame_size2 is None:
            self._say("Sin camara: no se puede calibrar.", error=True)
            return
        self._before_reset("calibration")
        self.input_text = ""
        cams = [c for c, size in ((1, self.frame_size), (2, self.frame_size2)) if size is not None]
        self._calib_next = cams[1:]
        self._begin_camera(cams[0])

    def _begin_camera(self, camera: int) -> None:
        """Empieza (o reinicia) los 4 clics de una cámara; se ve sola y en grande."""
        self.calibrating, self.calibrating_camera = [], camera
        other = " | 1/2 cambia de camara" if self.frame_size2 is not None else ""
        self._say(f"Calibrar camara {camera}: clic en el cruce {CALIBRATION_LABELS[0]} "
                  f"(borde exterior del doble, 1/4). Esc cancela{other}.")

    def _calibrate_camera(self, camera: int) -> None:
        """Tecla 1 o 2 durante la calibración: calibrar solo esa cámara."""
        size = self.frame_size if camera == 1 else self.frame_size2
        if size is None:
            return
        self._calib_next = []
        self._begin_camera(camera)

    def handle_click(self, u: float, v: float, camera: int = 1) -> None:
        """Clic en px del cuadro de `camera` (1 o 2): calibra o corrige un dardo."""
        if self.calibrating is None:
            if camera == 2:
                self._click_camera_2(u, v)
            else:
                self.click_dart(u, v)
            return
        if camera != self.calibrating_camera:
            self._say(f"Sigue en la camara {self.calibrating_camera}: clic en el cruce "
                      f"{CALIBRATION_LABELS[len(self.calibrating)]}.", error=True)
            return
        self.calibrating.append((float(u), float(v)))
        n = len(self.calibrating)
        if n < 4:
            self._say(f"Calibrar camara {camera}: clic en el cruce {CALIBRATION_LABELS[n]} ({n + 1}/4). Esc cancela.")
            return
        pts, self.calibrating, self.calibrating_camera = self.calibrating, None, None
        following, self._calib_next = self._calib_next, []
        try:
            H = compute_homography(pts)
        except ValueError as e:
            self.diag_log.emit("calibration_failed", reason=str(e), camera=camera)
            self._say(f"Calibracion invalida: {e}. Pulsa K para repetir.", error=True)
            return
        w, h = (self.frame_size2 if camera == 2 else self.frame_size) or (0, 0)
        save_calibration(self.settings_path, pts, w, h, "calibration_2" if camera == 2 else "calibration")
        diameter = board_diameter_px(pts)
        angle, major, minor = viewing_geometry(H)
        if camera == 2:
            self.calib_pts2, self.H2 = pts, H
            self.view_angle_deg2, self.board_minor_px2 = angle, minor
        else:
            self.calib_pts, self.H = pts, H
            self.view_angle_deg, self.board_minor_px = angle, minor
        self.collecting = False
        self.watch_reset_needed = True
        self.watch_reset_empty = True
        self.diag_log.emit("calibration_saved", camera=camera, board_diameter_px=round(diameter, 1),
                           board_major_px=round(major, 1), board_minor_px=round(minor, 1),
                           viewing_angle_deg=round(angle, 1), frame_width_px=w, frame_height_px=h,
                           points_px=[list(p) for p in pts])
        if angle > self.max_viewing_angle_deg:
            self._say(f"Calibracion guardada, pero la camara {camera} esta muy de lado ({angle:.0f} grados, "
                      f"max {self.max_viewing_angle_deg:.0f}). Acercala al frente y pulsa K.", error=True)
        else:
            self._say(f"Calibracion guardada (camara {camera}). Diana: {minor:.0f} px (lado corto), "
                      f"angulo {angle:.0f} grados.")
        if self.H is not None and self.H2 is not None:
            sep = camera_separation_deg(self.H, self.H2)
            self.camera_separation_deg = sep
            self.diag_log.emit("camera_separation", separation_deg=round(sep, 1),
                               camera1_direction_deg=round(camera_direction_deg(self.H), 1),
                               camera2_direction_deg=round(camera_direction_deg(self.H2), 1),
                               dart_lines_angle_deg=round(dart_lines_angle_deg(self.H, self.H2), 1))
            if sep < self.min_camera_separation_deg:
                self._say(f"Las camaras miran casi desde el mismo lado ({sep:.0f} grados). "
                          "Mueve una al otro lado y pulsa K.", error=True)
        if following:  # K calibra las dos seguidas: ahora la siguiente, sola y en grande
            done, err = self.message, self.message_is_error
            self._calib_next = following[1:]
            self._begin_camera(following[0])
            self._say(f"{done} Ahora {self.message[0].lower()}{self.message[1:]}", error=err)

    def _click_camera_2(self, u: float, v: float) -> None:
        """Clic de corrección en la vista de la cámara 2: se lleva a px de la cámara 1 por la diana."""
        if self.H2 is None:
            self._say("Camara 2 sin calibrar: pulsa K y da los clics en su vista.", error=True)
            return
        if self.H is None:
            self._say("Camara 1 sin calibrar: pulsa K.", error=True)
            return
        xy = image_to_board(self.H2, u, v)
        self.click_dart(*board_to_image(self.H, *xy))

    # --- Corrección con clic ------------------------------------------------------------------
    def click_dart(self, u: float, v: float) -> None:
        """Clic sobre la imagen: reemplaza el dardo visible más cercano o anota uno nuevo."""
        if self.H is None:
            return  # sin calibración un clic no puede puntuar
        if self.state.winner is not None and not self.visible():
            return
        xy = image_to_board(self.H, u, v)
        hit = score_point(*xy)
        snap = self.detection.click_snap_px if self.detection else DEFAULT_CLICK_SNAP_PX
        near = [(math.dist((u, v), self.inputs[i].tip_px), i) for i in self.visible()
                if self.inputs[i].tip_px is not None]
        near = [(d, i) for d, i in near if d <= snap]
        filled = [i for i in self.visible() if self.inputs[i].hit == MISS_HIT
                  and self.inputs[i].tip_px is None and self.inputs[i].board_xy_mm is None]
        if near:
            i = min(near)[1]
            self._replace(i, DartInput(hit, "manual", None, xy, self.inputs[i].detected_t_ns, (u, v)))
        elif filled:  # un fallo puesto al retirar: el clic dice dónde cayó ese dardo
            i = filled[0]
            self._replace(i, DartInput(hit, "manual", None, xy, self.inputs[i].detected_t_ns, (u, v)))
        elif self.state.winner is None:
            self._append(DartInput(hit, "manual", None, xy, self._clock_ns(), (u, v)))
