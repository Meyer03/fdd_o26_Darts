"""Estado de la sesión y reacción a teclas y clics. Sin cámara ni ventana: se prueba solo.

La app (app.py) le pasa las teclas y los clics (en píxeles del cuadro original) y dibuja
lo que este objeto expone. Todo dardo pasa por pipeline.record_dart.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import numpy as np

from dartscore.board import CALIBRATION_LABELS, HELP_TEXT, parse_hit
from dartscore.calibration import (
    board_diameter_px,
    compute_homography,
    load_calibration,
    save_calibration,
    viewing_geometry,
)
from dartscore.eventlog import EventLog
from dartscore.game501 import START_SCORE, GameState, new_game
from dartscore.pipeline import record_dart, undo, undone_record

KEY_ENTER = 13
KEY_ENTER_ALT = 10
KEY_BACKSPACE = 8
KEY_DELETE = 127  # macOS manda 127 con la tecla de borrar
KEY_ESC = 27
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
    ) -> None:
        self.max_viewing_angle_deg = max_viewing_angle_deg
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
        self.new_game()

    # --- Estado -------------------------------------------------------------------------------
    @property
    def state(self) -> GameState:
        return self.history[-1]

    def _say(self, text: str, error: bool = False) -> None:
        self.message, self.message_is_error = text, error

    def new_game(self) -> None:
        self.history = [new_game(self.players)]
        self.records = []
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
            self.submit()
        elif key in (KEY_BACKSPACE, KEY_DELETE):
            if self.input_text:
                self.input_text = self.input_text[:-1]
            else:
                self.undo_last()
        elif self.calibrating is None and chr(key).upper() in INPUT_CHARS and key < 128:
            if len(self.input_text) < MAX_INPUT_LEN:
                self.input_text += chr(key).upper()
        elif chr(key).lower() == "k" and key < 128:
            self.start_calibration()
        elif chr(key).lower() == "n" and key < 128:
            self.new_game()

    def _on_esc(self) -> None:
        if self.calibrating is not None:
            self.calibrating = None
            self._say("Calibracion cancelada.")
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
        prev = self.state
        self.throw_seq += 1
        new_state, record = record_dart(
            prev, hit, session_id=self.session_id, throw_seq=self.throw_seq, origin="manual",
            confidence=None, board_xy_mm=None, t_mono_ns=self._clock_ns(),
        )
        self.history.append(new_state)
        self.records.append(record)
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

    def undo_last(self) -> None:
        if not self.records:
            self._say("No hay dardos que deshacer.")
            return
        record = self.records.pop()
        undo(self.history)
        self.darts_log.emit("dart_undone", **undone_record(record))
        self._say(f"Deshecho: {record['sector']} de {record['player']}.")

    # --- Calibración --------------------------------------------------------------------------
    def start_calibration(self) -> None:
        if self.frame_size is None:
            self._say("Sin camara: no se puede calibrar.", error=True)
            return
        self.calibrating = []
        self.input_text = ""
        self._say(f"Calibrar: clic en el cruce {CALIBRATION_LABELS[0]} (borde exterior del doble). Esc cancela.")

    def handle_click(self, u: float, v: float) -> None:
        if self.calibrating is None:
            return
        self.calibrating.append((float(u), float(v)))
        n = len(self.calibrating)
        if n < 4:
            self._say(f"Calibrar: clic en el cruce {CALIBRATION_LABELS[n]} ({n + 1}/4). Esc cancela.")
            return
        pts, self.calibrating = self.calibrating, None
        try:
            H = compute_homography(pts)
        except ValueError as e:
            self.diag_log.emit("calibration_failed", reason=str(e))
            self._say(f"Calibracion invalida: {e}. Pulsa K para repetir.", error=True)
            return
        w, h = self.frame_size or (0, 0)
        save_calibration(self.settings_path, pts, w, h)
        self.calib_pts, self.H = pts, H
        diameter = board_diameter_px(pts)
        angle, major, minor = viewing_geometry(H)
        self.view_angle_deg, self.board_minor_px = angle, minor
        self.diag_log.emit("calibration_saved", board_diameter_px=round(diameter, 1),
                           board_major_px=round(major, 1), board_minor_px=round(minor, 1),
                           viewing_angle_deg=round(angle, 1), frame_width_px=w, frame_height_px=h,
                           points_px=[list(p) for p in pts])
        if angle > self.max_viewing_angle_deg:
            self._say(f"Calibracion guardada, pero la camara esta muy de lado ({angle:.0f} grados, "
                      f"max {self.max_viewing_angle_deg:.0f}). Acercala al frente y pulsa K.", error=True)
        else:
            self._say(f"Calibracion guardada. Diana: {minor:.0f} px (lado corto), angulo {angle:.0f} grados.")
