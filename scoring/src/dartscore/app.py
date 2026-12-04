"""Bucle principal: cámara → teclado/clics → pantalla → logs.

Arranque (desde scoring/):  PYTHONPATH=src .venv/bin/python -m dartscore --players 2
"""

from __future__ import annotations

import argparse
import hashlib
import platform
import statistics
import sys
import time
import tomllib
import traceback
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from dartscore import __version__
from dartscore.camera import CameraThread
from dartscore.controller import Controller
from dartscore.eventlog import EventLog, new_session_id, write_current_session
from dartscore.ui import board_overlay, layout, render

SCORING_DIR = Path(__file__).resolve().parents[2]
CONFIG_PATH = SCORING_DIR / "config.toml"
SETTINGS_PATH = SCORING_DIR / "settings.local.toml"
LOGS_DIR = SCORING_DIR / "logs"
WINDOW = "scoring - 501"
MAX_PLAYERS = 8


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="dartscore", description="Marcador de 501 con cámara fija.")
    ap.add_argument("--players", type=int, default=1, help="número de jugadores (1–8)")
    ap.add_argument("--camera", type=int, default=None, help="índice de cámara (por defecto, settings.local.toml o 0)")
    args = ap.parse_args(argv)
    if not 1 <= args.players <= MAX_PLAYERS:
        ap.error(f"--players debe estar entre 1 y {MAX_PLAYERS}")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config_bytes = CONFIG_PATH.read_bytes()
    config = tomllib.loads(config_bytes.decode())
    settings = tomllib.loads(SETTINGS_PATH.read_text()) if SETTINGS_PATH.exists() else {}
    camera_index = args.camera if args.camera is not None else settings.get("camera", {}).get("index", 0)

    session_id = new_session_id(datetime.now())
    session_dir = LOGS_DIR / session_id
    diag = EventLog(session_dir / "diagnostics.jsonl", session_id)
    darts = EventLog(session_dir / "darts.jsonl", session_id)
    write_current_session(LOGS_DIR, session_id, darts.path)
    players = [f"jugador_{i + 1}" for i in range(args.players)]

    diag.emit("startup", dartscore_version=__version__, python_version=platform.python_version(),
              opencv_version=cv2.__version__, numpy_version=np.__version__, platform=platform.platform(),
              config=config, config_sha256=hashlib.sha256(config_bytes).hexdigest(),
              settings_local_present=SETTINGS_PATH.exists(), camera_index=camera_index, players=players)

    ctrl = Controller(players, session_id, darts, diag, SETTINGS_PATH,
                      max_viewing_angle_deg=config["calibration"]["max_viewing_angle_deg"])
    diag.emit("calibration_loaded" if ctrl.H is not None else "calibration_missing")
    cam_cfg = config["camera"]
    camera = CameraThread(camera_index, cam_cfg["requested_width"], cam_cfg["requested_height"],
                          cam_cfg["reconnect_interval_s"])
    camera.start()

    display_w = config["ui"]["display_width_px"]
    perf_interval_ns = int(config["log"]["perf_summary_interval_s"] * 1e9)
    lay = layout(None, display_w)
    overlay, overlay_for = None, None
    loop_ms: list[float] = []
    frames_seen, last_frame_t, perf_t0 = 0, None, time.monotonic_ns()

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and x < lay.view_w and y < lay.view_h:
            ctrl.handle_click(x / lay.scale, y / lay.scale)

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, on_mouse)
    print(f"[scoring] sesión {session_id} — logs en {session_dir}", flush=True)

    try:
        while not ctrl.quit:
            t0 = time.monotonic_ns()
            try:
                for event, fields in camera.drain_events():
                    diag.emit(event, **fields)
                    if event == "camera_opened" and ctrl.calib_pts is not None:
                        _check_calibration_size(ctrl, fields, diag)
                item = camera.latest()
                frame = None
                if item is not None:
                    frame, t_frame = item
                    if t_frame != last_frame_t:
                        frames_seen += 1
                        last_frame_t = t_frame
                    h, w = frame.shape[:2]
                    ctrl.frame_size = (w, h)
                else:
                    ctrl.frame_size = None
                lay = layout(ctrl.frame_size, display_w)
                if ctrl.H is not None and overlay_for is not ctrl.H:
                    overlay, overlay_for = board_overlay(ctrl.H), ctrl.H
                info = {
                    "camera": f"{camera.actual_size[0]}x{camera.actual_size[1]} ({camera.status})"
                    if camera.actual_size else camera.status,
                    "board": f"{ctrl.board_minor_px:.0f} px, angulo {ctrl.view_angle_deg:.0f} grados"
                    if ctrl.calib_pts else "sin calibrar (K)",
                }
                cv2.imshow(WINDOW, render(frame, ctrl, lay, overlay, camera.status, info))
                ctrl.handle_key(cv2.waitKey(1))
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    ctrl.quit = True
            except Exception as e:  # una falla en un cuadro no detiene la partida
                diag.emit("frame_error", error=repr(e), traceback=traceback.format_exc())
                print(f"[scoring] error en un cuadro: {e!r}", file=sys.stderr, flush=True)
            # Primero se mostró el resultado; ahora se escriben los logs.
            darts.flush()
            loop_ms.append((time.monotonic_ns() - t0) / 1e6)
            now = time.monotonic_ns()
            if now - perf_t0 >= perf_interval_ns:
                secs = (now - perf_t0) / 1e9
                diag.emit("perf_summary", interval_s=round(secs, 1), camera_fps=round(frames_seen / secs, 1),
                          loop_fps=round(len(loop_ms) / secs, 1), loop_ms_p50=round(statistics.median(loop_ms), 1),
                          loop_ms_max=round(max(loop_ms), 1), camera_status=camera.status)
                loop_ms.clear()
                frames_seen, perf_t0 = 0, now
            diag.flush()
    finally:
        diag.emit("shutdown")
        camera.stop()
        darts.close()
        diag.close()
        cv2.destroyAllWindows()
    return 0


def _check_calibration_size(ctrl: Controller, fields: dict, diag: EventLog) -> None:
    saved = tomllib.loads(SETTINGS_PATH.read_text()).get("calibration", {}) if SETTINGS_PATH.exists() else {}
    size = (saved.get("frame_width_px"), saved.get("frame_height_px"))
    actual = (fields.get("actual_width_px"), fields.get("actual_height_px"))
    if size != actual:
        diag.emit("calibration_size_mismatch", calibration_size_px=list(size), camera_size_px=list(actual))
        ctrl._say("La calibracion es de otra resolucion de camara. Pulsa K para recalibrar.", error=True)
