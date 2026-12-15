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
from dartscore.detection_config import load_detection_config
from dartscore.eventlog import EventLog, new_session_id, write_current_session
from dartscore.fixtures import CaptureWriter
from dartscore.proposal import propose
from dartscore.ui import board_overlay, layout, render
from dartscore.vision import board_geometry, crop_bgr, crop_gray
from dartscore.watcher import BoardWatcher, DartLanded, Rejected, Takeout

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
    ap.add_argument("--capture", action="store_true",
                    help="guarda recortes de la diana en logs/<sesión>/captures/ para casos fijos (sin imágenes por defecto)")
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
    det_cfg, det_overrides = load_detection_config(config, settings)

    session_id = new_session_id(datetime.now())
    session_dir = LOGS_DIR / session_id
    diag = EventLog(session_dir / "diagnostics.jsonl", session_id)
    darts = EventLog(session_dir / "darts.jsonl", session_id)
    write_current_session(LOGS_DIR, session_id, darts.path)
    players = [f"jugador_{i + 1}" for i in range(args.players)]

    diag.emit("startup", dartscore_version=__version__, python_version=platform.python_version(),
              opencv_version=cv2.__version__, numpy_version=np.__version__, platform=platform.platform(),
              config=config, config_sha256=hashlib.sha256(config_bytes).hexdigest(),
              settings_local_present=SETTINGS_PATH.exists(), camera_index=camera_index, players=players,
              detection_config=det_cfg.as_dict(), detection_overrides=det_overrides)

    ctrl = Controller(players, session_id, darts, diag, SETTINGS_PATH,
                      max_viewing_angle_deg=config["calibration"]["max_viewing_angle_deg"], detection=det_cfg)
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
    detect_ms: list[float] = []
    capture = CaptureWriter(session_dir / "captures", session_id) if args.capture else None
    det = _Detection(det_cfg, ctrl, diag, capture=capture)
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
                    if event == "camera_recovered":
                        det.camera_recovered = True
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
                if frame is not None and camera.status == "ok":
                    ms = det.safe_step(frame, t_frame)
                    if ms is not None:
                        detect_ms.append(ms)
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
                          loop_ms_max=round(max(loop_ms), 1), camera_status=camera.status,
                          **_percentiles("detect_ms", detect_ms))
                loop_ms.clear()
                detect_ms.clear()
                frames_seen, perf_t0 = 0, now
            diag.flush()
    finally:
        det.finalize_capture()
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


def _percentiles(name: str, values: list[float]) -> dict:
    if not values:
        return {f"{name}_p50": None, f"{name}_p95": None}
    return {f"{name}_p50": round(float(np.percentile(values, 50)), 1),
            f"{name}_p95": round(float(np.percentile(values, 95)), 1)}


DETECTION_ERROR_LOG_INTERVAL_NS = 5_000_000_000  # un detection_error cada 5 s como mucho


class _Detection:
    """Une cámara → vigilante → propuesta → Controller. Vive en el hilo principal (principio 6)."""

    def __init__(self, cfg, ctrl: Controller, diag: EventLog, capture: CaptureWriter | None = None) -> None:
        self.cfg, self.ctrl, self.diag = cfg, ctrl, diag
        self.capture = capture
        self._ref_bgr = None  # copia en color de la referencia del vigilante (solo para --capture)
        self._empty_bgr = None
        self.watcher: BoardWatcher | None = None
        self.geom = None
        self._geom_for = None
        self._last_t: int | None = None
        self._frame_size: tuple[int, int] | None = None
        self._error_logged_ns: int | None = None
        self.camera_recovered = False

    def safe_step(self, frame: np.ndarray, t_frame: int) -> float | None:
        """step() sin dejar que una falla de la detección congele la ventana y el teclado."""
        try:
            return self.step(frame, t_frame)
        except Exception as e:
            now = time.monotonic_ns()
            if self._error_logged_ns is None or now - self._error_logged_ns >= DETECTION_ERROR_LOG_INTERVAL_NS:
                self._error_logged_ns = now
                self.diag.emit("detection_error", error=repr(e), traceback=traceback.format_exc())
                print(f"[scoring] error en la deteccion: {e!r}", file=sys.stderr, flush=True)
            self._geom_for = None  # al siguiente cuadro se reconstruye todo
            return None

    def step(self, frame: np.ndarray, t_frame: int) -> float | None:
        """Procesa un cuadro nuevo. Devuelve los ms de detección, o None si no se procesó."""
        ctrl = self.ctrl
        if (not self.cfg.enabled or ctrl.H is None or ctrl.calibrating is not None or ctrl.collecting
                or t_frame == self._last_t):
            return None
        self._last_t = t_frame
        t0 = time.monotonic_ns()
        h, w = frame.shape[:2]
        reason = None
        if self._geom_for is not ctrl.H or self._frame_size != (w, h):
            self._frame_size = (w, h)
            self.geom, self._geom_for = board_geometry(ctrl.H, (w, h), self.cfg), ctrl.H
            self.watcher = BoardWatcher(self.geom, self.cfg)
            self.diag.emit("detector_ready", roi=list(self.geom.roi), px_per_mm=round(self.geom.px_per_mm, 3),
                           mask_radius_mm=self.cfg.mask_radius_mm)
            reason = "calibration"
        elif self.camera_recovered:
            reason = "camera_recovered"
        elif ctrl.watch_reset_needed:
            reason = "requested"  # partida nueva, R o arranque
        gray = crop_gray(frame, self.geom)
        color = crop_bgr(frame, self.geom).copy() if self.capture else None
        if reason is not None:
            self.finalize_capture()
            empty = {"calibration": True, "camera_recovered": ctrl.darts_since_takeout == 0,
                     "requested": ctrl.watch_reset_empty}[reason]
            self.watcher.reset(gray, empty=empty)
            self._ref_bgr = self._empty_bgr = color
            ctrl.watch_reset_needed = False
            self.camera_recovered = False
            self.diag.emit("watcher_reset", reason=reason, empty=empty)
            return (time.monotonic_ns() - t0) / 1e6
        ref_before = self.watcher.reference
        for ev in self.watcher.update(gray, t_frame, ctrl.darts_since_takeout):
            ms = round((time.monotonic_ns() - t0) / 1e6, 1)
            self._capture(ev, color)
            if isinstance(ev, DartLanded):
                r = ev.result
                p = propose(r.tip_px, ctrl.H, self.cfg.tip_uncertainty_px, r.quality)
                n = len(ctrl.records)
                ctrl.auto_dart(p, ev.t_ns)
                self.diag.emit("dart_detected", throw_id=ctrl.records[-1]["throw_id"] if len(ctrl.records) > n else None,
                               tip_px=[round(c, 1) for c in r.tip_px], area_mm2=round(r.area_mm2, 1),
                               elongation=round(r.elongation, 2), quality=round(r.quality, 2),
                               sector=p.hit.label, confidence=p.confidence,
                               alternative=p.alternative.label if p.alternative else None,
                               method=p.method, detect_ms=ms)
            elif isinstance(ev, Takeout):
                filled = ctrl.takeout(ev.t_ns, "auto")
                self.diag.emit("takeout_detected", residual_frac=round(ev.residual_frac, 5), filled=filled)
            elif isinstance(ev, Rejected):
                self.diag.emit("detection_rejected", kind=ev.result.kind, changed_frac=round(ev.result.changed_frac, 4),
                               area_mm2=round(ev.result.area_mm2, 1), rebaselined=ev.rebaselined)
                if ev.result.kind == "occluded" and ev.rebaselined:
                    ctrl._say("La imagen de la diana cambio mucho. Si la camara se movio (o Center Stage "
                              "esta activo), pulsa K para recalibrar.", error=True)
        if self.capture and self.watcher.reference is not ref_before:
            self._ref_bgr = color
        return (time.monotonic_ns() - t0) / 1e6

    def _capture(self, ev, color) -> None:
        """Con --capture guarda el recorte de la referencia y el actual (antes de anotar el dardo)."""
        ctrl = self.ctrl
        if not self.capture or ctrl.calib_pts is None or self._ref_bgr is None:
            return
        origin = self.geom.roi[:2]
        if isinstance(ev, DartLanded):
            p = propose(ev.result.tip_px, ctrl.H, self.cfg.tip_uncertainty_px, ev.result.quality)
            self.capture.add("dart", self._ref_bgr, color, ctrl.calib_pts, origin, record_index=len(ctrl.records),
                             detected_sector=p.hit.label, tip_px=ev.result.tip_px)
        elif isinstance(ev, Takeout):
            self.capture.add("takeout", self._empty_bgr, color, ctrl.calib_pts, origin)
            self.finalize_capture()
            self._empty_bgr = color
        elif isinstance(ev, Rejected):
            self.capture.add("no_dart", self._ref_bgr, color, ctrl.calib_pts, origin)

    def finalize_capture(self) -> None:
        if self.capture:
            self.capture.finalize(self.ctrl.records, [d.tip_px for d in self.ctrl.inputs])
