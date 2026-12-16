"""Bucle principal: cámara → teclado/clics → pantalla → logs.

Arranque (desde scoring/):  PYTHONPATH=src .venv/bin/python -m dartscore --players 2
"""

from __future__ import annotations

import argparse
import dataclasses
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
from dartscore.detection_config import load_detection_config, load_fusion_config
from dartscore.eventlog import EventLog, new_session_id, write_current_session
from dartscore.fixtures import CaptureWriter
from dartscore.pairing import PairDecision, PairWaiter, SecondView
from dartscore.fusion import fuse, view_tip
from dartscore.proposal import propose, propose_board
from dartscore.ui import board_overlay, layout2, render_views, screen_views, window_to_frame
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
    ap.add_argument("--camera2", type=int, default=None,
                    help="índice de la segunda cámara de la diana (por defecto, settings.local.toml [camera_2] o ninguna)")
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
    camera2_index = args.camera2 if args.camera2 is not None else settings.get("camera_2", {}).get("index")
    det_cfg, det_overrides = load_detection_config(config, settings)
    fus_cfg, fus_overrides = load_fusion_config(config, settings)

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
              detection_config=det_cfg.as_dict(), detection_overrides=det_overrides,
              camera2_index=camera2_index, fusion_config=fus_cfg.as_dict(), fusion_overrides=fus_overrides)

    ctrl = Controller(players, session_id, darts, diag, SETTINGS_PATH,
                      max_viewing_angle_deg=config["calibration"]["max_viewing_angle_deg"], detection=det_cfg,
                      min_camera_separation_deg=fus_cfg.min_camera_separation_deg)
    diag.emit("calibration_loaded" if ctrl.H is not None else "calibration_missing")
    cam_cfg = config["camera"]
    camera = CameraThread(camera_index, cam_cfg["requested_width"], cam_cfg["requested_height"],
                          cam_cfg["reconnect_interval_s"])
    camera.start()
    camera2 = None
    if camera2_index is not None:
        camera2 = CameraThread(int(camera2_index), cam_cfg["requested_width"], cam_cfg["requested_height"],
                               cam_cfg["reconnect_interval_s"])
        camera2.start()

    display_w = config["ui"]["display_width_px"]
    perf_interval_ns = int(config["log"]["perf_summary_interval_s"] * 1e9)
    n_cams = 2 if camera2 is not None else 1
    views = layout2([None] * n_cams, [None] * n_cams, display_w)
    overlays: list = [None, None]
    overlay_for: list = [None, None]
    loop_ms: list[float] = []
    detect_ms: list[float] = []
    capture = CaptureWriter(session_dir / "captures", session_id) if args.capture else None
    capture_pair = (CaptureWriter(session_dir / "captures_pair", session_id)
                    if args.capture and camera2 is not None else None)
    det = _Detection(det_cfg, ctrl, diag, capture=capture, fusion=fus_cfg, camera2=camera2 is not None,
                     capture_pair=capture_pair)
    frames_seen, last_frame_t, perf_t0 = 0, None, time.monotonic_ns()
    frames2_seen, last_frame2_t = 0, None

    cursor: list = [None]  # (cámara, u, v) bajo el ratón: la lupa de la calibración

    def on_mouse(event, x, y, flags, param):
        hit = window_to_frame(views, x, y)
        if event == cv2.EVENT_MOUSEMOVE:
            cursor[0] = hit
        elif event == cv2.EVENT_LBUTTONDOWN and hit is not None:
            cam, u, v = hit
            ctrl.handle_click(u, v, camera=cam)

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, on_mouse)
    print(f"[scoring] sesión {session_id} — logs en {session_dir}", flush=True)

    try:
        while not ctrl.quit:
            t0 = time.monotonic_ns()
            try:
                for event, fields in camera.drain_events():
                    diag.emit(event, **fields)
                    on_camera_event(ctrl, det, diag, 1, event, fields)
                frame2 = None
                if camera2 is not None:
                    for event, fields in camera2.drain_events():
                        diag.emit(event, camera=2, **fields)
                        on_camera_event(ctrl, det, diag, 2, event, fields)
                    item2 = camera2.latest()
                    if item2 is not None:
                        frame2, t_frame2 = item2
                        if t_frame2 != last_frame2_t:
                            frames2_seen += 1
                            last_frame2_t = t_frame2
                            if camera2.status == "ok":
                                det.safe_step2(frame2, t_frame2)
                        ctrl.frame_size2 = (frame2.shape[1], frame2.shape[0])
                    else:
                        ctrl.frame_size2 = None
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
                sizes = [ctrl.frame_size] + ([ctrl.frame_size2] if camera2 is not None else [])
                views = screen_views(ctrl, sizes, display_w)
                for i, H in enumerate([ctrl.H, ctrl.H2][:n_cams]):
                    if H is not None and overlay_for[i] is not H:
                        overlays[i], overlay_for[i] = board_overlay(H), H
                    elif H is None:
                        overlays[i], overlay_for[i] = None, None
                info = {
                    "camera": _camera_text(camera),
                    "board": f"{ctrl.board_minor_px:.0f} px, angulo {ctrl.view_angle_deg:.0f} grados"
                    if ctrl.calib_pts else "sin calibrar (K)",
                }
                frames = [frame]
                statuses = [camera.status]
                if camera2 is not None:
                    info["camera2"] = _camera_text(camera2)
                    info["board2"] = (f"{ctrl.board_minor_px2:.0f} px, angulo {ctrl.view_angle_deg2:.0f} grados"
                                      if ctrl.H2 is not None else "sin calibrar (K)")
                    if ctrl.camera_separation_deg is not None and ctrl.H is not None and ctrl.H2 is not None:
                        info["separation"] = f"{ctrl.camera_separation_deg:.0f} grados"
                    frames.append(frame2)
                    statuses.append(camera2.status)
                cv2.imshow(WINDOW, render_views(frames, ctrl, views, overlays[:n_cams], statuses, info,
                                                cursor=cursor[0] if ctrl.calibrating is not None else None))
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
                          camera2_fps=round(frames2_seen / secs, 1) if camera2 is not None else None,
                          camera2_status=camera2.status if camera2 is not None else None,
                          **_percentiles("detect_ms", detect_ms))
                loop_ms.clear()
                detect_ms.clear()
                frames_seen, frames2_seen, perf_t0 = 0, 0, now
            diag.flush()
    finally:
        det.finalize_capture()
        diag.emit("shutdown")
        camera.stop()
        if camera2 is not None:
            camera2.stop()
        darts.close()
        diag.close()
        cv2.destroyAllWindows()
    return 0


def _camera_text(cam: CameraThread) -> str:
    return f"{cam.actual_size[0]}x{cam.actual_size[1]} ({cam.status})" if cam.actual_size else cam.status


def _check_calibration_size(ctrl: Controller, fields: dict, diag: EventLog, camera: int = 1) -> None:
    """¿La calibración guardada de esa cámara es de la resolución que llegó? Si no, se avisa.

    En la cámara 2 la calibración se desactiva hasta recalibrar: con otra resolución sus mm saldrían mal.
    """
    path = ctrl.settings_path
    section = "calibration_2" if camera == 2 else "calibration"
    saved = tomllib.loads(path.read_text()).get(section, {}) if path.exists() else {}
    size = (saved.get("frame_width_px"), saved.get("frame_height_px"))
    actual = (fields.get("actual_width_px"), fields.get("actual_height_px"))
    if size != actual:
        diag.emit("calibration_size_mismatch", camera=camera, calibration_size_px=list(size),
                  camera_size_px=list(actual))
        if camera == 2:
            ctrl.H2 = None
            ctrl._say("La calibracion de la camara 2 es de otra resolucion. Pulsa K y da los clics en su vista.",
                      error=True)
        else:
            ctrl._say("La calibracion es de otra resolucion de camara. Pulsa K para recalibrar.", error=True)


def on_camera_event(ctrl: Controller, det: "_Detection", diag: EventLog, camera: int, event: str,
                    fields: dict) -> None:
    """Qué hace la app con cada evento de una cámara. Al abrir o al volver se revisa la resolución:
    una cámara que vuelve con otra resolución (p. ej. Iriun a 720p) no puede seguir con su calibración."""
    calibrated = ctrl.calib_pts if camera == 1 else ctrl.calib_pts2
    if event in ("camera_opened", "camera_recovered") and calibrated is not None:
        _check_calibration_size(ctrl, fields, diag, camera=camera)
    if camera == 1:
        if event == "camera_recovered":
            det.camera_recovered = True
    elif event == "camera_lost":
        det.camera2_lost()
    elif event in ("camera_recovered", "camera_opened"):
        det.camera2_back()


def _percentiles(name: str, values: list[float]) -> dict:
    if not values:
        return {f"{name}_p50": None, f"{name}_p95": None}
    return {f"{name}_p50": round(float(np.percentile(values, 50)), 1),
            f"{name}_p95": round(float(np.percentile(values, 95)), 1)}


DETECTION_ERROR_LOG_INTERVAL_NS = 5_000_000_000  # un detection_error cada 5 s como mucho


class _Detection:
    """Une cámara → vigilante → propuesta → Controller. Vive en el hilo principal (principio 6).

    Con cámara 2 (día 3): la cámara 1 manda el ritmo; cada dardo espera a que la cámara 2 se
    aquiete (PairWaiter) y se registra lo que vio en `dart_pair`. La propuesta sigue siendo la de
    la cámara 1 hasta que la Tarea 9 use la fusión.
    """

    def __init__(self, cfg, ctrl: Controller, diag: EventLog, capture: CaptureWriter | None = None,
                 fusion=None, camera2: bool = False, capture_pair: CaptureWriter | None = None) -> None:
        self.cfg, self.ctrl, self.diag = cfg, ctrl, diag
        self.capture = capture
        self.fusion = fusion
        self.camera2 = camera2 and fusion is not None  # hay segunda cámara configurada
        self.capture_pair = capture_pair
        self.second: SecondView | None = None
        self._second_for = None  # (H2, tamaño) con que se construyó self.second
        self._camera2_lost = False
        self._waiter = PairWaiter(fusion, int(cfg.quiet_s * 1e9)) if self.camera2 else None
        self._pending: dict | None = None  # el DartLanded que espera a la cámara 2
        self._latest2_bgr = None
        self._ref2_bgr = None
        self._ref2_seen = None
        ctrl.on_before_reset = self.settle_pending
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
        color = crop_bgr(frame, self.geom).copy() if (self.capture or self.capture_pair) else None
        if reason is not None:
            self._resolve(self._waiter.force(self.second, t_frame) if self._waiter else None)
            if self.second is not None:
                self.second.request_reference()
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
        events = self.watcher.update(gray, t_frame, ctrl.darts_since_takeout)
        for ev in events:
            ms = round((time.monotonic_ns() - t0) / 1e6, 1)
            if isinstance(ev, DartLanded) and self.camera2:
                # Espera a la cámara 2. Si había otro dardo esperando, se resuelve ya.
                self._resolve(self._waiter.force(self.second, t_frame))
                self._pending = {"ev": ev, "ms": ms, "ref_bgr": self._ref_bgr, "color": color}
                self._waiter.start(ev.result, t_frame)
                continue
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
        if self.watcher.reference is not ref_before:
            if self.capture or self.capture_pair:
                self._ref_bgr = color
            if self.second is not None and not any(isinstance(e, DartLanded) for e in events):
                self.second.request_reference()  # la cámara 1 renovó su referencia: la 2 también
        if self._waiter is not None:
            self._resolve(self._waiter.poll(self._second_or_none(), t_frame))
        return (time.monotonic_ns() - t0) / 1e6

    # --- Cámara 2 (día 3) ---------------------------------------------------------------------
    def settle_pending(self, reason: str) -> None:
        """Antes de N, R o K. Con N el dardo pendiente se descarta (no pasa a la partida nueva); con R o K
        se anota ya, en su turno, con lo que la cámara 2 tenga en ese momento."""
        if self._pending is None or self._waiter is None:
            return
        t = self._last_t or 0
        if reason == "new_game":
            pending, self._pending = self._pending, None
            self._waiter.force(None, t)  # deja el waiter libre
            self.diag.emit("dart_discarded", reason=reason, tip_px=[round(c, 1) for c in pending["ev"].result.tip_px])
            return
        self._resolve(self._waiter.force(self._second_or_none(), t))

    def safe_step2(self, frame2: np.ndarray, t_frame2: int) -> None:
        """step2() sin dejar que una falla de la cámara 2 detenga la partida (S4)."""
        try:
            self.step2(frame2, t_frame2)
        except Exception as e:
            now = time.monotonic_ns()
            if self._error_logged_ns is None or now - self._error_logged_ns >= DETECTION_ERROR_LOG_INTERVAL_NS:
                self._error_logged_ns = now
                self.diag.emit("detection_error", camera=2, error=repr(e), traceback=traceback.format_exc())
            self.second, self._second_for = None, None

    def _second_or_none(self) -> SecondView | None:
        return None if self._camera2_lost else self.second

    def camera2_lost(self) -> None:
        self._camera2_lost = True
        self.ctrl._say("Camara 2 perdida: sigo con la camara 1.", error=True)

    def camera2_back(self) -> None:
        if self._camera2_lost:
            self._camera2_lost = False
            if self.second is not None:
                self.second.request_reference()

    def step2(self, frame2: np.ndarray, t_frame2: int) -> None:
        """Cuadro nuevo de la cámara 2: actualiza su movimiento y resuelve el dardo que la espera."""
        ctrl = self.ctrl
        if not self.camera2 or ctrl.H2 is None or ctrl.H is None or not self.cfg.enabled:
            self.second = None
            return
        size = (frame2.shape[1], frame2.shape[0])
        if self._second_for != (id(ctrl.H2), size):
            geom2 = board_geometry(ctrl.H2, size, self.cfg)
            self.second, self._second_for = SecondView(geom2, self.cfg), (id(ctrl.H2), size)
            self._ref2_seen = None
        if ctrl.calibrating is not None or ctrl.collecting:
            return
        gray2 = crop_gray(frame2, self.second.geom)
        self._latest2_bgr = crop_bgr(frame2, self.second.geom).copy() if self.capture_pair else None
        self.second.feed(gray2, t_frame2)
        self._track_ref2()
        if self._waiter is not None and not self._camera2_lost:
            self._resolve(self._waiter.poll(self.second, t_frame2))

    def _track_ref2(self) -> None:
        if self.second is not None and self.second.reference is not self._ref2_seen:
            self._ref2_seen = self.second.reference
            self._ref2_bgr = self._latest2_bgr

    def _resolve(self, d: PairDecision | None) -> None:
        """El dardo de la cámara 1 ya tiene lo que vio la cámara 2: se decide con las dos (Tarea 9) y se registra."""
        if d is None or self._pending is None:
            return
        pending, self._pending = self._pending, None
        ev, ctrl = pending["ev"], self.ctrl
        ref2_before = self._ref2_bgr
        self._track_ref2()
        r = ev.result
        c2 = d.cam2
        dart2 = c2 is not None and c2.kind == "dart"
        p, f = self._decide(r, c2 if dart2 and ctrl.H2 is not None else None)
        n = len(ctrl.records)
        ctrl.auto_dart(p, ev.t_ns)
        if self._camera2_lost:  # que el aviso no se pierda bajo el mensaje del dardo
            ctrl._say(f"{ctrl.message} | Camara 2 perdida", error=ctrl.message_is_error)
        throw_id = ctrl.records[-1]["throw_id"] if len(ctrl.records) > n else None
        self.diag.emit("dart_detected", throw_id=throw_id, tip_px=[round(c, 1) for c in r.tip_px],
                       area_mm2=round(r.area_mm2, 1), elongation=round(r.elongation, 2), quality=round(r.quality, 2),
                       sector=p.hit.label, confidence=p.confidence,
                       alternative=p.alternative.label if p.alternative else None, method=p.method,
                       detect_ms=pending["ms"], fusion_method=self.fusion.method,
                       fusion_source=f.source if f else "cam1",
                       spread_mm=round(f.spread_mm, 1) if f and f.spread_mm is not None else None,
                       cross_deg=round(f.cross_deg, 1) if f and f.cross_deg is not None else None,
                       camera2_kind=d.camera2_kind)
        self.diag.emit("dart_pair", throw_id=throw_id, waited_ms=d.waited_ms, camera2_kind=d.camera2_kind,
                       cam2_tip_px=[round(c, 1) for c in c2.tip_px] if dart2 else None,
                       cam2_area_mm2=round(c2.area_mm2, 1) if dart2 else None,
                       cam2_quality=round(c2.quality, 2) if dart2 else None)
        if self.capture_pair and ctrl.calib_pts is not None and pending["ref_bgr"] is not None:
            cam1 = (pending["ref_bgr"], pending["color"], ctrl.calib_pts, self.geom.roi[:2], r.tip_px)
            cam2 = None
            if (self.second is not None and ctrl.calib_pts2 is not None and ref2_before is not None
                    and self._latest2_bgr is not None):
                cam2 = (ref2_before, self._latest2_bgr, ctrl.calib_pts2, self.second.geom.roi[:2],
                        c2.tip_px if dart2 else None)
            self.capture_pair.add_pair(cam1, cam2, record_index=len(ctrl.records) - 1 if throw_id else None,
                                       detected_sector=p.hit.label,
                                       extra={"waited_ms": d.waited_ms, "camera2_kind": d.camera2_kind})

    def _decide(self, r, c2):
        """Propuesta del dardo con las dos cámaras (fusion.fuse); sin la cámara 2 y con método cam1, la de hoy."""
        ctrl, fus = self.ctrl, self.fusion
        v1 = view_tip(r, ctrl.H)
        v2 = view_tip(c2, ctrl.H2) if c2 is not None else None
        if v2 is None and fus.method == "cam1":
            return propose(r.tip_px, ctrl.H, self.cfg.tip_uncertainty_px, r.quality), None
        f = fuse(v1, v2, fus)
        if f is None:
            return propose(r.tip_px, ctrl.H, self.cfg.tip_uncertainty_px, r.quality), None
        used = {"cam1": [v1], "cam2": [v2]}.get(f.source, [v1, v2])
        quality = max(v.quality for v in used if v is not None)
        p = propose_board(f.board_xy_mm, ctrl.H, fus.uncertainty_mm, quality, method=f"pair_{f.source}")
        if v1 is not None and v2 is not None and f.spread_mm is not None and f.spread_mm > fus.agree_mm:
            # Las cámaras no coinciden: el dardo sale naranja para revisarlo.
            p = dataclasses.replace(p, confidence=min(p.confidence, round(self.cfg.confidence_low - 0.01, 2)))
        return p, f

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
        tips = [d.tip_px for d in self.ctrl.inputs]
        if self.capture:
            self.capture.finalize(self.ctrl.records, tips)
        if self.capture_pair:
            self.capture_pair.finalize(self.ctrl.records, tips)
