"""Estado de la app: un clip a la vez o el modo en vivo, la ronda más reciente, la rutina y los logs.

Los hilos del servidor llaman a `submit`, `start`, `set_hits`, `command` y `state`; el hilo principal, a `run_once`.
Todo el estado está detrás de un solo candado, que nunca se tiene durante un análisis. La cámara y la ronda en vivo
son solo del hilo principal: el servidor le pasa órdenes por la cola y lee la copia que él publica.
"""

import json
import queue
import threading
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from dartapp.analyze import RoundAnalysis, analyze_frames, load_floor, measure_floor, save_floor, throw_record
from dartapp.config import config_hash
from dartapp.live import PLAYER_ID, Live
from dartapp.logs import Session, to_jsonable
from dartapp.training import Training
from dartapp.types import FrameSample, RuleSet
from dartapp.video import ClipProblem

_ACTIVE = ("queued", "analyzing")
_COMMANDS = {
    "place": ("camera",),
    "start": ("mode",),
    "resume": (),
    "measure": (),
    "drop": ("throw_id",),
    "hits": ("round_id", "hits"),
    "board_open": ("cameras",),
    "board_close": (),
    "calibrate": (),
    "cancel_calibration": (),
    "next_round": (),
    "finish": (),
    "reopen": (),
    "fix": ("dart_id", "x", "y"),
    "add_dart": ("x", "y"),
    "remove_dart": ("dart_id",),
    "stop": (),
}
_OPTIONAL = {"start": {"empty"}, "add_dart": {"round_id"}}
_COMMAND_TIMEOUT_S = 4.0
_PUBLISH_EVERY_S = 0.1
PROJECTOR = {"x": 0.0, "y": 0.0, "k": 1.0, "guide": False}  # en pixeles de mueble.jpg
PROJECTOR_LIMITS = {"x": (-2752, 2752), "y": (-1536, 1536), "k": (0.2, 4.0)}
_FAILURE_EVERY_S = 5.0
_LIVE_ON = "La app está en el modo en vivo"


class Busy(Exception):
    """La app está ocupada con otra cosa; el texto dice cuál."""

    def __init__(self, message: str = "Hay un análisis en curso"):
        super().__init__(message)


class Service:
    def __init__(self, cfg: dict, rules: RuleSet, session: Session, floor_path: Path, read: Callable, live: Live | None = None):
        self._cfg, self._rules, self._session = cfg, rules, session
        self._floor_path, self._read = Path(floor_path), read
        self._config_hash = config_hash(cfg)
        self._lock = threading.Lock()
        self._revision = 0
        self._queue: queue.Queue = queue.Queue()
        self._training = Training()
        self.quitting = False  # lo pide la página; lo atiende el hilo principal
        self._projector_path = self._floor_path.with_name("projector.json")
        self._projector = dict(PROJECTOR)
        try:
            self.set_projector(json.loads(self._projector_path.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError):
            pass  # primera vez, o un archivo que no sirve
        self._floor = load_floor(self._floor_path)
        self._live = live
        self._live_on = False  # desde que se pide hasta que se apaga: los clips esperan
        self._live_view: dict | None = None
        self._published_s = 0.0
        self._publish_failed_s = float("-inf")
        if live is not None:
            live.floor, live.on_floor = self._floor, self._set_floor
        self._job: dict | None = None
        self._round: dict | None = None
        self._done: set[str] = set()  # clips ya analizados: un reintento no los cuenta otra vez

    # --- llamadas desde el servidor ---

    def submit(self, clip_id: str, kind: Literal["round", "floor"], path: Path) -> bool:
        """Encola el clip y se queda con el archivo. `False` si ese clip ya se había recibido (lo borra).

        Lanza `Busy` con otro clip en curso y `ValueError` si no se puede recibir una ronda ahora; en esos
        casos el archivo sigue siendo de quien llama.
        """
        path = Path(path)
        size = path.stat().st_size
        with self._lock:
            active = self._job is not None and self._job["status"] in _ACTIVE
            repeated = clip_id in self._done or (active and self._job["clip_id"] == clip_id)
            if not repeated:
                if self._live_on:
                    raise Busy(_LIVE_ON)
                if active:
                    raise Busy
                if kind not in ("round", "floor"):
                    raise ValueError(f"tipo de clip desconocido: {kind!r}")
                training = self._training.snapshot()
                if kind == "round" and (training["mode"] is None or training["finished"]):
                    raise ValueError("primero elige rutina o tiro libre")
                self._job = {"clip_id": clip_id, "kind": kind, "status": "queued", "progress": 0.0, "message": None}
                self._revision += 1
                self._queue.put((clip_id, kind, path))
        if repeated:
            path.unlink(missing_ok=True)
        self._session.emit("diagnostics", "clip_received", clip_id=clip_id, kind=kind, bytes=size, repeated=repeated)
        return not repeated

    def start(self, mode: str) -> None:
        with self._lock:
            if self._live_on:
                raise Busy(_LIVE_ON)
            if self._job is not None and self._job["status"] in _ACTIVE:
                raise Busy
            self._training.start(mode)
            self._round = self._job = None
            self._revision += 1
        self._session.emit("diagnostics", "training_started", mode=mode)

    def set_hits(self, round_id: str, hits: int) -> None:
        with self._lock:
            target = self._training.snapshot()["target"]
            self._training.set_hits(round_id, hits)
            self._revision += 1
        self._session.emit("throws", "round_hits", round_id=round_id, player_id=PLAYER_ID, target=target, hits=hits)

    def command(self, name: str, **data) -> None:
        """Una orden del modo en vivo: la ejecuta el hilo principal y aquí se espera el resultado."""
        if self._live is None or name not in _COMMANDS or set(data) - _OPTIONAL.get(name, set()) != set(_COMMANDS[name]):
            raise ValueError(f"orden desconocida: {name!r} {sorted(data)}")
        reply: queue.Queue = queue.Queue(1)
        with self._lock:
            if self._job is not None and self._job["status"] in _ACTIVE:
                raise Busy
            if name != "place" and not self._live_on:
                raise ValueError("el modo en vivo está apagado")
            self._live_on = True
            self._queue.put((name, data, reply))
        try:
            error = reply.get(timeout=_COMMAND_TIMEOUT_S)
        except queue.Empty:
            raise Busy("La Mac está ocupada. Intenta de nuevo.") from None
        if error is not None:
            raise error

    def preview(self) -> bytes | None:
        """La vista previa de la cámara, solo mientras se acomoda."""
        return self._live.preview if self._live else None

    def replay(self, throw_id: str) -> dict | None:
        """Los cuadros de un tiro reciente, si siguen en memoria."""
        return self._live.replay(throw_id) if self._live else None

    def set_projector(self, data: dict) -> None:
        """Dónde va la imagen para que el hueco quede sobre la diana real, y si se ve la guía."""
        if set(data) != set(PROJECTOR) or type(data["guide"]) is not bool:
            raise ValueError("posición no válida")
        clean = {"guide": data["guide"]}
        for name, (low, high) in PROJECTOR_LIMITS.items():
            v = data[name]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not low <= v <= high:
                raise ValueError(f"{name} no válido: {v!r}")
            clean[name] = round(float(v), 4)
        with self._lock:
            self._projector = clean
            self._revision += 1
        try:
            self._projector_path.parent.mkdir(parents=True, exist_ok=True)
            self._projector_path.write_text(json.dumps({**clean, "guide": False}), encoding="utf-8")
        except OSError as exc:  # sirve hasta cerrar la app
            self.log("projector_save_failed", reason=repr(exc))

    def log(self, event: str, **fields) -> None:
        """Un evento de diagnóstico del servidor."""
        self._session.emit("diagnostics", event, **fields)

    def state(self) -> dict:
        with self._lock:
            return {
                "revision": self._revision,
                "job": dict(self._job) if self._job else None,
                "training": to_jsonable(self._training.snapshot()),
                "round": self._round,  # se reemplaza entera, nunca se modifica
                "floor_ready": self._floor is not None,
                "projector": self._projector,
                "live": self._live_view,  # igual: se reemplaza entero
            }

    # --- hilo principal ---

    def run_once(self, timeout_s: float) -> bool:
        """Atiende el siguiente clip u orden; `False` si no había. En vivo no espera: da un paso de la cámara."""
        live = self._live is not None and self._live.phase is not None
        try:
            item = self._queue.get(timeout=timeout_s) if timeout_s > 0 and not live else self._queue.get_nowait()
        except queue.Empty:
            if live:
                self._live.step()
                if time.monotonic() - self._published_s >= _PUBLISH_EVERY_S:
                    self._publish()
            return False
        if item[0] in _COMMANDS:
            self._run_command(*item)
        else:
            self._run_clip(*item)
        return True

    def close(self) -> None:
        """Suelta las cámaras al cerrar la app."""
        if self._live is not None:
            self._live.close()

    def _run_command(self, name: str, data: dict, reply: queue.Queue) -> None:
        error = None
        try:
            getattr(self._live, name)(**data)
            if name == "start":  # lo de las grabaciones termina aquí, no al acomodar la cámara
                with self._lock:
                    self._training = Training()
                    self._round = self._job = None
        except Exception as exc:
            error = exc
        with self._lock:
            self._live_on = self._live.phase is not None
            if self._live.phase in (None, "playing"):  # la guía sobre la diana estorba a las cámaras
                self._projector = {**self._projector, "guide": False}
        self._publish()
        reply.put(error)

    def _publish(self) -> None:
        self._published_s = time.monotonic()
        try:
            view = self._live.view()
        except Exception:  # las páginas se quedan con lo último; la práctica sigue
            if self._published_s - self._publish_failed_s >= _FAILURE_EVERY_S:
                self._publish_failed_s = self._published_s
                self._session.emit("diagnostics", "publish_failed", traceback=traceback.format_exc())
            return
        with self._lock:
            if view != self._live_view:
                self._live_view = view
                self._revision += 1

    def _set_floor(self, floor: dict) -> None:
        save_floor(self._floor_path, floor)
        with self._lock:
            self._floor = floor
        if self._live is not None:
            self._live.floor = floor

    def _run_clip(self, clip_id: str, kind: str, path: Path) -> None:
        started = time.monotonic_ns()
        try:
            self._update_job(status="analyzing")
            frames = self._read(path, lambda p: self._update_job(progress=p))
            if kind == "floor":
                self._finish_floor(clip_id, frames, started)
            else:
                self._finish_round(clip_id, frames, started)
        except ClipProblem as exc:
            self._fail(clip_id, kind, str(exc), str(exc))
        except Exception:
            self._fail(clip_id, kind, "No pude analizar el clip. Intenta de nuevo.", traceback.format_exc())
        finally:
            path.unlink(missing_ok=True)

    def _update_job(self, **fields) -> None:
        with self._lock:
            self._job = {**self._job, **fields}
            self._revision += 1

    def _fail(self, clip_id: str, kind: str, message: str, detail: str) -> None:
        self._update_job(status="failed", message=message)
        self._session.emit("diagnostics", "clip_failed", clip_id=clip_id, kind=kind, message=message, traceback=detail)

    def _log_analyzed(self, clip_id: str, kind: str, frames: list[FrameSample], started: int, **fields) -> None:
        self._session.emit(
            "diagnostics",
            "clip_analyzed",
            clip_id=clip_id,
            kind=kind,
            frames=len(frames),
            width=frames[0].width,
            height=frames[0].height,
            clip_ms=frames[-1].t_capture_ms - frames[0].t_capture_ms,
            analysis_ms=(time.monotonic_ns() - started) // 1_000_000,
            **fields,
        )

    def _finish_floor(self, clip_id: str, frames: list[FrameSample], started: int) -> None:
        floor = measure_floor(frames, self._cfg)
        self._set_floor(floor)
        with self._lock:
            self._done.add(clip_id)
            self._job = {**self._job, "status": "done", "progress": 1.0}
            self._revision += 1
        self._log_analyzed(clip_id, "floor", frames, started, noise_floor=floor)

    def _finish_round(self, clip_id: str, frames: list[FrameSample], started: int) -> None:
        floor = self._floor
        analysis = analyze_frames(frames, self._cfg, self._rules, floor)
        throws = [
            {
                "ok": t.ok,
                "reason": t.reason,
                "metrics": t.metrics,
                "start_ms": t.start_ms,
                "end_ms": t.end_ms,
                "figure": t.figure,
            }
            for t in analysis.throws
        ]
        shown = to_jsonable({"throws": throws, "advice": analysis.advice, "trace": analysis.trace})
        with self._lock:
            self._training.add_round(clip_id, [t.metrics for t in analysis.throws])
            training = self._training.snapshot()
            target = training["target"]
            self._round = {"round_id": clip_id, "number": training["round_number"], "target": target, **shown}
            self._done.add(clip_id)
            self._job = {**self._job, "status": "done", "progress": 1.0}
            self._revision += 1
        self._log_analyzed(clip_id, "round", frames, started, throws_found=len(throws))
        self._log_throws(clip_id, target, analysis, floor)

    def _log_throws(self, clip_id: str, target: str | None, analysis: RoundAnalysis, floor: dict | None) -> None:
        for n, t in enumerate(analysis.throws, start=1):
            self._session.emit(
                "throws",
                "throw",
                throw_id=f"{clip_id}-{n}",
                round_id=clip_id,
                source="clip",
                player_id=PLAYER_ID,
                target=target,
                config_hash=self._config_hash,
                rules_hash=self._rules.hash,
                noise_floor=floor,
                **throw_record(t),
                advice=analysis.advice,
            )
