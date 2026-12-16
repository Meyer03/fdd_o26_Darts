# Copiado de coach/src/coach/logs.py (2026-12-15). Los cambios de fórmula se hacen primero allá.
"""Logs JSONL por sesión con hilo escritor y salud consultable (spec §12)."""

import dataclasses
import json
import math
import queue
import sys
import threading
import time
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Literal

import numpy as np

from dartapp.config import config_hash, load_config, snapshot_config

SCHEMA_VERSION = 1
STREAM_FILES = {
    "diagnostics": "diagnostics.jsonl",
    "throws": "throws.jsonl",
    "recording": "recording.jsonl",
}
COMMON_FIELDS = frozenset({"schema_version", "session_id", "ts", "t_mono_ms", "event"})
_STOP = object()


def to_jsonable(obj):
    """Convierte numpy, dataclasses, tuplas, conjuntos y Path; NaN/inf pasan a None."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.generic):
        return to_jsonable(obj.item())
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj  # no serializable: json.dumps falla en el escritor y se reporta


def _session_base() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _versions() -> dict:
    def dist(name: str):
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return None

    return {
        "python": ".".join(map(str, sys.version_info[:3])),
        "mediapipe": dist("mediapipe"),
        "numpy": dist("numpy"),
        "opencv": dist("opencv-contrib-python"),
    }


class Session:
    """Una sesión de logs: carpeta, snapshots y un hilo escritor único."""

    def __init__(self, log_root: Path, config_path: Path, rules_path: Path):
        cfg = load_config(config_path)  # falla antes de crear nada o arrancar el hilo
        rules = load_config(rules_path)
        log_root = Path(log_root)
        log_root.mkdir(parents=True, exist_ok=True)
        base = _session_base()
        self.session_id, n = base, 1
        while True:
            try:
                (log_root / self.session_id).mkdir()
                break
            except FileExistsError:
                n += 1
                self.session_id = f"{base}-{n}"
        self.dir = log_root / self.session_id

        self._lock = threading.Lock()
        self._errors = 0
        self._last_error: str | None = None
        self._closed = False
        self._files: dict = {}
        self._q: queue.Queue = queue.Queue()

        snapshot_config(config_path, self.dir, "config.snapshot.toml")
        snapshot_config(rules_path, self.dir, "rules.snapshot.toml")
        self._thread = threading.Thread(target=self._run, name="app-log-writer", daemon=True)
        self._thread.start()
        self.emit(
            "diagnostics",
            "session_start",
            config=cfg,
            config_hash=config_hash(cfg),
            rules=rules,
            rules_version=rules.get("rules_version"),
            rules_hash=config_hash(rules),
            versions=_versions(),
        )

    # --- API pública ---

    def emit(
        self, stream: Literal["diagnostics", "throws", "recording"], event: str, /, **fields
    ) -> None:
        """Encola una línea; nunca bloquea por E/S ni lanza por E/S.

        Los valores se copian (snapshot) en el hilo llamador: mutarlos después no afecta al log.
        """
        if stream not in STREAM_FILES:
            raise ValueError(f"stream desconocido: {stream!r}")
        clash = COMMON_FIELDS & fields.keys()
        if clash:
            raise ValueError(f"campos reservados: {sorted(clash)}")
        record = {
            "schema_version": SCHEMA_VERSION,
            "session_id": self.session_id,
            "ts": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "t_mono_ms": time.monotonic_ns() // 1_000_000,
            "event": event,
            **to_jsonable(fields),
        }
        with self._lock:
            closed = self._closed
            if not closed:
                self._q.put((stream, record))
        if closed:
            self._report(RuntimeError(f"emit tras close(): {stream}/{event} descartado"))

    def health(self) -> dict:
        with self._lock:
            return {
                "ok": self._errors == 0,
                "errors": self._errors,
                "last_error": self._last_error,
                "queued": self._q.unfinished_tasks,
            }

    def drain(self, timeout_s: float = 2.0) -> bool:
        """Espera a que lo encolado esté escrito; False si vence el tiempo."""
        deadline = time.monotonic() + timeout_s
        with self._q.all_tasks_done:
            while self._q.unfinished_tasks:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._q.all_tasks_done.wait(remaining)
        return True

    def close(self) -> None:
        """Vacía la cola, detiene el hilo y cierra los archivos; idempotente."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._q.put(_STOP)
        self._thread.join()
        for f in self._files.values():
            try:
                f.close()
            except Exception as exc:
                self._report(exc)
        self._files.clear()

    # --- escritor ---

    def _report(self, exc: BaseException) -> None:
        msg = f"{type(exc).__name__}: {exc}"
        with self._lock:
            self._errors += 1
            self._last_error = msg[:200]
        try:
            print(f"[logs] error de escritura: {msg}", file=sys.stderr, flush=True)
        except Exception:
            pass  # stderr roto: el error ya quedó contado en health()

    def _write_line(self, stream: str, line: str) -> None:
        f = self._files.get(stream)
        if f is None:
            f = open(self.dir / STREAM_FILES[stream], "a", encoding="utf-8")
            self._files[stream] = f
        f.write(line + "\n")
        f.flush()

    def _run(self) -> None:
        while True:
            item = self._q.get()
            try:
                if item is _STOP:
                    return
                stream, record = item
                line = json.dumps(to_jsonable(record), allow_nan=False, ensure_ascii=False)
                self._write_line(stream, line)
            except Exception as exc:
                self._report(exc)
            finally:
                self._q.task_done()
