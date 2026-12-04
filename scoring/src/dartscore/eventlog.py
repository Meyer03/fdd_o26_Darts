"""Registro JSONL con búfer: emit() solo guarda en memoria; flush() escribe.

Principio común 1: cada línea lleva schema_version, session_id, ts, t_mono_ms y event.
La app llama a flush() después de mostrar el cuadro, nunca una escritura por cuadro.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

SCHEMA_VERSION = 1


def new_session_id(now: datetime) -> str:
    return now.strftime("%Y%m%d-%H%M%S")


CURRENT_SESSION_FILENAME = "current_session.json"


def write_current_session(logs_dir: Path, session_id: str, darts_path: Path) -> Path:
    """Escribe el puntero fijo que coach/ lee para encontrar el darts.jsonl de la sesión actual.

    Se escribe en un temporal y se renombra (os.replace), así quien lo lea nunca ve un
    archivo a medias.
    """
    logs_dir = Path(logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)
    target = logs_dir / CURRENT_SESSION_FILENAME
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({
        "schema_version": SCHEMA_VERSION,
        "session_id": session_id,
        "darts_path": str(Path(darts_path).resolve()),
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }, ensure_ascii=False))
    os.replace(tmp, target)
    return target


class EventLog:
    def __init__(
        self,
        path: Path,
        session_id: str,
        clock_ns: Callable[[], int] = time.monotonic_ns,
        now: Callable[[], datetime] = lambda: datetime.now().astimezone(),
    ) -> None:
        self.path = Path(path)
        self.session_id = session_id
        self._clock_ns = clock_ns
        self._now = now
        self._pending: list[str] = []
        self._file = None

    def emit(self, event: str, t_mono_ns: int | None = None, **fields) -> None:
        mono = self._clock_ns() if t_mono_ns is None else t_mono_ns
        record = {
            "schema_version": SCHEMA_VERSION,
            "session_id": self.session_id,
            "ts": self._now().isoformat(timespec="milliseconds"),
            "t_mono_ms": mono // 1_000_000,
            "event": event,
            **fields,
        }
        self._pending.append(json.dumps(record, ensure_ascii=False, default=str))

    def flush(self) -> None:
        if not self._pending:
            return
        if self._file is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._file = self.path.open("a", encoding="utf-8")
        for line in self._pending:
            self._file.write(line + "\n")
            self._file.flush()
        self._pending.clear()

    def close(self) -> None:
        self.flush()
        if self._file is not None:
            self._file.close()
            self._file = None
