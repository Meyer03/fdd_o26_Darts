"""Cuándo pasó algo en `scoring/` que los dardos no dicen: los sacaron, o se ganó su partida.

Si esos archivos faltan o cambian, no pasa nada: la ronda también se cierra desde la página de control.
"""

import json
from pathlib import Path


class EventTimes:
    """Las horas de un evento de la sesión de `scoring/` que está abierta."""

    def __init__(self, pointer: Path, event: str, file: str):
        self._pointer, self._event, self._name = Path(pointer), event, file
        self._file: Path | None = None
        self._offset = 0

    def poll(self) -> list[int]:
        """Las nuevas (reloj monotónico, ms). Nunca lanza."""
        try:
            darts = json.loads(self._pointer.read_text(encoding="utf-8"))["darts_path"]
            file = Path(darts).parent / self._name
            if file != self._file:
                self._file, self._offset = file, 0
            with open(file, "rb") as f:
                f.seek(self._offset)
                data = f.read()
        except (OSError, ValueError, KeyError, TypeError):
            return []
        data = data[: data.rfind(b"\n") + 1]  # una línea a medias se lee la próxima vez
        self._offset += len(data)
        times = []
        for line in data.splitlines():
            if self._event.encode() not in line:
                continue
            try:
                event = json.loads(line)
                if event["event"] == self._event:
                    times.append(int(event["t_mono_ms"]))
            except (ValueError, KeyError, TypeError):
                continue
        return times
