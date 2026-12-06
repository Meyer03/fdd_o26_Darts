"""Anillo de FrameSample crudos de los últimos `seconds` segundos."""

from collections import deque

from coach.types import FrameSample


class RingBuffer:
    """Guarda las muestras con `t_capture_ms >= más_nuevo - seconds*1000`, en orden de llegada."""

    def __init__(self, seconds: float):
        self._span_ms = seconds * 1000.0
        self._samples: deque[FrameSample] = deque()

    def __len__(self) -> int:
        return len(self._samples)

    def push(self, s: FrameSample) -> None:
        self._samples.append(s)
        oldest_kept = s.t_capture_ms - self._span_ms
        while self._samples and self._samples[0].t_capture_ms < oldest_kept:
            self._samples.popleft()

    def window(self, t_center_ms: int, before_ms: int, after_ms: int) -> tuple[FrameSample, ...]:
        """Muestras con `t_center - before <= t_capture_ms <= t_center + after` (límites inclusivos)."""
        lo = t_center_ms - before_ms
        hi = t_center_ms + after_ms
        return tuple(s for s in self._samples if lo <= s.t_capture_ms <= hi)
