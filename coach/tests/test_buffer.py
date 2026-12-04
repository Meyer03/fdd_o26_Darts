import numpy as np

from coach.buffer import RingBuffer
from coach.types import FrameSample


def _sample(t: int) -> FrameSample:
    return FrameSample(t_capture_ms=t, width=1280, height=720, landmarks=np.zeros((33, 5)))


def _times(samples) -> list[int]:
    return [s.t_capture_ms for s in samples]


def test_window_bounds():
    buf = RingBuffer(3.0)
    for t in range(0, 4001, 100):
        buf.push(_sample(t))

    # Expulsión: solo quedan los de los últimos 3 s respecto al más nuevo (4000 ms).
    assert len(buf) == 31
    assert _times(buf.window(4000, 10_000, 0))[0] == 1000

    # Límites inclusivos en ambos extremos, en orden.
    got = buf.window(2000, 500, 0)
    assert isinstance(got, tuple)
    assert _times(got) == [1500, 1600, 1700, 1800, 1900, 2000]
    assert _times(buf.window(2000, 500, 200)) == [1500, 1600, 1700, 1800, 1900, 2000, 2100, 2200]
    assert _times(buf.window(2050, 0, 0)) == []

    # Fuera del rango retenido o del rango pedido: tupla vacía.
    assert buf.window(500, 400, 0) == ()
    assert buf.window(9000, 1000, 0) == ()


def test_eviction_keeps_exactly_seconds():
    buf = RingBuffer(1.0)
    for t in range(0, 2001, 100):
        buf.push(_sample(t))
    assert _times(buf.window(2000, 5000, 0)) == list(range(1000, 2001, 100))


def test_empty_buffer_window_is_empty_tuple():
    assert RingBuffer(3.0).window(1000, 1500, 0) == ()
