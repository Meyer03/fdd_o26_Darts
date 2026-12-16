"""La repetición en memoria: qué cuadros guarda, cuándo los olvida y dónde está la persona."""

import base64

import numpy as np
import pytest

from dartapp.replay import ASPECT, Replays

ARM = [12, 14, 16]
IMAGE = np.zeros((720, 1280, 3), np.uint8)


def body(x=0.5, visible=1.0):
    p = np.full((33, 5), np.nan)
    p[:, 2:] = visible
    for i, (dx, y) in {0: (0, 0.2), 23: (0, 0.7), 24: (0, 0.7), 12: (0, 0.35), 14: (0.08, 0.35), 16: (0.1, 0.25)}.items():
        p[i, :2] = x + dx, y
    return p


def make(**k):
    return Replays(**{"keep_s": 4, "margin_ms": 300, "keep": 2, "arm": ARM, "min_visibility": 0.5, **k})


def fill(r, t0=0, n=120, **k):
    for i in range(n):
        r.add(t0 + i * 33, IMAGE, body(**k))


def test_cut_has_the_throw_with_its_margins():
    r = make()
    fill(r)
    r.cut("a", 1000, 2000)
    clip = r.get("a")
    assert 267 <= clip["start_ms"] <= 300 and clip["end_ms"] - clip["start_ms"] == 1000
    assert clip["frames"][0]["t"] == 0 and 1534 <= clip["frames"][-1]["t"] <= 1600
    assert base64.b64decode(clip["frames"][0]["jpg"]).startswith(b"\xff\xd8")
    assert clip["frames"][0]["arm"] == [[0.5, 0.35], [0.58, 0.35], [0.6, 0.25]]


def test_old_frames_and_clips_are_forgotten():
    r = make()
    fill(r, n=300)
    assert r._frames[-1][0] - r._frames[0][0] <= 4000
    r.cut("viejo", 0, 100)
    assert r.get("viejo") is None and not r.has("viejo") and not r.has(None)
    for name in "abc":
        r.cut(name, 9000, 9500)
    assert [r.has(n) for n in "abc"] == [False, True, True]
    r.clear()
    assert r.get("c") is None and not r._frames


@pytest.mark.parametrize("x", [0.02, 0.5, 0.95])
def test_box_fits_in_the_image_and_holds_the_person(x):
    r = make()
    fill(r, x=x)
    r.cut("a", 1000, 2000)
    left, top, w, h = r.get("a")["box"]
    assert left >= 0 and top >= 0 and left + w <= 1.0001 and top + h <= 1.0001
    assert abs(w * 1280 / (h * 720) - ASPECT) < 0.01
    assert left <= x <= left + w and top <= 0.2 and top + h >= 0.7


def test_unseen_body_shows_the_whole_image_without_lines():
    r = make()
    for i in range(40):
        r.add(i * 33, IMAGE, np.full((33, 5), np.nan))
    r.cut("a", 300, 600)
    assert r.get("a")["box"] == [0, 0, 1, 1] and r.get("a")["frames"][0]["arm"] is None
    fill(r, t0=2000, visible=0.2)
    r.cut("b", 3000, 3500)
    assert r.get("b")["frames"][0]["arm"] is None
