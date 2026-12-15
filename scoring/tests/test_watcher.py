import math

import numpy as np

from dartscore.vision import board_geometry, crop_gray
from dartscore.watcher import BoardWatcher, DartLanded, Rejected, Takeout
from synth import FRAME_SIZE, H, board_frame, cfg, draw_dart, to_bgr

C = cfg()
GEOM = board_geometry(H, FRAME_SIZE, C)
DT = 50_000_000  # 20 fps


def crop(gray):
    return crop_gray(to_bgr(gray), GEOM)


def run(frames, darts_on_board=0, watcher=None, t0=0):
    w = watcher or BoardWatcher(GEOM, C)
    events = []
    for i, f in enumerate(frames):
        events += w.update(crop(f), t0 + i * DT, darts_on_board)
    return w, events


def empty(n, seed0=0):
    return [board_frame(seed0 + i) for i in range(n)]


def with_dart(n, tip=(430, 280), angle=60, base=None, seed0=100):
    out = []
    for i in range(n):
        f = board_frame(seed0 + i) if base is None else base[i] if isinstance(base, list) else base(seed0 + i)
        out.append(draw_dart(f, tip, angle))
    return out


def occluded(n, seed0=200):
    out = []
    for i in range(n):
        f = board_frame(seed0 + i)
        f[100:600, 150:650] = 250
        out.append(f)
    return out


def test_dart_appears_one_event():
    _, ev = run(empty(10) + with_dart(10))
    (e,) = ev
    assert isinstance(e, DartLanded)
    assert abs(e.t_ns - 10 * DT) <= DT
    assert math.dist(e.result.tip_px, (430, 280)) <= 3


def test_transient_occlusion_yields_nothing():
    _, ev = run(empty(10) + occluded(5) + empty(10, 300))
    assert ev == []


def test_occlusion_then_dart_yields_one_event():
    _, ev = run(empty(10) + occluded(5) + with_dart(10))
    assert [type(e) for e in ev] == [DartLanded]


def test_second_dart_compared_to_first():
    second = [draw_dart(f, (360, 420), 200) for f in with_dart(10, seed0=400)]
    _, ev = run(empty(10) + with_dart(10) + second)
    assert [type(e) for e in ev] == [DartLanded, DartLanded]
    assert math.dist(ev[1].result.tip_px, (360, 420)) <= 3


def test_takeout_detected():
    w, ev = run(empty(10) + with_dart(10))
    assert len(ev) == 1
    _, ev = run(occluded(5) + empty(10, 500), darts_on_board=1, watcher=w, t0=20 * DT)
    assert [type(e) for e in ev] == [Takeout]


def test_no_takeout_without_darts():
    w, _ = run(empty(10))
    _, ev = run(occluded(5) + empty(10, 500), darts_on_board=0, watcher=w, t0=10 * DT)
    assert ev == []


def test_global_light_change_no_event():
    bright = [np.clip(board_frame(600 + i) * 1.4, 0, 255).astype(np.uint8) for i in range(10)]
    _, ev = run(empty(10) + bright)
    assert ev == []


def projected(seed):
    f = board_frame(seed).astype(np.int32)
    for i in range(6):
        y = 260 + 30 * i
        for x in range(300, 500, 24):
            f[y:y + 20, x:x + 18] += 60  # cada "letra" del tamaño de un dardo (>= min_dart_area_mm2)
    return np.clip(f, 0, 255).astype(np.uint8)


def test_persistent_big_change_rebaselines_without_dart():
    proj = [projected(700 + i) for i in range(80)]  # 4 s de retro fija sobre la diana
    w, ev = run(empty(10) + proj)
    assert not any(isinstance(e, DartLanded) for e in ev)
    assert any(isinstance(e, Rejected) and e.rebaselined for e in ev)
    _, ev = run([draw_dart(projected(900 + i), (430, 280), 60) for i in range(10)], watcher=w, t0=90 * DT)
    assert [type(e) for e in ev] == [DartLanded]


def test_reset_takes_new_reference_without_event():
    w, _ = run(empty(10))
    other = draw_dart(board_frame(800), (430, 280), 60)
    w.reset(crop(other), empty=True)
    _, ev = run([other] * 10, watcher=w, t0=10 * DT)
    assert ev == []


# --- Revisión final: retiros que no deben ser dardos ----------------------------------------
TIP1, TIP2 = (430, 280), (360, 420)


def two_darts(seed):
    return draw_dart(draw_dart(board_frame(seed), TIP1, 60), TIP2, 200)


def test_partial_takeout_is_not_a_dart():
    w, ev = run(empty(10) + with_dart(10) + [two_darts(300 + i) for i in range(10)])
    assert [type(e) for e in ev] == [DartLanded, DartLanded]
    # se quita solo el dardo 1 y el jugador se detiene
    only2 = [draw_dart(board_frame(400 + i), TIP2, 200) for i in range(10)]
    _, ev = run(occluded(5) + only2, darts_on_board=2, watcher=w, t0=30 * DT)
    assert not any(isinstance(e, DartLanded) for e in ev)
    assert any(isinstance(e, Rejected) and e.result.kind == "removed" for e in ev)
    # al quitar el dardo 2 ya es retiro completo
    _, ev = run(occluded(5) + empty(10, 600), darts_on_board=2, watcher=w, t0=50 * DT)
    assert [type(e) for e in ev] == [Takeout]


def test_reset_with_darts_then_removal_is_takeout():
    w, _ = run(empty(10) + with_dart(10))
    w.reset(crop(draw_dart(board_frame(700), TIP1, 60)), empty=False)  # partida nueva con el dardo clavado
    _, ev = run(occluded(5) + empty(10, 710), darts_on_board=0, watcher=w, t0=20 * DT)
    assert [type(e) for e in ev] == [Takeout]


def test_camera_recovery_keeps_empty_board():
    w, _ = run(empty(10) + with_dart(10))
    w.reset(crop(draw_dart(board_frame(800), TIP1, 60)), empty=False)  # cámara recuperada
    _, ev = run([two_darts(810 + i) for i in range(10)], darts_on_board=1, watcher=w, t0=20 * DT)
    assert [type(e) for e in ev] == [DartLanded]
    _, ev = run(occluded(5) + empty(10, 830), darts_on_board=2, watcher=w, t0=30 * DT)
    assert [type(e) for e in ev] == [Takeout]


def test_quiet_empty_board_without_darts_gives_no_takeout():
    _, ev = run(empty(10) + occluded(5) + empty(10, 900))
    assert ev == []


# --- Prueba con cámara real (2026-12-06): referencia negra al arrancar ----------------------
def test_dark_first_frame_does_not_block_forever():
    black = [np.full_like(board_frame(0), 3)]  # el iPhone entrega un cuadro negro al abrir
    w, ev = run(black + empty(10) + [board_frame(1000 + i) for i in range(int(C.occluded_rebaseline_s * 20) + 5)])
    assert any(isinstance(e, Rejected) and e.result.kind == "occluded" and e.rebaselined for e in ev)
    _, ev = run(with_dart(10), watcher=w, t0=400 * DT)
    assert [type(e) for e in ev] == [DartLanded]


def test_short_still_occlusion_keeps_reference():
    still = occluded(1) * int(2.0 * 20)  # alguien quieto 2 s frente a la diana
    _, ev = run(empty(10) + still + with_dart(10))
    assert not any(getattr(e, "rebaselined", False) for e in ev)
    assert isinstance(ev[-1], DartLanded)


def test_projection_in_sentinel_ring_is_never_a_dart():
    wm = []
    for i in range(30):
        f = board_frame(300 + i).astype(np.int32)
        f[330:372, 560:680] += 90  # marca de agua quieta que cruza el anillo centinela
        wm.append(np.clip(f, 0, 255).astype(np.uint8))
    _, events = run(empty(10) + wm)
    assert not [e for e in events if isinstance(e, DartLanded)]
    assert any(isinstance(e, Rejected) and e.result.kind == "projection" for e in events)


def test_dart_after_projection_leaves_is_detected():
    wm = []
    for i in range(10):
        f = board_frame(300 + i).astype(np.int32)
        f[330:372, 560:680] += 90
        wm.append(np.clip(f, 0, 255).astype(np.uint8))
    _, events = run(empty(10) + wm + empty(10, seed0=400) + with_dart(10))
    assert len([e for e in events if isinstance(e, DartLanded)]) == 1
