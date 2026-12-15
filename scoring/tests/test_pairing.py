"""Tarea 5 del día 3: la cámara 2 acompaña a la 1 (cuándo mirarla y qué vio)."""

import tomllib
from pathlib import Path

from dartscore.analyze import ChangeResult
from dartscore.detection_config import load_fusion_config
from dartscore.pairing import PairWaiter, SecondView
from dartscore.vision import board_geometry, crop_gray
from synth import FRAME_SIZE, H, board_frame, cfg, draw_dart, to_bgr

C = cfg()
GEOM = board_geometry(H, FRAME_SIZE, C)
FUS, _ = load_fusion_config(tomllib.loads((Path(__file__).resolve().parents[1] / "config.toml").read_text()), {})
DT = 50_000_000  # 20 fps
QUIET_NS = int(C.quiet_s * 1e9)
TIP = (430, 280)


def crop(gray):
    return crop_gray(to_bgr(gray), GEOM)


def cam1_dart():
    return ChangeResult("dart", (430.0, 280.0), 900.0, 0.01, 5.0, 1.0)


def empty(seed):
    return crop(board_frame(seed))


def with_dart(seed, tip=TIP):
    return crop(draw_dart(board_frame(seed), tip, 60))


def settled_second_view(t0=0):
    sv = SecondView(GEOM, C)
    t = t0
    for i in range(10):  # diana vacía y quieta
        t += DT
        sv.feed(empty(i), t)
    sv.set_reference()
    return sv, t


def test_pair_waiter_waits_for_quiet_second_view():
    sv, t = settled_second_view()
    waiter = PairWaiter(FUS, QUIET_NS)
    waiter.start(cam1_dart(), t)
    decision = None
    moving_until = t + 150_000_000  # 0.15 s de retraso; con la quietud cabe en pair_wait_s
    k = 0
    while decision is None and k < 40:
        k += 1
        t += DT
        if t <= moving_until:  # el dardo todavía se ve moverse en la cámara 2 (llega con retraso)
            sv.feed(with_dart(100 + k, (430 + 15 * (k % 3), 280 - 20 * (k % 2))), t)
        else:
            sv.feed(with_dart(100 + k), t)
        decision = waiter.poll(sv, t)
        if t <= moving_until + QUIET_NS - DT:
            assert decision is None
    assert decision is not None
    assert decision.camera2_kind == "dart" and decision.cam2 is not None
    assert 150 + C.quiet_s * 1000 <= decision.waited_ms < FUS.pair_wait_s * 1000
    assert not waiter.active


def test_pair_waiter_times_out_not_quiet():
    sv, t = settled_second_view()
    waiter = PairWaiter(FUS, QUIET_NS)
    waiter.start(cam1_dart(), t)
    t_start, decision, k = t, None, 0
    while decision is None and k < 100:
        k += 1
        t += DT
        sv.feed(with_dart(200 + k, (380 + 40 * (k % 2), 250 + 30 * (k % 3))), t)  # siempre se mueve
        decision = waiter.poll(sv, t)
    assert decision is not None and decision.camera2_kind == "not_quiet" and decision.cam2 is None
    assert abs((t - t_start) / 1e9 - FUS.pair_wait_s) <= DT / 1e9 + 1e-9
    assert sv.reference_stale  # la referencia se renueva cuando la cámara 2 se aquiete


def test_pair_waiter_without_second_camera():
    waiter = PairWaiter(FUS, QUIET_NS)
    waiter.start(cam1_dart(), 1_000)
    d = waiter.poll(None, 2_000)
    assert d is not None and d.camera2_kind == "unavailable" and d.cam2 is None and d.cam1.kind == "dart"


def test_second_view_ignores_long_quiet_lagging_camera_until_it_moves():
    """Si la cámara 2 sigue quieta mostrando la diana de antes (llega con retraso), no se mira todavía."""
    sv, t = settled_second_view()
    for i in range(10):  # mucho tiempo quieta, todavía sin el dardo
        t += DT
        sv.feed(empty(20 + i), t)
    waiter = PairWaiter(FUS, QUIET_NS)
    waiter.start(cam1_dart(), t)
    t += DT
    sv.feed(empty(40), t)
    assert waiter.poll(sv, t) is None


def test_stale_reference_renews_once_quiet():
    sv, t = settled_second_view()
    t += DT
    sv.feed(with_dart(300, (400, 300)), t)  # se mueve
    sv.request_reference()
    assert sv.reference_stale
    for k in range(12):
        t += DT
        sv.feed(with_dart(301 + k), t)
    assert not sv.reference_stale
    assert sv.observe().kind == "none"  # la referencia ya incluye el dardo


def test_force_resolves_pending_now():
    sv, t = settled_second_view()
    waiter = PairWaiter(FUS, QUIET_NS)
    waiter.start(cam1_dart(), t)
    t += DT
    sv.feed(with_dart(400), t)  # se movió: no está quieta
    d = waiter.force(sv, t)
    assert d is not None and d.camera2_kind == "not_quiet" and not waiter.active
    assert waiter.force(sv, t) is None
    waiter.start(cam1_dart(), t)
    assert waiter.force(None, t).camera2_kind == "unavailable"
