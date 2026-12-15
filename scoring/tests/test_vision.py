import math

import numpy as np

from dartscore.calibration import viewing_geometry
from dartscore.vision import (
    board_geometry,
    change_mask,
    crop_gray,
    disk_mask,
    motion_fraction,
    ring_mask,
)
from synth import FRAME_SIZE, H, board_frame, cfg, draw_dart, to_bgr

C = cfg()


def setup():
    geom = board_geometry(H, FRAME_SIZE, C)
    sigma = C.illum_sigma_mm * geom.px_per_mm
    return geom, sigma


def crop(gray, geom):
    return crop_gray(to_bgr(gray), geom)


def changed(ref, cur, geom, sigma):
    mask = disk_mask(geom, C.mask_radius_mm)
    return change_mask(crop(ref, geom), crop(cur, geom), mask, C.diff_threshold, sigma)


def test_geometry_roi_and_scale():
    geom, _ = setup()
    x0, y0, x1, y1 = geom.roi
    assert 118 <= x0 <= 120 and 68 <= y0 <= 70 and 680 <= x1 <= 682 and 630 <= y1 <= 632
    assert abs(geom.px_per_mm - 1.0) < 1e-6


def test_disk_mask_area_matches_ellipse():
    geom, _ = setup()
    m = disk_mask(geom, 170.0)
    x0, y0, x1, y1 = geom.roi
    assert m.shape == (y1 - y0, x1 - x0)
    assert abs(m.sum() / (math.pi * 170 ** 2) - 1) < 0.03


def test_ring_mask_excludes_disk():
    geom, _ = setup()
    ring = ring_mask(geom, C.sentinel_inner_mm, C.sentinel_outer_mm)
    assert not (ring & disk_mask(geom, C.mask_radius_mm)).any() and ring.any()


def test_disk_mask_scaled():
    geom, _ = setup()
    h, w = disk_mask(geom, 170.0).shape
    hs, ws = disk_mask(geom, 170.0, scale=0.5).shape
    assert abs(hs - h / 2) <= 1 and abs(ws - w / 2) <= 1


def test_global_brightness_change_is_not_change():
    geom, sigma = setup()
    ref = board_frame(0)
    cur = np.clip(board_frame(1).astype(float) * 1.5, 0, 255).astype(np.uint8)
    assert changed(ref, cur, geom, sigma).sum() == 0


def test_linear_light_ramp_is_not_change():
    geom, sigma = setup()
    ref = board_frame(0)
    ramp = np.linspace(0.7, 1.3, FRAME_SIZE[0])[None, :]
    cur = np.clip(board_frame(1).astype(float) * ramp, 0, 255).astype(np.uint8)
    assert changed(ref, cur, geom, sigma).sum() == 0


def test_dart_is_change():
    geom, sigma = setup()
    ref = board_frame(0)
    cur = draw_dart(board_frame(1), (400, 300), 30)
    dart = draw_dart(np.zeros_like(ref), (400, 300), 30) > 0
    x0, y0, x1, y1 = geom.roi
    hit = changed(ref, cur, geom, sigma) & dart[y0:y1, x0:x1]
    assert hit.sum() >= 0.8 * dart.sum()


def test_change_outside_mask_ignored():
    geom, sigma = setup()
    ref = board_frame(0)
    cur = draw_dart(board_frame(1), (400, 85), 0)  # a 265 mm del centro: fuera del disco
    assert changed(ref, cur, geom, sigma).sum() == 0


def test_motion_fraction_identical_is_zero():
    geom, sigma = setup()
    a = crop(board_frame(0), geom)
    assert motion_fraction(a, a, disk_mask(geom, C.mask_radius_mm), C.diff_threshold, sigma) == 0.0


def test_px_per_mm_uses_minor_axis():
    geom, _ = setup()
    _, _, minor = viewing_geometry(H)
    assert abs(geom.px_per_mm - minor / 340) < 1e-9


def test_bright_dart_on_dark_sector_has_no_halo():
    geom, sigma = setup()
    ref = board_frame(0)
    cur = draw_dart(board_frame(1), (400, 247), 60)
    dart = draw_dart(np.zeros_like(ref), (400, 247), 60) > 0
    assert changed(ref, cur, geom, sigma).sum() <= 1.3 * dart.sum()

