"""Vigilante de la diana: decide CUÁNDO comparar (cuadros quietos) y detecta el retiro.

Qué cambió lo decide analyze_change. Máquina de estados pura: no lee la cámara ni dibuja.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from dataclasses import replace

from dartscore.analyze import ChangeResult, analyze_change, is_empty_board, matches_before
from dartscore.detection_config import DetectionConfig
from dartscore.vision import BoardGeometry, disk_mask, motion_fraction

NS_PER_S = 1_000_000_000


@dataclass(frozen=True)
class DartLanded:
    result: ChangeResult
    t_ns: int  # inicio del periodo quieto: ~ el impacto (coach/ empareja con esto)


@dataclass(frozen=True)
class Takeout:
    t_ns: int
    residual_frac: float


@dataclass(frozen=True)
class Rejected:
    result: ChangeResult
    t_ns: int
    rebaselined: bool


WatchEvent = DartLanded | Takeout | Rejected


class BoardWatcher:
    def __init__(self, geom: BoardGeometry, cfg: DetectionConfig) -> None:
        self.geom = geom
        self.cfg = cfg
        self._scale = cfg.work_scale
        self._mask = disk_mask(geom, cfg.mask_radius_mm, self._scale)
        self._sigma = cfg.illum_sigma_mm * geom.px_per_mm * self._scale
        self._quiet_ns = int(cfg.quiet_s * NS_PER_S)
        self._rebaseline_ns = int(cfg.rebaseline_s * NS_PER_S)
        self._occluded_rebaseline_ns = int(cfg.occluded_rebaseline_s * NS_PER_S)
        self._ref: np.ndarray | None = None
        self._empty: np.ndarray | None = None
        self._prev_small: np.ndarray | None = None
        self._prev_t: int | None = None
        self._quiet_start: int | None = None
        self._evaluated = True
        self._pending: ChangeResult | None = None  # too_big esperando rebaseline_s
        self._known: list[tuple[np.ndarray, np.ndarray]] = []  # (máscara, referencia previa) de cada dardo clavado
        self._maybe_darts = False  # tras un reset sin diana vacía puede haber dardos sin conocer

    @property
    def reference(self) -> np.ndarray | None:
        return self._ref

    def _small(self, gray: np.ndarray) -> np.ndarray:
        h, w = self._mask.shape
        return cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA)

    def reset(self, gray_full: np.ndarray, empty: bool) -> None:
        self._ref = gray_full
        if empty or self._empty is None:
            self._empty = gray_full
            self._known = []
            self._maybe_darts = False
        else:
            self._maybe_darts = True
        self._prev_small = self._small(gray_full)
        self._quiet_start = None
        self._evaluated = True
        self._pending = None

    def update(self, gray_full: np.ndarray, t_ns: int, darts_on_board: int) -> list[WatchEvent]:
        small = self._small(gray_full)
        if self._ref is None:
            self.reset(gray_full, empty=True)
            self._prev_t = t_ns
            return []
        moving = motion_fraction(self._prev_small, small, self._mask, self.cfg.diff_threshold,
                                 self._sigma) > self.cfg.motion_threshold_frac
        prev_t, self._prev_small, self._prev_t = self._prev_t, small, t_ns
        if moving:
            self._quiet_start, self._evaluated, self._pending = None, False, None
            return []
        if self._quiet_start is None:
            # El cuadro anterior ya mostraba la imagen nueva (el movimiento se mide contra él).
            self._quiet_start = prev_t if prev_t is not None else t_ns
        elapsed = t_ns - self._quiet_start
        events: list[WatchEvent] = []
        if not self._evaluated and elapsed >= self._quiet_ns:
            self._evaluated = True
            events += self._evaluate(gray_full, darts_on_board)
        if self._pending is not None:
            limit = self._occluded_rebaseline_ns if self._pending.kind == "occluded" else self._rebaseline_ns
            if elapsed >= limit:
                # Escena nueva: cuadro negro al abrir la cámara, cámara movida o proyección fija.
                self._ref = gray_full
                if self._pending.kind == "occluded" and not self._known and darts_on_board == 0:
                    self._empty = gray_full
                events.append(Rejected(self._pending, t_ns, rebaselined=True))
                self._pending = None
        return events

    def _takeout(self, gray: np.ndarray, residual: float) -> list[WatchEvent]:
        self._ref = self._empty = gray
        self._known = []
        self._maybe_darts = False
        return [Takeout(self._quiet_start, residual)]

    def _evaluate(self, gray: np.ndarray, darts_on_board: int) -> list[WatchEvent]:
        if darts_on_board > 0 or self._maybe_darts:
            empty, residual = is_empty_board(self._empty, gray, self.geom, self.cfg)
            if empty:
                return self._takeout(gray, residual)
        if self._known:
            # Un dardo retirado también es un cambio: si su región volvió a verse como antes,
            # no es un dardo nuevo (revisión final, hallazgo 1).
            gone = [k for k in self._known if matches_before(k[1], gray, k[0], self.geom, self.cfg)]
            if gone:
                self._known = [k for k in self._known if not any(k is g for g in gone)]
                if not self._known and not self._maybe_darts:
                    _, residual = is_empty_board(self._empty, gray, self.geom, self.cfg)
                    return self._takeout(gray, residual)
                self._ref = gray
                removed = ChangeResult("removed", None, 0.0, 0.0, None, 0.0)
                return [Rejected(removed, self._quiet_start, rebaselined=True)]
        result = analyze_change(self._ref, gray, self.geom, self.cfg)
        if result.kind == "dart":
            self._known.append((result.component, self._ref))
            self._ref = gray
            return [DartLanded(replace(result, component=None), self._quiet_start)]
        if result.kind == "none":
            self._ref = gray  # absorbe la deriva lenta de la luz
            return []
        if result.kind in ("too_big", "occluded", "projection"):
            self._pending = result
        return [Rejected(result, self._quiet_start, rebaselined=False)]
