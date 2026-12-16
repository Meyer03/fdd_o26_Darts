"""La cámara 2 acompaña a la 1 (día 3): cuándo mirarla y qué vio. Sin cámara ni ventana.

La cámara 1 conserva el vigilante (watcher.BoardWatcher) y manda el ritmo. La cámara 2 guarda su
propia referencia; cuando la cámara 1 detecta un dardo, se espera a que la cámara 2 también se
aquiete (Iriun va por Wi-Fi y puede llegar con retraso), como mucho `pair_wait_s`, y se analiza su
par antes/después con la misma `analyze_change`.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from dartscore.analyze import ChangeResult, analyze_change
from dartscore.detection_config import DetectionConfig, FusionConfig
from dartscore.vision import BoardGeometry, disk_mask, motion_fraction

NS_PER_S = 1_000_000_000
NONE_RESULT = ChangeResult("none", None, 0.0, 0.0, None, 0.0)


class SecondView:
    """Estado de la cámara 2: último cuadro (recorte en gris), movimiento y referencia."""

    def __init__(self, geom: BoardGeometry, cfg: DetectionConfig) -> None:
        self.geom = geom
        self.cfg = cfg
        self._mask = disk_mask(geom, cfg.mask_radius_mm, cfg.work_scale)
        self._sigma = cfg.illum_sigma_mm * geom.px_per_mm * cfg.work_scale
        self._quiet_ns = int(cfg.quiet_s * NS_PER_S)
        self._latest: np.ndarray | None = None
        self._prev_small: np.ndarray | None = None
        self._prev_t: int | None = None
        self._quiet_start: int | None = None
        self.last_motion_ns: int | None = None
        self.reference: np.ndarray | None = None
        self.reference_stale = False

    def _small(self, gray: np.ndarray) -> np.ndarray:
        h, w = self._mask.shape
        return cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA)

    def feed(self, gray_crop: np.ndarray, t_ns: int) -> None:
        small = self._small(gray_crop)
        if self._prev_small is not None:
            moving = motion_fraction(self._prev_small, small, self._mask, self.cfg.diff_threshold,
                                     self._sigma) > self.cfg.motion_threshold_frac
            if moving:
                self.last_motion_ns = t_ns
                self._quiet_start = None
            elif self._quiet_start is None:
                self._quiet_start = self._prev_t if self._prev_t is not None else t_ns
        self._prev_small, self._prev_t, self._latest = small, t_ns, gray_crop
        if self.reference is None:
            self.reference = gray_crop
        if self.reference_stale and self.quiet_for_ns(t_ns) >= self._quiet_ns:
            self.set_reference()

    def quiet_for_ns(self, t_ns: int) -> int:
        return t_ns - self._quiet_start if self._quiet_start is not None else 0

    @property
    def is_quiet(self) -> bool:
        return self._quiet_start is not None

    def set_reference(self) -> None:
        if self._latest is not None:
            self.reference = self._latest
            self.reference_stale = False

    def request_reference(self) -> None:
        """La cámara 1 renovó su referencia: la 2 también, ya o en cuanto se aquiete."""
        if self.is_quiet:
            self.set_reference()
        else:
            self.reference_stale = True

    def observe(self) -> ChangeResult:
        if self.reference is None or self._latest is None:
            return NONE_RESULT
        return analyze_change(self.reference, self._latest, self.geom, self.cfg)


@dataclass(frozen=True)
class PairDecision:
    cam1: ChangeResult
    cam2: ChangeResult | None
    camera2_kind: str  # kind de la cámara 2, "not_quiet" o "unavailable"
    waited_ms: float


class PairWaiter:
    """Un dardo de la cámara 1 esperando a la cámara 2."""

    def __init__(self, cfg: FusionConfig, quiet_ns: int) -> None:
        self.cfg = cfg
        self.quiet_ns = quiet_ns
        self._wait_ns = int(cfg.pair_wait_s * NS_PER_S)
        self._cam1: ChangeResult | None = None
        self._t0: int | None = None

    @property
    def active(self) -> bool:
        return self._cam1 is not None

    def start(self, cam1: ChangeResult, t_ns: int) -> None:
        self._cam1, self._t0 = cam1, t_ns

    def _done(self, cam2: ChangeResult | None, kind: str, t_ns: int) -> PairDecision:
        d = PairDecision(self._cam1, cam2, kind, round((t_ns - self._t0) / 1e6, 1))
        self._cam1, self._t0 = None, None
        return d

    def force(self, second: SecondView | None, t_ns: int) -> PairDecision | None:
        """Resuelve ya el dardo pendiente (reinicio del vigilante, recolección, otro dardo)."""
        if self._cam1 is None:
            return None
        if second is None:
            return self._done(None, "unavailable", t_ns)
        if second.is_quiet:
            r = second.observe()
            second.set_reference()
            return self._done(r, r.kind, t_ns)
        second.request_reference()
        return self._done(None, "not_quiet", t_ns)

    def poll(self, second: SecondView | None, t_ns: int) -> PairDecision | None:
        if self._cam1 is None:
            return None
        if second is None:
            return self._done(None, "unavailable", t_ns)
        # La cámara 1 avisa ~quiet_s después del impacto. La 2 debe haberse movido cerca del impacto
        # (o después, si llega con retraso) y llevar quiet_s quieta; si no, todavía muestra lo de antes.
        impact = self._t0 - self.quiet_ns
        moved = second.last_motion_ns is not None and second.last_motion_ns >= impact - self.quiet_ns
        if moved and second.quiet_for_ns(t_ns) >= self.quiet_ns:
            r = second.observe()
            second.set_reference()
            return self._done(r, r.kind, t_ns)
        if t_ns - self._t0 >= self._wait_ns:
            return self.force(second, t_ns)  # quieta pero sin movimiento visible: se mira igual
        return None
