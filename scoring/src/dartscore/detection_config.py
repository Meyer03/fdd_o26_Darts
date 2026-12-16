"""Umbrales de la detección automática: `[detection]` de config.toml, con sobrescritura por salón.

settings.local.toml puede cambiar claves de `[detection]`; una clave desconocida es un error
(un error de tipeo no debe pasar en silencio).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields


@dataclass(frozen=True)
class DetectionConfig:
    enabled: bool
    work_scale: float
    mask_radius_mm: float
    sentinel_inner_mm: float
    sentinel_outer_mm: float
    sentinel_max_frac: float
    illum_sigma_mm: float
    diff_threshold: float
    motion_threshold_frac: float
    quiet_s: float
    rebaseline_s: float
    occluded_rebaseline_s: float
    min_dart_area_mm2: float
    max_dart_area_mm2: float
    occlusion_frac: float
    takeout_residual_frac: float
    min_elongation: float
    tip_uncertainty_px: float
    confidence_low: float
    click_snap_px: float
    miss_fill_confidence: float
    removed_max_changed_frac: float

    def as_dict(self) -> dict:
        return asdict(self)


_KEYS = {f.name for f in fields(DetectionConfig)}


def load_detection_config(config: dict, settings: dict) -> tuple[DetectionConfig, list[str]]:
    base = dict(config.get("detection", {}))
    local = dict(settings.get("detection", {}))
    for origin, values in (("config.toml", base), ("settings.local.toml", local)):
        unknown = sorted(set(values) - _KEYS)
        if unknown:
            raise ValueError(f"Claves desconocidas en [detection] de {origin}: {unknown}")
    missing = sorted(_KEYS - set(base))
    if missing:
        raise ValueError(f"Faltan claves en [detection] de config.toml: {missing}")
    merged = {**base, **local}
    return DetectionConfig(**merged), sorted(local)


# --- Dos cámaras (día 3): `[fusion]` de config.toml, con sobrescritura por salón ------------------

FUSION_METHODS = ("cam1", "best", "mean", "mean_agree", "cross", "cross_checked")


@dataclass(frozen=True)
class FusionConfig:
    method: str
    pair_wait_s: float
    min_camera_separation_deg: float
    min_cross_deg: float
    max_cross_shift_mm: float
    agree_mm: float
    mean_max_spread_mm: float
    uncertainty_mm: float

    def as_dict(self) -> dict:
        return asdict(self)


_FUSION_KEYS = {f.name for f in fields(FusionConfig)}


def load_fusion_config(config: dict, settings: dict) -> tuple[FusionConfig, list[str]]:
    base = dict(config.get("fusion", {}))
    local = dict(settings.get("fusion", {}))
    for origin, values in (("config.toml", base), ("settings.local.toml", local)):
        unknown = sorted(set(values) - _FUSION_KEYS)
        if unknown:
            raise ValueError(f"Claves desconocidas en [fusion] de {origin}: {unknown}")
    missing = sorted(_FUSION_KEYS - set(base))
    if missing:
        raise ValueError(f"Faltan claves en [fusion] de config.toml: {missing}")
    merged = {**base, **local}
    if merged["method"] not in FUSION_METHODS:
        raise ValueError(f"[fusion] method debe ser uno de {FUSION_METHODS}, llegó {merged['method']!r}")
    return FusionConfig(**merged), sorted(local)
