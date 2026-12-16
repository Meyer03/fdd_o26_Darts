import tomllib
from pathlib import Path

import pytest

from dartscore.detection_config import DetectionConfig, load_detection_config

CONFIG = Path(__file__).resolve().parents[1] / "config.toml"


@pytest.fixture
def base():
    return tomllib.loads(CONFIG.read_text())


def test_defaults_from_config(base):
    cfg, ov = load_detection_config(base, {})
    assert isinstance(cfg, DetectionConfig)
    assert cfg.quiet_s == 0.35 and ov == []


def test_local_override(base):
    cfg, ov = load_detection_config(base, {"detection": {"diff_threshold": 0.2}})
    assert cfg.diff_threshold == 0.2 and ov == ["diff_threshold"]


def test_unknown_local_key_raises(base):
    with pytest.raises(ValueError):
        load_detection_config(base, {"detection": {"difthreshold": 0.2}})


def test_unknown_config_key_raises(base):
    base["detection"]["extra"] = 1
    with pytest.raises(ValueError):
        load_detection_config(base, {})


def test_missing_key_in_config_raises(base):
    del base["detection"]["quiet_s"]
    with pytest.raises(ValueError):
        load_detection_config(base, {})


def test_repo_config_loads(base):
    cfg, _ = load_detection_config(base, {})
    assert cfg.enabled is True and cfg.sentinel_outer_mm > cfg.sentinel_inner_mm > cfg.mask_radius_mm


def test_fusion_config_loads_and_overrides(base):
    from dartscore.detection_config import load_fusion_config
    cfg, overrides = load_fusion_config(base, {"fusion": {"method": "mean"}})
    assert cfg.method == "mean"
    assert overrides == ["method"]
    assert cfg.pair_wait_s == 0.6 and cfg.min_camera_separation_deg == 40.0


def test_fusion_config_rejects_unknown_method_and_keys(base):
    from dartscore.detection_config import load_fusion_config
    with pytest.raises(ValueError):
        load_fusion_config(base, {"fusion": {"method": "magic"}})
    with pytest.raises(ValueError):
        load_fusion_config(base, {"fusion": {"foo": 1}})


def test_fusion_config_has_mean_agree(base):
    from dartscore.detection_config import FUSION_METHODS, load_fusion_config
    assert "mean_agree" in FUSION_METHODS
    cfg, _ = load_fusion_config(base, {"fusion": {"method": "mean_agree"}})
    assert cfg.method == "mean_agree" and cfg.mean_max_spread_mm == 12.0
