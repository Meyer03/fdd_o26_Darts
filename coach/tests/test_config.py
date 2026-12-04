from pathlib import Path

from coach.config import config_hash, load_config, resolve_path, snapshot_config

REPO_CONFIG = Path(__file__).resolve().parent.parent / "config.toml"


def test_hash_stable_across_key_order():
    a = {"x": 1, "y": {"b": 2, "a": 3}}
    b = {"y": {"a": 3, "b": 2}, "x": 1}
    assert config_hash(a) == config_hash(b)
    assert len(config_hash(a)) == 12


def test_hash_changes_with_value():
    assert config_hash({"x": 1}) != config_hash({"x": 2})


def test_snapshot_is_byte_identical(tmp_path):
    src = tmp_path / "config.toml"
    src.write_bytes("[a]\nx = 1  # ñ\r\n".encode("utf-8"))
    dest = snapshot_config(src, tmp_path / "sesion" / "s1", "config.snapshot.toml")
    assert dest == tmp_path / "sesion" / "s1" / "config.snapshot.toml"
    assert dest.read_bytes() == src.read_bytes()


def test_relative_paths_resolve_against_config_dir(tmp_path):
    cfg_path = tmp_path / "coach" / "config.toml"
    assert resolve_path(cfg_path, "models/pose_landmarker_full.task") == (
        tmp_path / "coach" / "models" / "pose_landmarker_full.task"
    )
    assert resolve_path(cfg_path, "../scoring/logs/current_session.json") == (
        tmp_path / "scoring" / "logs" / "current_session.json"
    )
    absolute = tmp_path / "abs" / "f.json"
    assert resolve_path(cfg_path, str(absolute)) == absolute


def test_load_config_returns_parsed_toml_unchanged(tmp_path):
    p = tmp_path / "rules.toml"
    p.write_text('rules_version = 1\nrules = []\n', encoding="utf-8")
    assert load_config(p) == {"rules_version": 1, "rules": []}


def test_repo_config_has_load_bearing_values():
    cfg = load_config(REPO_CONFIG)
    assert cfg["detector"]["throw_wrist_speed_min"] == 3.0
    assert cfg["metrics"]["z_threshold"] == 2.0
    assert cfg["impacts"]["match_max_ms"] == 2500
    assert cfg["session"]["target"] == "T20"
    assert cfg["arm"]["side"] == "right"
    assert cfg["pose"]["model"] == "models/pose_landmarker_full.task"
    assert cfg["impacts"]["usable_position_sources"] == ["detected", "clicked"]
    assert cfg["display"] == {"font_px": 96, "small_font_px": 40}
