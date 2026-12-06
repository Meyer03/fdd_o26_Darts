"""Bases por jugador (Tarea 12b-2): montaje de una ventana, comparación ±15 % y archivo JSONL de la base."""

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from coach import baselines as bl
from coach.baselines import (
    BASELINE_MIN,
    BASELINE_TARGET,
    SCHEMA_VERSION,
    SETUP_TOLERANCE,
    BaselineRecording,
    median_setup,
    read_baseline,
    setup_matches,
    window_setup,
    write_baseline,
)
from coach.config import load_config
from coach.types import FrameSample, Impact, PoseKey, ThrowRecord, ThrowWindow
from synthetic import synthetic_throw

COACH_DIR = Path(__file__).resolve().parents[1]
CFG = load_config(COACH_DIR / "config.toml")
TRUNK_PX = math.hypot(5.0, 280.0)  # `synthetic`: medio de hombros (sx − 5, sy) → caderas (sx, sy + 280)


def window_of(st) -> ThrowWindow:
    return ThrowWindow(tuple(st.frames), st.peak_index, "auto")


def setup(w=1280, h=720, arm=230.0, trunk=280.0) -> dict:
    return {"width": w, "height": h, "upper_arm_px": arm, "trunk_px": trunk}


def pose_key(seed=0) -> PoseKey:
    rng = np.random.default_rng(seed)
    return PoseKey(*(rng.normal(size=(3, 2)) for _ in range(3)))


def record(i, *, impact=None, marked=False, metrics=None) -> ThrowRecord:
    m = {"elbow_drift": 0.1 * i, "trunk_drift": float("nan"), "throw_duration_ms": 300.0 + i}
    return ThrowRecord(f"s-{i:04d}", "jugador_1", metrics or m, pose_key(i), impact, marked)


def impact(x=1.5, y=100.0) -> Impact:
    return Impact("sc-7", "jugador_1", 12345, x, y, "detected", "T20", 60, 0.8)


def strict(line: str):
    def no_constants(name):
        raise ValueError(f"constante no JSON: {name}")

    return json.loads(line, parse_constant=no_constants)


def assert_records_equal(got: list[ThrowRecord], want: list[ThrowRecord]):
    assert len(got) == len(want)
    for g, w in zip(got, want):
        assert (g.throw_id, g.player_id, g.impact, g.marked_good) == (w.throw_id, w.player_id, w.impact, w.marked_good)
        assert type(g.marked_good) is bool
        assert g.metrics.keys() == w.metrics.keys()
        for k in w.metrics:
            assert (math.isnan(g.metrics[k]) and math.isnan(w.metrics[k])) or g.metrics[k] == w.metrics[k]
        for name in ("aim", "backswing", "release"):
            arr = getattr(g.pose_key, name)
            assert isinstance(arr, np.ndarray) and arr.dtype == np.float64 and arr.shape == (3, 2)
            np.testing.assert_array_equal(arr, getattr(w.pose_key, name))


# --- constantes -------------------------------------------------------------------------------------


def test_constants_match_the_spec():
    assert SETUP_TOLERANCE == 0.15 and BASELINE_TARGET == 20 and BASELINE_MIN == 15 and SCHEMA_VERSION == 1


# --- montaje de una ventana -------------------------------------------------------------------------


def test_window_setup_measures_known_lengths():
    s = window_setup(window_of(synthetic_throw(upper_arm_px=230.0)), CFG)
    assert set(s) == {"width", "height", "upper_arm_px", "trunk_px"}
    assert s["width"] == 1280 and s["height"] == 720
    assert s["upper_arm_px"] == pytest.approx(230.0, rel=1e-6)
    assert s["trunk_px"] == pytest.approx(TRUNK_PX, rel=1e-6)
    longer = window_setup(window_of(synthetic_throw(upper_arm_px=299.0)), CFG)
    assert longer["upper_arm_px"] == pytest.approx(299.0, rel=1e-6)


def test_window_setup_uses_the_last_frame_size():
    st = synthetic_throw()
    frames = list(st.frames)
    last = frames[-1]
    frames[-1] = FrameSample(last.t_capture_ms, 1920, 1080, last.landmarks)
    s = window_setup(ThrowWindow(tuple(frames), st.peak_index, "manual"), CFG)
    assert (s["width"], s["height"]) == (1920, 1080)


def test_window_setup_unmeasurable_lengths_are_nan():
    st = synthetic_throw()
    frames = []
    for f in st.frames:
        lm = f.landmarks.copy()
        lm[14, :2] = np.nan  # codo derecho sin posición
        lm[[23, 24], :2] = np.nan  # caderas sin posición
        frames.append(FrameSample(f.t_capture_ms, f.width, f.height, lm))
    s = window_setup(ThrowWindow(tuple(frames), st.peak_index, "auto"), CFG)
    assert math.isnan(s["upper_arm_px"]) and math.isnan(s["trunk_px"])


# --- mediana ----------------------------------------------------------------------------------------


def test_median_setup_ignores_non_finite_and_takes_last_size():
    out = median_setup([
        setup(arm=200.0, trunk=float("nan")),
        setup(arm=float("nan"), trunk=300.0),
        setup(arm=210.0, trunk=310.0),
        setup(w=1920, h=1080, arm=float("inf"), trunk=320.0),
    ])
    assert out["upper_arm_px"] == pytest.approx(205.0)
    assert out["trunk_px"] == pytest.approx(310.0)
    assert (out["width"], out["height"]) == (1920, 1080)


def test_median_setup_all_nan_gives_nan():
    out = median_setup([setup(arm=float("nan"), trunk=float("nan"))] * 3)
    assert math.isnan(out["upper_arm_px"]) and math.isnan(out["trunk_px"])


def test_median_setup_of_nothing_is_value_error():
    with pytest.raises(ValueError):
        median_setup([])


# --- comparación del montaje ------------------------------------------------------------------------


def test_setup_matches_identical():
    assert setup_matches(setup(), setup()) is True


@pytest.mark.parametrize("factor", [1.15, 0.85])
def test_setup_matches_exact_15_percent_edge_counts_as_match(factor):
    base = setup(arm=230.0, trunk=280.0)
    assert setup_matches(base, setup(arm=230.0 * factor)) is True
    assert setup_matches(base, setup(trunk=280.0 * factor)) is True


@pytest.mark.parametrize("factor", [1.16, 0.84])
def test_setup_matches_16_percent_is_mismatch(factor):
    base = setup(arm=230.0, trunk=280.0)
    assert setup_matches(base, setup(arm=230.0 * factor)) is False
    assert setup_matches(base, setup(trunk=280.0 * factor)) is False


def test_setup_matches_different_resolution_is_mismatch():
    assert setup_matches(setup(), setup(w=1920, h=1080)) is False
    assert setup_matches(setup(), setup(h=721)) is False
    # Aunque el brazo no se pueda medir, otra resolución ya es otro montaje.
    assert setup_matches(setup(), setup(w=640, arm=float("nan"))) is False


@pytest.mark.parametrize("bad", [float("nan"), 0.0, -3.0, float("inf")])
def test_setup_matches_unmeasured_arm_is_none(bad):
    assert setup_matches(setup(), setup(arm=bad)) is None
    assert setup_matches(setup(arm=bad), setup()) is None


def test_setup_matches_trunk_missing_in_one_is_not_compared():
    assert setup_matches(setup(trunk=float("nan")), setup(trunk=999.0)) is True
    assert setup_matches(setup(trunk=280.0), setup(trunk=0.0)) is True
    assert setup_matches(setup(trunk=280.0), setup(arm=300.0, trunk=float("nan"))) is False  # el brazo sí cuenta


def test_setup_matches_custom_tolerance():
    assert setup_matches(setup(arm=200.0), setup(arm=230.0), tolerance=0.2) is True
    assert setup_matches(setup(arm=200.0), setup(arm=230.0), tolerance=0.1) is False


# --- archivo ----------------------------------------------------------------------------------------


def test_write_then_read_round_trip(tmp_path):
    recs = [record(0), record(1, impact=impact(), marked=True), record(2, impact=impact(x=None, y=None))]
    path = tmp_path / "baselines" / "jugador_1.jsonl"  # la carpeta no existe todavía
    s = setup(arm=231.5, trunk=float("nan"))
    write_baseline(path, "jugador_1", s, recs)
    got = read_baseline(path, "jugador_1")
    assert got is not None
    got_setup, got_recs = got
    assert got_setup.keys() == {"width", "height", "upper_arm_px", "trunk_px"}
    assert got_setup["width"] == 1280 and got_setup["height"] == 720 and got_setup["upper_arm_px"] == 231.5
    assert math.isnan(got_setup["trunk_px"])
    assert_records_equal(got_recs, recs)


def test_written_file_is_strict_json_with_setup_first(tmp_path):
    recs = [record(0), record(1, impact=impact(), marked=True)]
    path = tmp_path / "jugador_1.jsonl"
    write_baseline(path, "jugador_1", setup(trunk=float("nan")), recs)
    lines = [strict(x) for x in path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 3
    head = lines[0]
    assert head == {
        "schema_version": 1, "event": "setup", "player_id": "jugador_1", "width": 1280, "height": 720,
        "upper_arm_px": 230.0, "trunk_px": None, "throws": 2,
    }
    for line, rec in zip(lines[1:], recs):
        assert set(line) == {"schema_version", "event", "throw_id", "player_id", "metrics", "pose_key", "impact",
                             "marked_good"}
        assert line["schema_version"] == 1 and line["event"] == "throw" and line["throw_id"] == rec.throw_id
        assert line["metrics"]["trunk_drift"] is None  # NaN → null
        assert set(line["pose_key"]) == {"aim", "backswing", "release"}
    assert lines[1]["impact"] is None and lines[1]["marked_good"] is False
    assert lines[2]["impact"]["throw_id"] == "sc-7" and lines[2]["marked_good"] is True


def test_write_replaces_previous_baseline_atomically(tmp_path, monkeypatch):
    path = tmp_path / "jugador_1.jsonl"
    write_baseline(path, "jugador_1", setup(), [record(0)])
    write_baseline(path, "jugador_1", setup(arm=240.0), [record(5), record(6)])
    s, recs = read_baseline(path, "jugador_1")
    assert s["upper_arm_px"] == 240.0 and [r.throw_id for r in recs] == ["s-0005", "s-0006"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["jugador_1.jsonl"]  # sin temporales

    # Un fallo a mitad de escritura no toca la base anterior ni deja temporales.
    before = path.read_bytes()
    real_replace = bl.os.replace
    calls = []

    def failing_replace(src, dst):
        calls.append((Path(src), Path(dst)))
        assert Path(src).parent == path.parent  # el temporal vive en la misma carpeta
        raise OSError("disco lleno")

    monkeypatch.setattr(bl.os, "replace", failing_replace)
    with pytest.raises(OSError):
        write_baseline(path, "jugador_1", setup(arm=999.0), [record(9)])
    monkeypatch.setattr(bl.os, "replace", real_replace)
    assert calls and calls[0][1] == path
    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["jugador_1.jsonl"]


def test_read_missing_file_is_none(tmp_path):
    assert read_baseline(tmp_path / "nadie.jsonl", "jugador_1") is None


def _valid_lines(tmp_path) -> list[dict]:
    path = tmp_path / "ok.jsonl"
    write_baseline(path, "jugador_1", setup(), [record(0, impact=impact()), record(1)])
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def _mutations():
    def setup_line(f):
        def m(lines):
            f(lines[0])
            return lines
        return m

    def throw_line(f):
        def m(lines):
            f(lines[1])
            return lines
        return m

    return {
        "sin_setup": lambda lines: lines[1:],
        "setup_no_es_el_primero": lambda lines: [lines[1], lines[0], lines[2]],
        "otra_schema_version": setup_line(lambda d: d.update(schema_version=2)),
        "otra_schema_version_en_tiro": throw_line(lambda d: d.update(schema_version=2)),
        "otro_jugador": setup_line(lambda d: d.update(player_id="jugador_2")),
        "otro_jugador_en_tiro": throw_line(lambda d: d.update(player_id="jugador_2")),
        "throws_no_cuadra": setup_line(lambda d: d.update(throws=5)),
        "sin_width": setup_line(lambda d: d.pop("width")),
        "width_texto": setup_line(lambda d: d.update(width="1280")),
        "brazo_texto": setup_line(lambda d: d.update(upper_arm_px="230")),
        "tiro_sin_metrics": throw_line(lambda d: d.pop("metrics")),
        "tiro_sin_pose_key": throw_line(lambda d: d.pop("pose_key")),
        "metrics_no_objeto": throw_line(lambda d: d.update(metrics=[1, 2])),
        "metrica_texto": throw_line(lambda d: d["metrics"].update(elbow_drift="x")),
        "pose_no_3x2": throw_line(lambda d: d["pose_key"].update(aim=[[0, 0], [1, 1]])),
        "pose_sin_release": throw_line(lambda d: d["pose_key"].pop("release")),
        "pose_texto": throw_line(lambda d: d["pose_key"]["aim"][0].__setitem__(0, "a")),
        "impacto_incompleto": throw_line(lambda d: d["impact"].pop("sector")),
        "impacto_no_objeto": throw_line(lambda d: d.update(impact=3)),
        "marked_good_no_bool": throw_line(lambda d: d.update(marked_good=1)),
        "tiro_sin_throw_id": throw_line(lambda d: d.pop("throw_id")),
        "evento_desconocido": throw_line(lambda d: d.update(event="otro")),
        "linea_no_objeto": lambda lines: [lines[0], [1, 2], lines[2]],
    }


@pytest.mark.parametrize("name", sorted(_mutations()))
def test_read_invalid_format_is_value_error(tmp_path, name):
    lines = _mutations()[name](_valid_lines(tmp_path))
    path = tmp_path / "jugador_1.jsonl"
    path.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    with pytest.raises(ValueError) as exc:
        read_baseline(path, "jugador_1")
    assert str(exc.value)


@pytest.mark.parametrize(
    "content",
    [b"", b"{no es json\n", b"\xff\xfe{}\n"],
)
def test_read_unparsable_file_is_value_error(tmp_path, content):
    path = tmp_path / "jugador_1.jsonl"
    path.write_bytes(content)
    with pytest.raises(ValueError):
        read_baseline(path, "jugador_1")


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
def test_read_rejects_non_json_constants_in_an_otherwise_valid_file(tmp_path, literal):
    """JSON estricto: una línea `setup` válida en todo lo demás, pero con `NaN` literal, no se acepta."""
    path = tmp_path / "jugador_1.jsonl"
    line = (
        '{"schema_version": 1, "event": "setup", "player_id": "jugador_1", "width": 1280, "height": 720, '
        f'"upper_arm_px": {literal}, "trunk_px": 280.0, "throws": 0}}\n'
    )
    path.write_text(line, encoding="utf-8")
    with pytest.raises(ValueError, match="constante no JSON"):
        read_baseline(path, "jugador_1")
    path.write_text(line.replace(literal, "null"), encoding="utf-8")  # el mismo archivo con null sí vale
    setup, recs = read_baseline(path, "jugador_1")
    assert math.isnan(setup["upper_arm_px"]) and recs == []


def test_read_unreadable_path_is_value_error(tmp_path):
    (tmp_path / "jugador_1.jsonl").mkdir()  # existe pero no es un archivo
    with pytest.raises(ValueError):
        read_baseline(tmp_path / "jugador_1.jsonl", "jugador_1")


def test_read_wrong_player_is_value_error(tmp_path):
    path = tmp_path / "jugador_1.jsonl"
    write_baseline(path, "jugador_1", setup(), [record(0)])
    with pytest.raises(ValueError):
        read_baseline(path, "jugador_2")


def test_read_restores_null_pose_and_metrics_as_nan(tmp_path):
    pk = PoseKey(np.full((3, 2), np.nan), np.zeros((3, 2)), np.ones((3, 2)))
    rec = replace(record(0), pose_key=pk, metrics={"elbow_drift": float("nan")})
    path = tmp_path / "jugador_1.jsonl"
    write_baseline(path, "jugador_1", setup(), [rec])
    _, (got,) = read_baseline(path, "jugador_1")
    assert math.isnan(got.metrics["elbow_drift"])
    assert np.isnan(got.pose_key.aim).all() and got.pose_key.aim.dtype == np.float64


# --- base en curso ----------------------------------------------------------------------------------


def test_baseline_recording_counts_and_closes_at_target():
    rec = BaselineRecording("jugador_2")
    assert rec.player_id == "jugador_2" and rec.count == 0 and not rec.enough and not rec.complete
    for i in range(BASELINE_MIN):
        rec.add(f"t{i}", setup(arm=200.0 + i))
    assert rec.count == 15 and rec.enough and not rec.complete
    for i in range(BASELINE_MIN, BASELINE_TARGET):
        rec.add(f"t{i}", setup(arm=200.0 + i))
    assert rec.complete and rec.throw_ids == [f"t{i}" for i in range(20)]
    assert median_setup(rec.setups)["upper_arm_px"] == pytest.approx(209.5)
