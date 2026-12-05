"""Pruebas de `python -m coach.replay detector`: emparejamiento marca↔pico y CLI sobre grabaciones."""

from pathlib import Path

import pytest

from coach.config import load_config
from coach.logs import Session
from coach.recording import Recorder, load_recording
from coach.replay import main, run_detector, score_detections
from synthetic import idle_sequence, synthetic_throw

COACH_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = COACH_DIR / "config.toml"
RULES_PATH = COACH_DIR / "rules.toml"
CFG = load_config(CONFIG_PATH)


# --- score_detections: pico en [marca − max_lag_ms, marca + tolerance_ms] ---------------

LAG, TOL = 3000, 300


def score(peaks, marks):
    return score_detections(peaks, marks, max_lag_ms=LAG, tolerance_ms=TOL)


def counts(s):
    return (s["detected"], s["marks"], s["hits"], s["misses"], s["false_positives"])


def test_score_peak_two_seconds_before_mark_is_hit():
    s = score([1000], [3000])
    assert counts(s) == (1, 1, 1, 0, 0)
    assert s["lags_ms"] == [2000] and s["median_lag_ms"] == 2000


def test_score_peak_too_early_is_miss_and_false_positive():
    s = score([1000], [4500])
    assert counts(s) == (1, 1, 0, 1, 1)
    assert s["lags_ms"] == [] and s["median_lag_ms"] is None


def test_score_peak_slightly_after_mark_is_hit():
    s = score([3200], [3000])
    assert counts(s) == (1, 1, 1, 0, 0) and s["lags_ms"] == [-200]


def test_score_window_edges_are_inclusive():
    assert score([0], [3000])["hits"] == 1  # marca − max_lag
    assert score([3300], [3000])["hits"] == 1  # marca + tolerancia
    assert score([-1], [3000])["hits"] == 0
    assert score([3301], [3000])["hits"] == 0


def test_score_two_peaks_in_one_window_earliest_is_hit():
    s = score([1000, 2500], [3000])
    assert counts(s) == (2, 1, 1, 0, 1)
    assert s["pairs"] == [(3000, 1000)] and s["lags_ms"] == [2000]


def test_score_two_marks_sharing_one_peak():
    s = score([1000], [2000, 2300])  # p. ej. una doble pulsación de L
    assert counts(s) == (1, 2, 1, 1, 0)
    assert s["pairs"] == [(2000, 1000)]


def test_score_unsorted_inputs():
    s = score([9000, 1000], [10000, 2000])
    assert counts(s) == (2, 2, 2, 0, 0)
    assert s["pairs"] == [(2000, 1000), (10000, 9000)] and s["lags_ms"] == [1000, 1000]
    assert s["median_lag_ms"] == 1000


def test_score_sequence_of_throws_every_five_seconds():
    peaks = [1000, 6000, 11000, 16000]
    marks = [2900, 8100, 17200]  # el tercer lanzamiento sin marca; el cuarto con 1,2 s de retraso
    s = score(peaks, marks)
    assert counts(s) == (4, 3, 3, 0, 1)
    assert s["lags_ms"] == [1900, 2100, 1200] and s["median_lag_ms"] == 1900


def test_score_no_marks_all_false_positives():
    assert counts(score([100, 5000, 9000], [])) == (3, 0, 0, 0, 3)


def test_score_no_detections_all_misses():
    assert counts(score([], [100, 5000])) == (0, 2, 0, 2, 0)


# --- run_detector y CLI ----------------------------------------------------------


def test_run_detector_finds_each_synthetic_throw():
    a = synthetic_throw(jitter_px=1.0, seed=1)
    b = synthetic_throw(jitter_px=1.0, seed=2, t0_ms=a.frames[-1].t_capture_ms + 33)
    peaks = run_detector(a.frames + b.frames, CFG)
    assert len(peaks) == 2
    assert abs(peaks[0] - a.peak_t_ms) <= 34 and abs(peaks[1] - b.peak_t_ms) <= 34


def write_recording(tmp_path: Path, frames, marks) -> Path:
    """Graba con el Recorder y la Session reales (ida y vuelta por disco)."""
    session = Session(tmp_path / "logs", CONFIG_PATH, RULES_PATH)
    rec = Recorder(session)
    rec.toggle(player_id="jugador_1")
    for f in frames:
        rec.add(f)
    for m in marks:
        rec.mark(m)
    rec.toggle()
    session.close()
    return session.dir / "recording.jsonl"


def test_cli_detector_on_recorded_file(tmp_path, capsys):
    a = synthetic_throw(jitter_px=1.0, seed=1)
    b = synthetic_throw(jitter_px=1.0, seed=2, t0_ms=a.frames[-1].t_capture_ms + 33)
    idle = idle_sequence(5.0, t0_ms=b.frames[-1].t_capture_ms + 33)
    frames = a.frames + b.frames + idle
    peaks = run_detector(frames, CFG)
    assert len(peaks) == 2
    # Marca del primer lanzamiento 1,8 s después de su pico; el segundo sin marca (falso positivo);
    # una marca en el reposo, a más de 3 s del segundo pico (omitida).
    marks = [peaks[0] + 1800, idle[90].t_capture_ms]
    assert marks[1] - peaks[1] > 3000
    path = write_recording(tmp_path, frames, marks)

    loaded, loaded_marks = load_recording(path)
    assert loaded_marks == marks
    assert run_detector(loaded, CFG) == peaks  # el detector es reproducible desde recording.jsonl

    assert main(["detector", str(path), "--config", str(CONFIG_PATH)]) == 0
    out = capsys.readouterr().out
    assert "recording.jsonl" in out
    assert "pico en [marca − 3000, marca + 300] ms" in out
    assert f"frames: {len(frames)}" in out
    assert "detectados: 2" in out and "marcas: 2" in out
    assert "aciertos: 1" in out
    assert "omitidas (marcas sin detección): 1" in out
    assert "falsos positivos: 1" in out
    assert "retrasos marca − pico (ms): +1800 · mediana +1800" in out


def test_cli_window_options_and_several_files(tmp_path, capsys):
    a = synthetic_throw()
    peak = run_detector(a.frames, CFG)[0]
    p1 = write_recording(tmp_path / "uno", a.frames, [peak + 3500])
    p2 = write_recording(tmp_path / "dos", idle_sequence(4.0), [])
    assert main(["detector", str(p1), str(p2)]) == 0  # config por defecto
    out = capsys.readouterr().out
    assert "aciertos: 0" in out  # 3500 ms > max_lag por defecto (3000)
    assert out.count("recording.jsonl") >= 2
    assert "total" in out
    assert main(["detector", str(p1), "--max-lag-ms", "4000"]) == 0
    out = capsys.readouterr().out
    assert "aciertos: 1" in out and "+3500" in out and "marca − 4000" in out
    p3 = write_recording(tmp_path / "tres", a.frames, [peak - 500])  # pico 500 ms DESPUÉS de la marca
    assert main(["detector", str(p3)]) == 0
    assert "aciertos: 0" in capsys.readouterr().out
    assert main(["detector", str(p3), "--tolerance-ms", "600"]) == 0
    out = capsys.readouterr().out
    assert "aciertos: 1" in out and "-500" in out and "marca + 600" in out


def no_traceback_one_line(err: str) -> bool:
    lines = [ln for ln in err.splitlines() if ln.strip()]
    return len(lines) == 1 and "Traceback" not in err


def test_cli_unreadable_file_reports_and_fails(tmp_path, capsys):
    bad = tmp_path / "roto.jsonl"
    bad.write_text("no es json\n", encoding="utf-8")
    assert main(["detector", str(bad)]) == 1
    err = capsys.readouterr().err
    assert "roto.jsonl" in err and no_traceback_one_line(err)


def test_cli_missing_recording_file(tmp_path, capsys):
    assert main(["detector", str(tmp_path / "no_existe.jsonl")]) != 0
    err = capsys.readouterr().err
    assert "no_existe.jsonl" in err and no_traceback_one_line(err)


def test_cli_empty_recording_is_not_a_pass(tmp_path, capsys):
    empty = write_recording(tmp_path / "vacia", [], [])
    good = write_recording(tmp_path / "buena", idle_sequence(2.0), [])
    assert main(["detector", str(empty), str(good)]) == 1
    captured = capsys.readouterr()
    assert no_traceback_one_line(captured.err) and "sin frames" in captured.err
    assert str(good) in captured.out  # los demás archivos se procesan igual


def test_cli_missing_config_file(tmp_path, capsys):
    rec = write_recording(tmp_path, idle_sequence(1.0), [])
    assert main(["detector", str(rec), "--config", str(tmp_path / "no.toml")]) != 0
    err = capsys.readouterr().err
    assert "no.toml" in err and no_traceback_one_line(err)


def test_cli_config_without_required_key(tmp_path, capsys):
    # Un config.snapshot.toml de una sesión antigua no tiene las claves nuevas del detector.
    rec = write_recording(tmp_path, idle_sequence(1.0), [])
    old = tmp_path / "config.snapshot.toml"
    text = CONFIG_PATH.read_text(encoding="utf-8")
    kept = [ln for ln in text.splitlines() if not ln.startswith("elbow_min_dip_deg")]
    old.write_text("\n".join(kept), encoding="utf-8")
    assert main(["detector", str(rec), "--config", str(old)]) != 0
    captured = capsys.readouterr()
    assert "elbow_min_dip_deg" in captured.err and no_traceback_one_line(captured.err)
    assert captured.out == ""


def test_cli_requires_subcommand():
    with pytest.raises(SystemExit):
        main([])
