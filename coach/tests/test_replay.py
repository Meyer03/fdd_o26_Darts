"""Pruebas de `python -m coach.replay`.

- `detector`: emparejamiento marca↔pico y CLI sobre grabaciones.
- `throws` (Tarea 13): recálculo de cada lanzamiento de una sesión con sus instantáneas, sobre la sesión
  sintética de `session_fixture.py` y el fixture `fixtures/session_synthetic/` (C5).
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from coach import app as app_mod
from coach import replay as replay_mod
from coach.config import load_config
from coach.logs import Session
from coach.recording import Recorder, load_recording
from coach.replay import ReplayInputError, main, replay_throws, run_detector, score_detections
import session_fixture
from session_fixture import SessionRig, build_session, snapshot_sources
from synthetic import idle_sequence, synthetic_throw
from test_app_evaluate import PEAK_OFFSET_MS
from test_app_impacts import dart

COACH_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = COACH_DIR / "config.toml"
RULES_PATH = COACH_DIR / "rules.toml"
FIXTURE_DIR = COACH_DIR / "tests" / "fixtures" / "session_synthetic"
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


# --- replay throws: ayudantes ----------------------------------------------------------------------


def read_jsonl(path: Path) -> list[dict]:
    """JSON estricto: NaN/Infinity no valen."""
    def no_constants(name):
        raise ValueError(f"constante no JSON: {name}")

    return [json.loads(ln, parse_constant=no_constants) for ln in path.read_text(encoding="utf-8").splitlines()]


def write_jsonl(path: Path, lines: list[dict]) -> None:
    text = "".join(json.dumps(x, ensure_ascii=False, allow_nan=False) + "\n" for x in lines)
    path.write_text(text, encoding="utf-8")


def evaluable_throws(session_dir: Path) -> list[dict]:
    """Las líneas `throw` que el replay debe recalcular, contadas sin pasar por `coach.replay`."""
    lines = read_jsonl(session_dir / "throws.jsonl")
    return [x for x in lines if x["event"] == "throw" and x["evaluation_exception"] is False]


def copy_fixture(tmp_path: Path) -> Path:
    return Path(shutil.copytree(FIXTURE_DIR, tmp_path / "sesion"))


def last_line(out: str) -> str:
    return out.splitlines()[-1]


def assert_clean(text: str) -> None:
    assert "Traceback" not in text and "error" not in text.lower()


def diff_lines(out: str, throw_id: str) -> list[str]:
    return [ln for ln in out.splitlines() if throw_id in ln]


# --- replay throws: los dos tests del plan -----------------------------------------------------------


def test_replay_matches_live_session(tmp_path, capsys):
    session_dir = build_session(tmp_path)
    n = len(evaluable_throws(session_dir))
    assert n > 0
    capsys.readouterr()  # lo que imprimió la app al construir la sesión
    assert main(["throws", str(session_dir)]) == 0
    captured = capsys.readouterr()
    assert last_line(captured.out) == f"idénticos {n}/{n}"
    assert captured.out.count("\n") == 1  # sin diferencias ni omitidos: solo el resumen
    assert_clean(captured.out + captured.err)


def test_replay_uses_snapshot_not_current_config(tmp_path, capsys, monkeypatch):
    work = tmp_path / "work"
    session_dir = build_session(work)
    n = len(evaluable_throws(session_dir))
    cfg_copy, rules_copy = snapshot_sources(work)
    cfg_text = cfg_copy.read_text(encoding="utf-8")
    rules_text = rules_copy.read_text(encoding="utf-8")
    for old in ("noise_floor_multiplier = 2.0", "min_visibility = 0.5"):
        assert old in cfg_text
    assert 'observation = "Tu codo bajó antes de soltar"' in rules_text
    # Tras la sesión cambian la config (umbral de regla y compuerta de calidad) y el texto de R1.
    cfg_copy.write_text(
        cfg_text.replace("noise_floor_multiplier = 2.0", "noise_floor_multiplier = 50.0").replace(
            "min_visibility = 0.5", "min_visibility = 0.99"
        ),
        encoding="utf-8",
    )
    rules_copy.write_text(
        rules_text.replace('observation = "Tu codo bajó antes de soltar"', 'observation = "Otro texto para R1"'),
        encoding="utf-8",
    )
    monkeypatch.setattr(replay_mod, "DEFAULT_CONFIG", cfg_copy)  # la única ruta por defecto del módulo
    capsys.readouterr()
    assert main(["throws", str(session_dir)]) == 0
    assert last_line(capsys.readouterr().out) == f"idénticos {n}/{n}"

    # El cambio discrimina: con esos archivos como instantáneas, el recálculo da otra cosa (no solo el hash).
    changed = Path(shutil.copytree(session_dir, tmp_path / "cambiada"))
    shutil.copyfile(cfg_copy, changed / "config.snapshot.toml")
    shutil.copyfile(rules_copy, changed / "rules.snapshot.toml")
    report = replay_throws(changed)
    assert report.total == n and report.identical < n
    fields = {name for d in report.differences for name, _, _ in d.fields}
    assert {"config_hash", "rules_hash"} <= fields
    assert {"kind", "observation"} <= fields  # la compuerta (0,99) deja todo en `no_eval`


# --- replay throws: el fixture del repo (C5) ---------------------------------------------------------


def test_fixture_session_replays_identically_and_covers_cases(capsys):
    lines = read_jsonl(FIXTURE_DIR / "throws.jsonl")
    throws = [x for x in lines if x["event"] == "throw"]
    n = len(evaluable_throws(FIXTURE_DIR))
    assert 8 <= n <= 16
    assert main(["throws", str(FIXTURE_DIR)]) == 0
    captured = capsys.readouterr()
    assert last_line(captured.out) == f"idénticos {n}/{n}" and captured.err == ""

    # (a) los primeros tiros recogen datos
    assert [x["kind"] for x in throws[:3]] == ["collecting"] * 3
    # (b) retro contra la referencia personal `typical`
    assert any(x["reference"]["kind"] == "typical" and x["kind"] == "consistent" for x in throws)
    # (c) R1 activada en modo general
    assert any(x["mode"] == "general" and x["case"] == "general_rule" and x["rule_id"] == "R1" for x in throws)
    # (d) tiros marcados con G y una retro en conflicto
    marked = [x for x in lines if x["event"] == "throw_marked"]
    assert len(marked) >= 3
    (exp,) = [x for x in throws if x["kind"] == "experiment"]
    assert exp["conflict"] is True and exp["conflict_rules"] == ["R1"] and exp["reference"]["kind"] == "marked"
    assert set(exp["reference"]["throw_ids"]) == {m["throw_id"] for m in marked}
    # (e) `no_eval` por la compuerta de calidad (articulación no visible), sin métricas
    gated = [x for x in throws if x["kind"] == "no_eval" and not x["evaluation_exception"]]
    assert gated and all(x["metrics"] is None and x["gate"]["ok"] is False for x in gated)
    assert any(x["gate"]["reason"].startswith("no veo") for x in gated)
    # (f) disparos manuales (Espacio) además de los automáticos
    assert {x["trigger"] for x in throws} == {"auto", "manual"}
    # (g) impactos emparejados por FakeFeed y una referencia `impacts`
    impacts = [x for x in lines if x["event"] == "throw_impact"]
    assert sum(x["impact"] is not None for x in impacts) >= 5
    assert any(x["reference"]["kind"] == "impacts" for x in throws)
    # (h) resúmenes de rendimiento
    diag = read_jsonl(FIXTURE_DIR / "diagnostics.jsonl")
    assert any(x["event"] == "perf_summary" for x in diag)

    files = sorted(p.name for p in FIXTURE_DIR.iterdir())
    assert files == ["config.snapshot.toml", "diagnostics.jsonl", "rules.snapshot.toml", "throws.jsonl"]
    assert sum(p.stat().st_size for p in FIXTURE_DIR.iterdir()) < 2_000_000
    home = str(Path.home())
    assert all(home not in p.read_text(encoding="utf-8") for p in FIXTURE_DIR.iterdir())


# --- replay throws: diferencias ----------------------------------------------------------------------


def _first(throws):
    return next(x for x in throws if x["throw_number"] == 1)


def _typical(throws):
    return next(x for x in throws if x["reference"]["kind"] == "typical" and x["kind"] == "consistent")


def _rule(throws):
    return next(x for x in throws if x["case"] == "general_rule" and x["reference"]["kind"] == "typical")


def _conflict(throws):
    return next(x for x in throws if x["conflict"] is True)


def _gated(throws):
    return next(x for x in throws if x["kind"] == "no_eval" and not x["evaluation_exception"])


def _bump_metric(delta):
    def f(rec):
        rec["metrics"]["elbow_drift"] += delta
    return f


def _set(field, value):
    def f(rec):
        rec[field] = value
    return f


def _bump(container_of, key, delta):
    def f(rec):
        container_of(rec)[key] += delta
    return f


def _shift_reference(rec):
    # La mediana de la referencia se aleja mucho: el tiro deja de ser consistente.
    median = rec["reference"]["median"]
    rec["reference"]["median"] = {k: (v + 1000.0 if v is not None else v) for k, v in median.items()}


def _move_landmark(rec):
    frame = rec["frames"][rec["peak_index"]]
    frame["landmarks"][14][1] += 0.05  # el codo del brazo derecho, 36 px más abajo en la suelta


# (elige el lanzamiento, lo altera, campo que debe nombrar la salida, ¿es el ÚNICO campo distinto?).
# Una entrada por cada campo comparado (`EXACT_FIELDS + TOLERANT_FIELDS` y los hashes en las pruebas de
# instantáneas): si una refactorización deja de comparar uno, su caso da `idénticos N/N` y falla.
DIFFERENCE_CASES = {
    # decisión y texto (exactos)
    "observation": (_typical, lambda r: r.update(observation=r["observation"] + " (cambiado)"), "observation", True),
    "suggestion": (_rule, lambda r: r.update(suggestion="Prueba: otra cosa"), "suggestion", True),
    "kind": (_typical, _set("kind", "deviation"), "kind", True),
    "case": (_typical, _set("case", "E_fail_P_fail"), "case", True),
    "mode": (_typical, _set("mode", "hybrid"), "mode", True),
    "rule_id": (_rule, _set("rule_id", "R2"), "rule_id", True),
    "conflict": (_conflict, _set("conflict", False), "conflict", True),
    "conflict_rules_emptied": (_conflict, _set("conflict_rules", []), "conflict_rules", True),
    "conflict_rules_added": (_rule, _set("conflict_rules", ["R1"]), "conflict_rules", True),
    "label": (_typical, _set("label", "Según otra referencia"), "label", True),
    "metric": (_rule, _set("metric", None), "metric", True),
    "joint": (_rule, _set("joint", "shoulder"), "joint", True),
    "target_pose": (_rule, _set("target_pose", "reference"), "target_pose", True),
    "gate_ok": (_gated, lambda r: r["gate"].update(ok=True), "gate", True),
    "gate_reason": (_gated, lambda r: r["gate"].update(reason="no veo tu hombro"), "gate", True),
    "phases": (_typical, _bump(lambda r: r["phases"], "release", 1), "phases", True),
    "evidence_summary": (_rule, lambda r: r.update(evidence_summary=r["evidence_summary"] + " (cambiado)"),
                         "evidence_summary", True),
    "source_ids_shorter": (_rule, lambda r: r.update(source_ids=r["source_ids"][:-1]), "source_ids", True),
    # números con tolerancia 1e-9
    "metric_1e-6": (_typical, _bump_metric(1e-6), "metrics.elbow_drift", True),
    "metric_null": (_typical, lambda r: r["metrics"].update(elbow_drift=None), "metrics.elbow_drift", True),
    "z_1e-6": (_typical, _bump(lambda r: r["z"], "elbow_drift", 1e-6), "z.elbow_drift", True),
    "z_null_to_number": (_first, lambda r: r["z"].update(elbow_drift=0.5), "z.elbow_drift", True),
    "rules_value_1e-6": (_rule, _bump(lambda r: r["rules_evaluated"][0], "value", 1e-6), "rules_evaluated", True),
    "rules_threshold_1e-6": (_rule, _bump(lambda r: r["rules_evaluated"][0], "threshold", 1e-6),
                             "rules_evaluated", True),
    "rules_fired": (_rule, lambda r: r["rules_evaluated"][0].update(fired=False), "rules_evaluated", True),
    "rules_truncated": (_rule, lambda r: r.update(rules_evaluated=r["rules_evaluated"][:-1]), "rules_evaluated", True),
    "rules_reordered": (_rule, lambda r: r.update(rules_evaluated=r["rules_evaluated"][::-1]), "rules_evaluated", True),
    "pose_key_1e-6": (_typical, _bump(lambda r: r["pose_key"]["release"][2], 0, 1e-6), "pose_key", True),
    # entradas: cambian la decisión recalculada
    "reference_median": (_typical, _shift_reference, "kind", False),
    "landmark": (_typical, _move_landmark, "metrics", False),
}


def diff_field_names(out: str, throw_id: str) -> list[str]:
    """Nombres de campo de las líneas `[throw_id] campo: registrado … · recalculado …`."""
    return [ln.split("] ", 1)[1].split(": ", 1)[0] for ln in diff_lines(out, throw_id)]


@pytest.mark.parametrize("case", sorted(DIFFERENCE_CASES))
def test_altered_line_is_reported(tmp_path, capsys, case):
    pick, mutate, field, only = DIFFERENCE_CASES[case]
    session_dir = copy_fixture(tmp_path)
    path = session_dir / "throws.jsonl"
    lines = read_jsonl(path)
    n = len(evaluable_throws(session_dir))
    target = pick([x for x in lines if x["event"] == "throw"])
    mutate(target)
    write_jsonl(path, lines)
    assert main(["throws", str(session_dir)]) == 1
    captured = capsys.readouterr()
    assert last_line(captured.out) == f"idénticos {n - 1}/{n}"
    names = diff_field_names(captured.out, target["throw_id"])
    assert any(name == field or name.startswith(field + ".") for name in names), captured.out
    if only:
        assert names == [field], captured.out
    assert all(ln.startswith(f"[{target['throw_id']}]") for ln in captured.out.splitlines()[:-1])
    assert captured.err == ""
    assert_clean(captured.out)


def test_metric_change_within_tolerance_is_identical(tmp_path, capsys):
    session_dir = copy_fixture(tmp_path)
    path = session_dir / "throws.jsonl"
    lines = read_jsonl(path)
    n = len(evaluable_throws(session_dir))
    _bump_metric(1e-12)(_typical([x for x in lines if x["event"] == "throw"]))
    write_jsonl(path, lines)
    assert main(["throws", str(session_dir)]) == 0
    assert last_line(capsys.readouterr().out) == f"idénticos {n}/{n}"


class PipelineRoto(Exception):
    pass


def test_exception_in_evaluate_counts_as_different_and_continues(tmp_path, capsys, monkeypatch):
    session_dir = copy_fixture(tmp_path)
    throws = evaluable_throws(session_dir)
    n = len(throws)
    bad_number = throws[4]["throw_number"]
    real = replay_mod.evaluate_with_reference

    def flaky(window, reference, ref_metrics, throw_number, *rest):
        if throw_number == bad_number:
            raise PipelineRoto("pipeline roto")
        return real(window, reference, ref_metrics, throw_number, *rest)

    monkeypatch.setattr(replay_mod, "evaluate_with_reference", flaky)
    assert main(["throws", str(session_dir)]) == 1
    captured = capsys.readouterr()
    assert last_line(captured.out) == f"idénticos {n - 1}/{n}"
    (line,) = diff_lines(captured.out, throws[4]["throw_id"])
    assert "excepción" in line and "PipelineRoto" in line and "pipeline roto" in line
    assert_clean(captured.out + captured.err)


# --- replay throws: instantáneas ---------------------------------------------------------------------


SNAPSHOT_CASES = {
    # Cambia el resultado y el hash.
    "config_multiplier": ("config.snapshot.toml", "noise_floor_multiplier = 2.0", "noise_floor_multiplier = 50.0",
                          "config_hash"),
    # No cambia ningún cálculo: lo delata solo el hash.
    "config_font": ("config.snapshot.toml", "font_px = 96", "font_px = 97", "config_hash"),
    "rules_text": ("rules.snapshot.toml", 'observation = "Tu codo bajó antes de soltar"',
                   'observation = "Otro texto para R1"', "rules_hash"),
    # Otra versión de las reglas: cambian `rules_version` (lo que se comprueba aquí) y `rules_hash`.
    "rules_version": ("rules.snapshot.toml", "rules_version = 1", "rules_version = 2", "rules_version"),
}


@pytest.mark.parametrize("case", sorted(SNAPSHOT_CASES))
def test_altered_snapshot_breaks_identity(tmp_path, capsys, case):
    name, old, new, field = SNAPSHOT_CASES[case]
    session_dir = copy_fixture(tmp_path)
    snap = session_dir / name
    text = snap.read_text(encoding="utf-8")
    assert old in text
    snap.write_text(text.replace(old, new), encoding="utf-8")
    n = len(evaluable_throws(session_dir))
    assert main(["throws", str(session_dir)]) == 1
    captured = capsys.readouterr()
    assert last_line(captured.out) == f"idénticos 0/{n}"
    assert f"] {field}:" in captured.out
    assert_clean(captured.out + captured.err)


# --- replay throws: omitidos -------------------------------------------------------------------------


def test_evaluation_exception_marked_and_impact_lines_are_skipped(tmp_path, capsys, monkeypatch):
    rig = SessionRig(tmp_path)
    rig.feed.next = ([dart("s-1", t=PEAK_OFFSET_MS + 500)], [], [])
    real = app_mod.evaluate

    def boom(*a, **k):
        raise RuntimeError("pipeline roto")

    monkeypatch.setattr(app_mod, "evaluate", boom)
    rig.throw(0, jitter_px=1.0, seed=1)
    monkeypatch.setattr(app_mod, "evaluate", real)
    rig.throw(1, jitter_px=1.0, seed=2)
    rig.press("g")
    session_dir = rig.close()
    lines = read_jsonl(session_dir / "throws.jsonl")
    assert [x["evaluation_exception"] for x in lines if x["event"] == "throw"] == [True, False]
    assert {x["event"] for x in lines} == {"throw", "throw_marked", "throw_impact"}
    capsys.readouterr()

    assert main(["throws", str(session_dir)]) == 0
    captured = capsys.readouterr()
    out = captured.out.splitlines()
    assert out[-1] == "idénticos 1/1"
    assert len(out) == 2 and "omitido" in out[0] and "1" in out[0] and "evaluation_exception" in out[0]
    assert_clean(captured.out + captured.err)
    report = replay_throws(session_dir)
    assert (report.total, report.identical, report.skipped) == (1, 1, 1)


# --- replay throws: entradas -------------------------------------------------------------------------


def _remove(name):
    def f(d: Path):
        (d / name).unlink()
    return f


def _overwrite(name, text):
    def f(d: Path):
        (d / name).write_text(text, encoding="utf-8")
    return f


def _replace_in(name, old, new):
    def f(d: Path):
        p = d / name
        text = p.read_text(encoding="utf-8")
        assert old in text
        p.write_text(text.replace(old, new, 1), encoding="utf-8")
    return f


def _drop_line_starting(name, prefix):
    def f(d: Path):
        p = d / name
        kept = [ln for ln in p.read_text(encoding="utf-8").splitlines() if not ln.startswith(prefix)]
        p.write_text("\n".join(kept) + "\n", encoding="utf-8")
    return f


INPUT_CASES = {
    "missing_config": (_remove("config.snapshot.toml"), "config.snapshot.toml"),
    "missing_rules": (_remove("rules.snapshot.toml"), "rules.snapshot.toml"),
    "missing_throws": (_remove("throws.jsonl"), "throws.jsonl"),
    "bad_toml_config": (_overwrite("config.snapshot.toml", "camera = = 1\n"), "config.snapshot.toml"),
    "bad_toml_rules": (_overwrite("rules.snapshot.toml", "rules_version = = 1\n"), "rules.snapshot.toml"),
    "rules_do_not_validate": (_replace_in("rules.snapshot.toml", 'status = "active"', 'status = "activa"'), "activa"),
    "config_without_key": (_drop_line_starting("config.snapshot.toml", "min_frame_fraction"), "min_frame_fraction"),
}


@pytest.mark.parametrize("case", sorted(INPUT_CASES))
def test_unreadable_input_reports_one_line(tmp_path, capsys, case):
    break_it, expected = INPUT_CASES[case]
    session_dir = copy_fixture(tmp_path)
    break_it(session_dir)
    assert main(["throws", str(session_dir)]) == 1
    captured = capsys.readouterr()
    assert no_traceback_one_line(captured.err) and captured.err.startswith("[replay] ")
    assert expected in captured.err and captured.out == ""
    assert_clean(captured.err)
    with pytest.raises(ReplayInputError):
        replay_throws(session_dir)


def test_missing_session_dir(tmp_path, capsys):
    missing = tmp_path / "no_existe"
    assert main(["throws", str(missing)]) == 1
    captured = capsys.readouterr()
    assert no_traceback_one_line(captured.err) and "no_existe" in captured.err and captured.out == ""
    with pytest.raises(ReplayInputError) as exc:
        replay_throws(missing)
    assert isinstance(exc.value, ValueError)


def test_truncated_last_line_is_reported_and_the_rest_evaluated(tmp_path, capsys):
    session_dir = copy_fixture(tmp_path)
    path = session_dir / "throws.jsonl"
    n_lines = len(path.read_text(encoding="utf-8").splitlines())
    n = len(evaluable_throws(session_dir))
    with open(path, "a", encoding="utf-8") as f:
        f.write('{"event": "throw", "throw_id": "x-0099", "fra')  # la app se cortó a mitad de línea
    assert main(["throws", str(session_dir)]) == 1
    captured = capsys.readouterr()
    assert last_line(captured.out) == f"idénticos {n}/{n}"
    assert no_traceback_one_line(captured.err) and f"línea {n_lines + 1}" in captured.err
    assert_clean(captured.out + captured.err)
    report = replay_throws(session_dir)
    assert [num for num, _ in report.unreadable] == [n_lines + 1]


def test_throw_line_without_needed_field_is_reported(tmp_path, capsys):
    session_dir = copy_fixture(tmp_path)
    path = session_dir / "throws.jsonl"
    lines = read_jsonl(path)
    n = len(evaluable_throws(session_dir))
    k = next(i for i, x in enumerate(lines) if x["event"] == "throw" and x["throw_number"] == 2)
    del lines[k]["frames"]
    write_jsonl(path, lines)
    assert main(["throws", str(session_dir)]) == 1
    captured = capsys.readouterr()
    assert last_line(captured.out) == f"idénticos {n - 1}/{n - 1}"  # no cuenta: no se pudo evaluar
    assert no_traceback_one_line(captured.err)
    assert f"línea {k + 1}" in captured.err and "frames" in captured.err
    assert_clean(captured.out + captured.err)


def test_session_without_evaluable_throws_is_not_a_pass(tmp_path, capsys):
    session_dir = copy_fixture(tmp_path)
    path = session_dir / "throws.jsonl"
    write_jsonl(path, [x for x in read_jsonl(path) if x["event"] != "throw"])
    assert main(["throws", str(session_dir)]) == 1
    captured = capsys.readouterr()
    assert last_line(captured.out) == "idénticos 0/0"
    assert no_traceback_one_line(captured.err) and "evaluables" in captured.err
    assert_clean(captured.out + captured.err)


# --- replay throws: solo lee y la API no imprime -------------------------------------------------------


def test_replay_throws_only_reads(tmp_path, capsys):
    session_dir = copy_fixture(tmp_path)
    before = {p.name: p.read_bytes() for p in session_dir.iterdir()}
    assert main(["throws", str(session_dir)]) == 0
    replay_throws(session_dir)
    assert {p.name: p.read_bytes() for p in session_dir.iterdir()} == before


def test_replay_throws_returns_report_without_printing(capsys):
    n = len(evaluable_throws(FIXTURE_DIR))
    report = replay_throws(FIXTURE_DIR)
    assert (report.total, report.identical, report.skipped) == (n, n, 0)
    assert report.differences == () and report.unreadable == ()
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""


# --- replay throws: valores `null` de entrada (ronda 1, M1) ------------------------------------------


def test_null_landmark_not_used_by_the_evaluation_keeps_identity(tmp_path, capsys):
    """La nariz a `null` en todos los frames (se lee como NaN): la evaluación no la usa, sigue N/N."""
    session_dir = copy_fixture(tmp_path)
    path = session_dir / "throws.jsonl"
    lines = read_jsonl(path)
    n = len(evaluable_throws(session_dir))
    target = _typical([x for x in lines if x["event"] == "throw"])
    for frame in target["frames"]:
        frame["landmarks"][0] = [None] * 5
    write_jsonl(path, lines)
    assert main(["throws", str(session_dir)]) == 0
    assert last_line(capsys.readouterr().out) == f"idénticos {n}/{n}"


def test_frame_without_pose_written_by_the_app_replays_as_nan(tmp_path, capsys):
    """Un frame sin pose dentro de la ventana: la app lo registra como `null` y el replay lo lee como NaN.

    Leído como 0.0 (el punto (0, 0) de la imagen) el resultado cambia: la misma línea con esos `null`
    cambiados por 0.0 ya no es idéntica.
    """
    rig = SessionRig(tmp_path / "work")
    t_missing = 3 * session_fixture.THROW_GAP_MS + 667  # un frame del apuntado del cuarto lanzamiento
    rig.pose.none_at = {t_missing}
    for k in range(4):
        rig.throw(k, jitter_px=1.0, seed=50 + k)
    session_dir = rig.close()
    capsys.readouterr()
    lines = read_jsonl(session_dir / "throws.jsonl")
    throws = [x for x in lines if x["event"] == "throw"]
    assert len(throws) == 4 and throws[3]["reference"]["kind"] == "typical"
    (missing,) = [f for f in throws[3]["frames"] if f["t_capture_ms"] == t_missing]
    assert all(v is None for row in missing["landmarks"] for v in row)
    assert throws[3]["gate"]["ok"] is True and throws[3]["metrics"] is not None
    assert main(["throws", str(session_dir)]) == 0
    assert last_line(capsys.readouterr().out) == "idénticos 4/4"

    as_zero = Path(shutil.copytree(session_dir, tmp_path / "ceros"))
    for x in throws:
        for f in x["frames"]:
            f["landmarks"] = [[0.0 if v is None else v for v in row] for row in f["landmarks"]]
    write_jsonl(as_zero / "throws.jsonl", lines)
    report = replay_throws(as_zero)
    assert report.total == 4 and report.identical == 3
    assert [d.throw_id for d in report.differences] == [throws[3]["throw_id"]]


# --- replay throws: más entradas (ronda 1, M5) -------------------------------------------------------


@pytest.mark.parametrize("constant", [float("nan"), float("inf")])
def test_line_with_nan_or_infinity_literal_is_unreadable(tmp_path, capsys, constant):
    session_dir = copy_fixture(tmp_path)
    path = session_dir / "throws.jsonl"
    lines = read_jsonl(path)
    n = len(evaluable_throws(session_dir))
    k = next(i for i, x in enumerate(lines) if x["event"] == "throw" and x["throw_number"] == 4)
    lines[k]["metrics"]["elbow_drift"] = constant
    text = [json.dumps(x, ensure_ascii=False) for x in lines]  # allow_nan: escribe NaN / Infinity
    assert "NaN" in text[k] or "Infinity" in text[k]
    path.write_text("\n".join(text) + "\n", encoding="utf-8")
    assert main(["throws", str(session_dir)]) == 1
    captured = capsys.readouterr()
    assert last_line(captured.out) == f"idénticos {n - 1}/{n - 1}"  # la línea no cuenta en N
    assert no_traceback_one_line(captured.err) and f"línea {k + 1}" in captured.err
    assert "no es JSON válido" in captured.err
    assert_clean(captured.out + captured.err)


def test_line_without_event_is_reported_not_skipped(tmp_path, capsys):
    session_dir = copy_fixture(tmp_path)
    path = session_dir / "throws.jsonl"
    lines = read_jsonl(path)
    n = len(evaluable_throws(session_dir))
    k = next(i for i, x in enumerate(lines) if x["event"] == "throw" and x["throw_number"] == 4)
    del lines[k]["event"]
    write_jsonl(path, lines)
    assert main(["throws", str(session_dir)]) == 1
    captured = capsys.readouterr()
    assert last_line(captured.out) == f"idénticos {n - 1}/{n - 1}"
    assert no_traceback_one_line(captured.err) and f"línea {k + 1}" in captured.err and "'event'" in captured.err
    assert_clean(captured.out + captured.err)


def test_session_without_noise_floor_replays_identically(tmp_path, capsys, monkeypatch):
    """Sin `baselines/noise_floor.json` la app escribe `noise_floor: {}`: ninguna regla se evalúa."""
    monkeypatch.setattr(session_fixture, "FLOOR", {})
    rig = SessionRig(tmp_path / "work")
    for k in range(4):
        rig.throw(k, jitter_px=1.0, seed=60 + k)
    rig.throw(4, upper_arm_drop_deg=20.0, jitter_px=1.0, seed=64)
    session_dir = rig.close()
    capsys.readouterr()
    throws = evaluable_throws(session_dir)
    assert len(throws) == 5 and all(x["noise_floor"] == {} for x in throws)
    assert not any(r["evaluated"] for x in throws for r in x["rules_evaluated"])
    assert main(["throws", str(session_dir)]) == 0
    assert last_line(capsys.readouterr().out) == "idénticos 5/5"


class WideRig(SessionRig):
    """Cámara de 960×720 (4:3): los landmarks normalizados pasan a otros píxeles que con 1280×720."""

    def frame_step(self, t):
        self.clock.t = t
        self.capture.frames.append((np.zeros((720, 960, 3), dtype=np.uint8), t))
        return self.app.step()


def test_session_at_another_resolution_replays_identically(tmp_path, capsys):
    rig = WideRig(tmp_path / "work")
    for k in range(4):
        rig.throw(k, jitter_px=1.0, seed=70 + k)
    session_dir = rig.close()
    capsys.readouterr()
    throws = evaluable_throws(session_dir)
    assert len(throws) == 4 and all((x["width"], x["height"]) == (960, 720) for x in throws)
    assert all(x["metrics"] is not None for x in throws)
    assert main(["throws", str(session_dir)]) == 0
    assert last_line(capsys.readouterr().out) == "idénticos 4/4"
