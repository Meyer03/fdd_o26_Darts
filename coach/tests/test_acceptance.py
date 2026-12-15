"""Aceptación de una sesión: `summarize`, veredictos y `scripts/acceptance.py` (spec §13, tarea 14)."""

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

COACH_DIR = Path(__file__).resolve().parents[1]
SCRIPT = COACH_DIR / "scripts" / "acceptance.py"
FIXTURE = COACH_DIR / "tests" / "fixtures" / "session_synthetic"

spec = importlib.util.spec_from_file_location("acceptance_script", SCRIPT)
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


# --- ayudas para armar sesiones mínimas en tmp_path ---


def jl(*records) -> str:
    return "".join(json.dumps(r) + "\n" for r in records)


def perf(fps) -> dict:
    return {"event": "perf_summary", "fps": fps}


def good_throw(tid, trigger="auto", ms=500, **over) -> dict:
    rec = {
        "event": "throw", "throw_id": tid, "throw_number": 1, "player_id": "jugador_1", "trigger": trigger,
        "mode": "general", "case": "general_collecting", "kind": "collecting", "rule_id": None,
        "source_ids": [], "evidence_summary": "", "reference": {"kind": "none"},
        "evaluation_exception": False, "release_to_display_ms": ms,
    }
    rec.update(over)
    return rec


def impact(tid, matched=True, **over) -> dict:
    rec = {
        "event": "throw_impact", "throw_id": tid, "scoring_throw_id": "s-" + str(tid) if matched else None,
        "impact": {"player": "jugador_1", "sector": "T20", "points": 60, "position_source": "detected"}
        if matched else None,
        "dt_ms": 500 if matched else None, "reason": None if matched else "window_expired",
    }
    rec.update(over)
    return rec


def make_session(root: Path, diag=(), throws=(), name="sesion") -> Path:
    d = root / name
    d.mkdir()
    (d / "diagnostics.jsonl").write_text(diag if isinstance(diag, str) else jl(*diag), encoding="utf-8")
    (d / "throws.jsonl").write_text(throws if isinstance(throws, str) else jl(*throws), encoding="utf-8")
    return d


def sha(folder: Path) -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir())}


def copy_fixture(tmp_path: Path) -> Path:
    dest = tmp_path / "copia"
    shutil.copytree(FIXTURE, dest)
    return dest


def throws_with_ids(n, **over):
    return [good_throw(f"t{i}", **over) for i in range(n)]


# --- percentil ---
# n=60/p95 es el caso que distingue un techo en coma flotante `ceil(p * 0.01 * n)` (da la 58.ª); con
# `ceil(p / 100 * n)` no hay diferencia para n pequeños, así que 30/p10 solo documenta el ejemplo del brief.


@pytest.mark.parametrize(
    "n,p,expected_pos",
    [(8, 10, 1), (30, 10, 3), (11, 95, 11), (20, 95, 19), (40, 95, 38), (1, 10, 1), (1, 95, 1), (60, 95, 57)],
)
def test_percentile_nearest_rank_examples(n, p, expected_pos):
    samples = [float(i) for i in range(n, 0, -1)]  # desordenadas: n..1
    assert script.percentile(samples, p) == expected_pos


def test_percentile_does_not_interpolate():
    assert script.percentile([10, 20], 95) == 20
    assert script.percentile([10, 20], 10) == 10
    assert script.percentile([1, 2, 3, 4], 10) == 1


# --- fixture ---


def test_summarize_synthetic_session():
    before = sha(FIXTURE)
    s = script.summarize(FIXTURE)
    assert s["fps_p10"] == 20.0
    assert s["latency_p95_ms"] == 507
    assert s["replay_identical"] is True
    assert s["match_rate"] == pytest.approx(5 / 11)
    assert s["unexplained_feedback"] == 0
    d = s["details"]
    assert d["fps_samples"] == 8
    assert d["latency_samples"] == 9
    assert d["manual_throws"] == 2
    assert d["throws"] == 11
    assert d["matched"] == 5
    assert d["replay_total"] == 11
    assert d["replay_identical_count"] == 11
    assert d["missing_files"] == []
    assert d["impacts_unmatched"] == 0
    assert d["unreadable_lines"] == {"diagnostics.jsonl": 0, "throws.jsonl": 0}
    assert d["unexplained_throw_ids"] == []
    assert len(d["pairs"]) == 11
    assert d["pairs"][0]["matched"] is True and d["pairs"][0]["sector"] == "T20"
    assert d["pairs"][5]["matched"] is False and d["pairs"][5]["reason"] == "window_expired"
    assert sha(FIXTURE) == before


# --- fps_p10 ---


def test_fps_without_perf_summary_is_none(tmp_path):
    d = make_session(tmp_path, diag=[{"event": "camera_info"}], throws=[])
    s = script.summarize(d)
    assert s["fps_p10"] is None and s["details"]["fps_samples"] == 0


def test_fps_missing_file_is_none_and_listed(tmp_path):
    d = make_session(tmp_path)
    (d / "diagnostics.jsonl").unlink()
    s = script.summarize(d)
    assert s["fps_p10"] is None
    assert s["details"]["missing_files"] == ["diagnostics.jsonl"]


def test_fps_null_is_not_a_sample_but_zero_is(tmp_path):
    d = make_session(tmp_path, diag=[perf(None), perf(30.0), perf(True), perf("25"), perf(float("nan"))])
    s = script.summarize(d)
    assert s["details"]["fps_samples"] == 1 and s["fps_p10"] == 30.0
    d2 = make_session(tmp_path, diag=[perf(0.0), perf(30.0)], name="otra")
    assert script.summarize(d2)["fps_p10"] == 0.0


def test_fps_threshold_exact(tmp_path):
    ok = script.summarize(make_session(tmp_path, diag=[perf(25.0)], name="a"))
    bad = script.summarize(make_session(tmp_path, diag=[perf(24.99)], name="b"))
    assert script.verdicts(ok)[0].passed is True
    assert script.verdicts(bad)[0].passed is False
    assert script.verdicts(ok)[0].number == 2


# --- latencia ---


def test_latency_without_throws_is_none(tmp_path):
    s = script.summarize(make_session(tmp_path))
    assert s["latency_p95_ms"] is None


def test_latency_only_manual_is_none(tmp_path):
    d = make_session(tmp_path, throws=[good_throw("a", "manual", 300), good_throw("b", "manual", 400)])
    s = script.summarize(d)
    assert s["latency_p95_ms"] is None and s["details"]["manual_throws"] == 2


def test_latency_manual_does_not_change_p95(tmp_path):
    autos = [good_throw(f"a{i}", ms=500) for i in range(5)]
    d = make_session(tmp_path, throws=autos + [good_throw("m", "manual", 99999)])
    s = script.summarize(d)
    assert s["latency_p95_ms"] == 500 and s["details"]["latency_samples"] == 5


def test_latency_includes_no_eval_and_exception(tmp_path):
    th = [
        good_throw("a", ms=100),
        good_throw("b", ms=2000, mode=None, case="no_eval", kind="no_eval", evaluation_exception=True),
    ]
    s = script.summarize(make_session(tmp_path, throws=th))
    assert s["latency_p95_ms"] == 2000 and s["details"]["latency_samples"] == 2


def test_latency_threshold_exact(tmp_path):
    ok = script.summarize(make_session(tmp_path, throws=[good_throw("a", ms=1000)], name="a"))
    bad = script.summarize(make_session(tmp_path, throws=[good_throw("a", ms=1001)], name="b"))
    assert script.verdicts(ok)[1].passed is True
    assert script.verdicts(bad)[1].passed is False
    assert script.verdicts(ok)[1].number == 5


# --- replay ---


def test_replay_without_snapshots_is_none_with_message(tmp_path):
    d = make_session(tmp_path, throws=throws_with_ids(2))
    s = script.summarize(d)
    det = s["details"]
    assert s["replay_identical"] is None
    assert isinstance(det["replay_message"], str) and det["replay_message"]
    assert det["replay_total"] is None and det["replay_identical_count"] is None
    assert det["replay_skipped"] is None and det["replay_unreadable"] is None


def test_replay_missing_folder_is_none(tmp_path):
    s = script.summarize(tmp_path / "no_existe")
    assert s["replay_identical"] is None
    assert s["details"]["missing_files"] == ["diagnostics.jsonl", "throws.jsonl"]
    assert s["fps_p10"] is None and s["match_rate"] is None


def test_replay_changed_feedback_text_is_false(tmp_path):
    d = copy_fixture(tmp_path)
    lines = (d / "throws.jsonl").read_text(encoding="utf-8").splitlines()
    out = []
    changed = False
    for line in lines:
        rec = json.loads(line)
        if rec["event"] == "throw" and rec["throw_number"] == 5:
            rec["evidence_summary"] = rec["evidence_summary"] + " alterado"
            changed = True
        out.append(json.dumps(rec))
    assert changed
    (d / "throws.jsonl").write_text("\n".join(out) + "\n", encoding="utf-8")
    s = script.summarize(d)
    assert s["replay_identical"] is False
    assert s["details"]["replay_identical_count"] == 10 and s["details"]["replay_total"] == 11


def test_replay_without_throw_lines_is_none(tmp_path):
    d = copy_fixture(tmp_path)
    lines = (d / "throws.jsonl").read_text(encoding="utf-8").splitlines()
    kept = [x for x in lines if json.loads(x)["event"] != "throw"]
    (d / "throws.jsonl").write_text("\n".join(kept) + "\n", encoding="utf-8")
    s = script.summarize(d)
    assert s["replay_identical"] is None
    assert s["details"]["replay_total"] == 0 and s["details"]["replay_message"] is None


def test_replay_broken_line_is_false(tmp_path):
    d = copy_fixture(tmp_path)
    with open(d / "throws.jsonl", "a", encoding="utf-8") as f:
        f.write("{esto no es json\n")
    s = script.summarize(d)
    assert s["replay_identical"] is False
    assert s["details"]["replay_unreadable"] == 1
    assert s["details"]["unreadable_lines"]["throws.jsonl"] == 1


# --- match_rate ---


def test_match_rate_without_impacts_is_zero(tmp_path):
    s = script.summarize(make_session(tmp_path, throws=throws_with_ids(3)))
    assert s["match_rate"] == 0.0
    assert script.verdicts(s)[3].passed is False
    p = s["details"]["pairs"][0]
    assert p["matched"] is False and p["reason"] is None and p["scoring_throw_id"] is None


def test_match_rate_without_throws_is_none(tmp_path):
    s = script.summarize(make_session(tmp_path, throws=[impact("x")]))
    assert s["match_rate"] is None and s["unexplained_feedback"] is None


def test_match_rate_last_impact_wins_both_ways(tmp_path):
    th = [good_throw("a"), good_throw("b")]
    im = [
        impact("a"), impact("a", matched=False, reason="undone"),  # objeto y luego null: no emparejado
        impact("b", matched=False), impact("b"),  # null y luego objeto: emparejado
    ]
    s = script.summarize(make_session(tmp_path, throws=th + im))
    assert s["details"]["matched"] == 1 and s["match_rate"] == 0.5
    pairs = s["details"]["pairs"]
    assert [p["matched"] for p in pairs] == [False, True]
    assert pairs[0]["reason"] == "undone"


def test_match_rate_orphan_impact_does_not_count(tmp_path):
    s = script.summarize(make_session(tmp_path, throws=[good_throw("a"), impact("zzz")]))
    assert s["match_rate"] == 0.0 and s["details"]["matched"] == 0


def test_match_rate_any_position_source_counts(tmp_path):
    im = impact("a")
    im["impact"]["position_source"] = "manual"
    s = script.summarize(make_session(tmp_path, throws=[good_throw("a"), im]))
    assert s["match_rate"] == 1.0


def test_match_rate_includes_manual_and_exception_in_denominator(tmp_path):
    th = [good_throw("a"), good_throw("b", "manual"), good_throw("c", evaluation_exception=True, mode=None)]
    s = script.summarize(make_session(tmp_path, throws=th + [impact("a")]))
    assert s["details"]["throws"] == 3 and s["details"]["matched"] == 1


@pytest.mark.parametrize("matched,total,passes", [(9, 10, True), (8, 9, False), (27, 30, True), (26, 30, False)])
def test_match_rate_threshold(tmp_path, matched, total, passes):
    th = throws_with_ids(total)
    im = [impact(f"t{i}") for i in range(matched)]
    s = script.summarize(make_session(tmp_path, throws=th + im))
    assert s["details"]["matched"] == matched
    assert script.verdicts(s)[3].passed is passes
    assert script.verdicts(s)[3].number == 8


def test_impacts_unmatched_counted(tmp_path):
    d = make_session(tmp_path, diag=[{"event": "impact_unmatched"}, {"event": "impact_unmatched"}])
    assert script.summarize(d)["details"]["impacts_unmatched"] == 2


# --- unexplained_feedback ---


def unexplained(tmp_path, *throws, name="u"):
    s = script.summarize(make_session(tmp_path, throws=list(throws), name=name))
    return s["unexplained_feedback"], s["details"]["unexplained_throw_ids"]


def rule_throw(tid="r", **over):
    base = dict(kind="rule", case="general_rule", rule_id="R1", source_ids=["dpc"], evidence_summary="texto")
    base.update(over)
    return good_throw(tid, **base)


def test_unexplained_clean_rule_is_zero(tmp_path):
    assert unexplained(tmp_path, rule_throw()) == (0, [])


def test_unexplained_branch_a(tmp_path):
    n, ids = unexplained(tmp_path, good_throw("a", mode=None), name="a")
    assert (n, ids) == (1, ["a"])
    bad_case = good_throw("b")
    del bad_case["case"]
    assert unexplained(tmp_path, bad_case, name="b")[0] == 1
    assert unexplained(tmp_path, good_throw("c", kind=""), name="c")[0] == 1
    assert unexplained(tmp_path, good_throw("d", case=""), name="d")[0] == 1


def test_unexplained_exception_counts(tmp_path):
    t = good_throw("e", mode=None, case="no_eval", kind="no_eval", evaluation_exception=True)
    assert unexplained(tmp_path, t)[0] == 1


def test_unexplained_branch_b(tmp_path):
    assert unexplained(tmp_path, rule_throw(source_ids=[]), name="a")[0] == 1
    assert unexplained(tmp_path, rule_throw(source_ids=["x", ""]), name="b")[0] == 1
    assert unexplained(tmp_path, rule_throw(source_ids="dpc"), name="c")[0] == 1
    assert unexplained(tmp_path, rule_throw(rule_id=None), name="d")[0] == 1
    assert unexplained(tmp_path, rule_throw(rule_id=""), name="e")[0] == 1
    assert unexplained(tmp_path, rule_throw(kind="experiment", evidence_summary=""), name="f")[0] == 1
    assert unexplained(tmp_path, rule_throw(kind="experiment", evidence_summary=None), name="g")[0] == 1


def test_unexplained_rule_id_with_text_demands_sources_even_if_kind_is_corrective(tmp_path):
    t = good_throw("c", kind="corrective", rule_id="R2", source_ids=[], reference={"kind": "typical"})
    assert unexplained(tmp_path, t)[0] == 1


def test_unexplained_branch_c(tmp_path):
    for i, kind in enumerate(("consistent", "deviation", "corrective")):
        assert unexplained(tmp_path, good_throw("x", kind=kind, reference={"kind": "none"}), name=f"n{i}")[0] == 1
        assert unexplained(tmp_path, good_throw("x", kind=kind, reference="typical"), name=f"s{i}")[0] == 1
        for ref in ("typical", "impacts", "marked"):
            t = good_throw("x", kind=kind, reference={"kind": ref})
            assert unexplained(tmp_path, t, name=f"{kind}{ref}")[0] == 0
    t = good_throw("y", kind="deviation")
    del t["reference"]
    assert unexplained(tmp_path, t, name="sinref")[0] == 1


def test_unexplained_collecting_and_gate_no_eval_do_not_count(tmp_path):
    coll = good_throw("c", kind="collecting", reference={"kind": "none"})
    gate = good_throw("g", kind="no_eval", case="no_eval", reference={"kind": "none"})
    ins = good_throw("i", kind="insufficient", reference={"kind": "none"})
    assert unexplained(tmp_path, coll, gate, ins) == (0, [])


def test_unexplained_throw_without_id_is_none_in_list(tmp_path):
    t = good_throw("a", mode=None)
    del t["throw_id"]
    assert unexplained(tmp_path, t) == (1, [None])


# --- lectura de líneas ---


def test_unreadable_lines_are_skipped_and_counted(tmp_path):
    raw = b'{"event": "perf_summary", "fps": 30.0}\n\n   \n\xff\xfe\n[1, 2]\n{"fps": 1}\n{"event": 3}\nno json\n'
    d = make_session(tmp_path)
    (d / "diagnostics.jsonl").write_bytes(raw)
    s = script.summarize(d)
    assert s["details"]["unreadable_lines"]["diagnostics.jsonl"] == 5
    assert s["fps_p10"] == 30.0


# --- veredictos ---


def test_no_none_gives_pass(tmp_path):
    d = tmp_path / "vacia"
    d.mkdir()
    s = script.summarize(d)
    assert s["fps_p10"] is None and s["latency_p95_ms"] is None and s["replay_identical"] is None
    assert s["match_rate"] is None and s["unexplained_feedback"] is None
    vs = script.verdicts(s)
    assert [v.number for v in vs] == [2, 5, 7, 8, 10]
    assert [v.passed for v in vs] == [False] * 5
    assert all("no medido" in v.description for v in vs)


def test_verdicts_from_fixture():
    vs = script.verdicts(script.summarize(FIXTURE))
    assert [v.passed for v in vs] == [False, True, True, False, True]


# --- CLI ---


def criterion_lines(out: str) -> list[str]:
    return [x for x in out.splitlines() if x.startswith("Criterio ")]


def test_cli_fixture(capsys):
    before = sha(FIXTURE)
    code = script.main([str(FIXTURE)])
    out = capsys.readouterr().out
    assert code == 1
    lines = criterion_lines(out)
    assert [x.split()[1] for x in lines] == ["2", "5", "7", "8", "10"]
    ends = [x.rsplit("— ", 1)[1] for x in lines]
    assert ends == ["NO PASA", "PASA", "PASA", "NO PASA", "PASA"]
    assert "20.00" in lines[0]
    assert "idénticos 11/11" in lines[2]
    assert "5/11" in lines[3] and "45.5" in lines[3]
    assert "a mano" in out
    assert "T20" in out and "sin impacto" in out
    assert out.rstrip().splitlines()[-1].startswith("3 de 5")
    assert "error" not in out.lower()
    assert sha(FIXTURE) == before


def test_cli_all_pass(tmp_path, capsys):
    d = copy_fixture(tmp_path)
    diag = [json.loads(x) for x in (d / "diagnostics.jsonl").read_text(encoding="utf-8").splitlines()]
    for r in diag:
        if r["event"] == "perf_summary":
            r["fps"] = 30.0
    (d / "diagnostics.jsonl").write_text(jl(*diag), encoding="utf-8")
    recs = [json.loads(x) for x in (d / "throws.jsonl").read_text(encoding="utf-8").splitlines()]
    for r in recs:
        if r["event"] == "throw_impact" and r["impact"] is None:
            r["impact"] = {"player": "jugador_1", "sector": "S1", "points": 1, "position_source": "manual"}
    (d / "throws.jsonl").write_text(jl(*recs), encoding="utf-8")
    code = script.main([str(d)])
    out = capsys.readouterr().out
    assert code == 0
    assert all(x.endswith("— PASA") for x in criterion_lines(out))
    assert out.rstrip().splitlines()[-1].startswith("5 de 5")


def test_cli_missing_folder(tmp_path, capsys):
    code = script.main([str(tmp_path / "nada")])
    cap = capsys.readouterr()
    assert code == 2
    assert cap.out == ""
    assert len(cap.err.strip().splitlines()) == 1
    assert "Traceback" not in cap.err


def test_cli_empty_folder_no_traceback(tmp_path, capsys):
    code = script.main([str(tmp_path)])
    cap = capsys.readouterr()
    assert code == 1
    assert len(criterion_lines(cap.out)) == 5
    assert all(x.endswith("— NO PASA") for x in criterion_lines(cap.out))
    assert "Aviso" in cap.out and "Traceback" not in cap.err
    assert "error" not in cap.out.lower()


def test_cli_warns_about_manual_and_unreadable(tmp_path, capsys):
    d = make_session(tmp_path, throws=[good_throw("a", "manual", 10)])
    with open(d / "throws.jsonl", "a", encoding="utf-8") as f:
        f.write("roto\n")
    script.main([str(d)])
    out = capsys.readouterr().out
    assert "ilegibles" in out and "manuales" in out


def test_cli_subprocess_on_fixture():
    env = {**os.environ, "PYTHONPATH": str(COACH_DIR / "src")}
    r = subprocess.run(
        [sys.executable, str(SCRIPT), str(FIXTURE)], capture_output=True, text=True, env=env, cwd=COACH_DIR
    )
    assert r.returncode == 1
    assert "Traceback" not in r.stderr
    assert len(criterion_lines(r.stdout)) == 5


# --- ronda 1 ---


def test_percentile_fixed_in_summarize(tmp_path):
    """fps_p10 es el p10 (no p20, p25, mínimo) y latency_p95_ms el p95 (no p75, p90, máximo)."""
    fps = [perf(float(i)) for i in range(1, 21)]
    lat = [good_throw(f"t{i}", ms=i) for i in range(1, 21)]
    s = script.summarize(make_session(tmp_path, diag=fps, throws=lat))
    assert s["fps_p10"] == 2.0  # p20 daría 4.0, p25 daría 5.0, el mínimo 1.0
    assert s["latency_p95_ms"] == 19  # p75 daría 15, p90 daría 18, el máximo 20
    assert isinstance(s["fps_p10"], float)


@pytest.mark.parametrize("count,passes", [(0, True), (1, False), (3, False)])
def test_criterion_10_verdict_edge(tmp_path, count, passes):
    th = [good_throw(f"ok{i}") for i in range(2)] + [good_throw(f"mal{i}", mode=None) for i in range(count)]
    s = script.summarize(make_session(tmp_path, throws=th))
    assert s["unexplained_feedback"] == count
    v = script.verdicts(s)[4]
    assert v.number == 10 and v.passed is passes


def test_criterion_10_failing_gives_exit_code_1(tmp_path, capsys):
    d = make_session(tmp_path, diag=[perf(30.0)], throws=[good_throw("a", mode=None), impact("a")])
    assert script.main([str(d)]) == 1
    lines = criterion_lines(capsys.readouterr().out)
    assert lines[4].endswith("— NO PASA")


@pytest.mark.parametrize("kind", ["rule", "experiment"])
@pytest.mark.parametrize("with_sources", [False, True])
def test_unexplained_rule_kind_without_rule_id(tmp_path, kind, with_sources):
    t = rule_throw(kind=kind, rule_id=None, source_ids=["dpc"] if with_sources else [])
    assert unexplained(tmp_path, t)[0] == 1


@pytest.mark.parametrize("field", ["fps", "release_to_display_ms"])
def test_huge_integer_is_not_a_sample(tmp_path, field, capsys):
    big = 10**400
    d = make_session(tmp_path)
    raw = '{"event": "perf_summary", "fps": %d}\n' % big if field == "fps" else ""
    (d / "diagnostics.jsonl").write_text(raw, encoding="utf-8")
    thr = '{"event": "throw", "throw_id": "a", "trigger": "auto", "release_to_display_ms": %d}\n' % big
    (d / "throws.jsonl").write_text(thr, encoding="utf-8")
    s = script.summarize(d)
    assert s["details"]["fps_samples"] == 0 and s["details"]["latency_samples"] == 0
    assert s["fps_p10"] is None and s["latency_p95_ms"] is None
    script.main([str(d)])
    assert "Traceback" not in capsys.readouterr().err


def test_duplicate_throw_id_counts_once_everywhere(tmp_path, capsys):
    th = [
        good_throw("a", ms=100), good_throw("a", ms=900, mode=None), good_throw("a", "manual"),
        good_throw("b", ms=300),
        impact("a"),
    ]
    d = make_session(tmp_path, throws=th)
    s = script.summarize(d)
    det = s["details"]
    assert (det["throws"], det["matched"], s["match_rate"]) == (2, 1, 0.5)
    assert det["duplicate_throws"] == 2
    assert det["latency_samples"] == 2 and det["manual_throws"] == 0
    assert s["unexplained_feedback"] == 0 and len(det["pairs"]) == 2
    script.main([str(d)])
    out = capsys.readouterr().out
    assert "1/2" in out and "duplicad" in out


def test_no_duplicate_warning_without_duplicates(tmp_path, capsys):
    script.main([str(make_session(tmp_path, throws=[good_throw("a")]))])
    assert "duplicad" not in capsys.readouterr().out


def test_throws_without_text_id_are_not_deduplicated(tmp_path):
    th = [good_throw(None), good_throw(None), good_throw(5), good_throw(5)]
    s = script.summarize(make_session(tmp_path, throws=th))
    assert s["details"]["throws"] == 4 and s["details"]["duplicate_throws"] == 0
    assert s["details"]["matched"] == 0


@pytest.mark.parametrize("matched,total,passes", [(89, 100, False), (90, 100, True), (17, 19, False), (18, 20, True)])
def test_match_rate_between_89_and_90(tmp_path, matched, total, passes):
    th = throws_with_ids(total)
    im = [impact(f"t{i}") for i in range(matched)]
    s = script.summarize(make_session(tmp_path, throws=th + im))
    assert script.verdicts(s)[3].passed is passes


def test_pairs_carry_dt_ms_and_scoring_player_and_print_them(tmp_path, capsys):
    im = impact("a", dt_ms=1234)
    im["impact"]["player"] = "jugador_2"
    d = make_session(tmp_path, throws=[good_throw("a", throw_number=7), im])
    p = script.summarize(d)["details"]["pairs"][0]
    assert p["dt_ms"] == 1234 and p["scoring_player"] == "jugador_2"
    assert p["sector"] == "T20" and p["points"] == 60 and p["scoring_throw_id"] == "s-a"
    script.main([str(d)])
    line = next(x for x in capsys.readouterr().out.splitlines() if x.startswith("  Tiro 7"))
    assert "jugador_2" in line and "1234" in line and "T20" in line


@pytest.mark.parametrize("bad", ["x", [], 5, True])
def test_non_object_impact_is_not_matched(tmp_path, bad):
    d = make_session(tmp_path, throws=[good_throw("a"), impact("a", impact=bad, reason=None)])
    s = script.summarize(d)
    assert s["details"]["matched"] == 0 and s["match_rate"] == 0.0


@pytest.mark.parametrize("trigger", [None, "otro", "AUTO"])
def test_latency_needs_trigger_exactly_auto(tmp_path, trigger):
    t = good_throw("a", ms=5000)
    if trigger is None:
        del t["trigger"]
    else:
        t["trigger"] = trigger
    s = script.summarize(make_session(tmp_path, throws=[t, good_throw("b", ms=10)]))
    assert s["latency_p95_ms"] == 10 and s["details"]["latency_samples"] == 1


def test_singular_sample_text(tmp_path, capsys):
    d = make_session(tmp_path, diag=[perf(30.0)], throws=[good_throw("a")])
    script.main([str(d)])
    out = capsys.readouterr().out
    assert "con 1 muestra " in out and "muestras" not in out.split("Criterio 5")[0].split("Criterio 2")[1]
    assert "con 1 muestras" not in out


def test_pair_line_for_invalid_impact_does_not_claim_missing_line(tmp_path, capsys):
    d = make_session(tmp_path, throws=[good_throw("a", throw_number=1), impact("a", impact="x", reason=None)])
    script.main([str(d)])
    line = next(x for x in capsys.readouterr().out.splitlines() if x.startswith("  Tiro 1"))
    assert "sin línea throw_impact" not in line and "sin impacto" in line
    d2 = make_session(tmp_path, throws=[good_throw("a", throw_number=2)], name="otra")
    script.main([str(d2)])
    line2 = next(x for x in capsys.readouterr().out.splitlines() if x.startswith("  Tiro 2"))
    assert "sin línea throw_impact" in line2
