"""Pruebas de las reglas técnicas externas: carga con validación y evaluación."""

import math
from pathlib import Path

import pytest

from dartapp.config import config_hash, load_config
from dartapp.metrics import METRIC_NAMES
from dartapp.rules import evaluate_rules, load_rules
from dartapp.types import Rule, RuleSet, Source

REPO_RULES = Path(__file__).resolve().parents[2] / "coach" / "rules.toml"

SMITH_URL = "https://www.shotdarts.com/blog/darts-technique-the-big-3"
DPC_URL = "https://globaldarts.de/globalDartsEN/sport/DartsPerformance/DPVA1.html"
SPEEDY_URL = "https://speedyhiredarts.com/how-to-throw-darts/"
BOLO_URL = "https://pages.cs.wisc.edu/~bolo/darts/throw_errors.html"
TRAN_DOI = "https://doi.org/10.1371/journal.pone.0223837"
LOHSE_DOI = "https://doi.org/10.1016/j.humov.2010.05.001"


def _rule_block(**over) -> str:
    """Bloque TOML de una regla válida; `over` pisa campos (None = quitar el campo)."""
    fields = {
        "id": "T1",
        "metric": "elbow_drop",
        "direction": "greater",
        "status": "active",
        "observation": "Obs",
        "suggestion": "Prueba: algo",
        "joint": "elbow",
        "evidence_summary": "Resumen",
    }
    fields.update(over)
    lines = ["[[rules]]"]
    for k, v in fields.items():
        if v is not None:
            lines.append(f'{k} = "{v}"')
    return "\n".join(lines)


def _source_block(**over) -> str:
    fields = {"id": "S1", "type": "coach", "title": "Titulo", "url": "https://ejemplo.org/x"}
    fields.update(over)
    lines = ["[[rules.sources]]"]
    for k, v in fields.items():
        if v is not None:
            lines.append(f'{k} = "{v}"')
    return "\n".join(lines)


def _write(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "rules.toml"
    p.write_text(text, encoding="utf-8")
    return p


def _valid(rule_over=None, source_over=None, header="rules_version = 1\n") -> str:
    return header + _rule_block(**(rule_over or {})) + "\n" + _source_block(**(source_over or {})) + "\n"


def _ruleset(*specs: tuple[str, str, str]) -> RuleSet:
    """RuleSet sintético: cada spec es (id, metric, status)."""
    src = (Source("S", "coach", "T", "https://x.org"),)
    rules = tuple(Rule(i, m, s, "o", "Prueba: s", "elbow", "e", src) for i, m, s in specs)
    return RuleSet(1, "h", rules)


# --- carga ---


def test_repo_rules_file_loads():
    rs = load_rules(REPO_RULES)
    assert rs.version == 1
    assert [r.id for r in rs.rules] == ["R1", "R2", "R3"]
    assert [r.metric for r in rs.rules] == ["elbow_drop", "trunk_drift", "follow_through_angle_deg"]
    assert [r.status for r in rs.rules] == ["active", "active", "disputed"]
    assert [r.joint for r in rs.rules] == ["elbow", "shoulder", "elbow"]


def test_repo_rules_hash_matches_config_hash():
    rs = load_rules(REPO_RULES)
    assert rs.hash == config_hash(load_config(REPO_RULES))


def test_empty_rules_list_is_valid(tmp_path):
    rs = load_rules(_write(tmp_path, "rules_version = 7\nrules = []\n"))
    assert rs.rules == ()
    assert rs.version == 7


def test_rules_keep_file_order(tmp_path):
    text = "rules_version = 1\n"
    for rid in ("Z", "A", "M"):
        text += _rule_block(id=rid) + "\n" + _source_block() + "\n"
    assert [r.id for r in load_rules(_write(tmp_path, text)).rules] == ["Z", "A", "M"]


def test_missing_file_passes_through(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_rules(tmp_path / "no_existe.toml")


def test_invalid_toml_passes_through(tmp_path):
    import tomllib

    with pytest.raises(tomllib.TOMLDecodeError):
        load_rules(_write(tmp_path, "esto no es = = toml"))


def test_rule_without_source_rejected(tmp_path):
    p = _write(tmp_path, "rules_version = 1\n" + _rule_block() + "\n")
    with pytest.raises(ValueError, match=r"T1.*sources"):
        load_rules(p)


def test_unknown_metric_rejected(tmp_path):
    with pytest.raises(ValueError, match=r"T1.*metric"):
        load_rules(_write(tmp_path, _valid({"metric": "no_existe"})))


@pytest.mark.parametrize(
    "rule_over, source_over, header, id_text, field",
    [
        ({"id": None}, None, "rules_version = 1\n", "regla 1", "id"),
        ({"metric": None}, None, "rules_version = 1\n", "T1", "metric"),
        ({"direction": None}, None, "rules_version = 1\n", "T1", "direction"),
        ({"status": None}, None, "rules_version = 1\n", "T1", "status"),
        ({"observation": None}, None, "rules_version = 1\n", "T1", "observation"),
        ({"suggestion": None}, None, "rules_version = 1\n", "T1", "suggestion"),
        ({"joint": None}, None, "rules_version = 1\n", "T1", "joint"),
        ({"evidence_summary": None}, None, "rules_version = 1\n", "T1", "evidence_summary"),
        ({"observation": ""}, None, "rules_version = 1\n", "T1", "observation"),
        ({"direction": "less"}, None, "rules_version = 1\n", "T1", "direction"),
        ({"status": "archived"}, None, "rules_version = 1\n", "T1", "status"),
        ({"joint": "knee"}, None, "rules_version = 1\n", "T1", "joint"),
        ({"suggestion": "Haz algo"}, None, "rules_version = 1\n", "T1", "suggestion"),
        (None, {"id": None}, "rules_version = 1\n", "T1", "id"),
        (None, {"type": None}, "rules_version = 1\n", "T1", "type"),
        (None, {"title": None}, "rules_version = 1\n", "T1", "title"),
        (None, {"url": None}, "rules_version = 1\n", "T1", "url"),
        (None, {"type": "blog"}, "rules_version = 1\n", "T1", "type"),
        (None, None, "", "rules_version", "rules_version"),
        (None, None, 'rules_version = "1"\n', "rules_version", "rules_version"),
        (None, None, "rules_version = true\n", "rules_version", "rules_version"),
        ({"suggestion": "Prueba mantén el codo"}, None, "rules_version = 1\n", "T1", "suggestion"),
        ({"status": "draft"}, None, "rules_version = 1\n", "T1", "status"),
    ],
)
def test_invalid_rule_names_rule_and_field(tmp_path, rule_over, source_over, header, id_text, field):
    p = _write(tmp_path, _valid(rule_over, source_over, header))
    with pytest.raises(ValueError) as exc:
        load_rules(p)
    msg = str(exc.value)
    assert id_text in msg
    assert field in msg
    assert "\n" not in msg


def test_empty_sources_list_rejected(tmp_path):
    p = _write(tmp_path, "rules_version = 1\n" + _rule_block() + "\nsources = []\n")
    with pytest.raises(ValueError, match=r"T1.*sources") as exc:
        load_rules(p)
    assert "\n" not in str(exc.value)


def test_rule_that_is_not_a_table_rejected(tmp_path):
    with pytest.raises(ValueError, match=r"regla 1") as exc:
        load_rules(_write(tmp_path, "rules_version = 1\nrules = [1]\n"))
    assert "\n" not in str(exc.value)


def test_source_that_is_not_a_table_rejected(tmp_path):
    p = _write(tmp_path, "rules_version = 1\n" + _rule_block() + "\nsources = [1]\n")
    with pytest.raises(ValueError, match=r"T1.*fuente 1.*sources") as exc:
        load_rules(p)
    assert "\n" not in str(exc.value)


def test_boolean_where_text_expected_rejected(tmp_path):
    text = _valid().replace('observation = "Obs"', "observation = true")
    with pytest.raises(ValueError, match=r"T1.*observation") as exc:
        load_rules(_write(tmp_path, text))
    assert "\n" not in str(exc.value)


@pytest.mark.parametrize("status", ["active", "disputed"])
def test_allowed_statuses_load(tmp_path, status):
    (rule,) = load_rules(_write(tmp_path, _valid({"status": status}))).rules
    assert rule.status == status


@pytest.mark.parametrize("stype", ["coach", "science", "video"])
def test_allowed_source_types_load(tmp_path, stype):
    (rule,) = load_rules(_write(tmp_path, _valid(None, {"type": stype}))).rules
    assert rule.sources[0].type == stype


def test_rules_not_a_list_rejected(tmp_path):
    with pytest.raises(ValueError, match="rules"):
        load_rules(_write(tmp_path, "rules_version = 1\nrules = 5\n"))


def test_duplicate_rule_id_rejected(tmp_path):
    text = "rules_version = 1\n"
    for _ in range(2):
        text += _rule_block() + "\n" + _source_block() + "\n"
    with pytest.raises(ValueError, match=r"T1.*id"):
        load_rules(_write(tmp_path, text))


# --- contenido del archivo del repo ---


def _by_id() -> dict[str, Rule]:
    return {r.id: r for r in load_rules(REPO_RULES).rules}


def test_repo_rules_texts_literal_from_spec():
    r = _by_id()
    assert r["R1"].observation == "Tu codo bajó antes de soltar"
    assert r["R1"].suggestion == "Prueba: mantén el codo a la altura de apuntado hasta que salga el dardo"
    assert r["R2"].observation == "Tu cuerpo se movió durante el lanzamiento"
    assert r["R2"].suggestion == "Prueba: quédate quieto hasta que el dardo llegue a la diana"
    assert r["R3"].suggestion.startswith("Prueba:")


def test_repo_rules_sources_are_only_supporting_coaches():
    r = _by_id()
    urls = {k: [s.url for s in v.sources] for k, v in r.items()}
    assert urls["R1"] == [DPC_URL, BOLO_URL, SMITH_URL]
    assert urls["R2"] == [SPEEDY_URL, BOLO_URL]
    assert urls["R3"] == [SPEEDY_URL]
    for rule in r.values():
        assert all(s.type == "coach" for s in rule.sources)


def test_repo_rules_science_only_in_evidence_summary():
    r = _by_id()
    assert TRAN_DOI in r["R1"].evidence_summary
    assert LOHSE_DOI in r["R2"].evidence_summary
    assert SMITH_URL in r["R3"].evidence_summary
    for rule in r.values():
        assert not any("doi.org" in s.url for s in rule.sources)
    for rid in ("R1", "R2"):
        assert r[rid].evidence_summary.startswith(
            "Recomendación común de entrenadores; sin umbral publicado; "
            "la evidencia científica no muestra una relación universal con la precisión"
        )


def test_repo_rule_metrics_are_known():
    assert all(r.metric in METRIC_NAMES for r in load_rules(REPO_RULES).rules)


def test_rules_text_has_no_error_word():
    for rule in load_rules(REPO_RULES).rules:
        for text in (rule.observation, rule.suggestion, rule.evidence_summary):
            assert "error" not in text.lower()


# --- evaluación ---


def test_rule_not_evaluated_without_noise_floor():
    rs = _ruleset(("R1", "elbow_drop", "active"))
    (res,) = evaluate_rules({"elbow_drop": 5.0}, rs, {}, 2.0)
    assert (res.evaluated, res.fired, res.threshold) == (False, False, None)
    assert res.value == 5.0


def test_rule_fires_only_above_noise_threshold():
    rs = _ruleset(("R1", "elbow_drop", "active"))
    floor = {"elbow_drop": 0.01}
    (low,) = evaluate_rules({"elbow_drop": 0.019}, rs, floor, 2.0)
    (high,) = evaluate_rules({"elbow_drop": 0.021}, rs, floor, 2.0)
    assert (low.evaluated, low.fired) == (True, False)
    assert (high.evaluated, high.fired) == (True, True)
    assert high.threshold == pytest.approx(0.02)
    assert high.value == 0.021
    assert high.rule_id == "R1"


def test_value_equal_to_threshold_does_not_fire():
    rs = _ruleset(("R1", "elbow_drop", "active"))
    (res,) = evaluate_rules({"elbow_drop": 0.5}, rs, {"elbow_drop": 0.25}, 2.0)
    assert (res.evaluated, res.fired) == (True, False)


def test_disputed_rule_never_fires():
    rs = _ruleset(("R3", "follow_through_angle_deg", "disputed"))
    (res,) = evaluate_rules({"follow_through_angle_deg": 100.0}, rs, {"follow_through_angle_deg": 0.01}, 2.0)
    assert (res.evaluated, res.fired) == (True, False)
    assert res.threshold == pytest.approx(0.02)


@pytest.mark.parametrize("floor", [0.0, -1.0, math.nan, math.inf])
def test_unusable_noise_floor_not_evaluated(floor):
    rs = _ruleset(("R1", "elbow_drop", "active"))
    (res,) = evaluate_rules({"elbow_drop": 5.0}, rs, {"elbow_drop": floor}, 2.0)
    assert (res.threshold, res.evaluated, res.fired) == (None, False, False)


@pytest.mark.parametrize("metrics", [{}, {"elbow_drop": math.nan}, {"elbow_drop": math.inf}])
def test_missing_or_nonfinite_value_not_evaluated(metrics):
    rs = _ruleset(("R1", "elbow_drop", "active"))
    (res,) = evaluate_rules(metrics, rs, {"elbow_drop": 0.01}, 2.0)
    assert (res.value, res.evaluated, res.fired) == (None, False, False)
    assert res.threshold == pytest.approx(0.02)


def test_evaluate_one_result_per_rule_in_order_ignoring_unknown_keys():
    rs = _ruleset(("B", "trunk_drift", "active"), ("A", "elbow_drop", "active"))
    res = evaluate_rules(
        {"trunk_drift": 1.0, "elbow_drop": 0.0, "otra": 3.0},
        rs,
        {"trunk_drift": 0.1, "elbow_drop": 0.1, "rara": 1.0},
        2.0,
    )
    assert [r.rule_id for r in res] == ["B", "A"]
    assert [r.fired for r in res] == [True, False]


def test_evaluate_with_empty_ruleset():
    assert evaluate_rules({}, RuleSet(1, "h", ()), {}, 2.0) == ()
