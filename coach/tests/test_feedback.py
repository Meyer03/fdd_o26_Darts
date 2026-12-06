"""Pruebas del motor híbrido de retroalimentación (spec §10, §11; rulings R2–R4 de la tarea 11).

Usan el `rules.toml` real del repo: R1 (`elbow_drop`, codo), R2 (`trunk_drift`, hombro), R3 disputada.
Con `FLOOR` y el multiplicador 2 de `config.toml`, R1 se activa con `elbow_drop > 0.04` y R2 con
`trunk_drift > 0.02`.
"""

import dataclasses
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from coach import feedback as fb_mod
from coach.config import load_config
from coach.feedback import (
    CONSISTENT_SUGGESTION,
    EXPERIMENT_PREFIX,
    LABEL_AGREE,
    LABEL_CONFLICT,
    LABEL_RULE,
    MESSAGES,
    NO_PHASES_REASON,
    PERSONAL_METRICS,
    RULE_PERSONAL_PAIRS,
    STATE_TEXTS,
    make_feedback,
    metric_joint,
)
from coach.logs import to_jsonable
from coach.reference import LABEL_IMPACTS, LABEL_MARKED, LABEL_TYPICAL, select_reference
from coach.rules import evaluate_rules, load_rules
from coach.types import Feedback, PoseKey, Reference, Rule, RuleResult, RuleSet, Source, ThrowRecord

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "config.toml")
RULES = load_rules(ROOT / "rules.toml")
RULE = {r.id: r for r in RULES.rules}
MULT = CFG["metrics"]["noise_floor_multiplier"]
SPEC = ROOT.parent / "docs" / "superpowers" / "specs" / "2026-12-03-ai-darts-coach-design.md"

FLOOR = {
    "elbow_drift": 0.01,
    "trunk_drift": 0.01,
    "elbow_min_angle_deg": 1.0,
    "follow_through_angle_deg": 1.0,
    "throw_duration_ms": 33.0,
    "elbow_drop": 0.02,
}
MEDIAN = {
    "elbow_drift": 0.10,
    "trunk_drift": 0.01,
    "elbow_min_angle_deg": 60.0,
    "follow_through_angle_deg": 160.0,
    "throw_duration_ms": 300.0,
    "elbow_drop": 0.0,
}
SCALE = {
    "elbow_drift": 0.05,
    "trunk_drift": 0.02,
    "elbow_min_angle_deg": 5.0,
    "follow_through_angle_deg": 5.0,
    "throw_duration_ms": 40.0,
    "elbow_drop": 0.03,
}
ZERO_SCALE = {m: 0.0 for m in SCALE}
ZERO_POSE = PoseKey(np.zeros((3, 2)), np.zeros((3, 2)), np.zeros((3, 2)))
LABELS = {"impacts": LABEL_IMPACTS, "marked": LABEL_MARKED, "typical": LABEL_TYPICAL, "none": ""}

R1_FIRES = {"elbow_drop": 0.10}
R2_FIRES = {"trunk_drift": 0.03}  # z personal = 1: no es desviación
ELBOW_DRIFT_UP = {"elbow_drift": 0.255}  # z = 3.1, "mayor"
ELBOW_DRIFT_DOWN = {"elbow_drift": -0.05}  # z = −3, "menor"
ELBOW_ANGLE_DOWN = {"elbow_min_angle_deg": 45.0}  # z = −3, "menor"


def ref_of(kind: str = "impacts", median=None, scale=None) -> Reference:
    if kind == "none":
        return Reference("none", "", (), {}, {}, None, ())
    return Reference(kind, LABELS[kind], ("a", "b", "c", "d", "e"), dict(median or MEDIAN), dict(scale or SCALE),
                     None, ())


def metrics(**over) -> dict:
    m = dict(MEDIAN)
    m.update(over)
    return m


def run(m, ref, *, ref_metrics=(), floor=FLOOR, gate=(True, None), n=7, rule_results=None) -> Feedback:
    if rule_results is None:
        rule_results = evaluate_rules(m, RULES, floor, MULT) if m is not None else ()
    return make_feedback(m, gate, ref, list(ref_metrics), rule_results, RULES, floor, CFG, throw_number=n)


def ref_firing(rule_metric: dict, fired: int, total: int) -> list[dict]:
    """`total` dicts de métricas de referencia; en los `fired` primeros se activa la regla de `rule_metric`."""
    return [metrics(**rule_metric) if i < fired else metrics() for i in range(total)]


def visible(f: Feedback) -> list[str]:
    return [f.observation, f.suggestion, f.label]


# --- frases y textos literales ---------------------------------------------------


def _spec_section(title: str, next_title: str) -> str:
    text = SPEC.read_text(encoding="utf-8")
    start = text.index(title)
    return text[start: text.index(next_title, start)]


def test_messages_are_literal_copy_of_spec_table():
    rows = {}
    for line in _spec_section("### 10.3", "## 11.").splitlines():
        m = re.match(r"^\| `(\w+)` (mayor|menor) \| (.+?) \| (.+?) \|$", line)
        if m:
            rows[(m[1], m[2])] = (m[3], m[4])
    assert len(rows) == 10
    assert MESSAGES == rows
    assert {m for m, _ in MESSAGES} == set(PERSONAL_METRICS) and "elbow_drop" not in PERSONAL_METRICS


def test_state_texts_and_labels_are_literal_from_spec():
    spec = SPEC.read_text(encoding="utf-8")
    assert STATE_TEXTS["no_eval"] in spec  # "... {motivo}" literal en §10.2
    assert STATE_TEXTS["collecting"].format(n="n") in spec
    assert STATE_TEXTS["insufficient"].format(n="n") in spec
    assert STATE_TEXTS["baseline"].format(k=7, n=20) in spec
    assert STATE_TEXTS["setup_mismatch"] in spec and STATE_TEXTS["no_impact"] in spec
    for label in (LABEL_RULE, LABEL_CONFLICT, LABEL_AGREE, CONSISTENT_SUGGESTION, "Según tus mejores tiros"):
        assert label in spec
    assert fb_mod.LABEL_ACCORDING.replace("{ref}", LABEL_IMPACTS) == "Según tus mejores tiros"
    assert fb_mod.CONSISTENT_OBSERVATION == "Como en {ref}" and EXPERIMENT_PREFIX == "Experimento opcional:"


def test_no_visible_text_contains_error():
    texts = [t for pair in MESSAGES.values() for t in pair] + list(STATE_TEXTS.values())
    texts += [LABEL_RULE, LABEL_CONFLICT, LABEL_AGREE, fb_mod.LABEL_ACCORDING, fb_mod.CONSISTENT_OBSERVATION,
              CONSISTENT_SUGGESTION, NO_PHASES_REASON, LABEL_IMPACTS, LABEL_MARKED, LABEL_TYPICAL]
    texts += [t for r in RULES.rules for t in (r.observation, r.suggestion)]
    for text in texts:
        assert "error" not in text.lower(), text
    for _, sugg in MESSAGES.values():
        assert sugg.startswith("Prueba:")
    assert CONSISTENT_SUGGESTION.startswith("Prueba:")


def test_active_rule_suggestions_start_with_prueba():
    active = [r for r in RULES.rules if r.status == "active"]
    assert [r.id for r in active] == ["R1", "R2"]
    for rule in active:
        assert rule.suggestion.startswith("Prueba:"), rule.id


def _synthetic_rules(suggestion: str) -> RuleSet:
    source = Source("s1", "coach", "Fuente sintética", "https://example.invalid/s1")
    rule = Rule("X1", "elbow_drop", "active", "Obs sintética", suggestion, "elbow", "Resumen sintético", (source,))
    return RuleSet(1, "sintetico", (rule,))


@pytest.mark.parametrize("suggestion,expected", [
    ("Prueba: deja el codo arriba", "Experimento opcional: deja el codo arriba"),
    ("deja el codo arriba", "Experimento opcional: deja el codo arriba"),  # sin prefijo: se antepone igual
])
def test_experiment_prefix_always_present(suggestion, expected):
    rules = _synthetic_rules(suggestion)
    m = metrics(**R1_FIRES)
    rr = evaluate_rules(m, rules, FLOOR, MULT)
    f = make_feedback(m, (True, None), ref_of("impacts"), [], rr, rules, FLOOR, CFG, throw_number=3)
    assert (f.kind, f.case, f.rule_id) == ("experiment", "E_fail_P_ok", "X1")
    assert f.suggestion == expected


# --- compuerta -------------------------------------------------------------------


def test_gate_fail_is_no_eval_with_reason():
    m = metrics(**R1_FIRES)
    rr = evaluate_rules(m, RULES, FLOOR, MULT)
    f = run(m, ref_of("impacts"), gate=(False, "no veo tu codo"), rule_results=rr)
    assert f.kind == "no_eval" and f.case == "no_eval" and f.mode == "hybrid"
    assert f.observation == "No pude evaluar este lanzamiento: no veo tu codo"
    assert (f.suggestion, f.label, f.metric, f.joint, f.target_pose, f.rule_id) == ("", "", None, None, None, None)
    assert f.z == {} and f.rules_evaluated == rr and f.conflict is False and f.conflict_rules == ()


def test_no_eval_without_reason_or_metrics_uses_phases_reason():
    f = run(None, ref_of("typical"))
    assert f.kind == "no_eval" and f.mode == "general" and f.case == "no_eval"
    assert f.observation == "No pude evaluar este lanzamiento: no reconocí las fases del lanzamiento"
    f = run(metrics(), ref_of("none"), gate=(False, None))
    assert f.kind == "no_eval" and f.mode == "general"
    assert f.observation.endswith(NO_PHASES_REASON)


# --- modo general ----------------------------------------------------------------


def test_general_mode_rule_fires():
    f = run(metrics(**R1_FIRES), ref_of("typical"))
    assert (f.kind, f.case, f.mode) == ("rule", "general_rule", "general")
    assert f.label == "Recomendación de entrenadores" and f.target_pose == "own_aim"
    assert f.observation == "Tu codo bajó antes de soltar"
    assert f.suggestion == "Prueba: mantén el codo a la altura de apuntado hasta que salga el dardo"
    assert (f.metric, f.joint, f.rule_id) == ("elbow_drop", "elbow", "R1")
    assert f.conflict is False and f.conflict_rules == ()


def test_general_mode_rule_fires_before_collecting():
    f = run(metrics(**R2_FIRES), ref_of("none"))
    assert (f.kind, f.case, f.rule_id, f.joint, f.metric) == ("rule", "general_rule", "R2", "shoulder", "trunk_drift")
    assert f.observation == "Tu cuerpo se movió durante el lanzamiento"


def test_general_mode_rule_wins_over_typical_deviation():
    f = run(metrics(**R1_FIRES, **ELBOW_DRIFT_UP), ref_of("typical"))  # 2a va antes que 2b
    assert (f.kind, f.case, f.rule_id) == ("rule", "general_rule", "R1")
    assert f.label == "Recomendación de entrenadores"
    assert f.observation == "Tu codo bajó antes de soltar"
    assert f.suggestion == "Prueba: mantén el codo a la altura de apuntado hasta que salga el dardo"
    assert f.z["elbow_drift"] == pytest.approx(3.1)  # la desviación existe, pero no gana


def test_general_mode_first_fired_rule_counts():
    f = run(metrics(**R1_FIRES, **R2_FIRES), ref_of("typical"))
    assert f.rule_id == "R1"


def test_general_mode_never_conflicts():
    f = run(metrics(**R2_FIRES), ref_of("typical"), ref_metrics=ref_firing(R2_FIRES, 5, 5))
    assert f.kind == "rule" and f.conflict is False and f.conflict_rules == ()
    assert f.label == LABEL_RULE


def test_general_mode_no_rule_typical_deviation():
    f = run(metrics(**ELBOW_DRIFT_UP), ref_of("typical"))
    assert (f.kind, f.case, f.mode) == ("deviation", "general_deviation", "general")
    assert f.observation == "Tu codo se movió más que en tu tiro típico"
    assert f.suggestion == "Prueba: deja el codo quieto hasta soltar"
    assert f.label == "Según tu tiro típico"
    assert (f.metric, f.joint, f.target_pose, f.rule_id) == ("elbow_drift", "elbow", "reference", None)


def test_general_mode_collecting():
    f = run(metrics(**ELBOW_DRIFT_UP), ref_of("none"), n=2)
    assert (f.kind, f.case, f.mode) == ("collecting", "general_collecting", "general")
    assert f.observation == "Lanzamiento 2 registrado. Sin observaciones por ahora"
    assert (f.suggestion, f.label, f.metric, f.joint, f.target_pose, f.rule_id) == ("", "", None, None, None, None)
    assert set(f.z) == set(PERSONAL_METRICS) and all(v is None for v in f.z.values())


def test_general_mode_insufficient():
    f = run(metrics(**ELBOW_DRIFT_UP), ref_of("typical", scale=ZERO_SCALE), n=4)
    assert (f.kind, f.case) == ("insufficient", "general_insufficient")
    assert f.observation == "Lanzamiento 4 registrado: necesito más tiros para comparar"
    assert (f.suggestion, f.label, f.metric, f.joint, f.target_pose) == ("", "", None, None, None)


def test_general_mode_consistent():
    f = run(metrics(), ref_of("typical"))
    assert (f.kind, f.case, f.mode) == ("consistent", "general_consistent", "general")
    assert f.observation == "Como en tu tiro típico"
    assert f.suggestion == "Prueba: repite este mismo lanzamiento"
    assert f.label == "Según tu tiro típico"
    assert (f.metric, f.joint, f.target_pose, f.rule_id) == (None, None, None, None)


# --- modo híbrido: tabla E × P ---------------------------------------------------


def test_hybrid_both_ok_is_consistent():
    f = run(metrics(), ref_of("impacts"))
    assert (f.kind, f.case, f.mode) == ("consistent", "E_ok_P_ok", "hybrid")
    assert f.observation == "Como en tus mejores tiros"
    assert f.suggestion == "Prueba: repite este mismo lanzamiento"
    assert f.label == "Según tus mejores tiros"
    assert (f.metric, f.joint, f.target_pose, f.rule_id) == (None, None, "reference", None)


def test_hybrid_marked_reference_uses_its_label():
    f = run(metrics(), ref_of("marked"))
    assert (f.kind, f.mode) == ("consistent", "hybrid")
    assert f.observation == "Como en tus tiros marcados como buenos"
    assert f.label == "Según tus tiros marcados como buenos"


def test_hybrid_e_none_p_ok_is_consistent():
    f = run(metrics(**R1_FIRES), ref_of("impacts"), floor={})  # sin piso: ninguna regla se evalúa
    assert (f.kind, f.case) == ("consistent", "E_none_P_ok")


def test_hybrid_rule_fails_personal_ok_is_experiment():
    f = run(metrics(**R1_FIRES), ref_of("impacts"))
    assert (f.kind, f.case, f.mode) == ("experiment", "E_fail_P_ok", "hybrid")
    assert f.observation == "Tu codo bajó antes de soltar"
    assert f.suggestion.startswith("Experimento opcional:")
    assert f.suggestion == "Experimento opcional: mantén el codo a la altura de apuntado hasta que salga el dardo"
    assert f.label == "Recomendación de entrenadores"
    assert (f.metric, f.joint, f.target_pose, f.rule_id) == ("elbow_drop", "elbow", "own_aim", "R1")
    assert f.conflict is False and f.conflict_rules == ()


def test_hybrid_rule_fails_personal_none_is_experiment():
    f = run(metrics(**R2_FIRES), ref_of("impacts", scale=ZERO_SCALE))
    assert (f.kind, f.case, f.rule_id) == ("experiment", "E_fail_P_none", "R2")
    assert f.suggestion == "Experimento opcional: quédate quieto hasta que el dardo llegue a la diana"


def test_hybrid_conflict_logged_and_labeled():
    f = run(metrics(**R2_FIRES), ref_of("impacts"), ref_metrics=ref_firing(R2_FIRES, 4, 5))
    assert (f.kind, f.case) == ("experiment", "E_fail_P_ok")
    assert f.conflict is True and f.conflict_rules == ("R2",)
    assert f.label == "Tus mejores tiros no siguen esta regla: es opcional"
    assert f.suggestion.startswith("Experimento opcional:") and f.rule_id == "R2"


def test_hybrid_conflict_needs_more_than_half():
    f = run(metrics(**R2_FIRES), ref_of("impacts"), ref_metrics=ref_firing(R2_FIRES, 2, 4))
    assert f.conflict is False and f.conflict_rules == () and f.label == LABEL_RULE
    f = run(metrics(**R2_FIRES), ref_of("impacts"), ref_metrics=ref_firing(R2_FIRES, 3, 5))
    assert f.conflict is True


def test_hybrid_conflict_rules_lists_all_fired_rules_in_conflict():
    both = metrics(**R1_FIRES, **R2_FIRES)
    f = run(both, ref_of("impacts"), ref_metrics=[metrics(**R1_FIRES, **R2_FIRES)] * 3)
    assert f.rule_id == "R1" and f.conflict is True and f.conflict_rules == ("R1", "R2")
    # Solo R2 (no la que cuenta) en conflicto: se registra, pero la retro no es de conflicto.
    f = run(both, ref_of("impacts"), ref_metrics=ref_firing(R2_FIRES, 3, 3))
    assert f.rule_id == "R1" and f.conflict is False and f.conflict_rules == ("R2",)
    assert f.label == LABEL_RULE


def test_hybrid_personal_fails_rule_ok_is_deviation():
    f = run(metrics(**ELBOW_ANGLE_DOWN), ref_of("impacts"))
    assert (f.kind, f.case, f.mode) == ("deviation", "E_ok_P_fail", "hybrid")
    assert f.observation == "Retrocediste más que en tus mejores tiros"
    assert f.suggestion == "Prueba: lleva la mano un poco menos atrás"
    assert f.label == "Según tus mejores tiros"
    assert (f.metric, f.joint, f.target_pose, f.rule_id) == ("elbow_min_angle_deg", "elbow", "reference", None)


def test_hybrid_e_none_p_fail_is_deviation():
    f = run(metrics(**ELBOW_DRIFT_UP, **R1_FIRES), ref_of("impacts"), floor={})
    assert (f.kind, f.case, f.metric) == ("deviation", "E_none_P_fail", "elbow_drift")


def test_hybrid_e_ok_p_none_is_insufficient():
    f = run(metrics(**ELBOW_DRIFT_UP), ref_of("impacts", scale=ZERO_SCALE), n=9)
    assert (f.kind, f.case, f.mode) == ("insufficient", "E_ok_P_none", "hybrid")
    assert f.observation == "Lanzamiento 9 registrado: necesito más tiros para comparar"
    assert (f.suggestion, f.label, f.metric, f.joint, f.target_pose, f.rule_id) == ("", "", None, None, None, None)


def test_hybrid_e_none_p_none_is_insufficient():
    f = run(metrics(**R1_FIRES), ref_of("marked", scale=ZERO_SCALE), floor={})
    assert (f.kind, f.case) == ("insufficient", "E_none_P_none")


def test_hybrid_both_fail_agree_is_corrective_with_rule():
    f = run(metrics(**R1_FIRES, **ELBOW_DRIFT_UP), ref_of("impacts"))
    assert (f.kind, f.case, f.mode) == ("corrective", "E_fail_P_fail_agree", "hybrid")
    assert f.observation == "Tu codo bajó antes de soltar"  # de R1
    assert f.suggestion == "Prueba: deja el codo quieto hasta soltar"  # personal
    assert f.label == "Entrenadores y tus mejores tiros coinciden"
    assert (f.metric, f.joint, f.target_pose, f.rule_id) == ("elbow_drift", "elbow", "reference", "R1")
    assert f.conflict is False


def test_hybrid_both_fail_disagree_personal_wins():
    f = run(metrics(**R2_FIRES, **ELBOW_ANGLE_DOWN), ref_of("impacts"))
    assert (f.kind, f.case) == ("corrective", "E_fail_P_fail_disagree")
    assert f.observation == "Retrocediste más que en tus mejores tiros"
    assert f.suggestion == "Prueba: lleva la mano un poco menos atrás"
    assert f.label == "Según tus mejores tiros"
    assert (f.metric, f.joint, f.target_pose, f.rule_id) == ("elbow_min_angle_deg", "elbow", "reference", "R2")


def test_hybrid_both_fail_other_joint_upper_direction_disagrees():
    # R2 (hombro) + `elbow_drift` mayor (codo): dirección "mayor" y sin conflicto, pero distinta articulación.
    f = run(metrics(**R2_FIRES, **ELBOW_DRIFT_UP), ref_of("impacts"))
    assert (f.kind, f.case) == ("corrective", "E_fail_P_fail_disagree")
    assert f.observation == "Tu codo se movió más que en tus mejores tiros"
    assert f.suggestion == "Prueba: deja el codo quieto hasta soltar"
    assert f.label == "Según tus mejores tiros"
    assert (f.rule_id, f.joint, f.metric, f.conflict) == ("R2", "elbow", "elbow_drift", False)


def test_hybrid_both_fail_same_joint_but_lower_direction_disagrees():
    f = run(metrics(**R1_FIRES, **ELBOW_DRIFT_DOWN), ref_of("impacts"))
    assert (f.kind, f.case, f.rule_id) == ("corrective", "E_fail_P_fail_disagree", "R1")
    assert f.observation == "Tu codo se movió menos que en tus mejores tiros"
    assert f.suggestion == "Prueba: repite este codo firme"


def test_hybrid_conflict_never_corrective_with_rule():
    f = run(metrics(**R1_FIRES, **ELBOW_DRIFT_UP), ref_of("impacts"), ref_metrics=ref_firing(R1_FIRES, 4, 5))
    assert (f.kind, f.case) == ("corrective", "E_fail_P_fail_disagree")
    assert f.conflict is True and f.conflict_rules == ("R1",)
    assert f.label == "Según tus mejores tiros" and f.label != LABEL_AGREE
    assert f.observation == "Tu codo se movió más que en tus mejores tiros"  # personal, no la de R1
    assert f.suggestion == "Prueba: deja el codo quieto hasta soltar"
    assert f.rule_id == "R1"


def test_hybrid_trunk_deviation_maps_to_shoulder_and_agrees_with_r2():
    f = run(metrics(trunk_drift=0.06), ref_of("impacts"))  # R2 activada y z personal 2.5 mayor: su pareja
    assert (f.kind, f.case, f.metric, f.joint, f.rule_id) == (
        "corrective", "E_fail_P_fail_agree", "trunk_drift", "shoulder", "R2")
    assert f.observation == "Tu cuerpo se movió durante el lanzamiento"
    assert f.suggestion == MESSAGES[("trunk_drift", "mayor")][1]
    assert f.suggestion == "Prueba: mantén el cuerpo quieto hasta que salga el dardo"
    assert f.label == "Entrenadores y tus mejores tiros coinciden" and f.target_pose == "reference"


# Ruling R8: "coinciden" exige la métrica pareja; compartir el codo con R1 ya no basta.
@pytest.mark.parametrize("metric,value", [
    ("elbow_min_angle_deg", 75.0),  # z = 3, mayor
    ("follow_through_angle_deg", 175.0),  # z = 3, mayor
    ("throw_duration_ms", 420.0),  # z = 3, mayor
])
def test_hybrid_r1_with_other_elbow_metric_upper_disagrees(metric, value):
    f = run(metrics(**R1_FIRES, **{metric: value}), ref_of("impacts"))
    assert f.z[metric] == pytest.approx(3.0)
    assert (f.kind, f.case, f.metric, f.rule_id) == ("corrective", "E_fail_P_fail_disagree", metric, "R1")
    observation, suggestion = MESSAGES[(metric, "mayor")]
    assert f.observation == observation.replace("{ref}", "tus mejores tiros")
    assert f.suggestion == suggestion.replace("{ref}", "tus mejores tiros")
    assert f.label == "Según tus mejores tiros" and f.joint == metric_joint(metric) == "elbow"


def test_rule_personal_pairs_cover_active_rules_of_real_rules_toml():
    assert RULE_PERSONAL_PAIRS == {"elbow_drop": "elbow_drift", "trunk_drift": "trunk_drift"}
    for rule in RULES.rules:
        if rule.status != "active":
            continue
        pair = RULE_PERSONAL_PAIRS[rule.metric]
        assert pair in PERSONAL_METRICS and (pair, "mayor") in MESSAGES
        assert metric_joint(pair) == rule.joint, rule.id


def test_rule_without_pair_never_agrees():
    # Regla sintética activa sobre una métrica del codo sin pareja: mismo codo y "mayor", pero no coincide.
    source = Source("s1", "coach", "Fuente sintética", "https://example.invalid/s1")
    rule = Rule("X2", "follow_through_angle_deg", "active", "Obs sintética", "Prueba: algo", "elbow", "Resumen",
                (source,))
    rules = RuleSet(1, "sintetico", (rule,))
    assert rule.metric not in RULE_PERSONAL_PAIRS
    m = metrics(follow_through_angle_deg=175.0)  # activa X2 (175 > 2 × 1.0) y z personal = 3, mayor
    rr = evaluate_rules(m, rules, FLOOR, MULT)
    f = make_feedback(m, (True, None), ref_of("impacts"), [], rr, rules, FLOOR, CFG, throw_number=3)
    assert (f.kind, f.case, f.rule_id, f.metric) == ("corrective", "E_fail_P_fail_disagree", "X2",
                                                    "follow_through_angle_deg")
    assert f.label == "Según tus mejores tiros" and f.observation == "Acompañaste más que en tus mejores tiros"


# --- evaluación personal ---------------------------------------------------------


def test_largest_abs_z_wins_and_text_exact():
    f = run(metrics(elbow_drift=0.255, elbow_min_angle_deg=47.0), ref_of("impacts"))  # z 3.1 y −2.6
    assert f.kind == "deviation" and f.metric == "elbow_drift"
    assert f.z["elbow_drift"] == pytest.approx(3.1) and f.z["elbow_min_angle_deg"] == pytest.approx(-2.6)
    assert f.observation == "Tu codo se movió más que en tus mejores tiros"
    assert f.suggestion == "Prueba: deja el codo quieto hasta soltar"


def test_abs_z_tie_goes_to_personal_metrics_order():
    f = run(metrics(elbow_min_angle_deg=45.0, follow_through_angle_deg=175.0), ref_of("impacts"))  # z −3 y +3
    assert f.z["elbow_min_angle_deg"] == -3.0 and f.z["follow_through_angle_deg"] == 3.0
    assert f.metric == "elbow_min_angle_deg"


def test_messages_ref_placeholder_in_suggestion_is_replaced():
    f = run(metrics(follow_through_angle_deg=180.0), ref_of("marked"))
    assert f.observation == "Acompañaste más que en tus tiros marcados como buenos"
    assert f.suggestion == "Prueba: termina el gesto como en tus tiros marcados como buenos"


def test_abs_z_tie_elbow_drift_beats_trunk_drift():
    median = dict(MEDIAN, elbow_drift=0.5, trunk_drift=0.5)
    scale = dict(SCALE, elbow_drift=0.25, trunk_drift=0.25)
    # z = −3.0 exacto en las dos; piso vacío: E queda "none" y no interviene R2.
    f = run(metrics(elbow_drift=-0.25, trunk_drift=-0.25), ref_of("impacts", median=median, scale=scale), floor={})
    assert f.z["elbow_drift"] == -3.0 and f.z["trunk_drift"] == -3.0
    assert (f.kind, f.case, f.metric) == ("deviation", "E_none_P_fail", "elbow_drift")


def test_abs_z_exactly_at_threshold_is_not_deviation():
    f = run(metrics(elbow_min_angle_deg=70.0), ref_of("impacts"))  # z = 10 / 5 = 2.0 exacto; 10 ≫ 2 × piso
    assert f.z["elbow_min_angle_deg"] == CFG["metrics"]["z_threshold"] == 2.0
    assert (f.kind, f.case) == ("consistent", "E_ok_P_ok")


def test_difference_exactly_at_floor_condition_is_not_deviation():
    scale = dict(SCALE, elbow_min_angle_deg=0.5)
    f = run(metrics(elbow_min_angle_deg=62.0), ref_of("impacts", scale=scale))  # 2.0 == 2 × 1.0; z = 4 ≫ 2
    assert f.z["elbow_min_angle_deg"] == 4.0
    assert 62.0 - 60.0 == MULT * FLOOR["elbow_min_angle_deg"]
    assert (f.kind, f.case) == ("consistent", "E_ok_P_ok")


@pytest.mark.parametrize("bad", [math.nan, math.inf, -1.0])
def test_unusable_floor_counts_as_zero_in_personal_evaluation(bad):
    f = run(metrics(**ELBOW_DRIFT_UP), ref_of("impacts"), floor={"elbow_drift": bad})  # piso 0: basta diferencia > 0
    assert (f.kind, f.case, f.metric) == ("deviation", "E_none_P_fail", "elbow_drift")


def test_big_z_below_noise_floor_condition_is_not_deviation():
    scale = dict(SCALE, elbow_drift=0.001)
    f = run(metrics(elbow_drift=0.115), ref_of("impacts", scale=scale))  # z = 15, pero 0.015 < 2 × 0.01
    assert f.z["elbow_drift"] == pytest.approx(15.0)
    assert f.kind == "consistent"


def test_z_is_none_when_scale_or_values_missing():
    scale = dict(SCALE, trunk_drift=0.0)
    m = metrics(elbow_drift=math.nan)
    del m["throw_duration_ms"]
    median = dict(MEDIAN, follow_through_angle_deg=math.nan)
    f = run(m, ref_of("impacts", median=median, scale=scale))
    assert list(f.z) == list(PERSONAL_METRICS)
    assert f.z["elbow_drift"] is None and f.z["trunk_drift"] is None
    assert f.z["follow_through_angle_deg"] is None and f.z["throw_duration_ms"] is None
    assert f.z["elbow_min_angle_deg"] == 0.0
    assert f.kind == "consistent"


def test_elbow_drop_does_not_take_part_in_personal_evaluation():
    f = run(metrics(elbow_drop=0.9), ref_of("impacts"), floor={})  # sin piso: R1 no se evalúa
    assert "elbow_drop" not in f.z and f.kind == "consistent"


def test_zero_mad_and_zero_floor_is_insufficient_not_consistent():
    history = [ThrowRecord(f"t{i}", "jugador_1", dict(MEDIAN), ZERO_POSE,
                           None, False) for i in range(3)]
    for marked in (False, True):
        hist = [dataclasses.replace(r, marked_good=marked) for r in history]
        ref = select_reference(hist, "T20", {}, CFG)
        assert all(s == 0.0 for s in ref.scale.values())
        f = run(dict(MEDIAN), ref, floor={}, n=4)
        assert f.kind == "insufficient" and f.kind != "consistent"
        assert f.case == ("E_none_P_none" if marked else "general_insufficient")


def test_zero_mad_uses_noise_floor():
    history = [ThrowRecord(f"t{i}", "jugador_1", dict(MEDIAN), ZERO_POSE,
                           None, False) for i in range(3)]
    ref = select_reference(history, "T20", {"elbow_drift": 0.01}, CFG)
    assert ref.scale["elbow_drift"] == 0.01
    f = run(metrics(elbow_drift=0.105), ref, floor={"elbow_drift": 0.01})
    assert f.z["elbow_drift"] == pytest.approx(0.5) and math.isfinite(f.z["elbow_drift"])
    assert f.kind == "consistent" and f.case == "general_consistent"


def test_quantized_duration_takes_part_only_with_floor():
    durations = [267.0, 267.0, 300.0, 267.0, 267.0]
    history = [ThrowRecord(f"t{i}", "jugador_1", dict(MEDIAN, throw_duration_ms=d),
                           ZERO_POSE, None, False)
               for i, d in enumerate(durations)]
    ref = select_reference(history, "T20", {}, CFG)
    f = run(metrics(throw_duration_ms=400.0), ref, floor={})
    assert f.z["throw_duration_ms"] is None
    floor = {"throw_duration_ms": 66.7}
    ref = select_reference(history, "T20", floor, CFG)
    f = run(metrics(throw_duration_ms=420.0), ref, floor=floor)
    assert f.z["throw_duration_ms"] == pytest.approx((420.0 - 267.0) / 66.7)  # 2.29 y 153 > 2 × 66.7
    assert (f.kind, f.metric) == ("deviation", "throw_duration_ms")
    assert f.observation == "Lanzaste más lento que en tu tiro típico"


# --- R3 disputada ----------------------------------------------------------------


def test_disputed_rule_never_changes_feedback():
    huge = 1e6
    m = metrics(follow_through_angle_deg=huge)
    median = dict(MEDIAN, follow_through_angle_deg=huge)
    rr = evaluate_rules(m, RULES, FLOOR, MULT)
    r3 = next(r for r in rr if r.rule_id == "R3")
    assert r3.evaluated and not r3.fired
    f = run(m, ref_of("impacts", median=median), ref_metrics=[m] * 5, rule_results=rr)
    assert (f.kind, f.case) == ("consistent", "E_ok_P_ok") and f.rules_evaluated == rr
    # Aunque llegara marcada como activada, R3 no cuenta para E ni aparece en la retro.
    forged = tuple(dataclasses.replace(r, fired=True) if r.rule_id == "R3" else r for r in rr)
    f = run(m, ref_of("impacts", median=median), ref_metrics=[m] * 5, rule_results=forged)
    assert (f.kind, f.case, f.rule_id, f.conflict_rules) == ("consistent", "E_ok_P_ok", None, ())
    assert RULE["R3"].observation not in visible(f) and f.rules_evaluated == forged


def test_disputed_rule_alone_evaluated_means_e_none():
    f = run(metrics(**R1_FIRES), ref_of("impacts"), floor={"follow_through_angle_deg": 1.0})
    assert f.case == "E_none_P_ok"


def test_disputed_rule_never_in_conflict_or_text():
    m = metrics(**R1_FIRES, follow_through_angle_deg=1e6)
    f = run(m, ref_of("impacts", median=dict(MEDIAN, follow_through_angle_deg=1e6)), ref_metrics=[m] * 5)
    assert f.conflict_rules == ("R1",) and f.rule_id == "R1"
    assert all(RULE["R3"].observation not in t and RULE["R3"].suggestion[8:] not in t for t in visible(f))


# --- robustez y motivo completo ---------------------------------------------------


def test_never_raises_on_nan_missing_or_empty_inputs():
    odd = {"elbow_drift": math.nan, "trunk_drift": math.inf}
    for ref in (ref_of("impacts"), ref_of("typical"), ref_of("none"), ref_of("marked", scale=ZERO_SCALE)):
        for m in (odd, {}, metrics(**R1_FIRES)):
            f = make_feedback(m, (True, None), ref, [], (), RULES, FLOOR, CFG, throw_number=1)
            assert f.mode and f.case
            f = make_feedback(m, (True, None), ref, [{}, odd], evaluate_rules(m, RULES, FLOOR, MULT), RULES, {}, CFG,
                              throw_number=1)
            assert f.mode and f.case


def _all_cases() -> list[Feedback]:
    out = [
        run(metrics(**R1_FIRES), ref_of("impacts"), gate=(False, "no veo tu codo")),
        run(metrics(**R1_FIRES), ref_of("typical")),
        run(metrics(**ELBOW_DRIFT_UP), ref_of("typical")),
        run(metrics(), ref_of("none")),
        run(metrics(), ref_of("typical", scale=ZERO_SCALE)),
        run(metrics(), ref_of("typical")),
        run(metrics(), ref_of("impacts")),
        run(metrics(), ref_of("impacts"), floor={}),
        run(metrics(**R1_FIRES), ref_of("impacts")),
        run(metrics(**R2_FIRES), ref_of("impacts", scale=ZERO_SCALE)),
        run(metrics(**ELBOW_ANGLE_DOWN), ref_of("impacts")),
        run(metrics(**ELBOW_ANGLE_DOWN), ref_of("impacts"), floor={}),
        run(metrics(), ref_of("impacts", scale=ZERO_SCALE)),
        run(metrics(), ref_of("impacts", scale=ZERO_SCALE), floor={}),
        run(metrics(**R1_FIRES, **ELBOW_DRIFT_UP), ref_of("impacts")),
        run(metrics(**R2_FIRES, **ELBOW_ANGLE_DOWN), ref_of("impacts")),
        run(metrics(**R2_FIRES), ref_of("impacts"), ref_metrics=ref_firing(R2_FIRES, 4, 5)),
    ]
    return out


def test_every_table_cell_is_reached():
    cases = {f.case for f in _all_cases()}
    assert cases == {
        "no_eval", "general_rule", "general_deviation", "general_collecting", "general_insufficient",
        "general_consistent", "E_ok_P_ok", "E_none_P_ok", "E_fail_P_ok", "E_fail_P_none", "E_ok_P_fail",
        "E_none_P_fail", "E_ok_P_none", "E_none_P_none", "E_fail_P_fail_agree", "E_fail_P_fail_disagree",
    }


def test_feedback_carries_full_reason():
    for f in _all_cases():
        assert f.mode in ("general", "hybrid") and isinstance(f.case, str) and f.case
        assert isinstance(f.rules_evaluated, tuple) and len(f.rules_evaluated) == len(RULES.rules)
        assert all(isinstance(r, RuleResult) for r in f.rules_evaluated)
        assert [r.rule_id for r in f.rules_evaluated] == ["R1", "R2", "R3"]
        assert isinstance(f.conflict, bool) and isinstance(f.conflict_rules, tuple)
        if f.kind in ("rule", "experiment", "corrective"):
            assert f.rule_id in ("R1", "R2")
        if f.kind != "no_eval":
            assert list(f.z) == list(PERSONAL_METRICS)
        for text in visible(f):
            assert "error" not in text.lower()
        if f.suggestion:
            assert f.suggestion.startswith(("Prueba:", "Experimento opcional:"))


def test_feedback_is_serializable_and_deterministic():
    first = [json.dumps(to_jsonable(f), allow_nan=False) for f in _all_cases()]
    second = [json.dumps(to_jsonable(f), allow_nan=False) for f in _all_cases()]
    assert first == second
    f = run(metrics(elbow_drift=math.nan), ref_of("impacts"))
    assert to_jsonable(f)["z"]["elbow_drift"] is None
