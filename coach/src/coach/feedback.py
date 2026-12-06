"""Motor híbrido de retroalimentación (spec §10): una retro por lanzamiento y el motivo completo.

Función pura y determinista: sin E/S, sin reloj, sin pygame. Junta dos evaluaciones:
- E (externa): las reglas `active` de `rules.toml`, ya evaluadas con `evaluate_rules`;
- P (personal): el z robusto de cada métrica contra la referencia personal (`coach.reference`).

Una regla `disputed` (R3) viaja en `rules_evaluated` pero nunca cuenta para E ni aparece en la retro.
La regla externa nunca se impone sobre los mejores tiros: si choca con ellos se registra el conflicto
y solo se muestra como experimento. Los textos son copia literal de la spec §10.2, §10.3 y §11.
"Coinciden" (`corrective` con la regla) sigue el ruling R8: exige la métrica pareja de la regla, no solo la
misma articulación.
"""

from coach.reference import LABEL_TYPICAL, is_finite_number, noise_floor_of
from coach.rules import evaluate_rules
from coach.types import Feedback, Reference, Rule, RuleResult, RuleSet

# Métricas de la tabla §10.3, en el orden que desempata |z| iguales. `elbow_drop` solo se usa en R1.
PERSONAL_METRICS = (
    "elbow_drift",
    "trunk_drift",
    "elbow_min_angle_deg",
    "follow_through_angle_deg",
    "throw_duration_ms",
)

# (métrica, dirección respecto a la referencia) → (observación, sugerencia). `{ref}` = etiqueta de la referencia.
MESSAGES: dict[tuple[str, str], tuple[str, str]] = {
    ("elbow_drift", "mayor"): ("Tu codo se movió más que en {ref}", "Prueba: deja el codo quieto hasta soltar"),
    ("elbow_drift", "menor"): ("Tu codo se movió menos que en {ref}", "Prueba: repite este codo firme"),
    ("trunk_drift", "mayor"): (
        "Tu cuerpo se movió más que en {ref}",
        "Prueba: mantén el cuerpo quieto hasta que salga el dardo",
    ),
    ("trunk_drift", "menor"): ("Tu cuerpo se movió menos que en {ref}", "Prueba: repite esta postura"),
    ("elbow_min_angle_deg", "menor"): ("Retrocediste más que en {ref}", "Prueba: lleva la mano un poco menos atrás"),
    ("elbow_min_angle_deg", "mayor"): ("Retrocediste menos que en {ref}", "Prueba: lleva la mano un poco más atrás"),
    ("follow_through_angle_deg", "menor"): (
        "Acompañaste menos que en {ref}",
        "Prueba: termina con la mano apuntando a la diana",
    ),
    ("follow_through_angle_deg", "mayor"): ("Acompañaste más que en {ref}", "Prueba: termina el gesto como en {ref}"),
    ("throw_duration_ms", "mayor"): ("Lanzaste más lento que en {ref}", "Prueba: un ritmo un poco más ágil"),
    ("throw_duration_ms", "menor"): (
        "Lanzaste más rápido que en {ref}",
        "Prueba: tómate un instante más al apuntar",
    ),
}

# Textos de estado (spec §10.2 y §11). Se rellenan con `str.format`.
STATE_TEXTS = {
    "no_eval": "No pude evaluar este lanzamiento: {motivo}",
    "collecting": "Lanzamiento {n} registrado. Sin observaciones por ahora",
    "insufficient": "Lanzamiento {n} registrado: necesito más tiros para comparar",
    "baseline": "Grabando base {k}/{n}",
    "setup_mismatch": "La cámara se movió: graba la base otra vez",
    "no_impact": "sin dato de la diana",
}
NO_PHASES_REASON = "no reconocí las fases del lanzamiento"

LABEL_RULE = "Recomendación de entrenadores"
LABEL_CONFLICT = "Tus mejores tiros no siguen esta regla: es opcional"
LABEL_AGREE = "Entrenadores y tus mejores tiros coinciden"
LABEL_ACCORDING = "Según {ref}"
CONSISTENT_OBSERVATION = "Como en {ref}"
CONSISTENT_SUGGESTION = "Prueba: repite este mismo lanzamiento"
SUGGESTION_PREFIX = "Prueba:"
EXPERIMENT_PREFIX = "Experimento opcional:"

# Pareja de cada regla (por `Rule.metric`) para que "coinciden": decisión del 2026-12-05 (ruling R8), más estricta
# que compartir articulación, para que la observación de la regla y la sugerencia personal hablen de lo mismo.
RULE_PERSONAL_PAIRS = {"elbow_drop": "elbow_drift", "trunk_drift": "trunk_drift"}

_REF_MARK = "{ref}"
_HYBRID_KINDS = ("impacts", "marked")


def metric_joint(metric: str) -> str:
    """Articulación ligada a la métrica (spec §10.2): hombro para `trunk_drift`, codo para el resto."""
    return "shoulder" if metric == "trunk_drift" else "elbow"


def _with_ref(text: str, label: str) -> str:
    return text.replace(_REF_MARK, label)


def _experiment(suggestion: str) -> str:
    """"Prueba: …" → "Experimento opcional: …". Sin ese prefijo (load_rules lo exige) se antepone igual."""
    if suggestion.startswith(SUGGESTION_PREFIX):
        return EXPERIMENT_PREFIX + suggestion[len(SUGGESTION_PREFIX):]
    return f"{EXPERIMENT_PREFIX} {suggestion}"


def _external(rules: RuleSet, rule_results: tuple[RuleResult, ...]) -> tuple[str, list[Rule]]:
    """(E, reglas `active` activadas en orden del archivo). E: "fail", "ok" o "none" (sin evaluar)."""
    by_id: dict[str, RuleResult] = {}
    for r in rule_results:
        by_id.setdefault(r.rule_id, r)
    active = [(rule, by_id.get(rule.id)) for rule in rules.rules if rule.status == "active"]
    fired = [rule for rule, res in active if res is not None and res.fired]
    if fired:
        return "fail", fired
    if any(res is not None and res.evaluated for _, res in active):
        return "ok", []
    return "none", []


def _personal(
    metrics: dict, ref: Reference, noise_floor: dict[str, float], cfg: dict
) -> tuple[str, dict[str, float | None], str | None, str | None]:
    """(P, z, métrica que cuenta, dirección). P: "fail", "ok" o "none" (ninguna escala > 0)."""
    z_threshold = cfg["metrics"]["z_threshold"]
    multiplier = cfg["metrics"]["noise_floor_multiplier"]
    z: dict[str, float | None] = {}
    best: str | None = None
    for m in PERSONAL_METRICS:
        value, center, scale = metrics.get(m), ref.median.get(m), ref.scale.get(m)
        if not (is_finite_number(value) and is_finite_number(center) and is_finite_number(scale) and scale > 0):
            z[m] = None  # sin datos suficientes: no participa, y nunca cuenta como "cumple"
            continue
        z[m] = (float(value) - center) / scale
        deviates = abs(z[m]) > z_threshold and abs(value - center) > multiplier * noise_floor_of(noise_floor, m)
        if deviates and (best is None or abs(z[m]) > abs(z[best])):  # estricto: el empate queda en el orden
            best = m
    if best is not None:
        return "fail", z, best, "mayor" if metrics[best] > ref.median[best] else "menor"
    if all(v is None for v in z.values()):
        return "none", z, None, None
    return "ok", z, None, None


def _conflict_rules(
    fired: list[Rule], ref_metrics: list[dict[str, float]], rules: RuleSet, noise_floor: dict[str, float], cfg: dict
) -> tuple[str, ...]:
    """Ids de las reglas activadas que también se activan en MÁS de la mitad de los tiros de referencia."""
    multiplier = cfg["metrics"]["noise_floor_multiplier"]
    counts = {rule.id: 0 for rule in fired}
    for m in ref_metrics:
        for res in evaluate_rules(m, rules, noise_floor, multiplier):
            if res.rule_id in counts and res.fired:
                counts[res.rule_id] += 1
    return tuple(rule.id for rule in fired if 2 * counts[rule.id] > len(ref_metrics))


def make_feedback(
    metrics: dict[str, float] | None,
    gate: tuple[bool, str | None],
    ref: Reference,
    ref_metrics: list[dict[str, float]],
    rule_results: tuple[RuleResult, ...],
    rules: RuleSet,
    noise_floor: dict[str, float],
    cfg: dict,
    *,
    throw_number: int,
) -> Feedback:
    """Una retro con su motivo, en el orden exacto de la spec §10.2 (ver la tabla de `case` en los rulings)."""
    mode = "hybrid" if ref.kind in _HYBRID_KINDS else "general"
    rule_results = tuple(rule_results)

    def build(kind, case, observation="", suggestion="", label="", metric=None, joint=None, target_pose=None,
              rule_id=None, z=None, conflict=False, conflict_rules=()):
        return Feedback(kind, observation, suggestion, label, metric, joint, target_pose, z if z is not None else {},
                        mode, case, rule_id, rule_results, conflict, conflict_rules)

    # 1. Compuerta de calidad.
    if not gate[0] or metrics is None:
        reason = gate[1] if not gate[0] and gate[1] else NO_PHASES_REASON
        return build("no_eval", "no_eval", STATE_TEXTS["no_eval"].format(motivo=reason))

    e, fired = _external(rules, rule_results)
    p, z, metric, direction = _personal(metrics, ref, noise_floor, cfg)
    collecting = STATE_TEXTS["collecting"].format(n=throw_number)
    insufficient = STATE_TEXTS["insufficient"].format(n=throw_number)

    def rule_feedback(kind, case, rule, label, conflict=False, conflict_rules=()):
        suggestion = _experiment(rule.suggestion) if kind == "experiment" else rule.suggestion
        return build(kind, case, rule.observation, suggestion, label, rule.metric, rule.joint, "own_aim", rule.id, z,
                     conflict, conflict_rules)

    def personal_feedback(kind, case, rule_id=None, conflict=False, conflict_rules=()):
        observation, suggestion = (_with_ref(t, ref.label) for t in MESSAGES[(metric, direction)])
        return build(kind, case, observation, suggestion, _with_ref(LABEL_ACCORDING, ref.label), metric,
                     metric_joint(metric), "reference", rule_id, z, conflict, conflict_rules)

    # 2. Modo general: la referencia es `typical` o `none`.
    if mode == "general":
        if e == "fail":
            return rule_feedback("rule", "general_rule", fired[0], LABEL_RULE)
        if ref.kind == "typical" and p == "fail":
            return personal_feedback("deviation", "general_deviation")
        if ref.kind == "none":
            return build("collecting", "general_collecting", collecting, z=z)
        if p == "none":
            return build("insufficient", "general_insufficient", insufficient, z=z)
        return build("consistent", "general_consistent", _with_ref(CONSISTENT_OBSERVATION, LABEL_TYPICAL),
                     CONSISTENT_SUGGESTION, _with_ref(LABEL_ACCORDING, LABEL_TYPICAL), z=z)

    # 3. Modo híbrido: tabla E × P.
    case = f"E_{e}_P_{p}"
    if e != "fail":
        if p == "ok":
            return build("consistent", case, _with_ref(CONSISTENT_OBSERVATION, ref.label), CONSISTENT_SUGGESTION,
                         _with_ref(LABEL_ACCORDING, ref.label), target_pose="reference", z=z)
        if p == "fail":
            return personal_feedback("deviation", case)
        return build("insufficient", case, insufficient, z=z)

    rule = fired[0]
    conflict_rules = _conflict_rules(fired, ref_metrics, rules, noise_floor, cfg)
    conflict = rule.id in conflict_rules
    if p != "fail":
        label = LABEL_CONFLICT if conflict else LABEL_RULE
        return rule_feedback("experiment", case, rule, label, conflict, conflict_rules)
    # Coinciden: la métrica personal es la pareja de la regla, en dirección "mayor", y la regla no está en conflicto.
    if RULE_PERSONAL_PAIRS.get(rule.metric) == metric and direction == "mayor" and not conflict:
        suggestion = _with_ref(MESSAGES[(metric, "mayor")][1], ref.label)
        return build("corrective", "E_fail_P_fail_agree", rule.observation, suggestion, LABEL_AGREE, metric,
                     metric_joint(metric), "reference", rule.id, z, conflict, conflict_rules)
    # No coinciden o hay conflicto: gana la desviación personal y la regla queda como secundaria.
    return personal_feedback("corrective", "E_fail_P_fail_disagree", rule.id, conflict, conflict_rules)
