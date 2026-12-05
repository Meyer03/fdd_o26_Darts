"""Pipeline puro de un lanzamiento: ventana → fases → compuerta → métricas → reglas → retro.

Sin E/S, sin reloj, sin pygame y sin estado entre llamadas (coach/AGENTS.md C2): el One Euro se crea
dentro de `smooth_window` en cada llamada y nada de lo que entra se modifica. No atrapa excepciones:
si algo lanza, decide la app.

- `evaluate`: la ruta en vivo; elige la referencia con el historial del jugador.
- `evaluate_with_reference`: la usará el replay (Tarea 13), que no tiene el historial: todo lo que
  necesita (referencia, métricas de sus tiros, piso de ruido, reglas, config) llega por argumentos y
  se guarda en la línea `throw`.
"""

from coach.feedback import NO_PHASES_REASON, make_feedback
from coach.kinematics import smooth_window
from coach.metrics import compute_metrics, pose_key
from coach.phases import find_phases, quality_gate
from coach.reference import select_reference
from coach.rules import evaluate_rules
from coach.types import Reference, RuleSet, ThrowRecord, ThrowResult, ThrowWindow


def reference_metrics(history: list[ThrowRecord], reference: Reference) -> list[dict[str, float]]:
    """Métricas de los lanzamientos de `reference.throw_ids`, en ese mismo orden (copias)."""
    by_id = {r.throw_id: r.metrics for r in history}
    return [dict(by_id[throw_id]) for throw_id in reference.throw_ids]


def evaluate_with_reference(
    window: ThrowWindow,
    reference: Reference,
    ref_metrics: list[dict[str, float]],
    throw_number: int,
    noise_floor: dict,
    rules: RuleSet,
    cfg: dict,
) -> ThrowResult:
    """Evalúa un lanzamiento contra una referencia ya elegida."""
    side = cfg["arm"]["side"]
    quality = cfg["quality"]
    smoothed = smooth_window(window.frames, cfg)
    phases = find_phases(window, smoothed, cfg)
    # Con `phases=None` la compuerta mira toda la ventana: si falla, gana el motivo de la articulación.
    gate = quality_gate(
        window, phases, side, quality["min_visibility"], min_frame_fraction=quality["min_frame_fraction"]
    )
    if gate[0] and phases is None:
        gate = (False, NO_PHASES_REASON)
    if gate[0]:
        metrics = compute_metrics(window, phases, smoothed, side)
        key = pose_key(smoothed, phases, side)
        rule_results = evaluate_rules(metrics, rules, noise_floor, cfg["metrics"]["noise_floor_multiplier"])
    else:
        metrics, key, rule_results = None, None, ()
    feedback = make_feedback(
        metrics, gate, reference, ref_metrics, rule_results, rules, noise_floor, cfg, throw_number=throw_number
    )
    return ThrowResult(phases, gate, metrics, key, reference, feedback)


def evaluate(
    window: ThrowWindow,
    history: list[ThrowRecord],
    target: str,
    noise_floor: dict,
    rules: RuleSet,
    cfg: dict,
    *,
    throw_number: int,
) -> ThrowResult:
    """`history` = lanzamientos ANTERIORES evaluados del jugador, en orden cronológico (sin el actual)."""
    reference = select_reference(history, target, noise_floor, cfg)
    ref_metrics = reference_metrics(history, reference)
    return evaluate_with_reference(window, reference, ref_metrics, throw_number, noise_floor, rules, cfg)
