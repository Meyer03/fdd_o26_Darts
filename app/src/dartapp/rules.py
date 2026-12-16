# Copiado de coach/src/coach/rules.py (2026-12-15). Los cambios de fórmula se hacen primero allá.
"""Reglas técnicas externas: carga con validación estricta y evaluación pura."""

import math
import tomllib
from pathlib import Path

from dartapp.config import config_hash
from dartapp.metrics import METRIC_NAMES
from dartapp.types import Rule, RuleResult, RuleSet, Source

DIRECTIONS = ("greater",)
STATUSES = ("active", "disputed")
JOINTS = ("elbow", "shoulder")
SOURCE_TYPES = ("coach", "science", "video")
SUGGESTION_PREFIX = "Prueba:"
_RULE_TEXT_FIELDS = ("id", "metric", "direction", "status", "observation", "suggestion", "joint", "evidence_summary")
_SOURCE_FIELDS = ("id", "type", "title", "url")


def _text(table: dict, field: str, where: str) -> str:
    """Devuelve un campo de texto no vacío o lanza ValueError nombrando `where` y el campo."""
    value = table.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: falta o está vacío el campo '{field}'")
    return value


def _choice(value: str, allowed: tuple[str, ...], field: str, where: str) -> None:
    if value not in allowed:
        raise ValueError(f"{where}: '{field}' debe ser uno de {', '.join(allowed)} (llegó '{value}')")


def _parse_source(table: object, where: str, n: int) -> Source:
    where = f"{where}, fuente {n}"
    if not isinstance(table, dict):
        raise ValueError(f"{where}: 'sources' debe ser una lista de tablas")
    vals = {f: _text(table, f, where) for f in _SOURCE_FIELDS}
    _choice(vals["type"], SOURCE_TYPES, "type", where)
    return Source(**vals)


def _parse_rule(table: object, pos: int, seen: set[str]) -> Rule:
    if not isinstance(table, dict):
        raise ValueError(f"regla {pos}: debe ser una tabla")
    rid = table.get("id")
    where = f"regla {rid}" if isinstance(rid, str) and rid.strip() else f"regla {pos}"
    vals = {f: _text(table, f, where) for f in _RULE_TEXT_FIELDS}
    if vals["id"] in seen:
        raise ValueError(f"{where}: campo 'id' repetido")
    _choice(vals["metric"], METRIC_NAMES, "metric", where)
    _choice(vals["direction"], DIRECTIONS, "direction", where)
    _choice(vals["status"], STATUSES, "status", where)
    _choice(vals["joint"], JOINTS, "joint", where)
    if not vals["suggestion"].startswith(SUGGESTION_PREFIX):
        raise ValueError(f"{where}: 'suggestion' debe empezar por '{SUGGESTION_PREFIX}'")
    raw_sources = table.get("sources")
    if not isinstance(raw_sources, list) or not raw_sources:
        raise ValueError(f"{where}: falta al menos una fuente en 'sources'")
    sources = tuple(_parse_source(s, where, i) for i, s in enumerate(raw_sources, start=1))
    seen.add(vals["id"])
    del vals["direction"]  # se valida, pero no forma parte del contrato `Rule`
    return Rule(sources=sources, **vals)


def load_rules(path: Path) -> RuleSet:
    """Lee y valida `rules.toml`. El hash es el mismo `config_hash` que registra `Session`."""
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    version = raw.get("rules_version")
    if isinstance(version, bool) or not isinstance(version, int):
        raise ValueError("rules_version: falta o no es un entero")
    raw_rules = raw.get("rules")
    if not isinstance(raw_rules, list):
        raise ValueError("rules: debe ser una lista de reglas")
    seen: set[str] = set()
    rules = tuple(_parse_rule(t, i, seen) for i, t in enumerate(raw_rules, start=1))
    return RuleSet(version=version, hash=config_hash(raw), rules=rules)


def _finite(x: object) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def evaluate_rules(
    metrics: dict[str, float],
    rules: RuleSet,
    noise_floor: dict[str, float],
    multiplier: float,
) -> tuple[RuleResult, ...]:
    """Una entrada por regla, en el orden del archivo. Umbral = multiplicador × piso de ruido.

    Sin piso utilizable la regla no se evalúa. Una regla `disputed` se evalúa pero nunca se activa.
    """
    results = []
    for rule in rules.rules:
        value = metrics.get(rule.metric)
        value = float(value) if _finite(value) else None
        floor = noise_floor.get(rule.metric)
        if not _finite(floor) or floor <= 0:
            results.append(RuleResult(rule.id, value, None, False, False))
            continue
        threshold = multiplier * floor
        if value is None:
            results.append(RuleResult(rule.id, None, threshold, False, False))
            continue
        fired = rule.status == "active" and value > threshold
        results.append(RuleResult(rule.id, value, threshold, fired, True))
    return tuple(results)
