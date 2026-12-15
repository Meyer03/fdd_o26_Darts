"""Regresión sobre los casos fijos reales (S5/S6): un caso que pasaba no puede dejar de pasar.

Una mejora se acepta actualizando tests/fixtures/baseline.json en el mismo commit de la
hipótesis, con la tabla antes/después en el PR (python -m dartscore.evaluate ... --json).
"""

import json
from pathlib import Path

import pytest

from dartscore.evaluate import default_config, evaluate_dir
from dartscore.fixtures import list_cases

FIXTURES = Path(__file__).resolve().parent / "fixtures"
BASELINE = FIXTURES / "baseline.json"


def test_fixtures_do_not_regress():
    if not list_cases(FIXTURES):
        pytest.skip("Todavía no hay casos fijos reales (Tarea 11 del plan del día 2)")
    if not BASELINE.exists():
        pytest.fail("Hay casos fijos pero falta baseline.json: corre dartscore.evaluate con --json")
    before = json.loads(BASELINE.read_text())["cases"]
    results, _ = evaluate_dir(FIXTURES, default_config())
    now = {r.name: r.passed for r in results}
    regressed = [name for name, c in before.items() if c["passed"] and not now.get(name, False)]
    assert regressed == [], f"Casos que pasaban y ya no: {regressed}"
