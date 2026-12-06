"""Pruebas de la referencia personal (spec §9.2, §14; rulings R1 y R3 de la tarea 11)."""

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

from coach.config import load_config
from coach.logs import to_jsonable
from coach.metrics import METRIC_NAMES
from coach.reference import LABEL_IMPACTS, LABEL_MARKED, LABEL_TYPICAL, select_reference
from coach.types import Impact, PoseKey, ThrowRecord

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.toml"
CFG = load_config(CONFIG_PATH)
T20 = (0.0, 103.0)  # centro del objetivo por defecto (spec §14)


def pk(v: float = 0.0) -> PoseKey:
    return PoseKey(np.full((3, 2), v), np.full((3, 2), v + 1.0), np.full((3, 2), v + 2.0))


def imp(tid: str, dist: float | None, source: str = "detected") -> Impact:
    """Impacto a `dist` mm del T20, justo encima; `dist=None` = sin posición."""
    x, y = (None, None) if dist is None else (T20[0], T20[1] + dist)
    return Impact(tid, "jugador_1", 0, x, y, source, "S20", 20, None)


def rec(i: int, *, dist: float | None = None, source: str | None = None, marked: bool = False,
        metrics: dict | None = None, pose: PoseKey | None = None) -> ThrowRecord:
    tid = f"t{i}"
    impact = None if source is None else imp(tid, dist, source)
    m = metrics if metrics is not None else {k: float(i) for k in METRIC_NAMES}
    return ThrowRecord(tid, "jugador_1", m, pose if pose is not None else pk(float(i)), impact, marked)


def select(history, noise_floor=None, cfg=None):
    return select_reference(history, "T20", noise_floor or {}, cfg or CFG)


def cfg_with(**reference) -> dict:
    cfg = copy.deepcopy(CFG)
    cfg["reference"].update(reference)
    return cfg


# --- orden de selección -----------------------------------------------------------


def test_reference_prefers_impacts():
    dists = [9, 1, 8, 2, 7, 3, 6, 4, 5, 10]
    history = [rec(i, dist=d, source="detected", marked=True) for i, d in enumerate(dists)]
    ref = select(history)
    assert ref.kind == "impacts" and ref.label == LABEL_IMPACTS == "tus mejores tiros"
    assert ref.throw_ids == ("t1", "t3", "t5", "t7", "t8")  # distancias 1, 2, 3, 4, 5
    assert ref.impacts == tuple((0.0, 103.0 + d) for d in (1, 2, 3, 4, 5))


def test_reference_falls_back_to_marked_then_typical_then_none():
    # 4 impactos (< 5) y 3 marcas → marcas, en orden de historial.
    history = [rec(i, dist=1.0, source="detected") for i in range(4)]
    history += [rec(i, marked=True) for i in (4, 5, 6)]
    ref = select(history)
    assert ref.kind == "marked" and ref.label == LABEL_MARKED == "tus tiros marcados como buenos"
    assert ref.throw_ids == ("t4", "t5", "t6") and ref.impacts == ()

    # 2 marcas (< 3) y 3 lanzamientos → típico con todo el historial.
    history = [rec(0, marked=True), rec(1, marked=True), rec(2)]
    ref = select(history)
    assert ref.kind == "typical" and ref.label == LABEL_TYPICAL == "tu tiro típico"
    assert ref.throw_ids == ("t0", "t1", "t2") and ref.impacts == ()

    # < 3 lanzamientos → nada.
    ref = select([rec(0, marked=True), rec(1, dist=1.0, source="detected")])
    assert ref.kind == "none" and ref.label == "" and ref.throw_ids == ()
    assert ref.median == {} and ref.scale == {} and ref.pose_key is None and ref.impacts == ()
    assert select([]).kind == "none"


def test_impacts_without_xy_not_used_for_selection():
    # `segment_center` (tecleado, posición inventada en el centro del segmento) no cuenta para llegar a 5.
    history = [rec(i, dist=0.0, source="segment_center") for i in range(6)]
    history += [rec(i, dist=1.0, source="detected") for i in (6, 7, 8, 9)]
    ref = select(history)
    assert ref.kind == "typical"

    # Con 5 que sí cuentan, un `segment_center` perfecto nunca se elige.
    history.append(rec(10, dist=50.0, source="clicked"))
    ref = select(history)
    assert ref.kind == "impacts"
    assert ref.throw_ids == ("t6", "t7", "t8", "t9", "t10")


def test_reference_none_counts_as_farthest_and_is_not_drawn():
    # 4 con posición + 1 fuera de la diana = 5 → cuenta, va al final y no está en `impacts`.
    history = [rec(0, dist=None, source="none")] + [rec(i, dist=float(i), source="detected") for i in (1, 2, 3, 4)]
    ref = select(history)
    assert ref.kind == "impacts"
    assert ref.throw_ids == ("t1", "t2", "t3", "t4", "t0")
    assert ref.impacts == tuple((0.0, 103.0 + d) for d in (1, 2, 3, 4))

    # Con 6, el de fuera de la diana queda fuera de los 5 elegidos.
    history.append(rec(5, dist=99.0, source="clicked"))
    ref = select(history)
    assert ref.throw_ids == ("t1", "t2", "t3", "t4", "t5")


def test_reference_without_impact_is_not_counted():
    history = [rec(i) for i in range(4)] + [rec(i, dist=1.0, source="detected") for i in range(4, 8)]
    assert select(history).kind == "typical"


@pytest.mark.parametrize("n,k", [(5, 5), (10, 5), (17, 5), (20, 6), (30, 9), (40, 12)])
def test_reference_k_by_n(n, k):
    history = [rec(i, dist=float(n - i), source="detected") for i in range(n)]  # el último es el más cercano
    ref = select(history)
    assert ref.kind == "impacts" and len(ref.throw_ids) == k
    assert ref.throw_ids == tuple(f"t{i}" for i in range(n - 1, n - 1 - k, -1))


def test_reference_ties_keep_history_order():
    history = [rec(i, dist=5.0, source="detected") for i in range(8)]
    history[6] = rec(6, dist=1.0, source="detected")
    ref = select(history)
    assert ref.throw_ids == ("t6", "t0", "t1", "t2", "t3")


# --- estadística del conjunto ----------------------------------------------------


def typical_with(values: dict[str, list[float]], noise_floor=None):
    n = max(len(v) for v in values.values())
    history = [rec(i, metrics={m: v[i] for m, v in values.items()}) for i in range(n)]
    return select(history, noise_floor)


def test_reference_median_and_scale_by_hand():
    ref = typical_with({"elbow_drift": [0.1, 0.2, 0.3, 0.4, 1.0], "trunk_drift": [0.05] * 5})
    assert ref.kind == "typical"
    assert ref.median["elbow_drift"] == pytest.approx(0.3)
    assert ref.scale["elbow_drift"] == pytest.approx(1.4826 * 0.1)  # |v − 0.3| = .2 .1 0 .1 .7 → MAD 0.1
    assert ref.median["trunk_drift"] == pytest.approx(0.05) and ref.scale["trunk_drift"] == 0.0
    assert list(ref.median) == list(METRIC_NAMES) and list(ref.scale) == list(METRIC_NAMES)
    # Métricas que faltan en los registros: mediana nan y escala 0 (sin datos).
    assert math.isnan(ref.median["throw_duration_ms"]) and ref.scale["throw_duration_ms"] == 0.0


def test_reference_scale_uses_noise_floor_when_larger():
    ref = typical_with({"elbow_drift": [0.1, 0.2, 0.3, 0.4, 1.0], "trunk_drift": [0.05] * 5},
                       {"elbow_drift": 0.5, "trunk_drift": 0.01})
    assert ref.scale["elbow_drift"] == 0.5
    assert ref.scale["trunk_drift"] == 0.01


def test_reference_ignores_nan_values():
    ref = typical_with({"elbow_drift": [0.1, math.nan, 0.3, math.inf], "trunk_drift": [math.nan] * 4})
    assert ref.median["elbow_drift"] == pytest.approx(0.2)
    assert ref.scale["elbow_drift"] == pytest.approx(1.4826 * 0.1)
    assert math.isnan(ref.median["trunk_drift"]) and ref.scale["trunk_drift"] == 0.0


@pytest.mark.parametrize("bad", [-0.5, math.nan, math.inf, -math.inf])
def test_reference_negative_or_nan_floor_counts_as_zero(bad):
    ref = typical_with({"elbow_drift": [0.2, 0.2, 0.2]}, {"elbow_drift": bad})
    assert ref.scale["elbow_drift"] == 0.0


def test_reference_quantized_duration_scale_is_zero_without_floor_and_floor_with_it():
    durations = [267.0, 267.0, 300.0, 267.0, 267.0]  # 7–9 frames a 30 fps: MAD 0 (ruling R3)
    ref = typical_with({"throw_duration_ms": durations})
    assert ref.median["throw_duration_ms"] == 267.0 and ref.scale["throw_duration_ms"] == 0.0
    ref = typical_with({"throw_duration_ms": durations}, {"throw_duration_ms": 66.7})
    assert ref.scale["throw_duration_ms"] == 66.7


def test_reference_pose_key_is_median_per_coordinate():
    poses = [pk(0.0), pk(1.0), pk(10.0)]
    nan_pose = pk(5.0)
    nan_pose.aim[0, 0] = math.nan
    poses.append(nan_pose)
    history = [rec(i, pose=p) for i, p in enumerate(poses)]
    ref = select(history)
    assert ref.pose_key.aim[0, 0] == pytest.approx(1.0)  # mediana de 0, 1, 10 (NaN ignorado)
    assert ref.pose_key.aim[1, 1] == pytest.approx(3.0)  # mediana de 0, 1, 10, 5
    assert ref.pose_key.backswing[0, 0] == pytest.approx(4.0)
    assert ref.pose_key.release[2, 1] == pytest.approx(5.0)


def test_reference_pose_key_all_nan_coordinate_stays_nan_without_warning():
    poses = [pk(float(i)) for i in range(3)]
    for p in poses:
        p.release[1, 0] = math.nan
    ref = select([rec(i, pose=p) for i, p in enumerate(poses)])  # -W error: un aviso de numpy fallaría
    assert math.isnan(ref.pose_key.release[1, 0])
    assert ref.pose_key.release[1, 1] == pytest.approx(3.0)


def test_reference_pose_key_from_chosen_set_only():
    history = [rec(i, dist=float(i), source="detected", pose=pk(100.0 * (i >= 5))) for i in range(10)]
    ref = select(history)
    assert ref.throw_ids == ("t0", "t1", "t2", "t3", "t4")
    assert np.all(ref.pose_key.aim == 0.0)


def test_reference_is_serializable_and_deterministic():
    def history():  # dos historiales construidos por separado: nada compartido entre llamadas
        out = []
        for i in range(6):
            m = {k: float(i) for k in reversed(METRIC_NAMES)}  # claves en orden inverso al de METRIC_NAMES
            m["elbow_drift"] = math.nan
            out.append(rec(i, dist=float(i), source="detected", metrics=m))
        return out

    a, b = select(history()), select(history())
    assert a.throw_ids == ("t0", "t1", "t2", "t3", "t4")
    assert list(a.median) == list(METRIC_NAMES) and list(a.scale) == list(METRIC_NAMES)
    ja, jb = to_jsonable(a), to_jsonable(b)
    assert json.dumps(ja, allow_nan=False) == json.dumps(jb, allow_nan=False)
    assert list(ja["median"]) == list(METRIC_NAMES) and ja["median"]["elbow_drift"] is None
    assert ja["throw_ids"] == ["t0", "t1", "t2", "t3", "t4"]
    for ref in (select(history()[:3]), select(history()[:2])):  # típico y nada
        json.dumps(to_jsonable(ref), allow_nan=False)


# --- umbrales leídos de cfg["reference"] -------------------------------------------


def test_reference_min_impacts_comes_from_cfg():
    history = [rec(i, dist=float(i), source="detected") for i in range(3)]
    assert select(history).kind == "typical"  # por defecto hacen falta 5
    ref = select(history, cfg=cfg_with(min_impacts=3))
    assert ref.kind == "impacts" and ref.throw_ids == ("t0", "t1", "t2")


def test_reference_top_fraction_comes_from_cfg():
    history = [rec(i, dist=float(i), source="detected") for i in range(20)]
    assert len(select(history).throw_ids) == 6  # 0.3 × 20
    ref = select(history, cfg=cfg_with(top_fraction=0.5))
    assert ref.throw_ids == tuple(f"t{i}" for i in range(10))


def test_reference_min_marked_comes_from_cfg():
    history = [rec(0, marked=True), rec(1, marked=True), rec(2)]
    assert select(history).kind == "typical"  # por defecto hacen falta 3 marcas
    ref = select(history, cfg=cfg_with(min_marked=2))
    assert ref.kind == "marked" and ref.throw_ids == ("t0", "t1")


def test_reference_min_history_comes_from_cfg():
    history = [rec(i) for i in range(3)]
    assert select(history).kind == "typical"
    assert select(history, cfg=cfg_with(min_history=4)).kind == "none"
