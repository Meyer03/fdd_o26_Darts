"""Bases por jugador (spec §9.2): archivo `baselines/<player_id>.jsonl` y comparación del montaje.

Una base son 15–20 lanzamientos grabados con `B` antes de la partida. El archivo empieza con una línea
`setup` (resolución y medianas de las longitudes de brazo superior y tronco en píxeles) y sigue con una
línea por tiro (`ThrowRecord`). Al usar la base en otra sesión se compara ese montaje con el del primer
lanzamiento (±15 %): si la cámara se movió, la base no sirve.

La comparación y el estado de la base en curso son puros; la E/S está solo en `write_baseline` y
`read_baseline`. Este módulo no escribe logs: la app registra los eventos.
"""

import json
import math
import os
import tempfile
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np

from coach import phases
from coach.impacts import POSITION_SOURCES
from coach.kinematics import smooth_window
from coach.logs import to_jsonable
from coach.types import Impact, PoseKey, ThrowRecord, ThrowWindow

SETUP_TOLERANCE = 0.15  # ±15 % (spec §9.2)
BASELINE_TARGET = 20  # la base se cierra sola al llegar aquí
BASELINE_MIN = 15  # mínimo para guardar al terminar con B
SCHEMA_VERSION = 1

SETUP_KEYS = ("width", "height", "upper_arm_px", "trunk_px")
LENGTH_KEYS = ("upper_arm_px", "trunk_px")
POSE_NAMES = ("aim", "backswing", "release")
POSE_SHAPE = (3, 2)
THROW_KEYS = {"schema_version", "event", "throw_id", "player_id", "metrics", "pose_key", "impact", "marked_good"}
IMPACT_KEYS = tuple(f.name for f in fields(Impact))
EDGE_REL_TOL = 1e-9  # el borde exacto (±15 % justo) cuenta como coincide pese al redondeo binario


# --- montaje (puro) ---


def window_setup(window: ThrowWindow, cfg: dict) -> dict:
    """Montaje de UNA ventana: ancho y alto del último frame y longitudes (mediana, px) de brazo y tronco.

    Las longitudes salen de los landmarks suavizados como las métricas; una que no se puede medir es `nan`.
    """
    last = window.frames[-1]
    smoothed = smooth_window(window.frames, cfg)
    return {
        "width": int(last.width),
        "height": int(last.height),
        "upper_arm_px": phases.upper_arm_length(smoothed, cfg["arm"]["side"]),
        "trunk_px": phases.trunk_length(smoothed),
    }


def _median_finite(values: list[float]) -> float:
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    return float(np.median(v)) if v.size else float("nan")


def median_setup(setups: list[dict]) -> dict:
    """Mediana por longitud ignorando no finitos (`nan` si no queda ninguno); `width`/`height` del último."""
    if not setups:
        raise ValueError("no hay ningún montaje del que sacar la mediana")
    last = setups[-1]
    out = {"width": int(last["width"]), "height": int(last["height"])}
    for key in LENGTH_KEYS:
        out[key] = _median_finite([s[key] for s in setups])
    return out


def _usable(length) -> bool:
    return isinstance(length, (int, float)) and math.isfinite(length) and length > 0


def _outside(base: float, current: float, tolerance: float) -> bool:
    diff, limit = abs(current - base), tolerance * base
    return diff > limit and not math.isclose(diff, limit, rel_tol=EDGE_REL_TOL)


def setup_matches(base: dict, current: dict, tolerance: float = SETUP_TOLERANCE) -> bool | None:
    """¿El montaje actual coincide con el de la base?

    `False` si la resolución difiere; `None` (no se puede comprobar) si el brazo superior no es finito y > 0
    en alguno de los dos; `False` si el brazo, o el tronco cuando es medible en los dos, difiere más de
    `tolerance` × base; `True` en otro caso. El borde exacto cuenta como coincide.
    """
    if int(base["width"]) != int(current["width"]) or int(base["height"]) != int(current["height"]):
        return False
    if not (_usable(base["upper_arm_px"]) and _usable(current["upper_arm_px"])):
        return None
    if _outside(base["upper_arm_px"], current["upper_arm_px"], tolerance):
        return False
    if _usable(base["trunk_px"]) and _usable(current["trunk_px"]):
        if _outside(base["trunk_px"], current["trunk_px"], tolerance):
            return False
    return True


class BaselineRecording:
    """Estado de la base que se está grabando con `B` (puro): qué tiros contaron y el montaje de cada uno."""

    def __init__(self, player_id: str):
        self.player_id = player_id
        self.throw_ids: list[str] = []
        self.setups: list[dict] = []

    @property
    def count(self) -> int:
        return len(self.throw_ids)

    @property
    def enough(self) -> bool:
        """Hay tiros suficientes para guardar al terminar con `B`."""
        return self.count >= BASELINE_MIN

    @property
    def complete(self) -> bool:
        """Llegó a `BASELINE_TARGET`: se cierra sola."""
        return self.count >= BASELINE_TARGET

    def add(self, throw_id: str, setup: dict) -> None:
        self.throw_ids.append(throw_id)
        self.setups.append(dict(setup))


# --- archivo ---


def _dumps(obj: dict) -> str:
    return json.dumps(to_jsonable(obj), allow_nan=False, ensure_ascii=False)


def write_baseline(path: Path, player_id: str, setup: dict, records: list[ThrowRecord]) -> None:
    """Escribe la base completa en un temporal de la misma carpeta y lo pone en su sitio con `os.replace`.

    Nunca deja un archivo a medias: si algo falla, la base anterior (si había) queda intacta y el
    temporal se quita. Sustituye la base anterior del mismo jugador. Lanza `OSError` si no se puede escribir.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        _dumps({
            "schema_version": SCHEMA_VERSION,
            "event": "setup",
            "player_id": player_id,
            **{key: setup[key] for key in SETUP_KEYS},
            "throws": len(records),
        })
    ]
    for rec in records:
        lines.append(_dumps({
            "schema_version": SCHEMA_VERSION,
            "event": "throw",
            "throw_id": rec.throw_id,
            "player_id": rec.player_id,
            "metrics": rec.metrics,
            "pose_key": {name: getattr(rec.pose_key, name) for name in POSE_NAMES},
            "impact": asdict(rec.impact) if rec.impact is not None else None,
            "marked_good": bool(rec.marked_good),
        }))
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write("".join(line + "\n" for line in lines))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)  # el temporal que acabamos de crear; la base anterior no se toca
        raise


def _reject_constant(name: str):
    raise ValueError(f"constante no JSON: {name}")


def _number(value, what: str) -> float:
    """Número JSON (`null` → `nan`); `bool` y texto no cuentan."""
    if value is None:
        return float("nan")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{what} no es un número (llegó {json.dumps(value)})")
    return float(value)


def _integer(value, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{what} no es un entero (llegó {json.dumps(value)})")
    return value


def _pose(value, what: str) -> np.ndarray:
    if not isinstance(value, list) or len(value) != POSE_SHAPE[0]:
        raise ValueError(f"{what} no es una pose 3×2")
    rows = []
    for row in value:
        if not isinstance(row, list) or len(row) != POSE_SHAPE[1]:
            raise ValueError(f"{what} no es una pose 3×2")
        rows.append([_number(v, what) for v in row])
    return np.array(rows, dtype=np.float64)


def _impact(value, what: str) -> Impact | None:
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != set(IMPACT_KEYS):
        raise ValueError(f"{what}: el impacto debe ser null o un objeto con {list(IMPACT_KEYS)}")
    if value["position_source"] not in POSITION_SOURCES:
        raise ValueError(f"{what}: position_source desconocido {value['position_source']!r}")
    return Impact(**value)


def _check_line(obj, n: int, event: str, player_id: str) -> dict:
    what = f"línea {n}"
    if not isinstance(obj, dict):
        raise ValueError(f"{what} no es un objeto")
    if obj.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"{what}: schema_version {obj.get('schema_version')!r} (se esperaba {SCHEMA_VERSION})")
    if obj.get("event") != event:
        raise ValueError(f"{what}: event {obj.get('event')!r} (se esperaba {event!r})")
    if obj.get("player_id") != player_id:
        raise ValueError(f"{what}: player_id {obj.get('player_id')!r} (se esperaba {player_id!r})")
    return obj


def _setup_from(obj: dict) -> tuple[dict, int]:
    missing = [k for k in (*SETUP_KEYS, "throws") if k not in obj]
    if missing:
        raise ValueError(f"línea 1: faltan {missing}")
    setup = {
        "width": _integer(obj["width"], "width"),
        "height": _integer(obj["height"], "height"),
        "upper_arm_px": _number(obj["upper_arm_px"], "upper_arm_px"),
        "trunk_px": _number(obj["trunk_px"], "trunk_px"),
    }
    return setup, _integer(obj["throws"], "throws")


def _record_from(obj: dict, n: int) -> ThrowRecord:
    what = f"línea {n}"
    missing = sorted(THROW_KEYS - set(obj))
    if missing:
        raise ValueError(f"{what}: faltan {missing}")
    if not isinstance(obj["throw_id"], str):
        raise ValueError(f"{what}: throw_id no es texto")
    metrics = obj["metrics"]
    if not isinstance(metrics, dict):
        raise ValueError(f"{what}: metrics no es un objeto")
    pk = obj["pose_key"]
    if not isinstance(pk, dict) or any(name not in pk for name in POSE_NAMES):
        raise ValueError(f"{what}: pose_key debe tener {list(POSE_NAMES)}")
    if not isinstance(obj["marked_good"], bool):
        raise ValueError(f"{what}: marked_good no es true/false")
    return ThrowRecord(
        throw_id=obj["throw_id"],
        player_id=obj["player_id"],
        metrics={str(k): _number(v, f"{what}: la métrica '{k}'") for k, v in metrics.items()},
        pose_key=PoseKey(*(_pose(pk[name], f"{what}: pose_key.{name}") for name in POSE_NAMES)),
        impact=_impact(obj["impact"], what),
        marked_good=obj["marked_good"],
    )


def read_baseline(path: Path, player_id: str) -> tuple[dict, list[ThrowRecord]] | None:
    """Lee la base de `player_id`: `(setup, registros)`, o `None` si el archivo no existe.

    Lanza `ValueError` con la causa si no se puede leer o no cumple el formato (JSON estricto, primera
    línea `setup`, `schema_version` 1, el mismo `player_id` en todas las líneas, tantos tiros como dice
    `throws`, cada tiro con métricas, pose 3×2, impacto y marca válidos). `null` vuelve a ser `nan`.
    """
    try:
        data = Path(path).read_bytes()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise ValueError(f"no se puede leer: {exc}") from exc
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"no es UTF-8 válido: {exc}") from exc
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("el archivo está vacío")
    objs = []
    for n, line in enumerate(lines, start=1):
        try:
            objs.append(json.loads(line, parse_constant=_reject_constant))
        except json.JSONDecodeError as exc:
            raise ValueError(f"línea {n}: no es JSON válido: {exc}") from exc
    setup, throws = _setup_from(_check_line(objs[0], 1, "setup", player_id))
    records = [_record_from(_check_line(obj, n, "throw", player_id), n) for n, obj in enumerate(objs[1:], start=2)]
    if throws != len(records):
        raise ValueError(f"la línea setup dice {throws} tiros y el archivo tiene {len(records)}")
    return setup, records
