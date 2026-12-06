"""Replay sin conexión: cd coach && PYTHONPATH=src .venv/bin/python -m coach.replay <subcomando> ...

Subcomandos:
- `detector <recording.jsonl|.jsonl.gz> [más archivos…] [--config RUTA] [--max-lag-ms 3000]
  [--tolerance-ms 300]`: pasa un detector nuevo por todos los frames de cada grabación y compara sus
  picos con las marcas `L` (criterios 3 y 4 de la spec §13). Solo lee: no escribe nada en disco.
- `throws <carpeta de sesión>`: recalcula cada línea `throw` de `throws.jsonl` con
  `evaluate_with_reference`, la config y las reglas de las instantáneas de la sesión
  (`config.snapshot.toml`, `rules.snapshot.toml`; nunca las actuales) y la referencia, sus métricas y
  el piso de ruido guardados en la línea, y comprueba que sale lo mismo (spec §12 "Replay", criterio 7
  de §13, coach/AGENTS.md C2 y C5). Imprime cada campo distinto y termina con `idénticos I/N`. Solo lee.

La lógica es pura (`run_detector`, `score_detections`, `replay_throws`); la CLI solo interpreta
argumentos e imprime. Los fallos de entrada (archivo o config ilegibles, config sin una clave, grabación
sin frames, sesión sin instantáneas) se explican en una línea en stderr y dan código de salida 1, sin traza.
"""

import argparse
import json
import math
import statistics
import sys
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np

from coach.config import config_hash, load_config
from coach.detector import Detector
from coach.evaluate import evaluate_with_reference
from coach.logs import to_jsonable
from coach.recording import load_recording
from coach.rules import load_rules
from coach.types import FrameSample, PoseKey, Reference, RuleSet, ThrowResult, ThrowWindow

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config.toml"  # coach/config.toml
# Ventana de acierto: pico en [marca − max_lag, marca + tolerancia]. Con un operador solo, la marca L
# llega 1–2 s después de la suelta (grabación 20261204-104827); el pico casi nunca va después.
DEFAULT_MAX_LAG_MS = 3000
DEFAULT_TOLERANCE_MS = 300

# --- replay throws ---
CONFIG_SNAPSHOT = "config.snapshot.toml"
RULES_SNAPSHOT = "rules.snapshot.toml"
THROWS_FILE = "throws.jsonl"
METRIC_TOLERANCE = 1e-9  # tolerancia absoluta de métricas, z, valor/umbral de reglas y pose clave (spec §12)
SHOW_MAX_CHARS = 100  # recorte de los valores en las líneas de diferencias
# Claves de la config que lee `evaluate_with_reference` (kinematics, phases, metrics, rules, feedback).
REQUIRED_CONFIG_KEYS = (
    ("arm", "side"),
    ("smoothing", "min_cutoff"),
    ("smoothing", "beta"),
    ("detector", "elbow_min_lookback_s"),
    ("detector", "aim_wrist_speed_max"),
    ("detector", "elbow_min_rise_deg"),
    ("phases", "backswing_end_tolerance_deg"),
    ("phases", "follow_end_tolerance_deg"),
    ("quality", "min_visibility"),
    ("quality", "min_frame_fraction"),
    ("metrics", "noise_floor_multiplier"),
    ("metrics", "z_threshold"),
)
# Campos de la línea `throw` (app.py, `_register_throw`): para reconstruir la entrada y para comparar.
INPUT_FIELDS = (
    "throw_id", "throw_number", "trigger", "width", "height", "frames", "peak_index",
    "reference", "ref_metrics", "noise_floor",
)
SNAPSHOT_FIELDS = ("config_hash", "rules_version", "rules_hash")
EXACT_FIELDS = (
    "kind", "case", "mode", "rule_id", "conflict", "conflict_rules", "observation", "suggestion",
    "label", "metric", "joint", "target_pose", "gate", "phases", "evidence_summary", "source_ids",
)
TOLERANT_FIELDS = ("metrics", "z", "rules_evaluated", "pose_key")
PER_KEY_FIELDS = ("metrics", "z")  # con las mismas claves, se informa cada clave distinta por separado
THROW_FIELDS = INPUT_FIELDS + SNAPSHOT_FIELDS + EXACT_FIELDS + TOLERANT_FIELDS


def run_detector(frames: Sequence[FrameSample], cfg: dict) -> list[int]:
    """Picos (`t_capture_ms`) que da un detector nuevo sobre `frames` en orden."""
    det = Detector(cfg, cfg["arm"]["side"])
    peaks = []
    for f in frames:
        p = det.update(f)
        if p is not None:
            peaks.append(p)
    return peaks


def score_detections(
    peaks: Sequence[int], marks: Sequence[int], *, max_lag_ms: float, tolerance_ms: float
) -> dict:
    """Empareja uno a uno marcas `L` y picos: acierto si `marca − max_lag_ms ≤ pico ≤ marca + tolerance_ms`.

    Las marcas se recorren en orden de tiempo y cada una toma el pico AÚN LIBRE más temprano dentro
    de su ventana (con ventanas de igual longitud este voraz es óptimo, y la suelta precede a
    cualquier movimiento posterior). Marcas sin pico = omitidas; picos sin marca = falsos positivos.
    Las entradas pueden venir desordenadas.

    Protocolo que supone: lanzamientos separados ≥ 4 s y una sola `L` por lanzamiento, pulsada
    antes de la siguiente suelta. El criterio 4 (falsos positivos) se mide solo en archivos sin
    marcas: en un archivo de lanzamientos, una detección espuria cerca de una marca puede contarse
    como acierto.

    Devuelve `detected`, `marks`, `hits`, `misses`, `false_positives`, `pairs` [(marca, pico)] y
    `lags_ms` (marca − pico de cada acierto), ambos en orden de marca, y `median_lag_ms` (None sin
    aciertos).
    """
    free = sorted(peaks)
    pairs = []
    for m in sorted(marks):
        for k, p in enumerate(free):
            if m - max_lag_ms <= p <= m + tolerance_ms:
                pairs.append((m, p))
                del free[k]
                break
    lags = [m - p for m, p in pairs]
    return {
        "detected": len(peaks),
        "marks": len(marks),
        "hits": len(pairs),
        "misses": len(marks) - len(pairs),
        "false_positives": len(peaks) - len(pairs),
        "pairs": pairs,
        "lags_ms": lags,
        "median_lag_ms": statistics.median(lags) if lags else None,
    }


def _format_block(title: str, n_frames: int, duration_s: float, s: dict) -> str:
    lags = ", ".join(f"{lag:+g}" for lag in s["lags_ms"]) or "—"
    if s["median_lag_ms"] is not None:
        lags += f" · mediana {s['median_lag_ms']:+g}"
    return "\n".join(
        [
            title,
            f"  frames: {n_frames} · duración: {duration_s:.1f} s",
            f"  detectados: {s['detected']} · marcas: {s['marks']}",
            f"  aciertos: {s['hits']} · omitidas (marcas sin detección): {s['misses']}"
            f" · falsos positivos: {s['false_positives']}",
            f"  retrasos marca − pico (ms): {lags}",
        ]
    )


def _fail(msg: str) -> None:
    print(f"[replay] {msg}", file=sys.stderr, flush=True)


def _load_detector_config(path: Path) -> dict | None:
    """Config legible y con todo lo que usa el detector; si no, una línea en stderr y None."""
    try:
        cfg = load_config(path)
    except OSError as exc:
        _fail(f"no pude leer la config {path}: {exc.strerror or exc}")
        return None
    except tomllib.TOMLDecodeError as exc:
        _fail(f"config {path} mal formada: {exc}")
        return None
    try:
        Detector(cfg, cfg["arm"]["side"])  # comprueba las claves que usa el detector
    except KeyError as exc:
        _fail(f"a la config {path} le falta la clave {exc} (¿snapshot de una sesión antigua?)")
        return None
    return cfg


def _cmd_detector(args) -> int:
    cfg = _load_detector_config(args.config)
    if cfg is None:
        return 1
    window = f"pico en [marca − {args.max_lag_ms:g}, marca + {args.tolerance_ms:g}] ms"
    rc = 0
    n_ok, n_frames, duration = 0, 0, 0.0
    agg = {"detected": 0, "marks": 0, "hits": 0, "misses": 0, "false_positives": 0, "lags_ms": []}
    for path in args.recordings:
        try:
            frames, marks = load_recording(path)
        except OSError as exc:
            _fail(f"no pude leer {path}: {exc.strerror or exc}")
            rc = 1
            continue
        except ValueError as exc:
            _fail(f"no pude leer {path}: {exc}")
            rc = 1
            continue
        if not frames:
            # Un archivo vacío no puede aprobar el criterio 4 por "0 falsos positivos".
            _fail(f"{path} no tiene frames: grabación sin frames, no cuenta como evaluada")
            rc = 1
            continue
        peaks = run_detector(frames, cfg)
        s = score_detections(peaks, marks, max_lag_ms=args.max_lag_ms, tolerance_ms=args.tolerance_ms)
        duration_s = (frames[-1].t_capture_ms - frames[0].t_capture_ms) / 1000.0
        print(_format_block(f"{path} ({window})", len(frames), duration_s, s), flush=True)
        n_ok += 1
        n_frames += len(frames)
        duration += duration_s
        for k in ("detected", "marks", "hits", "misses", "false_positives"):
            agg[k] += s[k]
        agg["lags_ms"] += s["lags_ms"]
    if n_ok > 1:
        agg["median_lag_ms"] = statistics.median(agg["lags_ms"]) if agg["lags_ms"] else None
        print(_format_block(f"total de {n_ok} archivos ({window})", n_frames, duration, agg), flush=True)
    return rc


class ReplayInputError(ValueError):
    """Sesión ilegible para `replay_throws`: falta la carpeta, una instantánea o `throws.jsonl`, un TOML
    está mal formado, las reglas no validan o a la config le falta una clave que usa la evaluación.
    El mensaje es una línea en español, lista para mostrar."""


class ThrowDifference(NamedTuple):
    """Un lanzamiento distinto: `fields` = (campo, registrado, recalculado), valores en forma JSON."""

    throw_id: str
    fields: tuple[tuple[str, object, object], ...]


class ReplayReport(NamedTuple):
    """Resultado de `replay_throws`.

    `total`: líneas `throw` recalculadas (N); `identical`: las que coinciden en todo (I); `skipped`:
    líneas `throw` con `evaluation_exception: true` (no hay retro que recalcular; no cuentan en N);
    `differences`: una entrada por lanzamiento distinto, en orden del archivo; `unreadable`:
    (número de línea desde 1, motivo) de las líneas que no son JSON válido o a las que les falta un campo
    necesario (no cuentan en N).
    """

    total: int
    identical: int
    skipped: int
    differences: tuple[ThrowDifference, ...]
    unreadable: tuple[tuple[int, str], ...]


def _one_line(exc: BaseException) -> str:
    return " ".join(str(exc).split())


def _load_snapshot_config(path: Path) -> dict:
    if not path.is_file():
        raise ReplayInputError(f"falta la instantánea {path}")
    try:
        cfg = load_config(path)
    except OSError as exc:
        raise ReplayInputError(f"no pude leer {path}: {exc.strerror or exc}") from None
    except ValueError as exc:  # incluye tomllib.TOMLDecodeError
        raise ReplayInputError(f"instantánea {path} mal formada: {_one_line(exc)}") from None
    for section, key in REQUIRED_CONFIG_KEYS:
        table = cfg.get(section)
        if not isinstance(table, dict) or key not in table:
            raise ReplayInputError(f"a la instantánea {path} le falta la clave '{section}.{key}'")
    return cfg


def _load_snapshot_rules(path: Path) -> RuleSet:
    if not path.is_file():
        raise ReplayInputError(f"falta la instantánea {path}")
    try:
        return load_rules(path)
    except OSError as exc:
        raise ReplayInputError(f"no pude leer {path}: {exc.strerror or exc}") from None
    except (ValueError, TypeError, KeyError) as exc:  # TOML mal formado o reglas que no validan
        raise ReplayInputError(f"la instantánea {path} no es válida: {_one_line(exc)}") from None


def _reject_constant(name: str):
    raise ValueError(f"constante no JSON: {name}")


def _parse_line(chunk: bytes) -> dict:
    """Una línea de `throws.jsonl` como JSON estricto (sin NaN ni Infinity); ValueError si no lo es."""
    rec = json.loads(chunk.decode("utf-8"), parse_constant=_reject_constant)
    if not isinstance(rec, dict):
        raise ValueError("no es un objeto JSON")
    return rec


def _num(v):
    """`null` registrado → NaN (así se serializó el NaN en vivo)."""
    return math.nan if v is None else v


def _array(rows) -> np.ndarray:
    return np.array([[_num(v) for v in row] for row in rows], dtype=np.float64)


def _rebuild(rec: dict) -> tuple[ThrowWindow, Reference, list[dict], int, dict]:
    """Desde la línea `throw`: ventana, referencia, métricas de sus tiros, número y piso de ruido."""
    frames = tuple(
        FrameSample(f["t_capture_ms"], rec["width"], rec["height"], _array(f["landmarks"])) for f in rec["frames"]
    )
    window = ThrowWindow(frames, rec["peak_index"], rec["trigger"])
    ref = rec["reference"]
    pk = ref["pose_key"]
    reference = Reference(
        ref["kind"],
        ref["label"],
        tuple(ref["throw_ids"]),
        {k: _num(v) for k, v in ref["median"].items()},
        {k: _num(v) for k, v in ref["scale"].items()},
        None if pk is None else PoseKey(*(_array(pk[name]) for name in ("aim", "backswing", "release"))),
        tuple(tuple(p) for p in ref["impacts"]),
    )
    ref_metrics = [{k: _num(v) for k, v in m.items()} for m in rec["ref_metrics"]]
    noise_floor = {k: _num(v) for k, v in rec["noise_floor"].items()}
    return window, reference, ref_metrics, rec["throw_number"], noise_floor


def _is_number(x: object) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _same(logged, got, tol: float) -> bool:
    """Igualdad de valores JSON; los números (no bool) con tolerancia absoluta `tol`. `null` solo iguala a `null`."""
    if _is_number(logged) and _is_number(got):
        return abs(logged - got) <= tol
    if isinstance(logged, dict) and isinstance(got, dict):
        return logged.keys() == got.keys() and all(_same(logged[k], got[k], tol) for k in logged)
    if isinstance(logged, list) and isinstance(got, list):
        return len(logged) == len(got) and all(_same(a, b, tol) for a, b in zip(logged, got))
    return type(logged) is type(got) and logged == got


def _recomputed(res: ThrowResult, rules_by_id: dict) -> dict:
    """Los campos comparables del resultado, en forma JSON, igual que los escribe la app."""
    fb = res.feedback
    rule = rules_by_id.get(fb.rule_id) if fb.rule_id is not None else None
    return to_jsonable(
        {
            "kind": fb.kind,
            "case": fb.case,
            "mode": fb.mode,
            "rule_id": fb.rule_id,
            "conflict": fb.conflict,
            "conflict_rules": fb.conflict_rules,
            "observation": fb.observation,
            "suggestion": fb.suggestion,
            "label": fb.label,
            "metric": fb.metric,
            "joint": fb.joint,
            "target_pose": fb.target_pose,
            "gate": {"ok": bool(res.gate[0]), "reason": res.gate[1]},
            "phases": res.phases,
            "evidence_summary": rule.evidence_summary if rule is not None else None,
            "source_ids": [src.id for src in rule.sources] if rule is not None else [],
            "metrics": res.metrics,
            "z": fb.z,
            "rules_evaluated": fb.rules_evaluated,
            "pose_key": res.pose_key,
        }
    )


def _compare(rec: dict, got: dict, expected_snapshot: dict) -> list[tuple[str, object, object]]:
    """(campo, registrado, recalculado) de cada campo distinto: primero los hashes, luego el resultado."""
    diffs = [(f, rec[f], expected_snapshot[f]) for f in SNAPSHOT_FIELDS if not _same(rec[f], expected_snapshot[f], 0)]
    for field in EXACT_FIELDS + TOLERANT_FIELDS:
        tol = METRIC_TOLERANCE if field in TOLERANT_FIELDS else 0.0
        logged, value = rec[field], got[field]
        if _same(logged, value, tol):
            continue
        same_keys = isinstance(logged, dict) and isinstance(value, dict) and logged.keys() == value.keys()
        if field in PER_KEY_FIELDS and same_keys:
            diffs += [(f"{field}.{k}", logged[k], value[k]) for k in logged if not _same(logged[k], value[k], tol)]
        else:
            diffs.append((field, logged, value))
    return diffs


def replay_throws(session_dir: Path) -> ReplayReport:
    """Recalcula cada línea `throw` de `session_dir/throws.jsonl` con las instantáneas de la sesión.

    Pura salvo la lectura: no imprime, no escribe y no llama a `sys.exit`. Se saltan las líneas que no
    son `throw` (`throw_marked`, `throw_impact`, …) y las `throw` con `evaluation_exception: true`
    (contadas en `skipped`). Un lanzamiento es idéntico si coinciden los hashes de las instantáneas
    (`config_hash`, `rules_version`, `rules_hash`), exactamente la decisión y el texto (`EXACT_FIELDS`,
    con `evidence_summary` y `source_ids` sacados de la regla de la instantánea, como en la app) y, con
    tolerancia 1e-9, `metrics`, `z`, valor/umbral de `rules_evaluated` y `pose_key`. Si
    `evaluate_with_reference` lanza, ese lanzamiento es distinto (campo `excepción`) y se sigue.

    Lanza `ReplayInputError` si la sesión es ilegible (ver su docstring).
    """
    session_dir = Path(session_dir)
    if not session_dir.is_dir():
        raise ReplayInputError(f"no existe la carpeta de sesión {session_dir}")
    cfg = _load_snapshot_config(session_dir / CONFIG_SNAPSHOT)
    rules = _load_snapshot_rules(session_dir / RULES_SNAPSHOT)
    throws_path = session_dir / THROWS_FILE
    if not throws_path.is_file():
        raise ReplayInputError(f"falta {throws_path}")
    try:
        raw = throws_path.read_bytes()
    except OSError as exc:
        raise ReplayInputError(f"no pude leer {throws_path}: {exc.strerror or exc}") from None
    expected_snapshot = {"config_hash": config_hash(cfg), "rules_version": rules.version, "rules_hash": rules.hash}
    rules_by_id = {rule.id: rule for rule in rules.rules}

    total = identical = skipped = 0
    differences: list[ThrowDifference] = []
    unreadable: list[tuple[int, str]] = []
    for number, chunk in enumerate(raw.splitlines(), start=1):
        try:
            rec = _parse_line(chunk)
        except ValueError as exc:  # incluye json.JSONDecodeError y UnicodeDecodeError
            unreadable.append((number, f"no es JSON válido ({_one_line(exc)})"))
            continue
        if "event" not in rec:
            unreadable.append((number, "le falta el campo 'event'"))
            continue
        if rec["event"] != "throw":
            continue
        flag = rec.get("evaluation_exception")
        if not isinstance(flag, bool):
            unreadable.append((number, "el campo 'evaluation_exception' falta o no es true/false"))
            continue
        if flag:
            skipped += 1
            continue
        missing = [f for f in THROW_FIELDS if f not in rec]
        if missing:
            unreadable.append((number, f"al lanzamiento le faltan los campos {', '.join(missing)}"))
            continue
        try:
            window, reference, ref_metrics, throw_number, noise_floor = _rebuild(rec)
        except KeyError as exc:
            unreadable.append((number, f"no pude reconstruir {rec['throw_id']}: falta el campo {exc}"))
            continue
        except (TypeError, ValueError, AttributeError) as exc:
            unreadable.append((number, f"no pude reconstruir {rec['throw_id']}: {_one_line(exc)}"))
            continue
        total += 1
        try:
            res = evaluate_with_reference(window, reference, ref_metrics, throw_number, noise_floor, rules, cfg)
        except Exception as exc:  # el replay sigue con los demás lanzamientos
            fields = [("excepción", None, f"{type(exc).__name__}: {_one_line(exc)}")]
        else:
            fields = _compare(rec, _recomputed(res, rules_by_id), expected_snapshot)
        if fields:
            differences.append(ThrowDifference(str(rec["throw_id"]), tuple(fields)))
        else:
            identical += 1
    return ReplayReport(total, identical, skipped, tuple(differences), tuple(unreadable))


def _show(value) -> str:
    text = json.dumps(value, ensure_ascii=False)
    return text if len(text) <= SHOW_MAX_CHARS else text[: SHOW_MAX_CHARS - 1] + "…"


def _cmd_throws(args) -> int:
    try:
        report = replay_throws(args.session_dir)
    except ReplayInputError as exc:
        _fail(str(exc))
        return 1
    for diff in report.differences:
        for field, logged, got in diff.fields:
            print(f"[{diff.throw_id}] {field}: registrado {_show(logged)} · recalculado {_show(got)}")
    if report.skipped:
        print(
            f"omitidos: {report.skipped} lanzamiento(s) con evaluation_exception "
            "(la app no pudo evaluarlos: no hay retro que recalcular)"
        )
    for number, reason in report.unreadable:
        _fail(f"{THROWS_FILE} línea {number}: {reason}; no se evaluó")
    if report.total == 0:
        _fail("no hubo lanzamientos evaluables: nada recalculado no cuenta como idéntico")
    print(f"idénticos {report.identical}/{report.total}", flush=True)
    ok = report.total > 0 and report.identical == report.total and not report.unreadable
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="coach.replay", description="Replay sin conexión de coach/.")
    sub = ap.add_subparsers(dest="command", required=True)
    det = sub.add_parser("detector", help="detector automático sobre grabaciones con marcas L")
    det.add_argument("recordings", nargs="+", type=Path, help="recording.jsonl o .jsonl.gz")
    det.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="ruta de config.toml")
    det.add_argument(
        "--max-lag-ms", type=float, default=DEFAULT_MAX_LAG_MS, help="máximo de pico ANTES de la marca (ms)"
    )
    det.add_argument(
        "--tolerance-ms", type=float, default=DEFAULT_TOLERANCE_MS, help="máximo de pico DESPUÉS de la marca (ms)"
    )
    det.set_defaults(func=_cmd_detector)
    thr = sub.add_parser("throws", help="recalcula los lanzamientos de una sesión con sus instantáneas")
    thr.add_argument("session_dir", type=Path, help="carpeta de la sesión (logs/<session_id>)")
    thr.set_defaults(func=_cmd_throws)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
