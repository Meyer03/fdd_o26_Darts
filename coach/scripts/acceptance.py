"""Aceptación de una sesión: dice, criterio por criterio, si PASA o NO PASA (spec §13, tarea 14).

Uso:
    cd coach && PYTHONPATH=src .venv/bin/python scripts/acceptance.py <carpeta de sesión>

Lee `diagnostics.jsonl` y `throws.jsonl` de la sesión (p. ej. `coach/logs/<sesión>`) y evalúa los
criterios 2 (fps), 5 (latencia), 7 (replay), 8 (emparejamiento con `scoring/`) y 10 (retro explicada).
Solo lee: no escribe nada. Lo que no se pudo medir es `no medido` y nunca cuenta como aprobado.
Los emparejamientos equivocados del criterio 8 los cuenta una persona a mano con la lista que imprime.
Código de salida: 0 si los cinco PASAN, 1 si alguno NO PASA, 2 si la carpeta no existe.
"""

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, NamedTuple

from coach.replay import ReplayInputError, replay_throws

# Umbrales de la spec §13 (criterios de aceptación, no parámetros de la app: no van a config.toml).
MIN_FPS = 25.0
MAX_LATENCY_P95_MS = 1000
MIN_MATCH_PCT = 90
MAX_UNEXPLAINED = 0

DIAGNOSTICS = "diagnostics.jsonl"
THROWS = "throws.jsonl"
SELF_COMPARING_KINDS = ("consistent", "deviation", "corrective")
RULE_KINDS = ("rule", "experiment")
REFERENCE_KINDS = ("typical", "impacts", "marked")


class Verdict(NamedTuple):
    number: int
    description: str
    passed: bool


def percentile(samples: list, p: int):
    """Rango más cercano, sin interpolar: la muestra de posición ceil(p·n/100) (techo con enteros)."""
    ordered = sorted(samples)
    rank = -(-p * len(ordered) // 100)
    return ordered[rank - 1]


def _is_sample(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:  # un entero JSON gigantesco no cabe en un float: no es muestra
        return False


def _is_text(value: Any) -> bool:
    return isinstance(value, str) and value != ""


def read_records(path: Path) -> tuple[list[dict] | None, int]:
    """Objetos JSON con `event` de un .jsonl y cuántas líneas ilegibles se saltaron (None si falta)."""
    try:
        data = path.read_bytes()
    except OSError:
        return None, 0
    records: list[dict] = []
    unreadable = 0
    for raw in data.split(b"\n"):
        if not raw.strip():
            continue
        try:
            rec = json.loads(raw.decode("utf-8"))
        except (ValueError, RecursionError):  # UnicodeDecodeError y JSONDecodeError son ValueError
            unreadable += 1
            continue
        if isinstance(rec, dict) and isinstance(rec.get("event"), str):
            records.append(rec)
        else:
            unreadable += 1
    return records, unreadable


def is_unexplained(rec: dict) -> bool:
    """Una línea `throw` cuya retro no dice por qué se mostró (criterio 10, rulings T14-6 y T14-7)."""
    if not (_is_text(rec.get("mode")) and _is_text(rec.get("case")) and _is_text(rec.get("kind"))):
        return True
    kind = rec["kind"]
    if kind in RULE_KINDS or rec.get("rule_id") is not None:
        sources = rec.get("source_ids")
        sources_ok = isinstance(sources, list) and bool(sources) and all(_is_text(s) for s in sources)
        if not (_is_text(rec.get("rule_id")) and sources_ok and _is_text(rec.get("evidence_summary"))):
            return True
    if kind in SELF_COMPARING_KINDS:
        ref = rec.get("reference")
        if not (isinstance(ref, dict) and ref.get("kind") in REFERENCE_KINDS):
            return True
    return False


def _replay(session_dir: Path) -> tuple[bool | None, dict]:
    keys = ("replay_total", "replay_identical_count", "replay_skipped", "replay_unreadable")
    try:
        report = replay_throws(session_dir)
    except ReplayInputError as exc:
        return None, {**dict.fromkeys(keys), "replay_message": str(exc)}
    info = {
        "replay_total": report.total,
        "replay_identical_count": report.identical,
        "replay_skipped": report.skipped,
        "replay_unreadable": len(report.unreadable),
        "replay_message": None,
    }
    if report.unreadable or report.identical != report.total:
        return False, info
    if report.total == 0:
        return None, info
    return True, info


def _pairs(throws: list[dict], impacts: list[dict]) -> list[dict]:
    last: dict[str, dict] = {}
    for imp in impacts:  # la última manda: un dart_undone escribe después una con impact null
        tid = imp.get("throw_id")
        if isinstance(tid, str):
            last[tid] = imp
    pairs = []
    for t in throws:
        tid = t.get("throw_id")
        imp = last.get(tid) if isinstance(tid, str) else None
        obj = imp.get("impact") if imp else None
        obj = obj if isinstance(obj, dict) else None
        pairs.append({
            "throw_id": tid,
            "throw_number": t.get("throw_number"),
            "player_id": t.get("player_id"),
            "trigger": t.get("trigger"),
            "matched": obj is not None,
            "impact_line": imp is not None,
            "scoring_throw_id": imp.get("scoring_throw_id") if imp else None,
            "scoring_player": obj.get("player") if obj else None,
            "sector": obj.get("sector") if obj else None,
            "points": obj.get("points") if obj else None,
            "dt_ms": imp.get("dt_ms") if imp else None,
            "reason": imp.get("reason") if imp else None,
        })
    return pairs


def _unique_throws(throws: list[dict]) -> tuple[list[dict], int]:
    """Un lanzamiento por `throw_id` de texto (manda la primera línea); sin id de texto no se deduplica."""
    seen: set[str] = set()
    unique = []
    for t in throws:
        tid = t.get("throw_id")
        if isinstance(tid, str):
            if tid in seen:
                continue
            seen.add(tid)
        unique.append(t)
    return unique, len(throws) - len(unique)


def _samples(n: int) -> str:
    return f"{n} muestra" if n == 1 else f"{n} muestras"


def summarize(session_dir: Path) -> dict:
    """Mide los criterios de una sesión. No imprime, no escribe y no lanza por datos que faltan."""
    session_dir = Path(session_dir)
    diag, diag_bad = read_records(session_dir / DIAGNOSTICS)
    thr, thr_bad = read_records(session_dir / THROWS)
    missing = [name for name, recs in ((DIAGNOSTICS, diag), (THROWS, thr)) if recs is None]
    diag = diag or []
    thr = thr or []

    fps = [r["fps"] for r in diag if r["event"] == "perf_summary" and _is_sample(r.get("fps"))]
    throws, duplicates = _unique_throws([r for r in thr if r["event"] == "throw"])
    impacts = [r for r in thr if r["event"] == "throw_impact"]
    latencies = [
        r["release_to_display_ms"] for r in throws
        if r.get("trigger") == "auto" and _is_sample(r.get("release_to_display_ms"))
    ]
    pairs = _pairs(throws, impacts)
    matched = sum(1 for p in pairs if p["matched"])
    unexplained_ids = [r.get("throw_id") for r in throws if is_unexplained(r)]
    replay_identical, replay_info = _replay(session_dir)

    return {
        "fps_p10": float(percentile(fps, 10)) if fps else None,
        "latency_p95_ms": percentile(latencies, 95) if latencies else None,
        "replay_identical": replay_identical,
        "match_rate": matched / len(throws) if throws else None,
        "unexplained_feedback": len(unexplained_ids) if throws else None,
        "details": {
            "missing_files": missing,
            "unreadable_lines": {DIAGNOSTICS: diag_bad, THROWS: thr_bad},
            "fps_samples": len(fps),
            "latency_samples": len(latencies),
            "manual_throws": sum(1 for r in throws if r.get("trigger") == "manual"),
            "throws": len(throws),
            "duplicate_throws": duplicates,
            "matched": matched,
            **replay_info,
            "unexplained_throw_ids": unexplained_ids,
            "impacts_unmatched": sum(1 for r in diag if r["event"] == "impact_unmatched"),
            "pairs": pairs,
        },
    }


def verdicts(summary: dict) -> list[Verdict]:
    """Los cinco veredictos (criterios 2, 5, 7, 8, 10). Un valor no medido nunca PASA."""
    d = summary["details"]
    out = []

    fps = summary["fps_p10"]
    text = f"fps (p10 de perf_summary), umbral ≥ {MIN_FPS:.2f}: "
    text += "no medido" if fps is None else f"medido {fps:.2f} con {_samples(d['fps_samples'])}"
    out.append(Verdict(2, text, fps is not None and fps >= MIN_FPS))

    lat = summary["latency_p95_ms"]
    text = f"latencia suelta→pantalla (p95, solo disparos automáticos), umbral ≤ {MAX_LATENCY_P95_MS} ms: "
    text += "no medido" if lat is None else f"medido {lat} ms con {_samples(d['latency_samples'])}"
    out.append(Verdict(5, text, lat is not None and lat <= MAX_LATENCY_P95_MS))

    rep = summary["replay_identical"]
    text = "replay de throws idéntico, umbral: todos idénticos: "
    if d["replay_total"] is not None:
        text += f"idénticos {d['replay_identical_count']}/{d['replay_total']}"
        if rep is None:
            text += " (no medido: sin lanzamientos que repetir)"
    else:
        text += f"no medido ({d['replay_message']})"
    out.append(Verdict(7, text, rep is True))

    rate = summary["match_rate"]
    text = f"lanzamientos emparejados con un dardo, umbral ≥ {MIN_MATCH_PCT} %: "
    if rate is None:
        text += "no medido"
    else:
        text += f"medido {d['matched']}/{d['throws']} ({rate * 100:.1f} %)"
    out.append(Verdict(8, text, rate is not None and d["matched"] * 100 >= MIN_MATCH_PCT * d["throws"]))

    un = summary["unexplained_feedback"]
    text = f"retros sin explicación (modo/caso o regla/fuentes), umbral ≤ {MAX_UNEXPLAINED}: "
    text += "no medido" if un is None else f"medido {un} de {d['throws']} lanzamientos"
    out.append(Verdict(10, text, un is not None and un <= MAX_UNEXPLAINED))
    return out


def _pair_line(p: dict) -> str:
    head = f"  Tiro {p['throw_number']} ({p['player_id']}, {p['trigger']}): "
    if not p["matched"]:
        if not p["impact_line"]:
            return head + "sin impacto (motivo: sin línea throw_impact)"
        return head + f"sin impacto (motivo: {p['reason'] or 'sin dato'})"
    return head + (
        f"dardo {p['scoring_throw_id']}, sector {p['sector']}, {p['points']} puntos, "
        f"jugador en scoring {p['scoring_player']}, dt {p['dt_ms']} ms"
    )


def format_report(session_dir: Path, summary: dict, results: list[Verdict]) -> list[str]:
    d = summary["details"]
    lines = [f"Sesión: {session_dir.name} ({session_dir})"]
    lines += [f"Criterio {v.number} — {v.description} — {'PASA' if v.passed else 'NO PASA'}" for v in results]
    lines.append(
        "Los emparejamientos equivocados del criterio 8 se cuentan a mano con esta lista "
        "(el script no puede saberlo):"
    )
    lines += [_pair_line(p) for p in d["pairs"]]
    lines.append(f"  Dardos de scoring sin lanzamiento (impact_unmatched): {d['impacts_unmatched']}")
    for name, n in d["unreadable_lines"].items():
        if n:
            lines.append(f"Aviso: {n} líneas ilegibles en {name} (se saltaron).")
    if d["missing_files"]:
        lines.append(f"Aviso: faltan archivos: {', '.join(d['missing_files'])}.")
    if d["duplicate_throws"]:
        lines.append(f"Aviso: {d['duplicate_throws']} líneas throw duplicadas (mismo throw_id) se saltaron; manda la primera.")
    if d["manual_throws"]:
        lines.append(
            f"Aviso: {d['manual_throws']} lanzamientos manuales quedan fuera de la latencia "
            "(incluye lo que tarda la persona en pulsar Espacio)."
        )
    if d["replay_skipped"]:
        lines.append(f"Aviso: el replay omitió {d['replay_skipped']} lanzamientos con excepción de evaluación.")
    lines.append(f"{sum(v.passed for v in results)} de {len(results)} criterios PASAN.")
    return lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Dice qué criterios de aceptación pasa una sesión grabada.")
    ap.add_argument("session_dir", type=Path, help="carpeta de la sesión (coach/logs/<sesión>)")
    args = ap.parse_args(argv)
    if not args.session_dir.is_dir():
        print(f"No existe la carpeta de sesión: {args.session_dir}", file=sys.stderr)
        return 2
    summary = summarize(args.session_dir)
    results = verdicts(summary)
    print("\n".join(format_report(args.session_dir, summary, results)))
    return 0 if all(v.passed for v in results) else 1


if __name__ == "__main__":
    sys.exit(main())
