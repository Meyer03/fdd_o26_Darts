"""El pipeline de evaluación conectado en la app (Tarea 12a): línea `throw`, historial, `G`, impactos y visor.

Usa los fakes de `test_app_smoke` (captura, pose guionizada, panel, reloj y una Session real en tmp_path)
y el lector falso de `test_app_impacts`. Los lanzamientos son sintéticos y pasan por el detector
automático, la misma ruta que en vivo.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from coach import app as app_mod
from coach.app import App, load_noise_floor
from coach.config import load_config
from coach.evaluate import evaluate_with_reference
from coach.feedback import NO_PHASES_REASON, STATE_TEXTS
from coach.logs import Session
from coach.rules import load_rules
from coach.types import FrameSample, PoseKey, Reference, ThrowWindow
from synthetic import synthetic_throw
from test_app_impacts import FakeFeed, dart
from test_app_smoke import (
    COMMON,
    CONFIG_PATH,
    RULES_PATH,
    FakeCapture,
    FakeClock,
    FakeDisplay,
    FakePose,
    SpySession,
    _copy_config,
    events,
    feed,
    read_lines,
)

RULES = load_rules(RULES_PATH)
FLOOR = {
    "elbow_drift": 0.01,
    "trunk_drift": 0.01,
    "elbow_min_angle_deg": 1.0,
    "follow_through_angle_deg": 1.0,
    "throw_duration_ms": 33.0,
    "elbow_drop": 0.02,
}
THROW_FIELDS = COMMON | {
    # identidad y captura (de antes)
    "throw_id", "throw_number", "player_id", "target", "trigger", "config_hash", "width", "height",
    "t_press_ms", "frames", "peak_index", "t_release_ms", "release_to_display_ms",
    # evaluación
    "phases", "gate", "metrics", "pose_key",
    # referencia
    "reference", "ref_metrics",
    # decisión
    "mode", "case", "kind", "rules_version", "rules_hash", "rules_evaluated", "rule_id", "conflict",
    "conflict_rules", "evidence_summary", "source_ids", "noise_floor", "evaluation_exception",
    # resultado
    "z", "observation", "suggestion", "label", "metric", "joint", "target_pose",
    # panel (Tarea 12b-2): qué mostró de verdad y si el tiro contó para una base en curso
    "panel_state", "baseline",
}
REFERENCE_FIELDS = {"kind", "label", "throw_ids", "median", "scale", "pose_key", "impacts"}
THROW_GAP_MS = 4000  # un lanzamiento sintético dura ~3,1 s; el detector los separa sin problema
PEAK_OFFSET_MS = 1400  # pico de rapidez de la muñeca de `synthetic_throw()` (t0 = 0)


class FakeViewer:
    """Visor abierto que solo anota qué retro recibe en cada dibujo."""

    def __init__(self):
        self.is_open = True
        self.frames_drawn = 0
        self.feedbacks: list = []

    def draw(self, frame, sample, *, fps, pose_latency_ms, feedback=None):
        self.feedbacks.append(feedback)
        self.frames_drawn += 1
        return True

    def close(self):
        self.is_open = False
        return {"frames_drawn": self.frames_drawn}


def make_rig(tmp_path, *, noise_floor=None, rules=RULES, viewer=None):
    cfg = load_config(CONFIG_PATH)
    record: list = []
    clock = FakeClock(0)
    session = SpySession(Session(tmp_path / "logs", CONFIG_PATH, RULES_PATH), record)
    capture, pose, display = FakeCapture(), FakePose(clock), FakeDisplay(record, clock)
    dart_feed = FakeFeed()
    kwargs = {} if noise_floor is None else {"noise_floor": noise_floor}
    if rules is not None:
        kwargs["rules"] = rules
    app = App(cfg, session=session, capture=capture, pose=pose, display=display, clock=clock,
              sleep=lambda s: None, dart_feed=dart_feed, viewer=viewer, **kwargs)

    class Rig:
        pass

    r = Rig()
    r.cfg, r.record, r.clock, r.session, r.capture, r.pose = cfg, record, clock, session, capture, pose
    r.display, r.app, r.feed, r.dir, r.viewer = display, app, dart_feed, session.dir, viewer

    def frame_step(t):
        clock.t = t
        capture.frames.append((np.zeros((720, 1280, 3), dtype=np.uint8), t))
        return app.step()

    r.frame_step = frame_step
    return r


@pytest.fixture
def erig(tmp_path):
    r = make_rig(tmp_path, noise_floor=FLOOR)
    yield r
    r.session._s.close()


def strict_lines(path: Path) -> list[dict]:
    """Como `read_lines`, pero falla ante NaN/Infinity (JSON estricto)."""
    def no_constants(name):
        raise ValueError(f"constante no JSON: {name}")

    return [json.loads(line, parse_constant=no_constants) for line in path.read_text(encoding="utf-8").splitlines()]


def throw_lines(r) -> list[dict]:
    r.session.drain()
    return [e for e in strict_lines(r.dir / "throws.jsonl") if e["event"] == "throw"]


def throw_k(r, k: int, **kw):
    """El lanzamiento sintético número k (desde 0), en t0 = k × THROW_GAP_MS, por el detector automático."""
    st = synthetic_throw(t0_ms=k * THROW_GAP_MS, **kw)
    feed(r, st.frames)
    return st


def panel_feedbacks(r) -> list:
    return [x[1] for x in r.record if x[0] == "show_feedback"]


# --- línea `throw` ----------------------------------------------------------------------------------


def test_throw_line_has_every_decision_field_and_is_strict_json(erig):
    seen_during_render = []

    def check_not_logged_yet(fb):
        erig.session.drain()
        seen_during_render.append([e for e in read_lines(erig.dir / "throws.jsonl") if e["event"] == "throw"])

    erig.display.on_feedback = check_not_logged_yet
    erig.app.start()
    throw_k(erig, 0, upper_arm_drop_deg=10.0, jitter_px=0.5, seed=1)
    erig.app.shutdown("test")

    (rec,) = throw_lines(erig)
    assert set(rec) == THROW_FIELDS
    assert set(rec["reference"]) == REFERENCE_FIELDS
    assert set(rec["phases"]) == {"aim_end", "backswing_end", "release", "follow_end"}
    assert rec["phases"]["release"] == rec["peak_index"]
    assert rec["gate"] == {"ok": True, "reason": None}
    assert set(rec["metrics"]) >= {"elbow_drift", "trunk_drift", "elbow_drop", "throw_duration_ms"}
    assert set(rec["pose_key"]) == {"aim", "backswing", "release"}
    assert np.array(rec["pose_key"]["release"]).shape == (3, 2)
    assert rec["reference"]["kind"] == "none" and rec["ref_metrics"] == []
    assert rec["rules_version"] == RULES.version and rec["rules_hash"] == RULES.hash
    assert [r["rule_id"] for r in rec["rules_evaluated"]] == ["R1", "R2", "R3"]
    assert all(set(r) == {"rule_id", "value", "threshold", "fired", "evaluated"} for r in rec["rules_evaluated"])
    assert rec["noise_floor"] == FLOOR
    assert rec["evaluation_exception"] is False
    # El codo baja: R1 se activa y se muestra con su motivo y sus fuentes (solo ids, nunca títulos).
    r1 = {r["rule_id"]: r for r in rec["rules_evaluated"]}["R1"]
    assert r1["fired"] is True and r1["evaluated"] is True and r1["threshold"] == pytest.approx(0.04)
    assert rec["kind"] == "rule" and rec["mode"] == "general" and rec["case"] == "general_rule"
    assert rec["rule_id"] == "R1" and rec["joint"] == "elbow" and rec["metric"] == "elbow_drop"
    rule = {x.id: x for x in RULES.rules}["R1"]
    assert rec["evidence_summary"] == rule.evidence_summary
    assert rec["source_ids"] == [s.id for s in rule.sources]
    assert rec["observation"] == rule.observation and rec["suggestion"] == rule.suggestion
    raw = (erig.dir / "throws.jsonl").read_text(encoding="utf-8")
    assert all(s.title not in raw for s in rule.sources)
    # Primero se dibuja (con la pose y la referencia del resultado) y después se escribe.
    assert seen_during_render == [[]]
    names = [x[:3] if x[0] == "emit" else x[:1] for x in erig.record]
    assert names.index(("show_feedback",)) < names.index(("emit", "throws", "throw"))
    (fb,) = panel_feedbacks(erig)
    assert fb.kind == "rule" and fb.observation == rec["observation"]


def test_throw_line_rules_hash_matches_session_start(erig):
    erig.app.start()
    throw_k(erig, 0)
    erig.app.shutdown("test")
    (start,) = [e for e in events(erig) if e["event"] == "session_start"]
    (rec,) = throw_lines(erig)
    assert rec["rules_hash"] == start["rules_hash"] and rec["rules_version"] == start["rules_version"]


def test_show_feedback_receives_pose_key_and_reference(erig):
    calls = []
    erig.display.show_feedback = lambda fb, current, ref, impact, **kw: calls.append((fb, current, ref, impact))
    erig.app.start()
    throw_k(erig, 0)
    erig.app.shutdown("test")
    ((fb, current, ref, impact),) = calls
    assert isinstance(current, PoseKey) and isinstance(ref, Reference) and impact is None
    assert ref.kind == "none" and fb.kind == "collecting"


def test_no_noise_floor_evaluates_no_rule(tmp_path):
    r = make_rig(tmp_path)  # sin `noise_floor`: {} (como `noise_floor_missing`)
    r.app.start()
    throw_k(r, 0, upper_arm_drop_deg=10.0)
    r.app.shutdown("test")
    r.session._s.close()
    (rec,) = throw_lines(r)
    assert rec["noise_floor"] == {}
    assert not any(x["evaluated"] or x["fired"] for x in rec["rules_evaluated"])
    assert rec["kind"] == "collecting" and rec["rule_id"] is None
    assert rec["evidence_summary"] is None and rec["source_ids"] == []


def test_app_without_injected_rules_uses_empty_rule_set(tmp_path):
    r = make_rig(tmp_path, noise_floor=FLOOR, rules=None)
    r.app.start()
    throw_k(r, 0, upper_arm_drop_deg=10.0)
    r.app.shutdown("test")
    r.session._s.close()
    (rec,) = throw_lines(r)
    assert rec["rules_version"] == 0 and rec["rules_hash"] == "" and rec["rules_evaluated"] == []


def _num(v):
    return np.nan if v is None else v


def _lm(rows):
    return np.array([[_num(v) for v in row] for row in rows], dtype=np.float64)


def replay_line(rec: dict, cfg: dict):
    """Reconstruye desde la línea `throw` (JSON estricto) todo lo que necesita `evaluate_with_reference`."""
    frames = tuple(FrameSample(f["t_capture_ms"], rec["width"], rec["height"], _lm(f["landmarks"])) for f in rec["frames"])
    window = ThrowWindow(frames, rec["peak_index"], rec["trigger"])
    ref = rec["reference"]
    pk = ref["pose_key"]
    reference = Reference(
        ref["kind"], ref["label"], tuple(ref["throw_ids"]),
        {k: _num(v) for k, v in ref["median"].items()}, {k: _num(v) for k, v in ref["scale"].items()},
        None if pk is None else PoseKey(*(_lm(pk[n]) for n in ("aim", "backswing", "release"))),
        tuple(tuple(p) for p in ref["impacts"]),
    )
    ref_metrics = [{k: _num(v) for k, v in m.items()} for m in rec["ref_metrics"]]
    floor = {k: _num(v) for k, v in rec["noise_floor"].items()}
    return evaluate_with_reference(window, reference, ref_metrics, rec["throw_number"], floor, RULES, cfg)


def _close(a, b) -> bool:
    if a is None or b is None:
        return a is b
    return a == pytest.approx(b, abs=1e-9)


def assert_replay_matches_line(rec: dict, cfg: dict):
    res = replay_line(rec, cfg)
    fb = res.feedback
    assert (fb.kind, fb.case, fb.mode, fb.observation, fb.suggestion, fb.label, fb.rule_id) == (
        rec["kind"], rec["case"], rec["mode"], rec["observation"], rec["suggestion"], rec["label"], rec["rule_id"]
    )
    assert (fb.metric, fb.joint, fb.target_pose) == (rec["metric"], rec["joint"], rec["target_pose"])
    assert (fb.conflict, list(fb.conflict_rules)) == (rec["conflict"], rec["conflict_rules"])
    assert fb.z.keys() == rec["z"].keys() and all(_close(fb.z[k], rec["z"][k]) for k in fb.z)
    assert len(fb.rules_evaluated) == len(rec["rules_evaluated"])
    for got, logged in zip(fb.rules_evaluated, rec["rules_evaluated"]):
        assert (got.rule_id, got.fired, got.evaluated) == (logged["rule_id"], logged["fired"], logged["evaluated"])
        assert _close(got.value, logged["value"]) and _close(got.threshold, logged["threshold"])
    assert {k: v for k, v in res.metrics.items()} == pytest.approx(rec["metrics"], abs=1e-9)
    return res


def test_throw_line_is_enough_to_replay_the_decision(erig):
    """Con los frames y los campos de la línea, `evaluate_with_reference` da la misma retro (Tarea 13)."""
    erig.app.start()
    for k in range(4):
        throw_k(erig, k, jitter_px=1.0, seed=10 + k)
    erig.app.shutdown("test")
    lines = throw_lines(erig)
    assert len(lines) == 4
    rec = lines[3]
    assert rec["reference"]["kind"] == "typical" and len(rec["ref_metrics"]) == 3
    assert_replay_matches_line(rec, erig.cfg)


def test_throw_line_replays_a_fired_rule_in_general_mode(erig):
    """Tres tiros típicos y después uno que baja el codo: R1 activada, `general_rule`."""
    erig.app.start()
    for k in range(3):
        throw_k(erig, k, jitter_px=1.0, seed=20 + k)
    throw_k(erig, 3, upper_arm_drop_deg=20.0, jitter_px=1.0, seed=23)
    erig.app.shutdown("test")
    rec = throw_lines(erig)[3]
    assert rec["reference"]["kind"] == "typical" and rec["case"] == "general_rule" and rec["rule_id"] == "R1"
    r1 = {r["rule_id"]: r for r in rec["rules_evaluated"]}["R1"]
    assert r1["fired"] is True
    assert any(v is not None for v in rec["z"].values())  # hay z que comparar
    assert_replay_matches_line(rec, erig.cfg)


def test_throw_line_replays_a_fired_rule_in_conflict_with_marked_throws(erig):
    """Tres tiros marcados que bajan el codo y otro igual: R1 activada y en conflicto → `experiment`."""
    erig.app.start()
    for k in range(3):
        throw_k(erig, k, upper_arm_drop_deg=20.0, jitter_px=1.0, seed=30 + k)
        erig.display.keys.append("g")
        erig.clock.t += 10
        erig.app.step()
    throw_k(erig, 3, upper_arm_drop_deg=20.0, jitter_px=1.0, seed=33)
    erig.app.shutdown("test")
    rec = throw_lines(erig)[3]
    assert rec["reference"]["kind"] == "marked" and rec["mode"] == "hybrid"
    assert rec["kind"] == "experiment" and rec["rule_id"] == "R1"
    assert rec["conflict"] is True and rec["conflict_rules"] == ["R1"]
    res = assert_replay_matches_line(rec, erig.cfg)
    assert res.feedback.conflict is True


# --- historial ----------------------------------------------------------------------------------


def test_history_grows_with_evaluated_throws_only(erig):
    erig.app.start()
    throw_k(erig, 0)
    # Un lanzamiento sin fases (pose fija de FakePose) es `no_eval` y no entra en el historial.
    t0 = 4000
    for t in range(t0, t0 + 400, 100):
        erig.frame_step(t)
    erig.display.keys.append("space")
    erig.frame_step(t0 + 400)
    erig.app.shutdown("test")
    lines = throw_lines(erig)
    assert [x["kind"] for x in lines] == ["collecting", "no_eval"]
    assert lines[1]["observation"] == STATE_TEXTS["no_eval"].format(motivo=NO_PHASES_REASON)
    assert lines[1]["gate"] == {"ok": False, "reason": NO_PHASES_REASON} and lines[1]["metrics"] is None
    hist = erig.app._history["jugador_1"]  # noqa: SLF001
    assert [h.throw_id for h in hist] == [lines[0]["throw_id"]]
    assert hist[0].impact is None and hist[0].marked_good is False and hist[0].player_id == "jugador_1"
    assert hist[0].metrics == pytest.approx(lines[0]["metrics"])


def test_third_evaluated_throw_still_collects_and_fourth_uses_typical(erig):
    erig.app.start()
    for k in range(4):
        throw_k(erig, k)
    erig.app.shutdown("test")
    lines = throw_lines(erig)
    assert [x["reference"]["kind"] for x in lines] == ["none", "none", "none", "typical"]
    assert lines[3]["reference"]["throw_ids"] == [x["throw_id"] for x in lines[:3]]
    assert lines[3]["kind"] == "consistent"  # tres tiros idénticos, piso medido
    assert [x["throw_number"] for x in lines] == [1, 2, 3, 4]


def test_marked_good_updates_history(erig, capsys):
    erig.app.start()
    for k in range(3):
        throw_k(erig, k)
    n_panel = len([x for x in erig.record if x[0] != "emit"])
    capsys.readouterr()
    erig.display.keys.append("g")
    erig.clock.t += 10
    erig.app.step()
    out = capsys.readouterr().out
    hist = erig.app._history["jugador_1"]  # noqa: SLF001
    assert [h.marked_good for h in hist] == [False, False, True]
    lines = throw_lines(erig)
    (marked,) = [e for e in strict_lines(erig.dir / "throws.jsonl") if e["event"] == "throw_marked"]
    assert marked["throw_id"] == lines[2]["throw_id"]
    assert marked["player_id"] == "jugador_1" and marked["marked_good"] is True
    assert "[coach] tiro 3 marcado como bueno" in out and out.count("\a") == 1
    assert len([x for x in erig.record if x[0] != "emit"]) == n_panel  # el panel no cambia (C4)

    # Tres marcados → el siguiente lanzamiento usa la referencia `marked` (y no la típica).
    k = 3
    for _ in range(2):
        throw_k(erig, k)
        erig.display.keys.append("g")
        erig.clock.t += 10
        erig.app.step()
        k += 1
    throw_k(erig, k)
    erig.app.shutdown("test")
    lines = throw_lines(erig)
    marks = [e for e in strict_lines(erig.dir / "throws.jsonl") if e["event"] == "throw_marked"]
    assert [m["throw_id"] for m in marks] == [lines[i]["throw_id"] for i in (2, 3, 4)]
    last = lines[5]
    assert last["reference"]["kind"] == "marked" and last["mode"] == "hybrid"
    assert last["reference"]["throw_ids"] == [lines[i]["throw_id"] for i in (2, 3, 4)]
    assert len(last["ref_metrics"]) == 3
    assert last["kind"] == "consistent" and last["case"] == "E_ok_P_ok"


def test_g_twice_on_same_throw_emits_once(erig, capsys):
    erig.app.start()
    throw_k(erig, 0)
    capsys.readouterr()
    for _ in range(2):
        erig.display.keys.append("g")
        erig.clock.t += 10
        erig.app.step()
    erig.app.shutdown("test")
    out = capsys.readouterr().out
    assert out.count("marcado como bueno") == 1
    assert len([e for e in strict_lines(erig.dir / "throws.jsonl") if e["event"] == "throw_marked"]) == 1
    (ign,) = [e for e in events(erig) if e["event"] == "mark_good_ignored"]
    assert ign["reason"] == "already_marked"


def test_g_without_throws_does_nothing(erig, capsys):
    erig.app.start()
    erig.frame_step(100)  # cámara viva: `ready`
    n_panel = len([x for x in erig.record if x[0] != "emit"])
    capsys.readouterr()
    erig.display.keys.append("g")
    erig.clock.t = 110
    erig.app.step()
    assert len([x for x in erig.record if x[0] != "emit"]) == n_panel  # ni show_state ni show_feedback
    erig.app.shutdown("test")
    assert "marcado como bueno" not in capsys.readouterr().out
    assert not [e for e in read_lines(erig.dir / "throws.jsonl") if e["event"] == "throw_marked"]
    (ign,) = [e for e in events(erig) if e["event"] == "mark_good_ignored"]
    assert ign["reason"] == "no_throws" and ign["player_id"] == "jugador_1"


def test_g_after_only_no_eval_throws_does_nothing(erig, capsys):
    erig.app.start()
    for t in range(100, 500, 100):
        erig.frame_step(t)
    erig.display.keys.append("space")
    erig.frame_step(500)  # `no_eval`: no entra en el historial
    erig.display.keys.append("g")
    erig.frame_step(600)
    erig.app.shutdown("test")
    assert "marcado como bueno" not in capsys.readouterr().out
    (ign,) = [e for e in events(erig) if e["event"] == "mark_good_ignored"]
    assert ign["reason"] == "no_throws"


def test_g_handler_failure_is_logged_and_loop_continues(erig, monkeypatch):
    erig.app.start()
    throw_k(erig, 0)

    def boom():
        raise RuntimeError("marca rota")

    monkeypatch.setattr(erig.app, "_mark_good", boom)
    erig.display.keys.append("g")
    erig.clock.t += 10
    assert erig.app.step() is True
    throw_k(erig, 1)
    erig.app.shutdown("test")
    (exc,) = [e for e in events(erig) if e["event"] == "mark_good_exception"]
    assert "marca rota" in exc["traceback"]
    assert len(throw_lines(erig)) == 2


# --- evaluate lanza -----------------------------------------------------------------------------


def test_evaluate_exception_shows_no_eval_and_loop_continues(erig, monkeypatch):
    real = app_mod.evaluate

    def boom(*a, **k):
        raise RuntimeError("pipeline roto")

    monkeypatch.setattr(app_mod, "evaluate", boom)
    erig.app.start()
    throw_k(erig, 0)
    monkeypatch.setattr(app_mod, "evaluate", real)
    throw_k(erig, 1)
    erig.app.shutdown("test")

    lines = throw_lines(erig)
    assert [x["throw_number"] for x in lines] == [1, 2]
    bad, good = lines
    expected = STATE_TEXTS["no_eval"].format(motivo="no pude procesarlo")
    assert bad["kind"] == "no_eval" and bad["case"] == "no_eval" and bad["observation"] == expected
    assert bad["evaluation_exception"] is True and good["evaluation_exception"] is False
    assert bad["gate"] == {"ok": False, "reason": "no pude procesarlo"}
    assert bad["phases"] is None and bad["metrics"] is None and bad["pose_key"] is None
    assert bad["reference"]["kind"] == "none" and bad["ref_metrics"] == []
    assert bad["rules_evaluated"] == [] and bad["rule_id"] is None and bad["mode"] is None
    assert bad["suggestion"] == "" and bad["label"] == "" and bad["z"] == {}
    # A5: el contador global avanza aunque el `no_eval` no entre en el historial.
    assert good["kind"] == "collecting" and good["observation"] == STATE_TEXTS["collecting"].format(n=2)
    assert set(bad) == THROW_FIELDS
    assert "error" not in expected.lower()
    fbs = panel_feedbacks(erig)
    assert fbs[0].kind == "no_eval" and fbs[0].observation == expected
    # No entra en el historial, pero sí en el emparejador (sale su `throw_impact` al cerrar).
    hist = erig.app._history["jugador_1"]  # noqa: SLF001
    assert [h.throw_id for h in hist] == [good["throw_id"]]
    impacts = [e for e in strict_lines(erig.dir / "throws.jsonl") if e["event"] == "throw_impact"]
    assert bad["throw_id"] in [e["throw_id"] for e in impacts]
    (exc,) = [e for e in events(erig) if e["event"] == "evaluate_exception"]
    assert "pipeline roto" in exc["traceback"] and exc["throw_id"] == bad["throw_id"]


def test_viewer_gets_emergency_feedback_when_evaluate_raises(tmp_path, monkeypatch):
    viewer = FakeViewer()
    r = make_rig(tmp_path, noise_floor=FLOOR, viewer=viewer)

    def boom(*a, **k):
        raise RuntimeError("pipeline roto")

    monkeypatch.setattr(app_mod, "evaluate", boom)
    r.app.start()
    throw_k(r, 0)
    r.app.shutdown("test")
    r.session._s.close()
    (shown,) = panel_feedbacks(r)
    assert shown.kind == "no_eval" and shown.observation == STATE_TEXTS["no_eval"].format(motivo="no pude procesarlo")
    assert viewer.feedbacks[-1] is shown  # el visor resalta la misma retro de emergencia (A5 de los rulings)


def test_throw_number_after_no_eval_counts_globally(erig):
    """A5: `throw_number` es el contador global `n`, también tras un `no_eval` que no entra al historial."""
    erig.app.start()
    for t in range(100, 500, 100):
        erig.frame_step(t)
    erig.display.keys.append("space")
    erig.frame_step(500)  # pose fija: `no_eval`
    throw_k(erig, 1)
    erig.app.shutdown("test")
    bad, good = throw_lines(erig)
    assert bad["kind"] == "no_eval" and bad["throw_number"] == 1
    assert good["throw_number"] == 2 and good["kind"] == "collecting"
    assert good["observation"] == STATE_TEXTS["collecting"].format(n=2)
    assert panel_feedbacks(erig)[1].observation == STATE_TEXTS["collecting"].format(n=2)


# --- impactos → historial -----------------------------------------------------------------------


def test_matched_impact_updates_record_and_undone_clears_it(erig):
    erig.app.start()
    st = synthetic_throw()
    peak = PEAK_OFFSET_MS
    erig.feed.next = ([dart("s-1", t=peak + 500)], [], [])
    feed(erig, st.frames)
    hist = erig.app._history["jugador_1"]  # noqa: SLF001
    assert hist[0].impact is not None and hist[0].impact.throw_id == "s-1"
    erig.feed.next = ([], ["s-1"], [])
    erig.clock.t += 200
    erig.app.step()
    assert erig.app._history["jugador_1"][0].impact is None  # noqa: SLF001
    erig.app.shutdown("test")


def test_impact_of_no_eval_throw_is_only_logged(erig):
    erig.app.start()
    for t in range(100, 1000, 100):
        erig.frame_step(t)
    erig.display.keys.append("space")
    erig.frame_step(1000)  # `no_eval` (pose fija)
    erig.feed.next = ([dart("s-1", t=1500)], [], [])
    erig.clock.t = 2000
    erig.app.step()
    erig.app.shutdown("test")
    assert erig.app._history.get("jugador_1", []) == []  # noqa: SLF001
    impacts = [e for e in strict_lines(erig.dir / "throws.jsonl") if e["event"] == "throw_impact"]
    assert [e["scoring_throw_id"] for e in impacts] == ["s-1"]


def test_five_usable_impacts_make_next_reference_impacts(erig):
    peaks = [k * THROW_GAP_MS + PEAK_OFFSET_MS for k in range(5)]
    erig.feed.next = ([dart(f"s-{k}", t=p + 500, y=103.0 + k) for k, p in enumerate(peaks)], [], [])
    erig.app.start()
    for k in range(6):
        throw_k(erig, k)
    erig.app.shutdown("test")
    lines = throw_lines(erig)
    hist = erig.app._history["jugador_1"]  # noqa: SLF001
    assert [h.impact.throw_id if h.impact else None for h in hist] == [f"s-{k}" for k in range(5)] + [None]
    assert [x["reference"]["kind"] for x in lines[:5]] == ["none", "none", "none", "typical", "typical"]
    last = lines[5]
    assert last["reference"]["kind"] == "impacts" and last["mode"] == "hybrid"
    assert last["reference"]["throw_ids"] == [x["throw_id"] for x in lines[:5]]
    assert last["reference"]["impacts"] == [[0.0, 103.0 + k] for k in range(5)]


# --- visor --------------------------------------------------------------------------------------


def test_viewer_gets_feedback_of_last_throw(tmp_path):
    viewer = FakeViewer()
    r = make_rig(tmp_path, noise_floor=FLOOR, viewer=viewer)
    r.app.start()
    r.frame_step(100)
    assert viewer.feedbacks == [None]  # antes del primer lanzamiento
    throw_k(r, 1)
    shown = panel_feedbacks(r)
    assert len(shown) == 1
    assert viewer.feedbacks[-1] is shown[0]  # la que se mostró, hasta el siguiente lanzamiento
    throw_k(r, 2)
    shown = panel_feedbacks(r)
    assert viewer.feedbacks[-1] is shown[1]
    r.app.shutdown("test")
    r.session._s.close()


# --- arranque: reglas y piso de ruido -----------------------------------------------------------


def _fake_components(monkeypatch, built: dict):
    class Cap(FakeCapture):
        def __init__(self, *a, **kw):
            super().__init__(alive=False)
            built["capture"] = self

    class Pose(FakePose):
        def __init__(self, model_path):
            super().__init__(FakeClock())
            built["pose"] = self

    class Disp(FakeDisplay):
        def __init__(self, cfg, calibration_path):
            super().__init__([], FakeClock())
            built["display"] = self

        def poll_keys(self):
            return ["q"]

    apps = []

    class SpyApp(app_mod.App):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            apps.append(self)

    monkeypatch.setattr(app_mod, "Capture", Cap)
    monkeypatch.setattr(app_mod, "PoseEstimator", Pose)
    monkeypatch.setattr(app_mod, "Display", Disp)
    monkeypatch.setattr(app_mod, "App", SpyApp)
    return apps


def _diag_of_only_session(cfg_path: Path) -> list[dict]:
    (session_dir,) = (cfg_path.parent / "logs").iterdir()
    return read_lines(session_dir / "diagnostics.jsonl")


def test_run_loads_rules_and_reports_missing_noise_floor(tmp_path, monkeypatch):
    cfg_path = _copy_config(tmp_path)
    apps = _fake_components(monkeypatch, {})
    app_mod.run(cfg_path)
    (app,) = apps
    assert app._rules.version == 1 and [x.id for x in app._rules.rules] == ["R1", "R2", "R3"]  # noqa: SLF001
    assert app._noise_floor == {}  # noqa: SLF001
    diag = _diag_of_only_session(cfg_path)
    (missing,) = [e for e in diag if e["event"] == "noise_floor_missing"]
    assert missing["path"] == str(cfg_path.parent / "baselines" / "noise_floor.json")
    assert app._rules.hash == diag[0]["rules_hash"]  # noqa: SLF001
    assert diag[-1]["event"] == "app_stop"


def test_run_loads_noise_floor(tmp_path, monkeypatch):
    cfg_path = _copy_config(tmp_path)
    (cfg_path.parent / "baselines").mkdir()
    (cfg_path.parent / "baselines" / "noise_floor.json").write_text(json.dumps(FLOOR, indent=2), encoding="utf-8")
    apps = _fake_components(monkeypatch, {})
    app_mod.run(cfg_path)
    assert apps[0]._noise_floor == FLOOR  # noqa: SLF001
    (loaded,) = [e for e in _diag_of_only_session(cfg_path) if e["event"] == "noise_floor_loaded"]
    assert loaded["noise_floor"] == FLOOR


def test_run_with_corrupt_noise_floor_starts_anyway(tmp_path, monkeypatch):
    cfg_path = _copy_config(tmp_path)
    (cfg_path.parent / "baselines").mkdir()
    (cfg_path.parent / "baselines" / "noise_floor.json").write_text('{"elbow_drop": 0.0', encoding="utf-8")
    apps = _fake_components(monkeypatch, {})
    app_mod.run(cfg_path)
    assert apps[0]._noise_floor == {}  # noqa: SLF001
    diag = _diag_of_only_session(cfg_path)
    (bad,) = [e for e in diag if e["event"] == "noise_floor_invalid"]
    assert bad["reason"] and bad["path"].endswith("noise_floor.json")
    assert diag[-1]["event"] == "app_stop" and diag[-1]["reason"] == "quit_key"


def test_run_with_rules_that_do_not_validate_refuses_to_start(tmp_path, monkeypatch, capsys):
    cfg_path = _copy_config(tmp_path)
    rules_path = cfg_path.parent / "rules.toml"
    text = rules_path.read_text(encoding="utf-8")
    assert 'status = "active"' in text
    rules_path.write_text(text.replace('status = "active"', 'status = "activa"', 1), encoding="utf-8")
    built: dict = {}
    _fake_components(monkeypatch, built)
    sessions: list = []
    closed: list = []

    class Sess(Session):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            sessions.append(self)

        def close(self):
            closed.append(True)
            super().close()

    monkeypatch.setattr(app_mod, "Session", Sess)
    with pytest.raises(SystemExit) as exc:
        app_mod.run(cfg_path)
    assert exc.value.code not in (0, None)
    assert built == {}  # ni cámara, ni modelo, ni panel
    assert closed == [True]  # la sesión se cierra una vez...
    assert not sessions[0]._thread.is_alive()  # noqa: SLF001  ...y su hilo escritor terminó
    err = capsys.readouterr().err
    lines = [x for x in err.splitlines() if x.strip()]
    assert len(lines) == 1 and lines[0].startswith("[coach] rules.toml no es válido: ")
    assert "activa" in lines[0] and "Traceback" not in err
    diag = _diag_of_only_session(cfg_path)
    assert diag[0]["event"] == "session_start"
    (inv,) = [e for e in diag if e["event"] == "rules_invalid"]
    assert "activa" in inv["reason"]
    assert diag[-1]["event"] == "rules_invalid"  # la sesión se cerró después
    assert not [e for e in diag if e["event"] == "startup_exception"]


def test_run_with_unparsable_rules_refuses_to_start_without_session(tmp_path, monkeypatch, capsys):
    cfg_path = _copy_config(tmp_path)
    (cfg_path.parent / "rules.toml").write_text("rules_version = = 1\n", encoding="utf-8")
    built: dict = {}
    _fake_components(monkeypatch, built)
    with pytest.raises(SystemExit) as exc:
        app_mod.run(cfg_path)
    assert exc.value.code not in (0, None)
    assert built == {}
    err = capsys.readouterr().err
    lines = [x for x in err.splitlines() if x.strip()]
    assert len(lines) == 1 and lines[0].startswith("[coach] rules.toml no es válido: ")
    assert "Traceback" not in err
    logs = cfg_path.parent / "logs"
    assert not logs.exists() or not any(logs.iterdir())  # no hay sesión donde escribir `rules_invalid`


# --- lector del piso de ruido -------------------------------------------------------------------


def _write(tmp_path, content) -> Path:
    p = tmp_path / "noise_floor.json"
    if isinstance(content, bytes):
        p.write_bytes(content)
    else:
        p.write_text(content, encoding="utf-8")
    return p


def test_load_noise_floor_missing_returns_none(tmp_path):
    assert load_noise_floor(tmp_path / "no_existe.json") is None


def test_load_noise_floor_reads_script_format(tmp_path):
    floors = dict(FLOOR, desconocida=3)
    p = _write(tmp_path, json.dumps(floors, indent=2, sort_keys=True))
    assert load_noise_floor(p) == floors  # claves desconocidas y enteros se conservan


def test_load_noise_floor_keeps_non_finite_values(tmp_path):
    p = _write(tmp_path, '{"elbow_drop": NaN, "trunk_drift": Infinity, "elbow_drift": 0.01}')
    out = load_noise_floor(p)
    assert np.isnan(out["elbow_drop"]) and out["trunk_drift"] == float("inf") and out["elbow_drift"] == 0.01


@pytest.mark.parametrize(
    "content",
    [
        "",
        "{",
        "[1, 2]",
        "3.5",
        '{"elbow_drop": "0.1"}',
        '{"elbow_drop": [0.1]}',
        '{"elbow_drop": null}',
        '{"elbow_drop": true}',
        b"\xff\xfe{}",
    ],
)
def test_load_noise_floor_invalid_raises_value_error(tmp_path, content):
    with pytest.raises(ValueError) as exc:
        load_noise_floor(_write(tmp_path, content))
    assert str(exc.value)


def test_load_noise_floor_unreadable_is_value_error(tmp_path):
    d = tmp_path / "noise_floor.json"
    d.mkdir()  # existe pero no se puede leer como archivo
    with pytest.raises(ValueError):
        load_noise_floor(d)
