"""Teclas del panel en la app (Tarea 12b-2): jugadores, objetivo, pausa, calibración y bases por jugador.

Usa los dobles de `test_app_smoke` (captura, pose guionizada, panel, reloj y una Session real en tmp_path),
el lector falso de `test_app_impacts` y los lanzamientos sintéticos de `test_app_evaluate`, que pasan por
el detector automático. Las bases se escriben siempre en `tmp_path / "baselines"`.
"""

import math

import numpy as np
import pytest

from coach import app as app_mod
from coach.app import CALIBRATION_SCALE_STEP, CALIBRATION_STEP_PX, App
from coach.baselines import read_baseline, window_setup, write_baseline
from coach.config import load_config
from coach.evaluate import evaluate
from coach.feedback import STATE_TEXTS
from coach.logs import Session
from coach.types import ThrowRecord, ThrowWindow
from synthetic import synthetic_throw
from test_app_evaluate import (
    FLOOR,
    PEAK_OFFSET_MS,
    RULES,
    THROW_GAP_MS,
    FakeViewer,
    _fake_components,
    strict_lines,
    throw_k,
    throw_lines,
)
from test_app_impacts import FakeFeed, dart
from test_app_smoke import (
    CONFIG_PATH,
    RULES_PATH,
    FakeCapture,
    FakeClock,
    FakeDisplay,
    FakePose,
    SpySession,
    _copy_config,
    feed,
    read_lines,
)

CFG = load_config(CONFIG_PATH)
H1 = "JUGADOR 1 · objetivo: T20"


def make_rig(tmp_path, *, baselines=True, feed_state="following", viewer=None):
    cfg = load_config(CONFIG_PATH)
    record: list = []
    clock = FakeClock(0)
    session = SpySession(Session(tmp_path / "logs", CONFIG_PATH, RULES_PATH), record)
    capture, pose, display = FakeCapture(), FakePose(clock), FakeDisplay(record, clock)
    dart_feed = None
    if feed_state is not None:
        dart_feed = FakeFeed()
        dart_feed.state = feed_state
    bdir = tmp_path / "baselines"
    app = App(cfg, session=session, capture=capture, pose=pose, display=display, clock=clock,
              sleep=lambda s: None, dart_feed=dart_feed, viewer=viewer, rules=RULES, noise_floor=FLOOR,
              baselines_dir=bdir if baselines else None)

    class Rig:
        pass

    r = Rig()
    r.cfg, r.record, r.clock, r.session, r.capture, r.pose = cfg, record, clock, session, capture, pose
    r.display, r.app, r.feed, r.dir, r.bdir, r.viewer = display, app, dart_feed, session.dir, bdir, viewer

    def frame_step(t):
        clock.t = t
        capture.frames.append((np.zeros((720, 1280, 3), dtype=np.uint8), t))
        return app.step()

    r.frame_step = frame_step
    return r


@pytest.fixture
def prig(tmp_path):
    r = make_rig(tmp_path)
    yield r
    r.session._s.close()


def press(r, *keys):
    """Pulsa las teclas (una iteración sin frame nuevo, 10 ms después)."""
    r.display.keys.extend(keys)
    r.clock.t += 10
    return r.app.step()


def diag(r, name=None) -> list[dict]:
    r.session.drain()
    lines = read_lines(r.dir / "diagnostics.jsonl")
    return [e for e in lines if name is None or e["event"] == name]


def no_throw_lines(r) -> bool:
    r.session.drain()
    path = r.dir / "throws.jsonl"
    return not path.exists() or throw_lines(r) == []


def panel_calls(r) -> list:
    return [x for x in r.record if x[0] != "emit"]


def start(r):
    r.app.start()
    r.frame_step(1)  # primer frame: cámara viva, `ready`


def no_eval_throw(r, t0):
    """Lanzamiento manual con la pose fija de FakePose: sin fases, `no_eval`."""
    for t in range(t0, t0 + 400, 100):
        r.frame_step(t)
    r.display.keys.append("space")
    r.frame_step(t0 + 400)


def base_records(n, player="jugador_1", **kw) -> list[ThrowRecord]:
    """Registros de una base anterior: lanzamientos sintéticos evaluados con el pipeline real."""
    recs = []
    for i in range(n):
        st = synthetic_throw(jitter_px=1.0, seed=100 + i, **kw)
        res = evaluate(ThrowWindow(tuple(st.frames), st.peak_index, "auto"), [], "T20", FLOOR, RULES, CFG,
                       throw_number=1)
        assert res.metrics is not None
        recs.append(ThrowRecord(f"old-{i:04d}", player, res.metrics, res.pose_key, None, False))
    return recs


def save_base(bdir, n=3, player="jugador_1", upper_arm_px=230.0) -> dict:
    st = synthetic_throw(upper_arm_px=upper_arm_px)
    setup = window_setup(ThrowWindow(tuple(st.frames), st.peak_index, "auto"), CFG)
    write_baseline(bdir / f"{player}.jsonl", player, setup, base_records(n, player, upper_arm_px=upper_arm_px))
    return setup


def last_state(r):
    return r.display.states[-1]


# --- bases: comprobar el montaje -----------------------------------------------------------------------


def test_setup_mismatch_detected(tmp_path):
    r = make_rig(tmp_path)
    base_setup = save_base(r.bdir, n=3, upper_arm_px=230.0)
    start(r)
    (loaded,) = diag(r, "baseline_loaded")
    assert loaded["player_id"] == "jugador_1" and loaded["throws"] == 3
    assert loaded["path"] == str(r.bdir / "jugador_1.jsonl")
    assert loaded["setup"]["upper_arm_px"] == pytest.approx(230.0)
    assert r.app._history.get("jugador_1", []) == []  # noqa: SLF001  pendiente: todavía no entra

    n_feedback = len(r.display.feedback_calls)
    throw_k(r, 1, upper_arm_px=230.0 * 1.3)  # la cámara se acercó: brazo un 30 % más largo
    (mm,) = diag(r, "setup_mismatch")
    assert mm["player_id"] == "jugador_1" and mm["tolerance"] == 0.15
    assert mm["baseline_setup"]["upper_arm_px"] == pytest.approx(base_setup["upper_arm_px"])
    assert mm["current_setup"]["upper_arm_px"] == pytest.approx(299.0, rel=1e-6)
    assert mm["current_setup"]["width"] == 1280 and mm["current_setup"]["height"] == 720
    # El panel muestra el aviso EN LUGAR de la retro.
    assert len(r.display.feedback_calls) == n_feedback
    assert last_state(r)[0] == "setup_mismatch" and last_state(r)[2] is None
    assert "error" not in STATE_TEXTS["setup_mismatch"].lower()
    (line,) = throw_lines(r)
    assert line["panel_state"] == "setup_mismatch" and line["baseline"] is False
    assert line["reference"]["kind"] == "none" and line["ref_metrics"] == []  # sin la base
    assert line["metrics"] is not None  # se evaluó y se registró igual
    assert r.app._last_feedback is None  # noqa: SLF001  el visor no resalta nada
    assert [h.throw_id for h in r.app._history["jugador_1"]] == [line["throw_id"]]  # noqa: SLF001
    assert not diag(r, "baseline_verified")

    # Descartada para la sesión: ni se vuelve a comparar ni se carga al volver al jugador.
    press(r, "2")
    press(r, "1")
    throw_k(r, 2, upper_arm_px=230.0)
    r.app.shutdown("test")
    assert len(diag(r, "setup_mismatch")) == 1 and len(diag(r, "baseline_loaded")) == 1
    second = throw_lines(r)[1]
    assert second["panel_state"] == "feedback" and second["reference"]["kind"] == "none"


def test_matching_baseline_is_verified_and_used(tmp_path, capsys):
    r = make_rig(tmp_path)
    save_base(r.bdir, n=3)
    start(r)
    r.feed.next = ([dart("sc-1", t=THROW_GAP_MS + PEAK_OFFSET_MS + 500)], [], [])
    throw_k(r, 1)
    (ver,) = diag(r, "baseline_verified")
    assert ver == {**ver, "player_id": "jugador_1", "throws": 3}
    names = [e["event"] for e in diag(r)]
    assert names.index("baseline_loaded") < names.index("baseline_verified")
    (line,) = throw_lines(r)
    # El primer tiro ya usa la referencia con los tiros de la base.
    assert line["reference"]["kind"] == "typical"
    assert line["reference"]["throw_ids"] == ["old-0000", "old-0001", "old-0002"]
    assert line["panel_state"] == "feedback" and line["baseline"] is False
    hist = r.app._history["jugador_1"]  # noqa: SLF001
    assert [h.throw_id for h in hist] == ["old-0000", "old-0001", "old-0002", line["throw_id"]]
    # El impacto cae en el tiro de la sesión, no en uno de la base.
    assert hist[3].impact is not None and hist[3].impact.throw_id == "sc-1"
    assert all(h.impact is None for h in hist[:3])

    capsys.readouterr()
    press(r, "g")
    hist = r.app._history["jugador_1"]  # noqa: SLF001
    assert [h.marked_good for h in hist] == [False, False, False, True]
    assert "[coach] tiro 1 marcado como bueno" in capsys.readouterr().out

    r.feed.next = ([dart("sc-2", t=2 * THROW_GAP_MS + PEAK_OFFSET_MS + 500)], [], [])
    throw_k(r, 2)
    press(r, "g")
    r.app.shutdown("test")
    hist = r.app._history["jugador_1"]  # noqa: SLF001
    assert [h.marked_good for h in hist] == [False, False, False, True, True]
    assert hist[4].impact.throw_id == "sc-2" and hist[3].impact.throw_id == "sc-1"
    marks = [e for e in strict_lines(r.dir / "throws.jsonl") if e["event"] == "throw_marked"]
    assert [m["throw_id"] for m in marks] == [x["throw_id"] for x in throw_lines(r)]
    assert len(diag(r, "baseline_verified")) == 1


def test_g_never_marks_a_baseline_throw(tmp_path):
    """Base verificada en un `no_eval` (brazo medible, articulaciones con poca confianza): G no toca la base."""
    r = make_rig(tmp_path)
    save_base(r.bdir, n=3)
    start(r)
    # Espacio a mitad de un lanzamiento con poca confianza: la compuerta falla, pero el brazo se mide.
    st = synthetic_throw(t0_ms=THROW_GAP_MS, visibility=0.1)
    feed(r, st.frames, until_t=THROW_GAP_MS + 1700)
    r.display.keys.append("space")
    r.frame_step(next(f.t_capture_ms for f in st.frames if f.t_capture_ms > THROW_GAP_MS + 1700))
    (line,) = throw_lines(r)
    assert line["kind"] == "no_eval" and line["panel_state"] == "feedback"
    assert len(diag(r, "baseline_verified")) == 1
    press(r, "g")
    r.app.shutdown("test")
    assert not any(h.marked_good for h in r.app._history["jugador_1"])  # noqa: SLF001
    (ign,) = diag(r, "mark_good_ignored")
    assert ign["reason"] == "no_throws"


def test_base_inserted_after_session_throws_keeps_g_and_impacts_on_the_right_throw(tmp_path, monkeypatch):
    """Si la base se verifica con tiros de la sesión ya en el historial, sus posiciones se corren."""
    r = make_rig(tmp_path)
    save_base(r.bdir, n=3)
    real = app_mod.window_setup
    calls = []

    def flaky(window, cfg):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("medida rota")  # el primer tiro no se puede comprobar: sigue pendiente
        return real(window, cfg)

    monkeypatch.setattr(app_mod, "window_setup", flaky)
    start(r)
    throw_k(r, 1)
    assert "medida rota" in diag(r, "baseline_exception")[0]["traceback"]
    assert not diag(r, "baseline_verified")
    first = throw_lines(r)[0]["throw_id"]
    throw_k(r, 2)
    assert len(diag(r, "baseline_verified")) == 1
    press(r, "g")
    # El dardo del tiro 1 (por su `detected_t_mono_ms`) llega tarde, ya con la base insertada.
    r.feed.next = ([dart("sc-1", t=THROW_GAP_MS + PEAK_OFFSET_MS + 2000)], [], [])
    for _ in range(20):
        press(r)
    r.app.shutdown("test")
    second = throw_lines(r)[1]["throw_id"]
    hist = r.app._history["jugador_1"]  # noqa: SLF001
    assert [h.throw_id for h in hist] == ["old-0000", "old-0001", "old-0002", first, second]
    assert hist[3].impact is not None and hist[3].impact.throw_id == "sc-1"
    assert [h.marked_good for h in hist] == [False, False, False, False, True]
    assert all(h.impact is None for h in hist[:3]) and hist[4].impact is None


def test_unmeasurable_arm_keeps_baseline_pending(tmp_path):
    r = make_rig(tmp_path)
    save_base(r.bdir, n=3)
    start(r)
    no_eval_throw(r, THROW_GAP_MS)  # pose fija: brazo de longitud 0, no se puede comprobar
    assert not diag(r, "baseline_verified") and not diag(r, "setup_mismatch")
    assert r.app._history.get("jugador_1", []) == []  # noqa: SLF001
    throw_k(r, 2)
    r.app.shutdown("test")
    assert len(diag(r, "baseline_verified")) == 1
    assert throw_lines(r)[1]["reference"]["kind"] == "typical"


def test_invalid_baseline_is_reported_and_ignored(tmp_path):
    r = make_rig(tmp_path)
    r.bdir.mkdir()
    (r.bdir / "jugador_1.jsonl").write_text("{no es json\n", encoding="utf-8")
    start(r)
    throw_k(r, 1)
    r.app.shutdown("test")
    (inv,) = diag(r, "baseline_invalid")
    assert inv["player_id"] == "jugador_1" and inv["path"].endswith("jugador_1.jsonl") and inv["reason"]
    assert not diag(r, "baseline_loaded")
    assert throw_lines(r)[0]["reference"]["kind"] == "none"


def test_baseline_of_each_player_loaded_once_when_first_chosen(tmp_path):
    r = make_rig(tmp_path)
    save_base(r.bdir, n=3, player="jugador_2")
    start(r)
    assert not diag(r, "baseline_loaded")  # jugador_1 no tiene base
    press(r, "2")
    press(r, "1")
    press(r, "2")
    (loaded,) = diag(r, "baseline_loaded")
    assert loaded["player_id"] == "jugador_2"
    names = [e["event"] for e in diag(r)]
    assert names.index("player_changed") < names.index("baseline_loaded")
    throw_k(r, 1)
    r.app.shutdown("test")
    (line,) = throw_lines(r)
    assert line["player_id"] == "jugador_2" and line["reference"]["kind"] == "typical"


def test_without_baselines_dir_nothing_is_loaded(tmp_path):
    r = make_rig(tmp_path, baselines=False)
    save_base(tmp_path / "baselines", n=3)
    start(r)
    throw_k(r, 1)
    r.app.shutdown("test")
    r.session._s.close()
    assert not diag(r, "baseline_loaded")
    assert throw_lines(r)[0]["reference"]["kind"] == "none"


# --- bases: grabar con B -----------------------------------------------------------------------------


def test_b_records_20_throws_and_saves_by_itself(prig, capsys):
    r = prig
    start(r)
    press(r, "b")
    (started,) = diag(r, "baseline_started")
    assert started["player_id"] == "jugador_1" and started["target_throws"] == 20
    assert last_state(r) == ("baseline", H1, "Grabando base 0/20")
    capsys.readouterr()
    for k in range(1, 21):
        throw_k(r, k)
        assert last_state(r) == ("baseline", H1, STATE_TEXTS["baseline"].format(k=k, n=20))
    out = capsys.readouterr().out
    assert not r.display.feedback_calls  # la retro no se muestra durante la base
    lines = throw_lines(r)
    assert all(x["panel_state"] == "baseline" and x["baseline"] is True for x in lines)
    (saved,) = diag(r, "baseline_saved")
    path = r.bdir / "jugador_1.jsonl"
    assert saved["player_id"] == "jugador_1" and saved["path"] == str(path) and saved["throws"] == 20
    assert saved["replaced"] is False and saved["setup"]["upper_arm_px"] == pytest.approx(230.0)
    setup, recs = read_baseline(path, "jugador_1")
    assert [x.throw_id for x in recs] == [x["throw_id"] for x in lines]
    assert setup["width"] == 1280 and setup["upper_arm_px"] == pytest.approx(230.0)
    assert "[coach] base de JUGADOR 1 guardada: 20 tiros\a" in out
    assert r.app._last_feedback is None  # noqa: SLF001

    # Terminó sola: el panel se queda en 20/20 hasta el siguiente lanzamiento (C4).
    n_panel = len(panel_calls(r))
    for _ in range(3):
        press(r)
    assert len(panel_calls(r)) == n_panel
    throw_k(r, 21)
    r.app.shutdown("test")
    assert len(r.display.feedback_calls) == 1
    assert throw_lines(r)[-1]["panel_state"] == "feedback" and throw_lines(r)[-1]["baseline"] is False
    assert throw_lines(r)[-1]["reference"]["kind"] == "typical"  # los tiros de la base siguen en el historial
    assert len(diag(r, "baseline_loaded")) == 0  # una base guardada en la sesión no se vuelve a cargar


def test_no_eval_during_baseline_shows_its_feedback_and_does_not_count(prig):
    r = prig
    start(r)
    press(r, "b")
    throw_k(r, 1)
    assert last_state(r)[2] == "Grabando base 1/20"
    no_eval_throw(r, 2 * THROW_GAP_MS)
    (shown,) = r.display.feedback_calls
    assert shown["fb"].kind == "no_eval"
    assert r.app._last_feedback is shown["fb"]  # noqa: SLF001
    throw_k(r, 3)
    assert last_state(r)[2] == "Grabando base 2/20"
    r.app.shutdown("test")
    lines = throw_lines(r)
    assert [(x["panel_state"], x["baseline"]) for x in lines] == [
        ("baseline", True), ("feedback", False), ("baseline", True)
    ]


def test_b_with_15_throws_saves_and_returns_to_ready(prig, capsys):
    r = prig
    start(r)
    press(r, "b")
    for k in range(1, 16):
        throw_k(r, k)
    capsys.readouterr()
    press(r, "b")
    out = capsys.readouterr().out
    assert last_state(r) == ("ready", H1, None)
    (saved,) = diag(r, "baseline_saved")
    assert saved["throws"] == 15 and saved["replaced"] is False
    _, recs = read_baseline(r.bdir / "jugador_1.jsonl", "jugador_1")
    assert len(recs) == 15
    assert "[coach] base de JUGADOR 1 guardada: 15 tiros\a" in out
    names = [x[:3] if x[0] == "emit" else x[:2] for x in r.record]
    i_draw = max(i for i, x in enumerate(names) if x == ("show_state", "ready"))
    assert i_draw < names.index(("emit", "diagnostics", "baseline_saved"))  # primero se dibuja

    # Una segunda base del mismo jugador sustituye a la anterior (marca G incluida).
    press(r, "b")
    for k in range(16, 31):
        throw_k(r, k)
        if k == 16:
            press(r, "g")
    press(r, "b")
    r.app.shutdown("test")
    second = diag(r, "baseline_saved")[1]
    assert second["replaced"] is True and second["throws"] == 15
    _, recs = read_baseline(r.bdir / "jugador_1.jsonl", "jugador_1")
    assert recs[0].throw_id == throw_lines(r)[15]["throw_id"] and recs[0].marked_good is True


def test_b_with_14_throws_cancels_and_writes_nothing(prig, capsys):
    r = prig
    start(r)
    press(r, "b")
    for k in range(1, 15):
        throw_k(r, k)
    capsys.readouterr()
    press(r, "b")
    out = capsys.readouterr().out
    r.app.shutdown("test")
    (cancel,) = diag(r, "baseline_cancelled")
    assert cancel["player_id"] == "jugador_1" and cancel["reason"] == "too_few" and cancel["throws"] == 14
    assert not diag(r, "baseline_saved")
    assert not r.bdir.exists() or not any(r.bdir.iterdir())
    assert "[coach] base cancelada: 14 tiros, hacen falta 15" in out
    assert last_state(r) == ("ready", H1, None)
    assert len(r.app._history["jugador_1"]) == 14  # noqa: SLF001  siguen en la sesión


def test_b_without_baselines_dir_is_ignored(tmp_path):
    r = make_rig(tmp_path, baselines=False)
    start(r)
    n_panel = len(panel_calls(r))
    press(r, "b")
    throw_k(r, 1)
    r.app.shutdown("test")
    r.session._s.close()
    (ign,) = diag(r, "key_ignored")
    assert ign["key"] == "b" and ign["reason"] == "no_baselines_dir"
    assert not diag(r, "baseline_started")
    assert len(panel_calls(r)) == n_panel + 1  # solo la retro del lanzamiento
    assert throw_lines(r)[0]["panel_state"] == "feedback"


def test_baseline_write_failure_is_logged_and_loop_continues(prig, monkeypatch, capsys):
    r = prig

    def boom(*a, **k):
        raise OSError("disco lleno")

    monkeypatch.setattr(app_mod, "write_baseline", boom)
    start(r)
    press(r, "b")
    for k in range(1, 16):
        throw_k(r, k)
    assert press(r, "b") is True
    throw_k(r, 16)
    r.app.shutdown("test")
    (exc,) = diag(r, "baseline_exception")
    assert "disco lleno" in exc["traceback"]
    assert not diag(r, "baseline_saved")
    assert len(throw_lines(r)) == 16 and throw_lines(r)[-1]["panel_state"] == "feedback"
    assert "error" not in capsys.readouterr().out.lower()


def test_impact_of_a_baseline_throw_is_not_drawn(prig):
    """El panel muestra "Grabando base k/20", no una mini-diana: el impacto se registra sin dibujar."""
    r = prig
    start(r)
    press(r, "b")
    r.feed.next = ([dart("sc-1", t=THROW_GAP_MS + PEAK_OFFSET_MS + 500)], [], [])
    throw_k(r, 1)
    r.app.shutdown("test")
    assert not [x for x in r.record if x[0] == "add_impact"]
    (imp,) = [e for e in strict_lines(r.dir / "throws.jsonl") if e["event"] == "throw_impact"]
    assert imp["scoring_throw_id"] == "sc-1" and imp["drawn"] is False
    assert r.app._history["jugador_1"][0].impact.throw_id == "sc-1"  # noqa: SLF001


# --- jugadores ---------------------------------------------------------------------------------------


def test_player_keys_change_header_and_keep_separate_histories(prig):
    r = prig
    start(r)
    for k in range(1, 6):
        throw_k(r, k)
    press(r, "2")
    (ch,) = diag(r, "player_changed")
    assert ch["from"] == "jugador_1" and ch["to"] == "jugador_2"
    assert last_state(r) == ("ready", "JUGADOR 2 · objetivo: T20", None)
    r.feed.next = ([dart("sc-1", t=6 * THROW_GAP_MS + PEAK_OFFSET_MS + 500, player="jugador_1")], [], [])
    throw_k(r, 6)
    line = throw_lines(r)[-1]
    assert line["player_id"] == "jugador_2" and line["kind"] == "collecting"
    assert line["reference"]["kind"] == "none"  # jugador_1 tiene 5, pero jugador_2 empieza de cero
    assert r.display.feedback_calls[-1]["header"] == "JUGADOR 2 · objetivo: T20 · tiro 6"
    (mismatch,) = diag(r, "player_mismatch")  # el emparejador usa el jugador actual
    assert mismatch["player_id"] == "jugador_2" and mismatch["scoring_player"] == "jugador_1"
    press(r, "3")
    assert last_state(r) == ("ready", "INVITADO · objetivo: T20", None)
    press(r, "1")
    throw_k(r, 7)
    r.app.shutdown("test")
    assert throw_lines(r)[-1]["reference"]["kind"] == "typical"  # el historial de jugador_1 sigue ahí
    hist = r.app._history  # noqa: SLF001
    assert len(hist["jugador_1"]) == 6 and len(hist["jugador_2"]) == 1 and "invitado" not in hist
    assert [(e["from"], e["to"]) for e in diag(r, "player_changed")] == [
        ("jugador_1", "jugador_2"), ("jugador_2", "invitado"), ("invitado", "jugador_1")
    ]


def test_same_player_key_does_nothing(prig):
    r = prig
    start(r)
    n_panel = len(panel_calls(r))
    press(r, "1")
    r.app.shutdown("test")
    assert len(panel_calls(r)) == n_panel
    assert not diag(r, "player_changed")


def test_recording_uses_current_player(prig):
    r = prig
    start(r)
    press(r, "2")
    press(r, "r")
    press(r, "r")
    r.app.shutdown("test")
    rec = read_lines(r.dir / "recording.jsonl")
    assert rec[0]["event"] == "recording_start" and rec[0]["player_id"] == "jugador_2"
    (started,) = diag(r, "recording_started")
    assert started["player_id"] == "jugador_2"


def test_viewer_drops_previous_player_feedback(tmp_path):
    viewer = FakeViewer()
    r = make_rig(tmp_path, viewer=viewer)
    start(r)
    throw_k(r, 1)
    assert viewer.feedbacks[-1] is r.display.feedback_calls[-1]["fb"]
    press(r, "2")
    r.frame_step(r.clock.t + 10)
    r.app.shutdown("test")
    r.session._s.close()
    assert viewer.feedbacks[-1] is None


# --- objetivo ----------------------------------------------------------------------------------------


def test_t_cycles_target_and_updates_header_line_and_matcher(prig):
    r = prig
    start(r)
    press(r, "t")
    assert last_state(r) == ("ready", "JUGADOR 1 · objetivo: BULL", None)
    r.feed.next = ([dart("sc-1", t=THROW_GAP_MS + PEAK_OFFSET_MS + 500, x=3.0, y=4.0)], [], [])
    throw_k(r, 1)
    assert r.display.feedback_calls[-1]["header"] == "JUGADOR 1 · objetivo: BULL · tiro 1"
    press(r, "t")
    assert last_state(r)[1] == "JUGADOR 1 · objetivo: T19"
    press(r, "t")
    assert last_state(r)[1] == H1
    r.app.shutdown("test")
    assert [(e["from"], e["to"]) for e in diag(r, "target_changed")] == [
        ("T20", "bull"), ("bull", "T19"), ("T19", "T20")
    ]
    assert throw_lines(r)[0]["target"] == "bull"
    (imp,) = [e for e in strict_lines(r.dir / "throws.jsonl") if e["event"] == "throw_impact"]
    assert imp["distance_to_target_mm"] == pytest.approx(5.0)  # contra el bull, no contra T20


# --- pausa -------------------------------------------------------------------------------------------


def test_pause_ignores_throws_and_space_until_resumed(prig):
    r = prig
    start(r)
    press(r, "p")
    assert last_state(r) == ("paused", H1, None)
    n_panel = len(panel_calls(r))
    throw_k(r, 1)
    no_eval_throw(r, 2 * THROW_GAP_MS)
    assert len(panel_calls(r)) == n_panel  # el panel no cambia
    assert no_throw_lines(r)
    (ign,) = diag(r, "throw_ignored")
    assert ign["reason"] == "paused" and ign["trigger"] == "auto"
    assert ign["t_peak_ms"] == pytest.approx(THROW_GAP_MS + PEAK_OFFSET_MS, abs=40)
    (man,) = diag(r, "manual_trigger_ignored")
    assert man["reason"] == "paused"
    assert diag(r, "detector_state")  # el detector siguió recibiendo frames
    press(r, "p")
    assert last_state(r) == ("ready", H1, None)
    throw_k(r, 3)
    r.app.shutdown("test")
    assert [e["event"] for e in diag(r) if e["event"] in ("paused", "resumed")] == ["paused", "resumed"]
    (line,) = throw_lines(r)
    assert line["throw_number"] == 1 and line["panel_state"] == "feedback"


# --- calibración -------------------------------------------------------------------------------------


def test_calibration_moves_scales_and_saves(prig):
    r = prig
    start(r)
    press(r, "c")
    assert ("show_calibration", H1) in r.record
    assert diag(r, "calibration_started")
    i0 = len(r.record)
    press(r, "left", "right", "up", "down", "plus", "minus")
    calls = [x for x in r.record[i0:] if x[0] != "emit"]
    step, scale = CALIBRATION_STEP_PX, CALIBRATION_SCALE_STEP
    assert step == 10 and scale == 1.05
    assert calls == [
        ("nudge_panel", -step, 0), ("show_calibration", H1),
        ("nudge_panel", step, 0), ("show_calibration", H1),
        ("nudge_panel", 0, -step), ("show_calibration", H1),
        ("nudge_panel", 0, step), ("show_calibration", H1),
        ("scale_panel", scale), ("show_calibration", H1),
        ("scale_panel", pytest.approx(1 / scale)), ("show_calibration", H1),
    ]
    throw_k(r, 1)  # en el modo no hay lanzamientos
    assert no_throw_lines(r)
    (ign,) = diag(r, "throw_ignored")
    assert ign["reason"] == "calibrating" and ign["trigger"] == "auto"
    press(r, "c")
    r.app.shutdown("test")
    assert ("save_calibration",) in r.record
    (saved,) = diag(r, "calibration_saved")
    assert saved["path"] == str(r.display.calibration_path) and saved["panel_rect"] == list(r.display.panel_rect)
    assert last_state(r) == ("ready", H1, None)


def test_arrows_outside_calibration_do_nothing(prig):
    r = prig
    start(r)
    n_panel = len(panel_calls(r))
    n_diag = len(diag(r))
    press(r, "left", "right", "up", "down", "plus", "minus")
    assert len(panel_calls(r)) == n_panel
    assert len(diag(r)) == n_diag
    r.app.shutdown("test")


def test_q_in_calibration_quits_without_saving(prig):
    r = prig
    start(r)
    press(r, "c", "left")
    assert press(r, "q") is False
    r.app.shutdown("test")
    assert ("save_calibration",) not in r.record
    assert not diag(r, "calibration_saved")
    (cancel,) = diag(r, "calibration_cancelled")
    assert cancel["reason"] == "quit_key"


def test_calibration_save_failure_stays_in_mode(prig):
    r = prig

    def boom():
        raise OSError("sin permiso")

    r.display.save_calibration = boom
    start(r)
    press(r, "c")
    assert press(r, "c") is True
    (exc,) = diag(r, "calibration_exception")
    assert "sin permiso" in exc["traceback"]
    press(r, "left")  # sigue en el modo
    r.app.shutdown("test")
    assert ("nudge_panel", -10, 0) in r.record


# --- estado en reposo --------------------------------------------------------------------------------


def test_idle_state_priority(prig):
    r = prig
    start(r)
    press(r, "p")
    r.capture.is_alive = False
    press(r)
    assert last_state(r)[0] == "camera_lost"
    r.capture.is_alive = True
    r.frame_step(r.clock.t + 10)
    assert last_state(r)[0] == "paused"  # la cámara vuelve estando en pausa: sigue en pausa
    press(r, "p", "b")
    assert last_state(r) == ("baseline", H1, "Grabando base 0/20")
    press(r, "p")
    assert last_state(r)[0] == "paused"  # pausa > base
    press(r, "p")
    assert last_state(r) == ("baseline", H1, "Grabando base 0/20")
    press(r, "b")  # 0 tiros: se cancela
    assert last_state(r) == ("ready", H1, None)
    press(r, "c")
    r.capture.is_alive = False
    press(r)
    assert last_state(r)[0] == "camera_lost"  # cámara perdida > calibración
    r.capture.is_alive = True
    i0 = len(r.record)
    r.frame_step(r.clock.t + 10)
    assert ("show_calibration", H1) in r.record[i0:]
    r.app.shutdown("test")


# --- retro -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("feed_state, board", [("following", True), ("no_file", False), ("no_pointer", False),
                                               (None, False)])
def test_feedback_gets_throw_header_and_board_only_when_following(tmp_path, feed_state, board):
    r = make_rig(tmp_path, feed_state=feed_state)
    start(r)
    throw_k(r, 1)
    throw_k(r, 2)
    r.app.shutdown("test")
    r.session._s.close()
    assert [c["header"] for c in r.display.feedback_calls] == [f"{H1} · tiro 1", f"{H1} · tiro 2"]
    assert [c["board"] for c in r.display.feedback_calls] == [board, board]
    assert all(c["impact"] is None for c in r.display.feedback_calls)
    assert all(x["panel_state"] == "feedback" and x["baseline"] is False for x in throw_lines(r))


def test_header_keeps_recording_suffix(prig):
    r = prig
    start(r)
    press(r, "r")
    throw_k(r, 1)
    r.app.shutdown("test")
    assert r.display.feedback_calls[0]["header"] == f"{H1} · tiro 1 · GRABANDO"


# --- teclas que no aplican ---------------------------------------------------------------------------


def test_keys_ignored_while_recording_baseline(prig):
    r = prig
    start(r)
    press(r, "b")
    n_panel = len(panel_calls(r))
    press(r, "1", "2", "3", "t", "c")
    assert len(panel_calls(r)) == n_panel
    ign = diag(r, "key_ignored")
    assert [(e["key"], e["reason"]) for e in ign] == [(k, "baseline") for k in ("1", "2", "3", "t", "c")]
    assert not diag(r, "player_changed") and not diag(r, "target_changed") and not diag(r, "calibration_started")
    press(r, "b")
    r.app.shutdown("test")


def test_keys_ignored_while_calibrating(prig):
    r = prig
    start(r)
    throw_k(r, 1)
    press(r, "c")
    n_panel = len(panel_calls(r))
    press(r, "1", "2", "3", "t", "b", "p", "g", "space")
    assert len(panel_calls(r)) == n_panel
    ign = diag(r, "key_ignored")
    keys = ("1", "2", "3", "t", "b", "p", "g", "space")
    assert [(e["key"], e["reason"]) for e in ign] == [(k, "calibrating") for k in keys]
    assert not diag(r, "player_changed") and not diag(r, "baseline_started") and not diag(r, "paused")
    assert not any(h.marked_good for h in r.app._history["jugador_1"])  # noqa: SLF001
    r.app.shutdown("test")
    assert len(throw_lines(r)) == 1


@pytest.mark.parametrize(
    "key, method, event",
    [
        ("2", "_select_player", "player_exception"),
        ("t", "_cycle_target", "target_exception"),
        ("p", "_toggle_pause", "pause_exception"),
        ("c", "_toggle_calibration", "calibration_exception"),
        ("b", "_baseline_key", "baseline_exception"),
    ],
)
def test_failing_panel_key_handler_is_logged_and_loop_continues(prig, monkeypatch, key, method, event):
    r = prig

    def boom(*a, **k):
        raise RuntimeError("manejador roto")

    monkeypatch.setattr(r.app, method, boom)
    start(r)
    assert press(r, key) is True
    throw_k(r, 1)
    r.app.shutdown("test")
    (exc,) = diag(r, event)
    assert "manejador roto" in exc["traceback"]
    assert len(throw_lines(r)) == 1


def test_failing_calibration_adjust_is_logged(prig, monkeypatch):
    r = prig

    def boom(dx, dy):
        raise RuntimeError("panel roto")

    r.display.nudge_panel = boom
    start(r)
    press(r, "c")
    assert press(r, "left") is True
    r.app.shutdown("test")
    (exc,) = diag(r, "calibration_exception")
    assert "panel roto" in exc["traceback"]


# --- run() -------------------------------------------------------------------------------------------


def test_run_passes_baselines_dir_and_loads_initial_player_base(tmp_path, monkeypatch):
    cfg_path = _copy_config(tmp_path)
    bdir = cfg_path.parent / "baselines"
    save_base(bdir, n=3)
    apps = _fake_components(monkeypatch, {})
    app_mod.run(cfg_path)
    (app,) = apps
    assert app._baselines_dir == bdir  # noqa: SLF001
    (session_dir,) = (cfg_path.parent / "logs").iterdir()
    diag_lines = read_lines(session_dir / "diagnostics.jsonl")
    (loaded,) = [e for e in diag_lines if e["event"] == "baseline_loaded"]
    assert loaded["path"] == str(bdir / "jugador_1.jsonl") and loaded["throws"] == 3
    assert math.isfinite(loaded["setup"]["upper_arm_px"])


# --- con el panel real (driver dummy) ------------------------------------------------------------------


def test_panel_keys_with_real_display(tmp_path, monkeypatch):
    """Las llamadas de la app encajan con `coach.display.Display`: calibración guardada en tmp_path y estados."""
    import pygame

    from coach.display import Display

    monkeypatch.setattr(pygame.display, "get_num_displays", lambda: 1)
    cfg = load_config(CONFIG_PATH)
    clock = FakeClock(0)
    session = Session(tmp_path / "logs", CONFIG_PATH, RULES_PATH)
    calibration = tmp_path / "calibration.local.toml"
    display = Display(cfg, calibration)
    keys: list[str] = []
    real_poll = display.poll_keys
    display.poll_keys = lambda: [keys.pop(0) for _ in range(len(keys))] + real_poll()
    capture = FakeCapture()
    pose = FakePose(clock)
    app = App(cfg, session=session, capture=capture, pose=pose, display=display, clock=clock, sleep=lambda s: None,
              dart_feed=FakeFeed(), rules=RULES, noise_floor=FLOOR, baselines_dir=tmp_path / "baselines")
    try:
        app.start()

        def step(*pressed, t=None):
            keys.extend(pressed)
            if t is not None:
                clock.t = t
                capture.frames.append((np.zeros((720, 1280, 3), dtype=np.uint8), t))
            else:
                clock.t += 10
            assert app.step() is True

        step(t=1)
        x0, y0, w0, _ = display.panel_rect
        step("c", "right", "down", "plus")
        assert display.panel_rect[:2] == (x0 + 10, y0 + 10) and display.panel_rect[2] > w0
        step("c")
        assert calibration.exists() and "x = " in calibration.read_text(encoding="utf-8")
        step("t", "2", "p", "p", "b")
        st = synthetic_throw(t0_ms=THROW_GAP_MS)
        for f in st.frames:
            pose.script[f.t_capture_ms] = f.landmarks
        for f in st.frames:
            step(t=f.t_capture_ms)
        step("b")  # 1 tiro: se cancela
    finally:
        app.shutdown("test")
        pygame.display.quit()
    lines = read_lines(session.dir / "diagnostics.jsonl")
    names = [e["event"] for e in lines]
    for name in ("calibration_started", "calibration_saved", "target_changed", "player_changed", "paused", "resumed",
                 "baseline_started", "baseline_cancelled"):
        assert name in names
    assert not [e for e in lines if e["event"].endswith("_exception")]
    (line,) = [e for e in read_lines(session.dir / "throws.jsonl") if e["event"] == "throw"]
    assert line["panel_state"] == "baseline" and line["player_id"] == "jugador_2" and line["target"] == "bull"


# --- ronda 1 de arreglos: estado de la base, retro del visor, mini-diana y fallos del panel ------------


def fail_show_state_once(r, when=lambda state, text: True):
    """El siguiente `show_state` que cumpla `when` lanza (una sola vez); el resto llega al doble del panel."""
    real = r.display.show_state
    failed = []

    def show_state(state, header, *, text=None):
        if not failed and when(state, text):
            failed.append((state, text))
            raise RuntimeError("panel roto")
        return real(state, header, text=text)

    r.display.show_state = show_state
    return failed


def test_panel_failure_on_baseline_state_does_not_count_or_duplicate_the_throw(prig):
    """I1 (a): si "Grabando base 3/20" no se puede dibujar, ese tiro no cuenta y la base no repite registros."""
    r = prig
    start(r)
    press(r, "b")
    failed = fail_show_state_once(r, lambda state, text: text == "Grabando base 3/20")
    for k in range(1, 17):  # el tiro 3 falla al dibujar: quedan 15 que cuentan
        throw_k(r, k)
    assert failed == [("baseline", "Grabando base 3/20")]
    assert len(diag(r, "frame_exception")) == 1
    assert last_state(r)[2] == "Grabando base 15/20"
    press(r, "b")
    r.app.shutdown("test")
    counted = [x["throw_id"] for x in throw_lines(r) if x["baseline"]]
    assert len(counted) == 15 and len(set(counted)) == 15
    path = r.bdir / "jugador_1.jsonl"
    head = strict_lines(path)[0]
    _, recs = read_baseline(path, "jugador_1")
    ids = [x.throw_id for x in recs]
    assert len(ids) == len(set(ids)) == head["throws"] == 15
    assert ids == counted
    (saved,) = diag(r, "baseline_saved")
    assert saved["throws"] == 15


@pytest.mark.parametrize("n, event", [(15, "baseline_saved"), (2, "baseline_cancelled")])
def test_panel_failure_after_b_still_saves_or_cancels(prig, n, event):
    """I1 (b): un fallo al redibujar tras `B` no impide guardar (≥ 15) ni cancelar (< 15)."""
    r = prig
    start(r)
    press(r, "b")
    for k in range(1, n + 1):
        throw_k(r, k)
    failed = fail_show_state_once(r, lambda state, text: state == "ready")
    assert press(r, "b") is True
    r.app.shutdown("test")
    assert failed == [("ready", None)]
    assert len(diag(r, event)) == 1
    (exc,) = diag(r, "baseline_exception")
    assert "panel roto" in exc["traceback"]
    assert r.app._baseline is None  # noqa: SLF001
    path = r.bdir / "jugador_1.jsonl"
    if n >= 15:
        _, recs = read_baseline(path, "jugador_1")
        assert len(recs) == n
    else:
        assert not path.exists()


def test_viewer_feedback_cleared_when_panel_shows_baseline_instead(prig):
    """I2: tras una retro, un tiro que cuenta para la base deja `_last_feedback = None` (el visor no la resalta)."""
    r = prig
    start(r)
    throw_k(r, 1)
    assert r.app._last_feedback is not None  # noqa: SLF001
    press(r, "b")
    assert r.app._last_feedback is not None  # noqa: SLF001  B solo redibuja el reposo
    throw_k(r, 2)
    r.app.shutdown("test")
    assert last_state(r)[2] == "Grabando base 1/20"
    assert r.app._last_feedback is None  # noqa: SLF001


def test_viewer_feedback_cleared_when_panel_shows_setup_mismatch_instead(tmp_path):
    """I2: tras la retro de un `no_eval` (base aún pendiente), el aviso de montaje deja `_last_feedback = None`."""
    viewer = FakeViewer()
    r = make_rig(tmp_path, viewer=viewer)
    save_base(r.bdir, n=3, upper_arm_px=230.0)
    start(r)
    no_eval_throw(r, THROW_GAP_MS)  # brazo sin medir: la base sigue pendiente y se ve la retro `no_eval`
    assert r.app._last_feedback is not None and r.app._last_feedback.kind == "no_eval"  # noqa: SLF001
    throw_k(r, 2, upper_arm_px=230.0 * 1.3)
    r.frame_step(r.clock.t + 10)
    r.app.shutdown("test")
    r.session._s.close()
    assert len(diag(r, "setup_mismatch")) == 1 and last_state(r)[0] == "setup_mismatch"
    assert r.app._last_feedback is None  # noqa: SLF001
    assert viewer.feedbacks[-1] is None


@pytest.mark.parametrize("base_arm_px", [230.0, 230.0 * 1.3])
def test_b_discards_the_pending_baseline(tmp_path, base_arm_px):
    """I3: con una base cargada y sin verificar, `B` la descarta: el primer tiro de la base nueva no la compara."""
    r = make_rig(tmp_path)
    save_base(r.bdir, n=3, upper_arm_px=base_arm_px)  # coincida o no con el montaje actual
    start(r)
    assert len(diag(r, "baseline_loaded")) == 1
    press(r, "b")
    throw_k(r, 1)
    throw_k(r, 2)
    r.app.shutdown("test")
    r.session._s.close()
    assert not diag(r, "baseline_verified") and not diag(r, "setup_mismatch")
    assert last_state(r)[2] == "Grabando base 2/20"
    lines = throw_lines(r)
    assert [x["panel_state"] for x in lines] == ["baseline", "baseline"]
    assert [x["reference"]["kind"] for x in lines] == ["none", "none"]
    assert [h.throw_id for h in r.app._history["jugador_1"]] == [x["throw_id"] for x in lines]  # noqa: SLF001


@pytest.mark.parametrize("key", ["t", "p", "r"])
def test_late_impact_not_drawn_after_idle_redraw(prig, key):
    """I4: retro con mini-diana → una tecla redibuja el reposo → el dardo tardío no se dibuja (`drawn: false`)."""
    r = prig
    start(r)
    throw_k(r, 1)
    assert r.display.feedback_calls[-1]["board"] is True
    press(r, key)
    r.feed.next = ([dart("sc-1", t=THROW_GAP_MS + PEAK_OFFSET_MS + 500)], [], [])
    for _ in range(12):  # más de un `poll_ms`, todavía dentro de la ventana de dibujo (2,5 s)
        press(r)
    r.app.shutdown("test")
    assert not [x for x in r.record if x[0] == "add_impact"]
    (imp,) = [e for e in strict_lines(r.dir / "throws.jsonl") if e["event"] == "throw_impact"]
    assert imp["scoring_throw_id"] == "sc-1" and imp["usable_for_reference"] is True and imp["drawn"] is False


def test_late_impact_still_drawn_when_feedback_stays(prig):
    """Control de I4: sin redibujar el reposo, el mismo dardo tardío sí se dibuja una vez."""
    r = prig
    start(r)
    throw_k(r, 1)
    r.feed.next = ([dart("sc-1", t=THROW_GAP_MS + PEAK_OFFSET_MS + 500)], [], [])
    for _ in range(12):
        press(r)
    r.app.shutdown("test")
    assert len([x for x in r.record if x[0] == "add_impact"]) == 1
    (imp,) = [e for e in strict_lines(r.dir / "throws.jsonl") if e["event"] == "throw_impact"]
    assert imp["drawn"] is True


@pytest.mark.parametrize(
    "key, event, exc_event",
    [
        ("p", "paused", "pause_exception"),
        ("2", "player_changed", "player_exception"),
        ("t", "target_changed", "target_exception"),
        ("b", "baseline_started", "baseline_exception"),
        ("c", "calibration_started", "calibration_exception"),
    ],
)
def test_state_change_keeps_its_event_when_redraw_fails(tmp_path, key, event, exc_event):
    """M1: si el redibujo falla, el cambio de estado deja igual su evento (y lo que viene después)."""
    r = make_rig(tmp_path)
    save_base(r.bdir, n=3, player="jugador_2")
    start(r)
    r.display.show_state = r.display.show_calibration = _raise_panel
    assert press(r, key) is True
    r.app.shutdown("test")
    r.session._s.close()
    assert len(diag(r, event)) == 1
    (exc,) = diag(r, exc_event)
    assert "panel roto" in exc["traceback"]
    if key == "2":
        (loaded,) = diag(r, "baseline_loaded")  # la carga de su base tampoco se pierde
        assert loaded["player_id"] == "jugador_2" and r.app._player_id == "jugador_2"  # noqa: SLF001
    if key == "b":
        assert r.app._baseline is not None  # noqa: SLF001


def _raise_panel(*a, **k):
    raise RuntimeError("panel roto")


def test_auto_save_write_failure_at_throw_20_is_baseline_exception(prig, monkeypatch, capsys):
    """M3: el `OSError` al guardarse sola en el tiro 20 queda como `baseline_exception` y la app sigue."""
    r = prig

    def boom(*a, **k):
        raise OSError("disco lleno")

    monkeypatch.setattr(app_mod, "write_baseline", boom)
    start(r)
    press(r, "b")
    for k in range(1, 21):
        throw_k(r, k)
    assert r.app._baseline is None  # noqa: SLF001  la base se cerró sola
    throw_k(r, 21)
    r.app.shutdown("test")
    (exc,) = diag(r, "baseline_exception")
    assert "disco lleno" in exc["traceback"]
    assert not diag(r, "frame_exception") and not diag(r, "baseline_saved")
    assert len(throw_lines(r)) == 21 and throw_lines(r)[-1]["panel_state"] == "feedback"
    assert "no se pudo guardar la base de JUGADOR 1" in capsys.readouterr().err


def test_window_setup_failure_is_logged_after_drawing(tmp_path, monkeypatch):
    """M4: el `baseline_exception` de medir el montaje se registra después de dibujar la retro."""
    r = make_rig(tmp_path)
    save_base(r.bdir, n=3)

    def boom(window, cfg):
        raise RuntimeError("medida rota")

    monkeypatch.setattr(app_mod, "window_setup", boom)
    start(r)
    throw_k(r, 1)
    r.app.shutdown("test")
    names = [x[:3] if x[0] == "emit" else x[:1] for x in r.record]
    i_draw = names.index(("show_feedback",))
    i_exc = names.index(("emit", "diagnostics", "baseline_exception"))
    assert i_draw < i_exc
    assert "medida rota" in diag(r, "baseline_exception")[0]["traceback"]
