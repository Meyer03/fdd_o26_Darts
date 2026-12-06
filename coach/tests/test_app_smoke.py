"""Bucle principal con captura, pose, panel y reloj falsos y una Session real en tmp_path."""

import json
from collections import deque
from pathlib import Path

import numpy as np
import pytest

from coach.app import App
from coach.config import config_hash, load_config
from coach.detector import Detector
from coach.feedback import NO_PHASES_REASON, STATE_TEXTS
from coach.kinematics import ARM_LANDMARKS, smooth_window, speeds
from coach.logs import Session
from synthetic import synthetic_throw

COACH_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = COACH_DIR / "config.toml"
RULES_PATH = COACH_DIR / "rules.toml"
COMMON = {"schema_version", "session_id", "ts", "t_mono_ms", "event"}
PERF_FIELDS = {"fps", "pose_latency_ms_p50", "pose_latency_ms_p95", "low_confidence_pct", "impacts_reader"}


def read_lines(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class FakeClock:
    def __init__(self, t: int = 0):
        self.t = t

    def __call__(self) -> int:
        return self.t


class FakeCapture:
    def __init__(self, alive: bool = True):
        self.is_alive = alive
        self.frames: deque = deque()
        self.started = False
        self.stopped = False

    def start(self):
        self.started = True

    def alive(self):
        return self.is_alive

    def latest(self):
        return self.frames.popleft() if self.frames else None

    def info(self):
        return {
            "index": 1,
            "requested_width": 1280,
            "requested_height": 720,
            "actual_width": 1280 if self.is_alive else None,
            "actual_height": 720 if self.is_alive else None,
            "reported_fps": 30.0,
            "failed_reads_total": 0 if self.is_alive else 30,
            "last_error": None if self.is_alive else "dispositivo no abierto",
        }

    def stop(self):
        self.stopped = True


class FakePose:
    """Devuelve una pose fija; puede fallar, no detectar o tardar (avanza el reloj)."""

    def __init__(self, clock: FakeClock, latency_ms: int = 0):
        self.clock = clock
        self.latency_ms = latency_ms
        self.raise_at: set[int] = set()
        self.none_at: set[int] = set()
        self.script: dict[int, np.ndarray] = {}  # landmarks guionizados por t_ms (secuencias sintéticas)
        self.closed = False

    def detect(self, frame, t_ms):
        self.clock.t += self.latency_ms
        if t_ms in self.raise_at:
            raise RuntimeError(f"pose falló en {t_ms}")
        if t_ms in self.none_at:
            return None
        if t_ms in self.script:
            return self.script[t_ms].copy()
        lm = np.full((33, 5), 0.5)
        lm[:, 3] = 0.9  # visibility
        lm[0, 0] = t_ms / 1000.0  # marca para reconocer el frame
        return lm

    def close(self):
        self.closed = True


class FakeDisplay:
    """Doble del panel con la API de `coach.display.Display` (Tarea 12b): anota cada llamada y no dibuja."""

    def __init__(self, record: list, clock: FakeClock, on_feedback=None):
        self.record = record
        self.clock = clock
        self.on_feedback = on_feedback
        self.keys: list[str] = []
        self.fallback = False
        self.fallback_reason = None
        self.closed = False
        self.poll_raises_after: int | None = None
        self._polls = 0
        self.panel_rect = (0, 0, 1280, 720)
        self.calibration_path = Path("calibration.local.toml")  # solo se devuelve: el doble nunca escribe
        self.states: list[tuple] = []  # (estado, cabecera, texto) de cada show_state
        self.feedback_calls: list[dict] = []  # argumentos de cada show_feedback

    def info(self):
        return {"fallback": self.fallback, "num_displays": 1, "display_index": 0, "fullscreen": False}

    def show_state(self, state, header, *, text=None):
        self.record.append(("show_state", state))
        self.states.append((state, header, text))

    def show_feedback(self, fb, current, ref, impact, *, board=False, header=None):
        self.record.append(("show_feedback", fb))
        self.feedback_calls.append(
            {"fb": fb, "current": current, "ref": ref, "impact": impact, "board": board, "header": header}
        )
        if self.on_feedback:
            self.on_feedback(fb)
        self.clock.t += 7  # el render tarda 7 ms

    def add_impact(self, impact):
        self.record.append(("add_impact", impact))

    def show_calibration(self, header):
        self.record.append(("show_calibration", header))

    def nudge_panel(self, dx, dy):
        self.record.append(("nudge_panel", dx, dy))
        x, y, w, h = self.panel_rect
        self.panel_rect = (x + dx, y + dy, w, h)

    def scale_panel(self, factor):
        self.record.append(("scale_panel", factor))

    def save_calibration(self):
        self.record.append(("save_calibration",))
        return self.calibration_path

    def poll_keys(self):
        self._polls += 1
        if self.poll_raises_after is not None and self._polls > self.poll_raises_after:
            raise RuntimeError("panel roto")
        keys, self.keys = self.keys, []
        return keys

    def close(self):
        self.closed = True


class SpySession:
    """Delega en una Session real y registra emit/close en la lista compartida."""

    def __init__(self, session: Session, record: list):
        self._s = session
        self.record = record
        self.closed = False
        self.health_override = None

    def emit(self, stream, event, /, **fields):
        self.record.append(("emit", stream, event))
        self._s.emit(stream, event, **fields)

    def health(self):
        return self.health_override() if self.health_override else self._s.health()

    def close(self):
        self.closed = True
        self._s.close()

    def __getattr__(self, name):
        return getattr(self._s, name)


@pytest.fixture
def rig(tmp_path):
    cfg = load_config(CONFIG_PATH)
    record: list = []
    clock = FakeClock(0)
    session = SpySession(Session(tmp_path / "logs", CONFIG_PATH, RULES_PATH), record)
    capture = FakeCapture()
    pose = FakePose(clock)
    display = FakeDisplay(record, clock)
    sleeps: list[float] = []
    app = App(
        cfg,
        session=session,
        capture=capture,
        pose=pose,
        display=display,
        clock=clock,
        sleep=sleeps.append,
    )

    class Rig:
        pass

    r = Rig()
    r.cfg, r.record, r.clock, r.session, r.capture = cfg, record, clock, session, capture
    r.pose, r.display, r.app, r.sleeps = pose, display, app, sleeps
    r.dir = session.dir

    def frame_step(t: int):
        """Avanza el reloj a t, deja un frame capturado en t y ejecuta una iteración."""
        clock.t = t
        capture.frames.append((np.zeros((720, 1280, 3), dtype=np.uint8), t))
        return app.step()

    r.frame_step = frame_step
    yield r
    session._s.close()


def events(rig, stream="diagnostics"):
    return read_lines(rig.dir / f"{stream}.jsonl")


def test_app_smoke(rig):
    seen_during_render = []

    def check_not_logged_yet(fb):
        rig.session.drain()
        seen_during_render.append([r for r in events(rig, "throws") if r["event"] == "throw"])

    rig.display.on_feedback = check_not_logged_yet
    rig.app.start()
    assert rig.capture.started
    for i in range(1, 11):
        rig.frame_step(i * 33)
    rig.display.keys.append("space")
    rig.frame_step(11 * 33)
    rig.app.shutdown("test")

    throws = [r for r in events(rig, "throws") if r["event"] == "throw"]
    assert len(throws) == 1
    rec = throws[0]
    assert COMMON <= set(rec)
    assert rec["session_id"] == rig.session.session_id
    assert rec["throw_id"] == f"{rig.session.session_id}-0001"
    assert rec["throw_number"] == 1
    assert rec["player_id"] == "jugador_1"
    assert rec["target"] == rig.cfg["session"]["target"]
    assert rec["trigger"] == "manual"
    assert rec["config_hash"] == config_hash(rig.cfg)
    assert rec["width"] == 1280 and rec["height"] == 720
    frames = rec["frames"]
    assert [f["t_capture_ms"] for f in frames] == [i * 33 for i in range(1, 12)]
    assert all(np.array(f["landmarks"]).shape == (33, 5) for f in frames)
    assert frames[3]["landmarks"][0][0] == pytest.approx(4 * 33 / 1000.0)  # crudos, sin tocar
    assert rec["peak_index"] == len(frames) - 1
    assert rec["t_release_ms"] == frames[-1]["t_capture_ms"]
    assert rec["release_to_display_ms"] == 7  # medido después del render
    # La pose fija de FakePose no tiene fases: el pipeline real da `no_eval` con ese motivo.
    no_phases = STATE_TEXTS["no_eval"].format(motivo=NO_PHASES_REASON)
    assert rec["kind"] == "no_eval"
    assert rec["observation"] == no_phases
    assert rec["suggestion"] == "" and rec["label"] == ""

    # Render antes del log.
    names = [r[:3] if r[0] == "emit" else r[:1] for r in rig.record]
    i_render = names.index(("show_feedback",))
    i_log = names.index(("emit", "throws", "throw"))
    assert i_render < i_log
    assert seen_during_render == [[]]
    fb = rig.record[i_render][1]
    assert fb.kind == "no_eval" and fb.observation == no_phases

    diag = [r["event"] for r in events(rig)]
    assert diag[0] == "session_start"
    assert "camera_info" in diag
    assert diag[-1] == "app_stop"
    assert rig.session.closed


def test_second_throw_numbering(rig):
    rig.app.start()
    for i in range(1, 6):
        rig.frame_step(i * 33)
    rig.display.keys.append("space")
    rig.frame_step(6 * 33)
    # El refractario (refractory_s) aplica también a Espacio: la segunda pulsación llega después.
    for i in range(7, 45):
        rig.frame_step(i * 33)
    rig.display.keys.append("space")
    rig.frame_step(45 * 33)
    rig.app.shutdown("test")
    throws = [r for r in events(rig, "throws") if r["event"] == "throw"]
    assert [t["throw_number"] for t in throws] == [1, 2]
    assert throws[1]["observation"] == STATE_TEXTS["no_eval"].format(motivo=NO_PHASES_REASON)  # pose fija: sin fases
    assert throws[1]["throw_id"].endswith("-0002")


def test_second_space_within_refractory_is_ignored(rig):
    rig.app.start()
    for i in range(1, 6):
        rig.frame_step(i * 33)
    rig.display.keys.append("space")
    rig.frame_step(6 * 33)
    n_drawn = len([r for r in rig.record if r[0] in ("show_feedback", "show_state")])
    rig.display.keys.append("space")
    rig.frame_step(7 * 33)
    rig.app.shutdown("test")
    assert len([r for r in events(rig, "throws") if r["event"] == "throw"]) == 1
    ignored = [r for r in events(rig) if r["event"] == "manual_trigger_ignored"]
    assert len(ignored) == 1 and ignored[0]["reason"] == "refractory"
    # El panel no cambia: la retro del primer lanzamiento sigue a la vista (C4).
    assert len([r for r in rig.record if r[0] in ("show_feedback", "show_state")]) == n_drawn


def test_manual_window_is_last_1_5_s(rig):
    rig.app.start()
    for t in range(100, 3001, 100):
        rig.frame_step(t)
    rig.display.keys.append("space")
    rig.frame_step(3100)
    rig.app.shutdown("test")
    rec = [r for r in events(rig, "throws") if r["event"] == "throw"][0]
    assert [f["t_capture_ms"] for f in rec["frames"]] == list(range(1600, 3101, 100))


def test_perf_summary_emitted(rig):
    rig.pose.latency_ms = 20
    rig.pose.none_at = {i * 100 for i in range(5, 61, 5)}  # 1 de cada 5 sin pose
    rig.clock.t = 20  # cada iteración termina 20 ms (latencia de pose) después de su frame
    rig.app.start()
    for i in range(1, 61):
        rig.frame_step(i * 100)  # 6 s en total; el primer resumen vence a los 5 s
    rig.app.shutdown("test")
    summaries = [r for r in events(rig) if r["event"] == "perf_summary"]
    assert len(summaries) == 1
    s = summaries[0]
    assert set(s) - COMMON == PERF_FIELDS
    assert s["fps"] == pytest.approx(10.0)
    assert s["pose_latency_ms_p50"] == pytest.approx(20.0)
    assert s["pose_latency_ms_p95"] == pytest.approx(20.0)
    assert s["low_confidence_pct"] == pytest.approx(20.0)
    assert s["impacts_reader"] == "off"


def test_low_visibility_counts_as_low_confidence(rig):
    side = rig.cfg["arm"]["side"]
    wrist = 16 if side == "right" else 15
    other_wrist = 15 if side == "right" else 16
    orig = rig.pose.detect

    def detect(frame, t_ms):
        lm = orig(frame, t_ms)
        if t_ms <= 2500:
            lm[wrist, 3] = 0.1  # muñeca del brazo de tiro poco visible
        else:
            lm[other_wrist, 3] = 0.1  # el otro brazo no cuenta
        return lm

    rig.pose.detect = detect
    rig.app.start()
    for i in range(1, 51):
        rig.frame_step(i * 100)
    rig.app.shutdown("test")
    s = [r for r in events(rig) if r["event"] == "perf_summary"][0]
    assert s["low_confidence_pct"] == pytest.approx(50.0)


def test_camera_lost_event_emitted(rig):
    rig.capture.is_alive = False
    rig.app.start()
    assert [r for r in rig.record if r[0] == "show_state"] == [("show_state", "camera_lost")]  # esperando cámara
    for t in (10, 20, 30):
        rig.clock.t = t
        rig.app.step()
    rig.session.drain()
    assert not [r for r in events(rig) if r["event"] == "camera_lost"]

    rig.capture.is_alive = True
    rig.frame_step(40)
    rig.capture.is_alive = False
    rig.clock.t = 50
    rig.app.step()
    rig.clock.t = 60
    rig.app.step()  # sigue perdida: un solo evento
    rig.capture.is_alive = True
    rig.frame_step(70)
    rig.app.shutdown("test")

    diag = [r for r in events(rig) if r["event"] in ("camera_info", "camera_lost", "camera_recovered")]
    assert [r["event"] for r in diag] == ["camera_info", "camera_lost", "camera_recovered"]
    assert diag[0]["actual_width"] == 1280
    lost = diag[1]
    assert lost["last_error"] == "dispositivo no abierto"
    assert lost["failed_reads_total"] == 30
    states = [r[1] for r in rig.record if r[0] == "show_state"]
    assert states == ["camera_lost", "ready", "camera_lost", "ready"]


def test_frame_exception_logged_and_loop_continues(rig):
    rig.pose.raise_at = {100}
    rig.app.start()
    for t in (100, 200, 300):
        assert rig.frame_step(t) is True
    rig.display.keys.append("space")
    rig.frame_step(400)
    rig.app.shutdown("test")
    exc = [r for r in events(rig) if r["event"] == "frame_exception"]
    assert len(exc) == 1
    assert "RuntimeError" in exc[0]["traceback"] and "pose falló en 100" in exc[0]["traceback"]
    assert exc[0]["t_capture_ms"] == 100
    rec = [r for r in events(rig, "throws") if r["event"] == "throw"][0]
    assert [f["t_capture_ms"] for f in rec["frames"]] == [200, 300, 400]


def test_missing_pose_is_pushed_as_nan(rig):
    rig.pose.none_at = {200}
    rig.app.start()
    for t in (100, 200, 300):
        rig.frame_step(t)
    rig.display.keys.append("space")
    rig.frame_step(400)
    rig.app.shutdown("test")
    rec = [r for r in events(rig, "throws") if r["event"] == "throw"][0]
    assert [f["t_capture_ms"] for f in rec["frames"]] == [100, 200, 300, 400]
    missing = rec["frames"][1]["landmarks"]
    assert len(missing) == 33 and all(v is None for row in missing for v in row)


def test_space_with_empty_buffer_is_ignored(rig):
    rig.capture.is_alive = False
    rig.app.start()
    rig.display.keys.append("space")
    rig.clock.t = 10
    rig.app.step()
    rig.app.shutdown("test")
    assert not [r for r in events(rig, "throws") if r["event"] == "throw"]
    ignored = [r for r in events(rig) if r["event"] == "manual_trigger_ignored"]
    assert len(ignored) == 1
    assert ignored[0]["reason"] == "camera_not_alive"
    assert not [r for r in rig.record if r[0] == "show_feedback"]
    assert [r[1] for r in rig.record if r[0] == "show_state"][-1] == "camera_lost"


def test_q_quits_and_idle_loop_sleeps(rig):
    rig.capture.is_alive = False

    calls = {"n": 0}
    orig_poll = rig.display.poll_keys

    def poll():
        calls["n"] += 1
        if calls["n"] == 3:
            rig.display.keys.append("q")
        return orig_poll()

    rig.display.poll_keys = poll
    rig.app.run(max_iterations=1000)
    assert calls["n"] == 3
    assert rig.sleeps and all(0 < s <= 0.002 for s in rig.sleeps)
    stop = [r for r in events(rig) if r["event"] == "app_stop"]
    assert len(stop) == 1 and stop[0]["reason"] == "quit_key"
    assert rig.session.closed and rig.capture.stopped and rig.pose.closed and rig.display.closed


def test_session_closed_even_when_loop_raises(rig):
    rig.display.poll_raises_after = 2
    with pytest.raises(RuntimeError, match="panel roto"):
        rig.app.run(max_iterations=100)
    assert rig.session.closed and rig.capture.stopped and rig.pose.closed and rig.display.closed
    diag = events(rig)
    exc = [r for r in diag if r["event"] == "app_exception"]
    assert len(exc) == 1 and "panel roto" in exc[0]["traceback"]
    assert diag[-1]["event"] == "app_stop" and diag[-1]["reason"] == "exception"


def test_display_fallback_emitted(rig):
    rig.display.fallback = True
    rig.display.fallback_reason = "solo hay 1 pantalla"
    rig.app.start()
    rig.app.shutdown("test")
    fb = [r for r in events(rig) if r["event"] == "display_fallback"]
    assert len(fb) == 1 and fb[0]["reason"] == "solo hay 1 pantalla"


def test_log_writer_health_reported_on_terminal(rig, capsys):
    state = {"errors": 0}
    rig.session.health_override = lambda: {
        "ok": state["errors"] == 0,
        "errors": state["errors"],
        "last_error": "OSError: disco lleno" if state["errors"] else None,
        "queued": 0,
    }
    rig.app.start()
    rig.clock.t = 500
    rig.app.step()
    state["errors"] = 2
    rig.clock.t = 900
    rig.app.step()  # aún no pasa 1 s desde la última comprobación
    assert "disco lleno" not in capsys.readouterr().err
    rig.clock.t = 1000
    rig.app.step()
    rig.clock.t = 2000
    rig.app.step()  # sin errores nuevos: nada más
    rig.app.shutdown("test")
    err = capsys.readouterr().err
    assert err.count("disco lleno") == 1
    health = [r for r in events(rig) if r["event"] == "log_writer_health"]
    assert len(health) == 1 and health[0]["errors"] == 2


def _copy_config(tmp_path: Path) -> Path:
    cfg_dir = tmp_path / "coachdir"
    cfg_dir.mkdir()
    (cfg_dir / "config.toml").write_bytes(CONFIG_PATH.read_bytes())
    (cfg_dir / "rules.toml").write_bytes(RULES_PATH.read_bytes())
    return cfg_dir / "config.toml"


def test_run_wires_paths_and_quits(tmp_path, monkeypatch):
    from coach import app as app_mod

    cfg_path = _copy_config(tmp_path)
    built = {}

    class Cap(FakeCapture):
        def __init__(self, index, width, height, **kw):
            super().__init__(alive=False)
            built["capture"] = (index, width, height, kw, self)

    class Pose(FakePose):
        def __init__(self, model_path):
            super().__init__(FakeClock())
            built["model"] = model_path
            built["pose"] = self

    class Disp(FakeDisplay):
        def __init__(self, cfg, calibration_path):
            super().__init__([], FakeClock())
            built["calibration"] = calibration_path
            built["display"] = self

        def poll_keys(self):
            return ["q"]

    monkeypatch.setattr(app_mod, "Capture", Cap)
    monkeypatch.setattr(app_mod, "PoseEstimator", Pose)
    monkeypatch.setattr(app_mod, "Display", Disp)
    apps = []

    class SpyApp(app_mod.App):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            apps.append(self)

    monkeypatch.setattr(app_mod, "App", SpyApp)
    app_mod.run(cfg_path)
    # `run()` construye el visor y lo pasa a la app, pero no lo abre al arrancar.
    from coach.viewer import Viewer

    assert isinstance(apps[0]._viewer, Viewer) and not apps[0]._viewer.is_open  # noqa: SLF001

    cfg = load_config(cfg_path)
    index, width, height, kw, cap = built["capture"]
    assert (index, width, height) == (cfg["camera"]["index"], cfg["camera"]["width"], cfg["camera"]["height"])
    assert kw == {
        "lost_after_failed_reads": cfg["camera"]["lost_after_failed_reads"],
        "reopen_interval_s": cfg["camera"]["reopen_interval_s"],
    }
    assert built["model"] == (cfg_path.parent / cfg["pose"]["model"]).resolve()
    assert built["calibration"] == cfg_path.parent / "calibration.local.toml"
    assert cap.started and cap.stopped and built["pose"].closed and built["display"].closed
    (session_dir,) = (cfg_path.parent / "logs").iterdir()
    diag = read_lines(session_dir / "diagnostics.jsonl")
    assert diag[0]["event"] == "session_start"
    assert diag[-1]["event"] == "app_stop" and diag[-1]["reason"] == "quit_key"


def test_run_startup_failure_closes_session(tmp_path, monkeypatch):
    from coach import app as app_mod

    cfg_path = _copy_config(tmp_path)
    caps = []

    class Cap(FakeCapture):
        def __init__(self, *a, **kw):
            super().__init__()
            caps.append(self)

    def no_model(model_path):
        raise FileNotFoundError(f"No existe el modelo de pose: {model_path}")

    monkeypatch.setattr(app_mod, "Capture", Cap)
    monkeypatch.setattr(app_mod, "PoseEstimator", no_model)
    with pytest.raises(FileNotFoundError):
        app_mod.run(cfg_path)
    assert caps[0].stopped
    (session_dir,) = (cfg_path.parent / "logs").iterdir()
    diag = read_lines(session_dir / "diagnostics.jsonl")
    assert diag[-1]["event"] == "startup_exception"
    assert "No existe el modelo de pose" in diag[-1]["traceback"]


def test_run_bad_config_after_build_cleans_up(tmp_path, monkeypatch):
    from coach import app as app_mod

    cfg_path = _copy_config(tmp_path)
    text = cfg_path.read_text(encoding="utf-8")
    assert 'side = "right"' in text
    cfg_path.write_text(text.replace('side = "right"', 'side = "Right"'), encoding="utf-8")
    built = {}
    closed = []

    class Sess(Session):
        def close(self):
            closed.append(True)
            super().close()

    class Cap(FakeCapture):
        def __init__(self, *a, **kw):
            super().__init__()
            built["capture"] = self

    class Pose(FakePose):
        def __init__(self, model_path):
            super().__init__(FakeClock())
            built["pose"] = self

    class Disp(FakeDisplay):
        def __init__(self, cfg, calibration_path):
            super().__init__([], FakeClock())
            built["display"] = self

    monkeypatch.setattr(app_mod, "Session", Sess)
    monkeypatch.setattr(app_mod, "Capture", Cap)
    monkeypatch.setattr(app_mod, "PoseEstimator", Pose)
    monkeypatch.setattr(app_mod, "Display", Disp)
    with pytest.raises(KeyError):
        app_mod.run(cfg_path)
    assert closed == [True]
    assert built["capture"].stopped and built["pose"].closed and built["display"].closed
    (session_dir,) = (cfg_path.parent / "logs").iterdir()
    diag = read_lines(session_dir / "diagnostics.jsonl")
    assert diag[0]["event"] == "session_start"
    assert diag[-1]["event"] == "startup_exception"
    assert "Right" in diag[-1]["traceback"]


def test_frame_exception_rate_limited(rig):
    rig.pose.raise_at = {100, 500, 1200, 1300}
    rig.app.start()
    for t in (100, 500, 1200, 1300, 1400):
        assert rig.frame_step(t) is True
    rig.app.shutdown("test")
    diag = events(rig)
    exc = [r for r in diag if r["event"] == "frame_exception"]
    assert [(r["t_capture_ms"], r["suppressed_count"]) for r in exc] == [(100, 0), (1200, 1)]
    stop = diag[-1]
    assert stop["event"] == "app_stop"
    assert stop["frame_exceptions_total"] == 4
    assert stop["frame_exceptions_suppressed"] == 1  # el de 1300, aún sin línea propia


def test_camera_transition_failure_does_not_end_app(rig):
    def broken_info():
        raise OSError("info roto")

    rig.capture.info = broken_info
    rig.app.start()
    for t in (100, 200, 300):
        assert rig.frame_step(t) is True
    rig.display.keys.append("space")
    assert rig.frame_step(400) is True
    rig.app.shutdown("test")
    diag = events(rig)
    exc = [r for r in diag if r["event"] == "camera_exception"]
    assert len(exc) == 1 and "info roto" in exc[0]["traceback"]
    assert len([r for r in events(rig, "throws") if r["event"] == "throw"]) == 1


def test_capture_latest_failure_does_not_end_app(rig):
    calls = {"n": 0}
    orig = rig.capture.latest

    def flaky():
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("buzón roto")
        return orig()

    rig.capture.latest = flaky
    rig.app.start()
    for t in (100, 200, 300):
        assert rig.frame_step(t) is True
    rig.app.shutdown("test")
    exc = [r for r in events(rig) if r["event"] == "camera_exception"]
    assert len(exc) == 1 and "buzón roto" in exc[0]["traceback"]


def test_perf_stats_summary_and_reset():
    from coach.app import PerfStats

    stats = PerfStats()
    assert stats.summary(5000) == {
        "fps": 0.0,
        "pose_latency_ms_p50": None,
        "pose_latency_ms_p95": None,
        "low_confidence_pct": None,
        "impacts_reader": "off",
    }
    for i in range(10):
        stats.add_frame(latency_ms=10 if i < 5 else 30, low_confidence=i < 2)
    s = stats.summary(2000)
    assert set(s) == PERF_FIELDS
    assert s["fps"] == pytest.approx(5.0)
    assert s["pose_latency_ms_p50"] == pytest.approx(20.0)
    assert s["pose_latency_ms_p95"] == pytest.approx(30.0)
    assert s["low_confidence_pct"] == pytest.approx(20.0)
    stats.reset()
    assert stats.summary(1000)["pose_latency_ms_p50"] is None


def test_camera_monitor_edges():
    from coach.app import CameraMonitor

    mon = CameraMonitor()
    assert mon.alive is False
    assert [mon.update(a) for a in (False, False, True, True, False, False, True, False)] == [
        None,
        None,
        "camera_info",
        None,
        "camera_lost",
        None,
        "camera_recovered",
        "camera_lost",
    ]
    assert mon.alive is False


# --- modo grabación (R / L) y cámara ---


def recording_lines(rig) -> list[dict]:
    rig.session.drain()
    return read_lines(rig.dir / "recording.jsonl")


def test_r_records_frames_and_l_marks_last_frame(rig, capsys):
    rig.app.start()
    rig.frame_step(100)  # antes de grabar: no se escribe
    rig.display.keys.append("r")
    rig.frame_step(200)  # las teclas se leen tras procesar el frame: este tampoco entra
    for t in (300, 400):
        rig.frame_step(t)
    rig.display.keys.append("l")
    rig.frame_step(500)
    rig.display.keys.append("r")
    rig.frame_step(600)  # el frame se procesa antes de leer R: entra el último
    rig.app.shutdown("test")

    rec = read_lines(rig.dir / "recording.jsonl")
    assert rec[0]["event"] == "recording_start" and rec[0]["player_id"] == "jugador_1"
    frames = [f for r in rec if r["event"] == "frames" for f in r["frames"]]
    assert [f["t_capture_ms"] for f in frames] == [300, 400, 500, 600]
    marks = [r["t_capture_ms"] for r in rec if r["event"] == "throw_mark"]
    assert marks == [500]
    assert rec[-1]["event"] == "recording_stop" and rec[-1]["frames"] == 4 and rec[-1]["marks"] == 1
    diag = {r["event"]: r for r in events(rig)}
    assert diag["recording_started"]["player_id"] == "jugador_1"
    assert diag["recording_stopped"]["frames"] == 4 and diag["recording_stopped"]["marks"] == 1
    out = capsys.readouterr().out
    assert out.count("[coach]") >= 2


def test_l_confirms_each_mark_on_terminal(rig, capsys):
    """Quien lanza no ve el panel cambiar con L: la terminal confirma cada marca (texto y timbre)."""
    rig.app.start()
    rig.display.keys.append("r")
    rig.frame_step(100)
    capsys.readouterr()
    for t in (200, 300):
        rig.display.keys.append("l")
        rig.frame_step(t)
    out = capsys.readouterr().out
    rig.app.shutdown("test")
    assert "[coach] marca 1 registrada" in out and "[coach] marca 2 registrada" in out
    assert out.count("\a") == 2


def test_recording_header_and_frames_without_pose(rig):
    headers = []
    rig.display.show_state = lambda state, header: headers.append((state, header))
    rig.pose.none_at = {300}
    rig.app.start()
    rig.frame_step(100)
    rig.display.keys.append("r")
    rig.frame_step(200)
    rig.frame_step(300)  # sin pose: se graba igual, como NaN
    rig.display.keys.append("r")
    rig.frame_step(400)
    rig.app.shutdown("test")
    assert headers[-2][1].endswith(" · GRABANDO") and not headers[-1][1].endswith("GRABANDO")
    frames = [f for r in read_lines(rig.dir / "recording.jsonl") if r["event"] == "frames" for f in r["frames"]]
    assert [f["t_capture_ms"] for f in frames] == [300, 400]
    assert all(v is None for row in frames[0]["landmarks"] for v in row)


def test_space_still_works_while_recording(rig):
    rig.app.start()
    rig.frame_step(100)
    rig.display.keys.append("r")
    rig.frame_step(200)
    rig.display.keys.append("space")
    rig.frame_step(300)
    rig.app.shutdown("test")
    assert len([r for r in events(rig, "throws") if r["event"] == "throw"]) == 1


def test_shutdown_while_recording_flushes_pending_block(rig):
    rig.app.start()
    rig.display.keys.append("r")
    for t in (100, 200, 300):
        rig.frame_step(t)
    rig.app.shutdown("test")
    rec = read_lines(rig.dir / "recording.jsonl")
    assert [r["event"] for r in rec] == ["recording_start", "frames", "recording_stop"]
    assert len(rec[1]["frames"]) == 2 and rec[2]["frames"] == 2  # 200 y 300 (el 100 se procesó antes de R)
    diag = [r["event"] for r in events(rig)]
    assert diag.index("recording_stopped") < diag.index("app_stop")


def test_loop_exception_while_recording_still_flushes(rig):
    rig.display.keys.append("r")
    for t in (100, 200):  # el 100 se procesa antes de R; el 200 queda en el bloque pendiente
        rig.capture.frames.append((np.zeros((720, 1280, 3), dtype=np.uint8), t))
    rig.display.poll_raises_after = 1
    with pytest.raises(RuntimeError, match="panel roto"):
        rig.app.run(max_iterations=10)
    rec = read_lines(rig.dir / "recording.jsonl")
    kinds = [r["event"] for r in rec]
    assert kinds[0] == "recording_start" and kinds[-1] == "recording_stop"
    block = [r for r in rec if r["event"] == "frames"]
    assert len(block) == 1 and [f["t_capture_ms"] for f in block[0]["frames"]] == [200]
    assert kinds.index("frames") < kinds.index("recording_stop")


def test_l_when_not_recording_writes_nothing(rig, capsys):
    rig.app.start()
    rig.display.keys.append("l")  # sin ningún frame
    rig.clock.t = 10
    rig.app.step()
    rig.frame_step(100)
    rig.display.keys.append("l")  # hay frame, pero no se graba
    rig.frame_step(200)
    rig.app.shutdown("test")
    assert not (rig.dir / "recording.jsonl").exists()
    assert capsys.readouterr().out.count("[coach]") >= 2  # una nota por cada L ignorada


def test_l_before_any_frame_while_recording_is_ignored(rig):
    rig.app.start()
    rig.display.keys.append("r")
    rig.clock.t = 10
    rig.app.step()
    rig.display.keys.append("l")
    rig.clock.t = 20
    rig.app.step()
    rig.app.shutdown("test")
    assert not [r for r in read_lines(rig.dir / "recording.jsonl") if r["event"] == "throw_mark"]


def test_camera_info_failure_still_draws_and_emits_lost(rig):
    rig.app.start()
    rig.frame_step(100)  # cámara viva: ready
    rig.capture.is_alive = False

    def broken_info():
        raise OSError("info roto")

    rig.capture.info = broken_info
    rig.clock.t = 200
    rig.app.step()
    rig.app.shutdown("test")
    states = [r[1] for r in rig.record if r[0] == "show_state"]
    assert states[-1] == "camera_lost"
    i_draw = max(i for i, r in enumerate(rig.record) if r == ("show_state", "camera_lost"))
    i_emit = rig.record.index(("emit", "diagnostics", "camera_lost"))
    assert i_draw < i_emit  # primero se dibuja, después se registra
    diag = events(rig)
    assert [r["event"] for r in diag if r["event"] == "camera_lost"] == ["camera_lost"]
    lost = [r for r in diag if r["event"] == "camera_lost"][0]
    assert "actual_width" not in lost
    assert any(r["event"] == "camera_exception" and "info roto" in r["traceback"] for r in diag)


def test_alive_raising_counts_as_lost(rig):
    rig.app.start()
    rig.frame_step(100)  # ready
    calls = {"n": 0}

    def broken_alive():
        calls["n"] += 1
        raise OSError("alive roto")

    rig.capture.alive = broken_alive
    for t in (200, 300):
        rig.clock.t = t
        assert rig.app.step() is True
    rig.app.shutdown("test")
    states = [r[1] for r in rig.record if r[0] == "show_state"]
    assert states[-1] == "camera_lost"
    diag = events(rig)
    assert len([r for r in diag if r["event"] == "camera_lost"]) == 1
    assert any(r["event"] == "camera_exception" and "alive roto" in r["traceback"] for r in diag)


def test_l_ignored_when_camera_not_alive(rig, capsys):
    rig.app.start()
    rig.frame_step(100)  # cámara viva
    rig.display.keys.append("r")
    rig.frame_step(200)
    rig.capture.is_alive = False
    rig.display.keys.append("l")
    rig.clock.t = 3200
    rig.app.step()  # cámara perdida: la marca caería sobre el último frame, segundos antes
    rig.app.shutdown("test")
    assert not [r for r in read_lines(rig.dir / "recording.jsonl") if r["event"] == "throw_mark"]
    assert "L ignorada" in capsys.readouterr().out


def test_recorder_add_exception_logged_and_loop_continues(rig):
    def broken_add(sample):
        raise RuntimeError("add roto")

    rig.app._recorder.add = broken_add
    rig.app.start()
    for t in (100, 200, 300):
        assert rig.frame_step(t) is True
    rig.display.keys.append("space")
    assert rig.frame_step(400) is True
    rig.app.shutdown("test")
    exc = [r for r in events(rig) if r["event"] == "frame_exception"]
    assert len(exc) == 1 and "add roto" in exc[0]["traceback"]
    assert len([r for r in events(rig, "throws") if r["event"] == "throw"]) == 1


@pytest.mark.parametrize("key, method", [("r", "toggle"), ("l", "mark")])
def test_failing_recording_key_emits_recording_exception(rig, key, method):
    rig.app.start()
    rig.display.keys.append("r")
    rig.frame_step(100)
    if key == "r":
        rig.app._recorder.toggle = lambda **kw: (_ for _ in ()).throw(RuntimeError("toggle roto"))
    else:
        rig.app._recorder.mark = lambda t: (_ for _ in ()).throw(RuntimeError("mark roto"))
    rig.display.keys.append(key)
    assert rig.frame_step(200) is True
    assert rig.frame_step(300) is True  # el bucle sigue
    rig.display.keys.append("space")
    assert rig.frame_step(400) is True
    rig.session.drain()
    exc = [r for r in events(rig) if r["event"] == "recording_exception"]
    assert len(exc) == 1 and "roto" in exc[0]["traceback"]
    assert len([r for r in events(rig, "throws") if r["event"] == "throw"]) == 1
    if key == "r":
        del rig.app._recorder.toggle  # permite el cierre normal
    rig.app.shutdown("test")


# --- detector automático (Tarea 7) ---


def feed(rig, frames, until_t=None):
    """Guioniza la pose con `frames` y procesa cada uno (reloj = su t_capture_ms)."""
    for f in frames:
        rig.pose.script[f.t_capture_ms] = f.landmarks
    for f in frames:
        if until_t is not None and f.t_capture_ms > until_t:
            break
        rig.frame_step(f.t_capture_ms)


def reference_run(rig, frames):
    """Lo que el detector puro da sobre los mismos frames: (picos con su t de entrega, cambios)."""
    det = Detector(rig.cfg, rig.cfg["arm"]["side"])
    peaks, changes = [], []
    for f in frames:
        p = det.update(f)
        if p is not None:
            peaks.append((p, f.t_capture_ms))
        changes.extend(det.changes)
    return peaks, changes


def test_auto_throw_logged_once_with_auto_window(rig):
    st = synthetic_throw(jitter_px=1.0, seed=2)
    (expected_peak, t_detect), = reference_run(rig, st.frames)[0]
    seen_during_render = []

    def check_not_logged_yet(fb):
        rig.session.drain()
        seen_during_render.append([r for r in events(rig, "throws") if r["event"] == "throw"])

    rig.display.on_feedback = check_not_logged_yet
    rig.app.start()
    feed(rig, st.frames)
    rig.app.shutdown("test")

    throws = [r for r in events(rig, "throws") if r["event"] == "throw"]
    assert len(throws) == 1
    rec = throws[0]
    assert rec["trigger"] == "auto"
    assert rec["t_press_ms"] is None
    assert rec["t_release_ms"] == expected_peak
    assert abs(expected_peak - st.peak_t_ms) <= 34
    before = rig.cfg["detector"]["window_before_s"] * 1000
    after = rig.cfg["detector"]["window_after_s"] * 1000
    times = [f["t_capture_ms"] for f in rec["frames"]]
    lo, hi = expected_peak - before, expected_peak + after
    assert times == [f.t_capture_ms for f in st.frames if lo <= f.t_capture_ms <= hi]
    assert times[rec["peak_index"]] == expected_peak
    # Landmarks crudos, sin tocar.
    src = {f.t_capture_ms: f.landmarks for f in st.frames}
    assert np.allclose(np.array(rec["frames"][0]["landmarks"]), src[times[0]])
    # La retro se dibuja al detectar (post_peak_s después del pico) y se mide tras el render.
    assert rec["release_to_display_ms"] == t_detect + 7 - expected_peak
    assert rec["kind"] == "collecting"  # lanzamiento válido, todavía sin historial
    assert rec["observation"] == STATE_TEXTS["collecting"].format(n=1)
    assert seen_during_render == [[]]  # primero se dibuja, después se escribe
    assert len([r for r in rig.record if r[0] == "show_feedback"]) == 1


def test_state_changes_reported(rig):
    st = synthetic_throw()
    _, expected = reference_run(rig, st.frames)
    rig.app.start()
    feed(rig, st.frames)
    rig.app.shutdown("test")
    got = [r for r in events(rig) if r["event"] == "detector_state"]
    assert [(r["from"], r["to"], r["t_capture_ms"]) for r in got] == [
        (c.from_state, c.to_state, c.t_capture_ms) for c in expected
    ]
    assert [(r["from"], r["to"]) for r in got][:4] == [
        ("rest", "aiming"),
        ("aiming", "throwing"),
        ("throwing", "cooldown"),
        ("cooldown", "rest"),
    ]
    assert all(set(r) - COMMON == {"from", "to", "t_capture_ms"} for r in got)


def test_space_within_refractory_after_auto_is_ignored(rig):
    st = synthetic_throw()
    (_, t_detect), = reference_run(rig, st.frames)[0]
    rig.app.start()
    feed(rig, st.frames, until_t=t_detect)
    drawn = len([r for r in rig.record if r[0] in ("show_feedback", "show_state")])
    rig.display.keys.append("space")
    nxt = next(f.t_capture_ms for f in st.frames if f.t_capture_ms > t_detect)
    rig.frame_step(nxt)
    rig.app.shutdown("test")
    throws = [r for r in events(rig, "throws") if r["event"] == "throw"]
    assert [t["trigger"] for t in throws] == ["auto"]
    ignored = [r for r in events(rig) if r["event"] == "manual_trigger_ignored"]
    assert len(ignored) == 1 and ignored[0]["reason"] == "refractory"
    assert len([r for r in rig.record if r[0] in ("show_feedback", "show_state")]) == drawn


def test_space_during_throw_uses_wrist_speed_argmax_and_cancels_auto(rig):
    st = synthetic_throw(jitter_px=0.5, seed=9)
    (expected_peak, t_detect), = reference_run(rig, st.frames)[0]
    t_press = expected_peak + 300  # antes de que el detector entregue el pico (post_peak_s = 0.5 s)
    rig.app.start()
    feed(rig, st.frames, until_t=t_press - 1)
    rig.clock.t = t_press
    rig.display.keys.append("space")
    rig.app.step()
    feed(rig, [f for f in st.frames if f.t_capture_ms >= t_press])
    rig.app.shutdown("test")

    throws = [r for r in events(rig, "throws") if r["event"] == "throw"]
    assert len(throws) == 1  # el manual cancela el automático en curso
    rec = throws[0]
    assert rec["trigger"] == "manual" and rec["t_press_ms"] == t_press
    # La pulsación llega antes de procesar el frame capturado en t_press: la ventana acaba en el anterior.
    window = [f for f in st.frames if t_press - 1500 <= f.t_capture_ms < t_press]
    assert [f["t_capture_ms"] for f in rec["frames"]] == [f.t_capture_ms for f in window]
    side = rig.cfg["arm"]["side"]
    sm = smooth_window(window, rig.cfg)
    sp = speeds(sm[:, ARM_LANDMARKS[side][2]], np.array([f.t_capture_ms for f in window]))
    # Misma regla que la app: se ignora [0] (no es medida), máximo entre los finitos, en empate el último.
    finite = [i for i in range(1, len(sp)) if np.isfinite(sp[i])]
    best = max(sp[i] for i in finite)
    assert rec["peak_index"] == max(i for i in finite if sp[i] == best)
    assert rec["t_release_ms"] == window[rec["peak_index"]].t_capture_ms
    assert abs(rec["t_release_ms"] - st.peak_t_ms) <= 34
    changes = [(r["from"], r["to"], r["t_capture_ms"]) for r in events(rig) if r["event"] == "detector_state"]
    assert ("throwing", "cooldown", t_press) in changes


def test_space_with_only_poseless_frames_falls_back_to_last_frame(rig):
    rig.pose.none_at = {100, 200, 300, 400}
    rig.app.start()
    for t in (100, 200, 300):
        rig.frame_step(t)
    rig.display.keys.append("space")
    rig.frame_step(400)
    rig.app.shutdown("test")
    rec = [r for r in events(rig, "throws") if r["event"] == "throw"][0]
    assert rec["peak_index"] == 3 and rec["t_release_ms"] == 400


def test_detector_exception_logged_and_loop_continues(rig):
    def broken_update(sample):
        raise RuntimeError("detector roto")

    rig.app._detector.update = broken_update
    rig.app.start()
    for t in (100, 200, 300):
        assert rig.frame_step(t) is True
    rig.display.keys.append("space")
    assert rig.frame_step(400) is True
    rig.app.shutdown("test")
    exc = [r for r in events(rig) if r["event"] == "frame_exception"]
    assert len(exc) == 1 and "detector roto" in exc[0]["traceback"]
    assert len([r for r in events(rig, "throws") if r["event"] == "throw"]) == 1


def test_start_prints_keys_help(rig, capsys):
    import coach

    rig.app.start()
    rig.app.shutdown("test")
    assert f"[coach] {coach.KEYS_HELP}" in capsys.readouterr().out
