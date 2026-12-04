import json
import math

import numpy as np
import pytest

from dartscore.board import CALIBRATION_POINTS_MM
from dartscore.calibration import load_calibration
from dartscore.controller import KEY_BACKSPACE, KEY_ENTER, KEY_ESC, Controller
from dartscore.eventlog import EventLog


class Clock:
    def __init__(self):
        self.t = 0

    def __call__(self):
        self.t += 1_000_000  # 1 ms por llamada
        return self.t


@pytest.fixture
def env(tmp_path):
    clock = Clock()
    darts = EventLog(tmp_path / "darts.jsonl", "sid", clock_ns=clock)
    diag = EventLog(tmp_path / "diagnostics.jsonl", "sid", clock_ns=clock)
    ctrl = Controller(["jugador_1", "jugador_2"], "sid", darts, diag, tmp_path / "settings.local.toml", clock_ns=clock)

    def events(name="darts"):
        log = darts if name == "darts" else diag
        log.flush()
        return [json.loads(x) for x in log.path.read_text().splitlines()] if log.path.exists() else []

    return ctrl, events, clock


def type_text(ctrl, text):
    for ch in text:
        ctrl.handle_key(ord(ch))
    ctrl.handle_key(KEY_ENTER)


def test_starts_with_game_started(env):
    ctrl, events, _ = env
    (e,) = events()
    assert e["event"] == "game_started" and e["players"] == ["jugador_1", "jugador_2"] and e["start_score"] == 501


def test_typed_dart_is_scored_and_logged(env):
    ctrl, events, _ = env
    type_text(ctrl, "t20")
    assert ctrl.state.remaining == (441, 501)
    e = events()[-1]
    assert e["event"] == "dart_scored" and e["sector"] == "T20" and e["origin"] == "manual"
    assert e["throw_id"] == "sid-0001" and ctrl.input_text == ""


def test_invalid_input_rejected_and_game_unchanged(env):
    ctrl, events, _ = env
    type_text(ctrl, "T25")
    assert ctrl.state.remaining == (501, 501)
    assert ctrl.message_is_error and "T25" in ctrl.message
    assert [e["event"] for e in events()] == ["game_started"]


def test_ignores_keys_outside_grammar(env):
    ctrl, _, _ = env
    for ch in "x?q":
        ctrl.handle_key(ord(ch))
    assert ctrl.input_text == ""


def test_turn_ended_after_three_darts(env):
    ctrl, events, _ = env
    for t in ["T20", "T20", "T20"]:
        type_text(ctrl, t)
    e = events()[-1]
    assert e["event"] == "turn_ended" and e["player"] == "jugador_1" and e["turn_points"] == 180
    assert "180" in ctrl.last_turn


def test_backspace_edits_then_undoes(env):
    ctrl, events, _ = env
    type_text(ctrl, "T20")
    ctrl.handle_key(ord("5"))
    ctrl.handle_key(KEY_BACKSPACE)  # borra el "5"
    assert ctrl.input_text == "" and ctrl.state.remaining == (441, 501)
    ctrl.handle_key(KEY_BACKSPACE)  # deshace el T20
    assert ctrl.state.remaining == (501, 501)
    e = events()[-1]
    assert e["event"] == "dart_undone" and e["throw_id"] == "sid-0001"
    type_text(ctrl, "5")
    assert events()[-1]["throw_id"] == "sid-0002"  # un id nuevo, nunca se reutiliza


def test_undo_with_nothing_is_harmless(env):
    ctrl, events, _ = env
    ctrl.handle_key(KEY_BACKSPACE)
    assert ctrl.state.remaining == (501, 501)
    assert [e["event"] for e in events()] == ["game_started"]


def test_checkout_logs_game_won_and_blocks_more_darts(env):
    from dataclasses import replace

    ctrl, events, _ = env
    ctrl.history[-1] = replace(ctrl.state, remaining=(40, 501), turn_start=40)
    type_text(ctrl, "D20")
    names = [e["event"] for e in events()]
    assert names[-2:] == ["turn_ended", "game_won"]
    type_text(ctrl, "5")
    assert ctrl.message_is_error and ctrl.state.winner == "jugador_1"


def test_new_game_key(env):
    ctrl, events, _ = env
    type_text(ctrl, "T20")
    ctrl.handle_key(ord("n"))
    assert ctrl.state.remaining == (501, 501)
    assert events()[-1]["event"] == "game_started"


def test_double_esc_quits(env):
    ctrl, _, clock = env
    ctrl.handle_key(KEY_ESC)
    assert not ctrl.quit
    ctrl.handle_key(KEY_ESC)
    assert ctrl.quit


def test_calibration_by_clicks(env, tmp_path):
    ctrl, events, _ = env
    ctrl.frame_size = (1920, 1080)
    ctrl.handle_key(ord("k"))
    assert ctrl.calibrating == []
    pts = [(960 + x, 540 - y) for x, y in CALIBRATION_POINTS_MM]  # 1 px por mm
    for u, v in pts:
        ctrl.handle_click(u, v)
    assert ctrl.calibrating is None and ctrl.H is not None
    assert np.allclose(load_calibration(tmp_path / "settings.local.toml"), pts)
    e = events("diag")[-1]
    assert e["event"] == "calibration_saved" and e["board_diameter_px"] == pytest.approx(340)
    assert e["frame_width_px"] == 1920


def test_calibration_logs_viewing_angle(env):
    ctrl, events, _ = env
    ctrl.frame_size = (1920, 1080)
    ctrl.handle_key(ord("k"))
    for x, y in CALIBRATION_POINTS_MM:
        ctrl.handle_click(960 + x, 540 - y)
    e = events("diag")[-1]
    assert e["viewing_angle_deg"] == pytest.approx(0, abs=0.5)
    assert e["board_minor_px"] == pytest.approx(340, rel=1e-2)
    assert not ctrl.message_is_error


def test_calibration_warns_when_too_tilted(env):
    ctrl, events, _ = env
    ctrl.frame_size = (1920, 1080)
    ctrl.handle_key(ord("k"))
    c = math.cos(math.radians(60))
    for x, y in CALIBRATION_POINTS_MM:
        ctrl.handle_click(960 + x, 540 - y * c)
    assert ctrl.H is not None  # se guarda igual: la partida no se detiene
    assert ctrl.message_is_error and "60" in ctrl.message
    assert events("diag")[-1]["viewing_angle_deg"] == pytest.approx(60, abs=0.5)


def test_calibration_needs_camera(env):
    ctrl, _, _ = env
    ctrl.frame_size = None
    ctrl.handle_key(ord("k"))
    assert ctrl.calibrating is None and ctrl.message_is_error


def test_esc_cancels_calibration(env):
    ctrl, _, _ = env
    ctrl.frame_size = (1920, 1080)
    ctrl.handle_key(ord("k"))
    ctrl.handle_click(10, 10)
    ctrl.handle_key(KEY_ESC)
    assert ctrl.calibrating is None and not ctrl.quit and ctrl.H is None


def test_clicks_ignored_when_not_calibrating(env):
    ctrl, events, _ = env
    ctrl.handle_click(10, 10)
    assert [e["event"] for e in events()] == ["game_started"]
