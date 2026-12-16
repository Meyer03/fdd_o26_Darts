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


# --- Día 2: dardos automáticos, confirmar, corregir, retiro ---------------------------------
from dataclasses import replace as dc_replace  # noqa: E402

from dartscore.board import parse_hit  # noqa: E402
from dartscore.calibration import compute_homography  # noqa: E402
from dartscore.controller import KEY_TAB  # noqa: E402
from dartscore.proposal import Proposal  # noqa: E402
from synth import cfg as det_cfg  # noqa: E402


@pytest.fixture
def env2(tmp_path):
    clock = Clock()
    darts = EventLog(tmp_path / "darts.jsonl", "sid", clock_ns=clock)
    diag = EventLog(tmp_path / "diagnostics.jsonl", "sid", clock_ns=clock)
    ctrl = Controller(["jugador_1", "jugador_2"], "sid", darts, diag, tmp_path / "settings.local.toml",
                      clock_ns=clock, detection=det_cfg())
    ctrl.H = compute_homography([(960 + x, 540 - y) for x, y in CALIBRATION_POINTS_MM])

    def events(name="darts"):
        log = darts if name == "darts" else diag
        log.flush()
        return [json.loads(x) for x in log.path.read_text().splitlines()] if log.path.exists() else []

    return ctrl, events


def prop(label, tip=(960, 437), conf=0.8, alt=None):
    return Proposal(parse_hit(label), (0.0, 103.0), conf, parse_hit(alt) if alt else None, tip, "heuristic_v0")


def scored(events):
    return [e for e in events() if e["event"] == "dart_scored"]


def test_auto_dart_logged_as_auto(env2):
    ctrl, events = env2
    ctrl.auto_dart(prop("T20"), 7_000_000_000)
    (e,) = scored(events)
    assert e["origin"] == "auto" and e["position_source"] == "detected" and e["confidence"] == 0.8
    assert e["detected_t_mono_ms"] == 7000 and ctrl.selected == 0 and ctrl.darts_since_takeout == 1


def test_enter_confirms_selected(env2):
    ctrl, events = env2
    ctrl.auto_dart(prop("T20"), 1)
    ctrl.handle_key(KEY_ENTER)
    (c,) = [e for e in events("diag") if e["event"] == "dart_confirmed"]
    assert c["throw_id"] == "sid-0001" and ctrl.selected is None
    assert len(scored(events)) == 1


def test_typed_text_replaces_selected(env2):
    ctrl, events = env2
    ctrl.auto_dart(prop("T20"), 5_000_000_000)
    ctrl.handle_key(KEY_TAB)  # revisión final: el texto solo reemplaza un dardo elegido a propósito
    type_text(ctrl, "S20")
    ev = [e for e in events() if e["event"] in ("dart_scored", "dart_undone")]
    assert [(e["event"], e.get("sector")) for e in ev] == [("dart_scored", "T20"), ("dart_undone", None), ("dart_scored", "S20")]
    assert ev[-1]["origin"] == "manual" and ev[-1]["detected_t_mono_ms"] == 5000
    assert ctrl.state.remaining == (481, 501) and ctrl.darts_since_takeout == 1


def test_typed_text_without_selection_adds(env2):
    ctrl, events = env2
    ctrl.auto_dart(prop("T20"), 1)
    ctrl.handle_key(KEY_ENTER)
    type_text(ctrl, "5")
    assert [e["sector"] for e in scored(events)] == ["T20", "S5"]


def test_alternative_key(env2):
    ctrl, events = env2
    ctrl.auto_dart(prop("S20", alt="S1"), 1)
    ctrl.handle_key(ord("a"))
    last = scored(events)[-1]
    assert last["sector"] == "S1" and last["origin"] == "manual"


def test_replace_first_of_three_emits_undone_and_new(env2):
    ctrl, events = env2
    for _ in range(3):
        ctrl.auto_dart(prop("T20"), 1)
    ctrl.handle_key(KEY_TAB)  # elige el 3.º (el último detectado)
    ctrl.handle_key(KEY_TAB)  # pasa al 1.º
    assert ctrl.selected == 0
    type_text(ctrl, "S1")
    ev = events()
    undone = [e["throw_id"] for e in ev if e["event"] == "dart_undone"]
    assert undone == ["sid-0003", "sid-0002", "sid-0001"]
    new = scored(events)[3:]
    assert [(e["sector"], e["origin"]) for e in new] == [("S1", "manual"), ("T20", "auto"), ("T20", "auto")]
    assert ctrl.state.remaining == (380, 501) and ctrl.state.current == 1


def test_click_near_dart_replaces_it(env2):
    ctrl, events = env2
    ctrl.auto_dart(prop("T20", tip=(960, 437)), 1)
    ctrl.handle_click(960, 440)  # 100 mm arriba del centro: sigue en T20, otro punto
    last = scored(events)[-1]
    assert last["position_source"] == "clicked" and last["origin"] == "manual" and last["board_y_mm"] == 100.0
    assert len(ctrl.records) == 1


def test_click_far_adds_dart(env2):
    ctrl, events = env2
    ctrl.auto_dart(prop("T20"), 1)
    ctrl.handle_click(960, 540)  # centro: 50
    assert [e["sector"] for e in scored(events)] == ["T20", "50"]


def test_takeout_fills_misses(env2):
    ctrl, events = env2
    ctrl.auto_dart(prop("T20"), 1)
    assert ctrl.takeout(2, "auto") == 2
    new = scored(events)[1:]
    assert [(e["sector"], e["origin"], e["confidence"]) for e in new] == [("0", "auto", 0.5)] * 2
    assert ctrl.state.current == 1 and ctrl.darts_since_takeout == 0
    assert any(e["event"] == "takeout" and e["filled"] == 2 for e in events("diag"))


def test_takeout_after_three_fills_nothing(env2):
    ctrl, _ = env2
    for _ in range(3):
        ctrl.auto_dart(prop("T20"), 1)
    assert ctrl.takeout(2, "auto") == 0 and ctrl.darts_since_takeout == 0


def test_darts_since_takeout_counts_new_not_replaced(env2):
    ctrl, _ = env2
    ctrl.auto_dart(prop("T20"), 1)
    ctrl.auto_dart(prop("T20"), 1)
    ctrl.handle_key(KEY_TAB)
    type_text(ctrl, "S20")
    assert ctrl.darts_since_takeout == 2
    ctrl.takeout(3, "auto")
    assert ctrl.darts_since_takeout == 0


def test_visible_survives_takeout_until_next_turn(env2):
    ctrl, _ = env2
    for _ in range(3):
        ctrl.auto_dart(prop("T20"), 1)
    ctrl.takeout(2, "auto")
    assert ctrl.visible() == [0, 1, 2]
    ctrl.auto_dart(prop("S5"), 3)
    assert ctrl.visible() == [3]


def test_auto_ignored_after_win(env2):
    ctrl, events = env2
    ctrl.history[-1] = dc_replace(ctrl.state, remaining=(40, 501), turn_start=40)
    type_text(ctrl, "D20")
    n = len(scored(events))
    ctrl.auto_dart(prop("T20"), 1)
    assert len(scored(events)) == n and ctrl.state.winner == "jugador_1"


def test_r_key_manual_takeout_requests_reset(env2):
    ctrl, events = env2
    ctrl.auto_dart(prop("T20"), 1)
    ctrl.handle_key(ord("r"))
    assert ctrl.watch_reset_needed and [e["origin"] for e in scored(events)][1:] == ["manual", "manual"]


def test_calibration_requests_watch_reset(env2):
    ctrl, _ = env2
    ctrl.frame_size = (1920, 1080)
    ctrl.watch_reset_needed = False
    ctrl.handle_key(ord("k"))
    for x, y in CALIBRATION_POINTS_MM:
        ctrl.handle_click(960 + x, 540 - y)
    assert ctrl.watch_reset_needed is True


# --- Revisión final ------------------------------------------------------------------------
def test_typed_after_unconfirmed_auto_adds_new_dart(env2):
    ctrl, events = env2
    ctrl.auto_dart(prop("T20"), 1)  # correcto, nadie pulsa Enter
    type_text(ctrl, "S5")  # el dardo 2 no se detectó
    assert [r["sector"] for r in ctrl.records] == ["T20", "S5"]
    assert not any(e["event"] == "dart_undone" for e in events())


def test_typing_freezes_target(env2):
    ctrl, events = env2
    ctrl.auto_dart(prop("T20"), 1)
    ctrl.handle_key(KEY_TAB)
    ctrl.handle_key(ord("S"))
    ctrl.auto_dart(prop("S1", tip=(900, 500)), 2)  # cae el dardo 2 mientras se teclea
    assert ctrl.selected == 0
    ctrl.handle_key(ord("2"))
    ctrl.handle_key(ord("0"))
    ctrl.handle_key(KEY_ENTER)
    assert [r["sector"] for r in ctrl.records] == ["S20", "S1"]


def test_click_replaces_filled_miss(env2):
    ctrl, events = env2
    ctrl.auto_dart(prop("T20"), 1)
    ctrl.auto_dart(prop("T20"), 1)
    ctrl.takeout(2, "auto")  # el dardo 3 no se vio: se llenó con fallo
    ctrl.handle_click(960, 540)  # el jugador marca dónde cayó (50)
    assert [r["sector"] for r in ctrl.records] == ["T20", "T20", "50"]
    assert ctrl.records[2]["player"] == "jugador_1" and ctrl.records[2]["position_source"] == "clicked"


def test_reset_kinds(env2):
    ctrl, _ = env2
    ctrl.handle_key(ord("n"))
    assert ctrl.watch_reset_needed and ctrl.watch_reset_empty is False
    ctrl.watch_reset_needed = False
    ctrl.handle_key(ord("r"))
    assert ctrl.watch_reset_needed and ctrl.watch_reset_empty is True


# --- Recolección (R pausa y reanuda) --------------------------------------------------------
def test_r_starts_collection_and_second_r_ends_it(env2):
    ctrl, events = env2
    ctrl.auto_dart(prop("T20"), 1)
    ctrl.handle_key(ord("r"))
    assert ctrl.collecting is True
    ctrl.watch_reset_needed = False
    ctrl.handle_key(ord("r"))
    assert ctrl.collecting is False and ctrl.watch_reset_needed and ctrl.watch_reset_empty is True
    names = [e["event"] for e in events("diag")]
    assert names.count("takeout") == 1  # el segundo R no vuelve a llenar el turno
    assert names.index("collection_started") < names.index("collection_ended")


def test_typing_still_works_while_collecting(env2):
    ctrl, events = env2
    ctrl.handle_key(ord("r"))
    type_text(ctrl, "S5")
    assert ctrl.collecting and [r["sector"] for r in ctrl.records] == ["S5"]


def test_new_game_ends_collection(env2):
    ctrl, _ = env2
    ctrl.handle_key(ord("r"))
    ctrl.handle_key(ord("n"))
    assert ctrl.collecting is False


def test_calibration_ends_collection(env2):
    ctrl, _ = env2
    ctrl.frame_size = (1920, 1080)
    ctrl.handle_key(ord("r"))
    ctrl.handle_key(ord("k"))
    for x, y in CALIBRATION_POINTS_MM:
        ctrl.handle_click(960 + x, 540 - y)
    assert ctrl.collecting is False


# --- Día 3: dos cámaras ----------------------------------------------------------------------

from dartscore.calibration import board_to_image, image_to_board  # noqa: E402

CAM2_PTS = [(640 + 1.5 * x, 360 - 1.5 * y) for x, y in CALIBRATION_POINTS_MM]  # cámara 2: 1.5 px/mm


def _squashed_pts(theta_deg, c=math.cos(math.radians(32)), center=(960, 540)):
    t = math.radians(theta_deg)
    u = np.array([math.cos(t), math.sin(t)])
    squash = np.eye(2) - (1 - c) * np.outer(u, u)
    out = []
    for p in CALIBRATION_POINTS_MM:
        x, y = squash @ np.array(p)
        out.append((center[0] + x, center[1] - y))
    return out


def test_calibration_key_2_switches_to_camera_2(env, tmp_path):
    # Antes: el primer clic elegía la cámara. Ahora (pedido de la persona): K empieza por la 1 y la tecla 2 cambia.
    ctrl, events, _ = env
    ctrl.frame_size, ctrl.frame_size2 = (1920, 1080), (1280, 720)
    ctrl.handle_key(ord("k"))
    assert ctrl.calibrating_camera == 1
    ctrl.handle_key(ord("2"))
    assert ctrl.calibrating_camera == 2 and ctrl.calibrating == []
    for u, v in CAM2_PTS:
        ctrl.handle_click(u, v, camera=2)
    assert ctrl.calibrating is None
    assert np.allclose(load_calibration(tmp_path / "settings.local.toml", "calibration_2"), CAM2_PTS)
    assert ctrl.H is None and ctrl.H2 is not None
    saved = [e for e in events("diag") if e["event"] == "calibration_saved"][-1]
    assert saved["camera"] == 2 and saved["frame_width_px"] == 1280
    assert ctrl.watch_reset_needed


def test_calibration_ignores_clicks_on_other_camera(env):
    ctrl, _, _ = env
    ctrl.frame_size, ctrl.frame_size2 = (1920, 1080), (1280, 720)
    ctrl.handle_key(ord("k"))
    ctrl.handle_click(100, 100, camera=1)
    ctrl.handle_click(200, 200, camera=2)
    assert len(ctrl.calibrating) == 1
    assert "Sigue en la camara 1" in ctrl.message


def test_click_on_camera_2_maps_to_camera_1_pixels(env2):
    ctrl, events = env2
    ctrl.H2 = compute_homography(CAM2_PTS)
    u2, v2 = board_to_image(ctrl.H2, 0.0, 103.0)  # T20 visto por la cámara 2
    ctrl.handle_click(u2, v2, camera=2)
    (e,) = scored(events)
    assert e["sector"] == "T20"
    xy = image_to_board(ctrl.H2, u2, v2)
    assert np.allclose(ctrl.inputs[-1].tip_px, board_to_image(ctrl.H, *xy), atol=0.5)


def test_click_on_camera_2_without_calibration_is_ignored(env2):
    ctrl, events = env2
    ctrl.handle_click(640, 360, camera=2)
    assert scored(events) == []
    assert "Camara 2 sin calibrar" in ctrl.message


def test_close_cameras_warn_on_calibration(env):
    ctrl, events, _ = env
    ctrl.frame_size, ctrl.frame_size2 = (1920, 1080), (1920, 1080)
    ctrl.handle_key(ord("k"))
    from synth import camera_pts
    for u, v in camera_pts(100):
        ctrl.handle_click(u, v, camera=1)
    assert ctrl.calibrating_camera == 2  # sigue sola con la cámara 2
    for u, v in camera_pts(80):
        ctrl.handle_click(u, v, camera=2)
    sep = [e for e in events("diag") if e["event"] == "camera_separation"][-1]
    assert sep["separation_deg"] == pytest.approx(20, abs=5)
    assert sep["camera1_direction_deg"] == pytest.approx(100, abs=5)
    assert sep["camera2_direction_deg"] == pytest.approx(80, abs=5)
    assert ctrl.message_is_error and "mismo lado" in ctrl.message


def test_opposite_cameras_do_not_warn(env):
    # Sesión real 20261215-174606: cámaras a la izquierda y a la derecha; antes daba 6° y avisaba.
    ctrl, events, _ = env
    from synth import camera_pts
    ctrl.frame_size, ctrl.frame_size2 = (1920, 1080), (1920, 1080)
    ctrl.handle_key(ord("k"))
    for u, v in camera_pts(180):
        ctrl.handle_click(u, v, camera=1)
    assert ctrl.calibrating_camera == 2  # sigue sola con la cámara 2
    for u, v in camera_pts(330):
        ctrl.handle_click(u, v, camera=2)
    sep = [e for e in events("diag") if e["event"] == "camera_separation"][-1]
    assert sep["separation_deg"] == pytest.approx(150, abs=5)
    assert sep["dart_lines_angle_deg"] == pytest.approx(30, abs=5)
    assert not ctrl.message_is_error
    assert ctrl.camera_separation_deg == pytest.approx(150, abs=5)


def test_single_camera_calibration_unchanged(env, tmp_path):
    ctrl, events, _ = env
    ctrl.frame_size = (1920, 1080)
    ctrl.handle_key(ord("k"))
    pts = [(960 + x, 540 - y) for x, y in CALIBRATION_POINTS_MM]
    for u, v in pts:
        ctrl.handle_click(u, v)
    assert np.allclose(load_calibration(tmp_path / "settings.local.toml"), pts)
    assert load_calibration(tmp_path / "settings.local.toml", "calibration_2") is None
    assert [e for e in events("diag") if e["event"] == "calibration_saved"][-1]["camera"] == 1



# --- Calibración de una cámara a la vez (pedido de la persona, día 3) ---------------------------

def test_calibration_goes_camera_1_then_camera_2(env, tmp_path):
    ctrl, events, _ = env
    from synth import camera_pts
    ctrl.frame_size, ctrl.frame_size2 = (1920, 1080), (1920, 1080)
    ctrl.handle_key(ord("k"))
    assert ctrl.calibrating_camera == 1
    for u, v in camera_pts(150):
        ctrl.handle_click(u, v, camera=1)
    assert ctrl.calibrating == [] and ctrl.calibrating_camera == 2
    assert "camara 2" in ctrl.message
    for u, v in camera_pts(30):
        ctrl.handle_click(u, v, camera=2)
    assert ctrl.calibrating is None and ctrl.calibrating_camera is None
    assert ctrl.H is not None and ctrl.H2 is not None
    assert [e["camera"] for e in events("diag") if e["event"] == "calibration_saved"] == [1, 2]


def test_esc_on_camera_2_keeps_camera_1(env, tmp_path):
    ctrl, events, _ = env
    from synth import camera_pts
    ctrl.frame_size, ctrl.frame_size2 = (1920, 1080), (1920, 1080)
    ctrl.handle_key(ord("k"))
    for u, v in camera_pts(150):
        ctrl.handle_click(u, v, camera=1)
    ctrl.handle_click(10, 10, camera=2)
    ctrl.handle_key(27)
    assert ctrl.calibrating is None and ctrl.H is not None and ctrl.H2 is None
    assert load_calibration(tmp_path / "settings.local.toml", "calibration_2") is None


def test_key_1_restarts_on_camera_1(env):
    ctrl, _, _ = env
    ctrl.frame_size, ctrl.frame_size2 = (1920, 1080), (1920, 1080)
    ctrl.handle_key(ord("k"))
    ctrl.handle_key(ord("2"))
    ctrl.handle_click(10, 10, camera=2)
    ctrl.handle_key(ord("1"))
    assert ctrl.calibrating_camera == 1 and ctrl.calibrating == []
    assert ctrl.input_text == ""  # las teclas 1/2 no se escriben como puntaje mientras se calibra


def test_key_2_without_second_camera_does_nothing(env):
    ctrl, _, _ = env
    ctrl.frame_size = (1920, 1080)
    ctrl.handle_key(ord("k"))
    ctrl.handle_key(ord("2"))
    assert ctrl.calibrating_camera == 1


def test_calibration_starts_on_camera_2_when_camera_1_missing(env):
    ctrl, _, _ = env
    ctrl.frame_size, ctrl.frame_size2 = None, (1920, 1080)
    ctrl.handle_key(ord("k"))
    assert ctrl.calibrating_camera == 2
