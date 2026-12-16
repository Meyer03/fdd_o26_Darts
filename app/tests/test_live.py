"""El modo en vivo completo, con cámara y pose falsas y los archivos de dardos de verdad."""

import json
import threading
import time

import numpy as np
import pytest

from dartapp.board import EMPTY, RESUME, STUCK, TAKEN_OUT, Board
from dartapp.devices import Camera as Device
from dartapp.live import Live
from dartapp.rules import load_rules
from dartapp.service import Busy, Service
from dartapp.types import Refused
from test_board import Process
from synthetic import idle_sequence, synthetic_throw
from test_impacts import Files, scored, write
from test_service import CONFIG, RULES_PATH, Rig
from test_throws import CFG

IPHONE, MAC, VIRTUAL = Device("id-a", "iPhone", "iphone"), Device("id-z", "FaceTime", "mac"), Device("id-m", "Iriun", "other")
IMAGE = np.zeros((720, 1280, 3), np.uint8)


class Camera:
    """Sustituye a `Capture`: `item` es el siguiente frame."""

    opened = []

    def __init__(self, camera_id, *a, **k):
        self.id, self.item, self.running, self.ok = camera_id, None, False, True
        Camera.opened.append(self)

    def start(self):
        self.running = True

    def stop(self):
        self.running = False

    def latest(self):
        item, self.item = self.item, None
        return item

    def alive(self):
        return self.ok

    def info(self):
        return {"index": self.id, "last_error": None}


class Pose:
    next = None
    broken = False

    def __init__(self):
        self.closed = False

    def detect(self, image, t_ms):
        if Pose.broken:
            raise RuntimeError("falla de prueba")
        return Pose.next

    def close(self):
        self.closed = True


class LiveRig(Rig):
    def __init__(self, tmp_path):
        super().__init__(tmp_path)
        Camera.opened, Pose.next, Pose.broken = [], None, False
        self.now = 100_000
        self.devices = [IPHONE, VIRTUAL, MAC]
        self.files = Files(tmp_path / "diana")
        (tmp_path / "diana").mkdir()
        cfg = {**CFG, "scoring": {"pointer": str(self.files.pointer)}}
        self.processes = []
        board = Board(tmp_path / "diana", tmp_path / "baselines" / "board.json", lambda *a, **k: None, launch=self.launch)
        self.live = Live(
            cfg, load_rules(RULES_PATH), self.session, self.files.pointer,
            make_capture=Camera, make_pose=Pose, cameras=lambda: self.devices, allowed=lambda: True, board=board,
            clock=lambda: self.now,
        )
        self.service = Service(CFG, load_rules(RULES_PATH), self.session, self.floor_path, self.read, self.live)

    def launch(self, folder, ids):
        self.processes.append(Process(folder, ids))
        return self.processes[-1]

    @property
    def camera(self):
        return Camera.opened[-1]

    def do(self, name, **data):
        """Una orden, como la manda el servidor: desde otro hilo, mientras el principal trabaja."""
        out = []

        def call():
            try:
                self.service.command(name, **data)
            except Exception as exc:
                out.append(exc)

        t = threading.Thread(target=call)
        t.start()
        while t.is_alive():
            self.service.run_once(0)
            time.sleep(0.001)
        if out:
            raise out[0]

    def play(self, frames):
        for f in frames:
            self.now = f.t_capture_ms
            Pose.next = None if np.isnan(f.landmarks).all() else f.landmarks
            self.camera.item = (IMAGE, f.t_capture_ms)
            self.service.run_once(0)

    def idle(self, ms):
        end = self.now + ms
        while self.now < end:
            self.now += 33
            self.service.run_once(0)

    def throw(self, sector=None, seed=0, **dart):
        """Un tiro completo; si hay `sector`, su dardo cae 700 ms después del pico."""
        s = synthetic_throw(t0_ms=self.now + 33, jitter_px=1.0, seed=seed)
        before = [f for f in s.frames if f.t_capture_ms <= s.peak_t_ms + 700]
        self.play(before)
        if sector:
            n = len(self.darts.read_text().splitlines()) if self.darts.exists() else 0
            write(self.darts, scored(f"d-{n}", t=round(s.peak_t_ms) + 700, sector=sector, **dart))
        self.play(s.frames[len(before):])
        self.idle(1200)

    def takeout(self, event="takeout", file="diagnostics.jsonl"):
        write(self.darts.parent / file, {"event": event, "t_mono_ms": self.now})
        self.idle(200)

    def board(self):
        self.darts = self.files.point_to()
        self.darts.touch()

    def begin(self, mode="routine"):
        self.do("place", camera="id-a")
        self.do("start", mode=mode)
        self.idle(2500)  # la diana queda a oscuras

    @property
    def view(self):
        self.service._published_s = 0.0  # el reloj de la prueba corre más rápido que el real
        self.service.run_once(0)
        return self.service.state()["live"]

    def slots(self):
        return [(s["ok"], s["dart"] and s["dart"]["sector"]) for s in self.view["game"]["slots"]]


@pytest.fixture
def rig(tmp_path):
    r = LiveRig(tmp_path)
    yield r
    r.service.close()
    r.session.close()


def test_off_by_default(rig):
    assert rig.view is None
    with pytest.raises(ValueError):
        rig.do("start", mode="routine")


def test_whole_round(rig):
    rig.board()
    rig.begin()
    assert rig.view["phase"] == "playing" and rig.view["game"]["slots"] == []
    for i, sector in enumerate(("T20", "S20", "T20")):
        rig.throw(sector, seed=i)
    game = rig.view["game"]
    assert rig.slots() == [(True, "T20"), (True, "S20"), (True, "T20")]
    assert (game["round_number"], game["complete"], game["hits"]) == (1, True, 2)
    assert game["advice"]["kind"] == "no_floor" and rig.view["scoring"] is True
    assert game["slots"][0]["figure"]["arm"] and game["slots"][0]["metrics"]["elbow_min_angle_deg"]
    json.dumps(rig.service.state(), allow_nan=False)
    rig.throw("T20", seed=4)  # sin sacar los dardos no cuenta
    assert rig.view["game"]["round_number"] == 1 and rig.view["game"]["extra"] == 1
    rig.takeout()
    assert rig.view["game"]["round_number"] == 1  # la repetición sigue un momento
    rig.throw("T20", seed=5)
    assert rig.view["game"]["round_number"] == 2 and len(rig.slots()) == 1


def test_gestures_without_a_dart_do_not_count(rig):
    rig.board()
    rig.begin()
    rig.throw()
    rig.throw("T20", seed=1)
    assert rig.view["game"]["by_darts"] and rig.slots() == [(True, "T20")]


def test_replay_of_the_round(rig):
    rig.board()
    rig.begin("free")
    for i in range(3):
        rig.throw("S20", seed=i)
        assert bool(rig.view["game"]["replays"]) == (i == 2)  # nada se mueve mientras se lanza
    ids = rig.view["game"]["replays"]
    assert len(ids) == 3 and ids == [s["throw_id"] for s in rig.view["game"]["slots"]]
    clip = rig.service.replay(ids[0])
    assert len(clip["frames"]) > 15 and clip["frames"][0]["arm"]
    rig.do("finish")
    assert rig.service.replay(ids[0])
    rig.do("stop")
    assert rig.service.replay(ids[0]) is None


def test_a_note_for_each_throw(rig, monkeypatch):
    monkeypatch.setattr("dartapp.live.throw_note", lambda view, rules: "Tu codo bajó antes de soltar")
    rig.board()
    rig.begin("free")
    rig.throw("S20")
    assert rig.view["game"]["slots"][0]["note"] == "Tu codo bajó antes de soltar"


def test_correcting_darts_from_the_page(rig):
    rig.board()
    rig.begin("501")
    rig.throw("T20")
    dart_id = rig.view["game"]["slots"][0]["dart"]["id"]
    rig.do("fix", dart_id=dart_id, x=0, y=0)
    rig.do("add_dart", x=None, y=None)
    game = rig.view["game"]
    assert (rig.slots(), game["remaining"], game["points"]) == ([(True, "50"), (False, "0")], 451, 50)
    rig.do("remove_dart", dart_id=dart_id)
    assert rig.slots() == [(False, "0")]
    with pytest.raises(ValueError):
        rig.do("fix", dart_id="otro", x=0, y=0)
    names = [e["event"] for e in rig.lines("throws")]
    assert names[-3:] == ["dart_fixed", "dart_added", "dart_removed"]


@pytest.fixture
def playing(rig):
    """Con la ventana de `scoring/` abierta por la app y la práctica ya a oscuras."""
    rig.do("place", camera=MAC.id)
    rig.do("board_open", cameras=[IPHONE.id])
    rig.board()
    rig.keys = lambda: rig.processes[0].keys
    rig.processes[0].keys = ""
    rig.do("start", mode="free")
    assert rig.keys() == ""  # el mapa de calor puede seguir proyectado: primero se apaga
    rig.idle(2500)
    assert rig.keys() == EMPTY
    rig.processes[0].keys = ""
    return rig


def test_scoring_is_kept_in_step(playing):
    rig = playing
    rig.throw("S20")
    rig.do("next_round")
    assert rig.keys() == TAKEN_OUT and rig.view["game"]["round_number"] == 2
    rig.do("next_round")  # ya no hay nada que cerrar
    assert rig.keys() == TAKEN_OUT
    rig.processes[0].keys = ""
    rig.takeout("game_won", "darts.jsonl")  # su partida se ganó: otra, para que siga anotando
    assert rig.keys() == "n"


def test_next_round_when_scoring_was_already_paused(playing):
    rig = playing
    rig.throw("S20")
    rig.takeout("collection_started")  # alguien pulsó R en su ventana
    rig.do("next_round")
    assert rig.keys() == RESUME  # dos R la volverían a pausar
    rig.takeout("collection_ended")
    rig.throw("S20", seed=1)
    rig.processes[0].keys = ""
    rig.do("next_round")
    assert rig.keys() == TAKEN_OUT


def test_darts_seen_while_the_board_is_lit_do_not_count(playing):
    rig = playing
    rig.throw("S20")
    rig.do("place", camera=None)  # con la guía del proyector encendida sobre la diana
    write(rig.darts, scored("luz", t=rig.now + 1000, sector="S11"))
    rig.idle(3000)
    rig.do("resume")
    write(rig.darts, scored("se apaga", t=rig.now + 700, sector="S3"))
    rig.idle(2500)
    assert rig.keys() == STUCK  # mira otra vez, sin dar por vacía la diana
    assert rig.slots() == [(True, "S20")]
    rig.throw("S1", seed=1)
    assert rig.slots() == [(True, "S20"), (True, "S1")]


def test_starting_again_asks_if_the_darts_are_still_in(playing):
    rig = playing
    assert not rig.view["darts_in"]
    rig.throw("S20")
    rig.do("finish")
    rig.idle(200)
    assert rig.view["darts_in"]
    rig.do("start", mode="free", empty=True)  # la persona dice que ya los sacó
    assert not rig.view["darts_in"]
    rig.idle(2500)
    assert rig.keys() == EMPTY
    rig.processes[0].keys = ""
    rig.throw("S20", seed=1)
    rig.do("start", mode="free")  # no lo dice: no se da por vacía
    rig.idle(2500)
    assert rig.keys() == STUCK
    rig.takeout()
    assert not rig.view["darts_in"]


def test_going_back_to_correct_the_last_dart(playing):
    rig = playing
    rig.throw("S20")
    rig.do("finish")
    rig.idle(30_000)
    assert rig.view["game"]["finished"] and rig.keys() == ""
    rig.do("reopen")
    rig.idle(2500)
    assert rig.slots() == [(True, "S20")]
    assert rig.keys() == STUCK  # el mapa se apagó: `scoring/` mira otra vez


def test_scoring_keeps_its_history_until_the_end_is_sure(playing):
    rig = playing
    rig.throw("S20")
    rig.do("finish")
    rig.takeout("game_won", "darts.jsonl")
    assert rig.keys() == ""  # así el último dardo aún se corrige en su ventana
    rig.do("reopen")
    rig.idle(200)
    assert rig.keys() == "n"


def test_scoring_opened_elsewhere_needs_its_own_key(rig):
    rig.board()
    rig.begin("free")
    assert "pulsa N" in rig.view["message"]
    rig.throw("S20")
    assert rig.view["message"] is None
    rig.takeout("game_won", "darts.jsonl")
    assert "pulsa N" in rig.view["message"]


def test_leaving_a_calibration(rig):
    rig.do("place", camera=MAC.id)
    rig.do("board_open", cameras=[IPHONE.id])
    assert rig.view["board"]["calibrating"]
    rig.do("cancel_calibration")
    assert not rig.view["board"]["calibrating"]


def test_finish_shows_the_summary(rig):
    rig.board()
    rig.begin("free")
    rig.throw("S20")
    rig.do("finish")
    game = rig.view["game"]
    assert game["finished"] and game["summary"]["heat"] == [[0.0, 103.0]] and game["advice"] is None
    rig.throw("S20", seed=1)
    assert rig.view["game"]["summary"]["darts"] == 1


def test_dart_orders_need_the_board(rig):
    rig.begin("free")
    for name, data in (("next_round", {}), ("fix", {"dart_id": "a", "x": 0, "y": 0}), ("add_dart", {"x": 0, "y": 0})):
        with pytest.raises(ValueError):
            rig.do(name, **data)
    with pytest.raises(Refused, match="diana"):
        rig.do("start", mode="501")
    assert rig.view["game"]["mode"] == "free"


def test_the_arm_camera_is_remembered_only_when_chosen(rig):
    rig.do("place", camera=None)
    assert rig.camera.id == IPHONE.id
    rig.do("place", camera=MAC.id)
    rig.do("stop")
    rig.do("place", camera=None)
    assert rig.camera.id == MAC.id


def test_throw_is_shown_soon_after_release(rig):
    rig.begin("free")
    rig.throw()
    (event,) = [e for e in rig.lines("throws") if e["event"] == "throw"]
    assert event["source"] == "live" and event["shown_after_ms"] < 900
    assert len(event["frames"]) > 10 and event["round_id"] == rig.view["game"]["round_id"]


def test_advice_waits_for_the_whole_round(rig):
    rig.begin("free")
    rig.throw(seed=0)
    rig.throw(seed=1)
    assert rig.view["game"]["advice"] is None
    rig.throw(seed=2)
    assert rig.view["game"]["advice"]["kind"] == "no_floor"


def test_darts_from_before_do_not_count(rig):
    rig.board()
    write(rig.darts, scored("viejo", t=rig.now - 60_000, sector="T20"))
    rig.begin()
    rig.idle(4000)
    assert rig.slots() == []


def test_correction_changes_the_shown_dart(rig):
    rig.board()
    rig.begin()
    rig.throw("S1")
    t = json.loads(rig.darts.read_text().splitlines()[-1])["detected_t_mono_ms"]
    write(rig.darts, {"schema_version": 1, "event": "dart_undone", "throw_id": "d-0"}, scored("d-0b", t=t, sector="T20"))
    rig.idle(400)
    assert rig.slots() == [(True, "T20")] and rig.view["game"]["hits"] == 1
    hows = [e["how"] for e in rig.lines("throws") if e["event"] == "dart"]
    assert hows == ["time", "corrected"]


def test_dart_scored_and_undone_between_two_reads(rig):
    rig.board()
    rig.begin()
    write(rig.darts, scored("d", t=rig.now + 10), {"schema_version": 1, "event": "dart_undone", "throw_id": "d"})
    rig.idle(4000)
    assert rig.slots() == []


def test_without_scoring_hits_are_marked_by_hand(rig):
    rig.begin()
    for i in range(3):
        rig.throw(seed=i)
    rig.idle(1500)
    assert rig.view["scoring"] is False
    assert [s["dart_missing"] for s in rig.view["game"]["slots"]] == [True] * 3
    (pending,) = rig.view["game"]["unmarked"]
    rig.do("hits", round_id=pending["round_id"], hits=2)
    assert rig.view["game"]["hits"] == 2
    with pytest.raises(ValueError):
        rig.do("hits", round_id=pending["round_id"], hits=7)


def test_drop_a_gesture(rig):
    rig.begin()
    rig.throw()
    throw_id = rig.view["game"]["slots"][0]["throw_id"]
    rig.throw(seed=1)  # llegó otro entre ver la página y tocar
    rig.do("drop", throw_id=throw_id)
    rig.do("drop", throw_id=throw_id)
    (left,) = rig.view["game"]["slots"]
    assert left["throw_id"] != throw_id
    assert [e["event"] for e in rig.lines("throws")] == ["throw", "throw", "throw_dropped"]


def test_camera_lost_keeps_the_round(rig):
    rig.begin()
    rig.throw()
    assert rig.view["camera"]["status"] == "ok"
    rig.idle(3000)
    assert rig.view["camera"]["status"] == "lost"
    rig.throw(seed=1)
    assert rig.view["camera"]["status"] == "ok" and len(rig.slots()) == 2
    names = [e["event"] for e in rig.lines("diagnostics")]
    assert names.count("camera_lost") == 1 and names.count("camera_back") == 1


def test_camera_that_never_opens(rig):
    rig.do("place", camera="id-x")
    camera = rig.view["camera"]
    assert (camera["id"], camera["name"], camera["status"]) == ("id-x", "Cámara desconectada", "opening")
    rig.idle(6000)
    assert rig.view["camera"]["status"] == "lost"


def test_chooses_the_iphone_then_the_mac(rig):
    rig.devices = [VIRTUAL, MAC]
    rig.do("place", camera=None)
    assert rig.view["camera"]["id"] == MAC.id
    rig.devices = [IPHONE, VIRTUAL, MAC]  # se conecta con la app abierta
    rig.idle(1100)
    assert [c["name"] for c in rig.view["cameras"]] == ["iPhone", "FaceTime", "Iriun"]
    assert rig.view["camera"]["id"] == MAC.id  # no cambia sola
    rig.do("stop")
    rig.do("place", camera=None)
    assert rig.camera.id == IPHONE.id
    rig.do("place", camera=None)  # recargar la página no la vuelve a abrir
    assert len(Camera.opened) == 2


def test_slow_camera_is_reported(rig):
    rig.do("place", camera=None)
    for _ in range(12):
        rig.camera.item = (IMAGE, rig.now)
        rig.idle(1000)
    assert rig.view["camera"]["fps"] <= 2


def test_preview_only_while_placing(rig):
    rig.do("place", camera="id-z")
    rig.play(synthetic_throw(t0_ms=rig.now).frames[:30])
    assert rig.service.preview().startswith(b"\xff\xd8") and rig.view["camera"]["arm_seen"]
    rig.do("start", mode="free")
    rig.play(synthetic_throw(t0_ms=rig.now + 33).frames[:30])
    assert rig.service.preview() is None


def test_preview_follows_every_frame(rig):
    rig.do("place", camera=None)
    images = []
    for f in synthetic_throw(t0_ms=rig.now + 33).frames[:30]:
        rig.play([f])
        images.append(rig.service.preview())
    assert all(a is not b for a, b in zip(images, images[1:]))


def test_moving_the_camera_keeps_the_routine(rig):
    rig.begin()
    rig.throw()
    rig.do("place", camera="id-z")
    assert rig.view["phase"] == "placing" and Camera.opened[0].running is False and rig.camera.running
    rig.throw(seed=1)  # mientras se acomoda no se cuentan tiros
    rig.do("resume")
    assert rig.view["phase"] == "playing" and len(rig.slots()) == 1


def test_measure_still_arm(rig):
    rig.do("place", camera="id-a")
    rig.do("measure")
    assert rig.view["measuring"] == {"stage": "ready", "seconds_left": 5}
    rig.play(idle_sequence(36, t0_ms=rig.now + 33, sway_deg=0, jitter_px=1.0))
    assert rig.view["phase"] == "placing" and rig.view["message"] == "Listo, tu brazo quieto quedó medido."
    assert rig.service.state()["floor_ready"] and rig.floor_path.exists()


def test_measure_with_movement_explains(rig):
    rig.do("place", camera="id-a")
    rig.do("measure")
    rig.idle(36_000)
    assert "Intenta de nuevo" in rig.view["message"] and not rig.service.state()["floor_ready"]


def test_a_bad_frame_does_not_stop_the_app(rig):
    rig.begin()
    Pose.broken = True
    rig.play(synthetic_throw(t0_ms=rig.now).frames)
    Pose.broken = False
    failures = [e for e in rig.lines("diagnostics") if e["event"] == "live_failed"]
    assert len(failures) == 1 and "falla de prueba" in failures[0]["traceback"]
    rig.idle(1000)
    rig.throw()
    assert len(rig.slots()) == 1


def test_failure_building_the_page_does_not_close_the_app(rig, monkeypatch):
    rig.begin()
    good = rig.live.view
    monkeypatch.setattr(rig.live, "view", lambda: 1 / 0)
    for _ in range(5):
        rig.view
    monkeypatch.setattr(rig.live, "view", good)
    assert rig.view["phase"] == "playing"
    failures = [e for e in rig.lines("diagnostics") if e["event"] == "publish_failed"]
    assert len(failures) == 1 and "ZeroDivisionError" in failures[0]["traceback"]


def test_ignored_fillers_are_logged(rig):
    rig.board()
    rig.begin()
    write(rig.darts, scored("x", t=rig.now + 10, source="none", sector="0", x=None, y=None, points=0))
    rig.idle(3000)
    (e,) = [e for e in rig.lines("throws") if e["event"] == "dart"]
    assert (e["how"], e["round_id"], rig.slots()) == ("ignored", None, [])


def test_live_and_clips_do_not_mix(rig):
    rig.service.start("routine")
    rig.service.submit("a", "round", rig.clip())
    with pytest.raises(Busy):
        rig.service.command("place", camera="id-a")
    rig.service.run_once(0)
    rig.do("place", camera="id-a")
    with pytest.raises(Busy):
        rig.service.submit("b", "round", rig.clip("b"))
    with pytest.raises(Busy):
        rig.service.start("free")
    rig.do("stop")
    s = rig.service.state()
    assert s["live"] is None and s["training"]["mode"] == "routine"  # solo acomodar no borra la rutina
    assert rig.camera.running is False
    rig.do("place", camera="id-a")
    rig.do("start", mode="free")
    rig.do("stop")
    assert rig.service.state()["training"]["mode"] is None and rig.service.state()["round"] is None


def test_failed_start_leaves_live_off(rig, monkeypatch):
    monkeypatch.setattr(Pose, "__init__", lambda self: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        rig.do("place", camera="id-a")
    assert rig.view is None
    rig.service.start("free")


def test_perf_is_logged(rig):
    rig.begin()
    rig.play(idle_sequence(11, t0_ms=rig.now + 33))
    perf = [e for e in rig.lines("diagnostics") if e["event"] == "live_perf"]
    assert len(perf) == 2 and 28 <= perf[1]["fps"] <= 32 and perf[1]["arm_seen_fraction"] == 1.0


# --- abrir scoring/ desde la app ---


def test_board_cameras(rig):
    rig.do("place", camera=MAC.id)
    assert rig.view["board"]["status"] == "off"
    rig.do("board_open", cameras=[IPHONE.id, VIRTUAL.id])
    assert rig.processes[0].ids == [IPHONE.id, VIRTUAL.id]
    assert rig.view["board"]["status"] == "open"
    rig.do("start", mode="free")  # la práctica no lo cierra
    assert rig.view["board"]["status"] == "open"
    rig.do("board_close")
    rig.processes[0].code = 1
    rig.idle(1100)
    assert rig.view["board"]["status"] == "off"


def test_arm_camera_is_never_a_board_camera(rig):
    rig.do("place", camera=None)
    rig.do("board_open", cameras=[IPHONE.id])
    assert rig.processes == [] and "tu brazo" in rig.view["board"]["message"]
    rig.do("place", camera=MAC.id)
    rig.do("board_open", cameras=[IPHONE.id])
    assert rig.view["board"]["status"] == "open" and rig.view["board"]["message"] is None
    rig.do("place", camera=IPHONE.id)
    assert rig.view["camera"]["id"] == MAC.id and "la diana" in rig.view["message"]


def test_a_board_camera_that_left_is_explained(rig):
    rig.do("place", camera=MAC.id)
    rig.do("board_open", cameras=["id-x"])
    assert rig.processes == [] and "conectada" in rig.view["board"]["message"]


def test_board_opened_elsewhere_is_not_opened_twice(rig):
    rig.board()
    rig.do("place", camera=MAC.id)
    assert rig.view["board"]["status"] == "elsewhere"
    rig.do("board_open", cameras=[IPHONE.id])
    assert rig.processes == []
    log = rig.darts.parent / "diagnostics.jsonl"
    log.write_text('{"event": "perf_summary"}\n{"event": "shutdown"}\n')  # se cerró bien: no hay que esperar 25 s
    rig.idle(1100)
    assert rig.view["board"]["status"] == "off" and not rig.view["scoring"]


def test_leaving_closes_the_board(rig):
    rig.do("place", camera=MAC.id)
    rig.do("board_open", cameras=[IPHONE.id])
    rig.do("stop")
    assert rig.processes[0].signals
    rig.do("place", camera=None)  # el puntaje sigue cerrándose y aún tiene el iPhone
    assert rig.camera.id == MAC.id


def test_closing_the_app_waits_for_the_board(rig):
    rig.do("place", camera=MAC.id)
    rig.do("board_open", cameras=[IPHONE.id])
    rig.service.close()
    assert rig.processes[0].code == 0
