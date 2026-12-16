"""Abrir y cerrar `scoring/` desde la app, con un proceso falso y sus archivos de verdad."""

import signal

import pytest

from dartapp import scoring_window
from dartapp.board import CALIBRATE, CANCEL, Board
from dartapp.devices import Camera
from dartapp.scoring_window import Keys, with_keys


class Process:
    def __init__(self, folder, ids):
        self.folder, self.ids, self.code, self.signals = folder, ids, None, []
        self.stdin, self.keys = self, ""

    def write(self, data):
        if self.code is not None:
            raise BrokenPipeError
        self.keys += data.decode()

    def flush(self):
        pass

    def poll(self):
        return self.code

    def send_signal(self, s):
        self.signals.append(s)

    def terminate(self):
        self.signals.append("terminate")

    def kill(self):
        self.signals.append("kill")
        self.code = -9

    def wait(self, timeout=None):
        self.code = 0 if self.code is None else self.code


class Rig:
    def __init__(self, tmp_path):
        self.folder, self.memory = tmp_path / "scoring", tmp_path / "baselines" / "board.json"
        self.folder.mkdir()
        self.started, self.events, self.now = [], [], 0.0
        self.board = self.make()

    def make(self):
        return Board(self.folder, self.memory, lambda e, **f: self.events.append((e, f)), launch=self.launch, clock=lambda: self.now)

    def launch(self, folder, ids):
        self.started.append(Process(folder, ids))
        return self.started[-1]

    def calibrate(self, **saved_at):
        """Lo que escribe `save_calibration` de scoring/, con la hora de cada cámara."""
        self.folder.joinpath("settings.local.toml").write_text(
            "\n".join(f'[{k}]\npoints_px = [[1.0, 2.0]]\nsaved_at = "{v}"' for k, v in saved_at.items())
        )


@pytest.fixture
def rig(tmp_path):
    return Rig(tmp_path)


def test_opens_with_the_chosen_cameras_and_closes_cleanly(rig):
    assert rig.board.view()["status"] == "off"
    rig.board.open(["a", "b"])
    rig.board.open(["a", "b"])  # un segundo toque no abre otra
    assert [(p.folder, p.ids) for p in rig.started] == [(rig.folder, ["a", "b"])]
    assert rig.board.in_use() == ["a", "b"]
    assert rig.board.view()["status"] == "open"
    rig.board.close()
    assert rig.started[0].signals == [signal.SIGINT]
    assert rig.board.view()["status"] == "closing"
    rig.started[0].code = 1
    rig.board.poll()
    v = rig.board.view()
    assert (v["status"], v["message"], v["cameras"]) == ("off", None, ["a", "b"])  # recuerda cuáles eran
    assert rig.board.in_use() == []


def test_a_window_that_does_not_close_is_forced(rig):
    rig.board.open(["a"])
    rig.board.close()
    rig.now = 6
    rig.board.poll()
    rig.board.poll()
    assert rig.started[0].signals == [signal.SIGINT, "kill"]


def test_closing_the_window_by_hand_is_not_an_error(rig):
    rig.board.open(["a"])
    rig.started[0].code = 0
    rig.board.poll()
    assert (rig.board.view()["status"], rig.board.view()["message"]) == ("off", None)


def test_a_crash_is_explained(rig):
    rig.board.open(["a"])
    rig.started[0].code = 1
    rig.board.poll()
    assert "se cerró por un error" in rig.board.view()["message"]
    assert ("board_closed", {"code": 1, "expected": False}) in rig.events


def test_a_launch_that_fails_is_explained(rig):
    def launch(folder, ids):
        raise OSError("sin memoria")

    rig.board._launch = launch
    rig.board.open(["a"])
    assert (rig.board.view()["status"], rig.board.view()["message"]) == ("off", "No pude abrir el puntaje.")


def test_calibration_belongs_to_the_camera_it_was_made_with(rig):
    rig.calibrate(calibration="t1")
    rig.board.open(["a", "b"])
    assert rig.board.view()["calibration"] == ["unknown", "missing"]  # hecha sin la app: no se sabe con qué cámara
    rig.calibrate(calibration="t2", calibration_2="t3")
    rig.board.poll()
    assert rig.board.view()["calibration"] == ["ready", "ready"]
    rig.started[0].code = 0
    rig.board.poll()

    rig.board = rig.make()  # otro día
    rig.board.open(["a", "b"])
    assert rig.board.view()["calibration"] == ["ready", "ready"]
    rig.started[-1].code = 0
    rig.board.poll()
    rig.board.open(["b", "a"])  # cámaras cambiadas de lugar: los puntos no sirven
    assert rig.board.view()["calibration"] == ["unknown", "unknown"]


def test_calibrating_right_before_closing_counts(rig):
    rig.board.open(["a"])
    rig.calibrate(calibration="t1")
    rig.started[0].code = 0
    rig.board.poll()
    rig.board.open(["a"])
    assert rig.board.view()["calibration"] == ["ready"]


@pytest.mark.parametrize("text", ["no es json", "[]", '{"cameras": 3}', '{"cameras": ["a"], "calibrated": 1}'])
def test_broken_files_do_not_stop_the_app(rig, text):
    rig.memory.parent.mkdir()
    rig.memory.write_text(text)
    rig.folder.joinpath("settings.local.toml").write_text("[calibration")
    board = rig.make()
    board.open(["a"])
    assert board.view()["calibration"] == ["missing"]


@pytest.mark.parametrize("ids", [[], ["a", "b", "c"], ["a", "a"], [0], "ab", None, [""]])
def test_bad_choices(rig, ids):
    with pytest.raises(ValueError):
        rig.board.open(ids)
    assert rig.started == []


def test_window_opens_each_camera_by_identity(monkeypatch):
    listed, opened = [Camera("z", "Mac", "mac")], []
    monkeypatch.setattr(scoring_window.devices, "list_cameras", lambda: listed)

    class Real:
        def __init__(self, *args):
            self.args, self.ok = args, False

        def read(self):
            return self.ok, None

    capture = scoring_window.by_identity(["a", "z"], Real, opened.append)
    mac = capture(1, 1200)
    assert mac.args == (0, 1200)
    assert capture(0, 1200).args == ()  # el iPhone no está: cerrada, nunca la de la Mac
    listed.insert(0, Camera("a", "iPhone", "iphone"))
    assert (capture(0, 1200).args, capture(1, 1200).args) == ((0, 1200), (1, 1200))
    mac.read()
    assert opened == []
    mac._camera.ok = True
    assert mac.read() == (True, None) and opened == [1]  # la cámara 2 ya da imagen


def test_calibration_starts_by_itself_only_if_needed(rig):
    rig.board.open(["a", "b"])
    assert rig.started[0].keys == CALIBRATE
    rig.calibrate(calibration="t1", calibration_2="t2")
    rig.started[0].code = 0
    rig.board.poll()
    rig.board.open(["a", "b"])
    assert rig.started[1].keys == ""
    rig.board.press("rr")
    assert rig.started[1].keys == "rr"
    rig.started[1].code = 0
    rig.board.press("n")  # se cerró justo ahora
    assert rig.events[-1][0] == "board_keys_failed"
    rig.board.poll()
    rig.board.press("n")


def test_an_unfinished_calibration_is_known_and_can_be_left(rig):
    rig.calibrate(calibration="t1", calibration_2="t2")
    rig.board.open(["a", "b"])  # no se sabe de qué cámara eran los puntos
    assert rig.board.view()["calibrating"]
    rig.calibrate(calibration="t3", calibration_2="t2")
    rig.board.poll()
    assert rig.board.view()["calibrating"]  # falta la segunda
    rig.calibrate(calibration="t3", calibration_2="t4")
    rig.board.poll()
    assert not rig.board.view()["calibrating"]
    rig.board.press(CALIBRATE)
    assert rig.board.view()["calibrating"]
    rig.board.press(CANCEL)
    assert not rig.board.view()["calibrating"]
    rig.board.press(CALIBRATE)
    rig.started[0].code = 0
    rig.board.poll()
    assert not rig.board.view()["calibrating"]


def test_leaving_the_calibration_before_it_starts():
    keys = Keys(1, clock=lambda: 0.0)
    for k in "k\x1bn":
        keys.push(k)
    assert [keys.next(), keys.next(), keys.next()] == ["\x1b", "n", None]  # sin imagen, `k` detenía a las demás


def test_remembers_the_arm_camera(rig):
    rig.board.remember_arm("mac")
    assert rig.make().arm == "mac"


def test_keys_reach_the_window():
    now = [0.0]
    keys = Keys(2, clock=lambda: now[0])
    pressed, fronts = [-1], []
    wait = with_keys(lambda *a: pressed[0], keys, lambda: fronts.append(1))
    for k in "kn":
        keys.push(k)
    assert wait(1) == -1  # las cámaras aún no dan imagen
    keys.saw(0)
    now[0] = 19.0
    assert wait(1) == -1
    keys.saw(1)
    assert wait(1) == -1
    now[0] = 21.1
    pressed[0] = 27
    assert wait(1) == 27  # lo que pulsa la persona va primero
    pressed[0] = -1
    assert [wait(1), wait(1), wait(1)] == [ord("k"), ord("n"), -1] and fronts == [1]


def test_calibration_does_not_wait_forever_for_a_missing_camera():
    now = [0.0]
    keys = Keys(2, clock=lambda: now[0])
    keys.push("k")
    now[0] = 30.0
    assert keys.next() is None  # ninguna da imagen: no hay qué calibrar
    keys.saw(0)
    assert keys.next() == "k"
