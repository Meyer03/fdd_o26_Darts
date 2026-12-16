"""Un clip a la vez: estado, reintentos, fallos, archivos temporales y logs."""

import json
import threading

import pytest

from dartapp.config import resolve_path
from dartapp.logs import Session
from dartapp.rules import load_rules
from dartapp.service import Busy, Service
from dartapp.video import ClipProblem
from synthetic import idle_sequence
from test_throws import APP, CFG, three_throws

CONFIG = APP / "config.toml"
RULES_PATH = resolve_path(CONFIG, CFG["coach"]["rules"])
ROUND = three_throws()[0]
STILL = idle_sequence(30, sway_deg=0, jitter_px=1.0)


class Rig:
    """Servicio real con un lector de video falso: `self.result` son los frames o la excepción a lanzar."""

    def __init__(self, tmp_path):
        self.tmp = tmp_path
        self.session = Session(tmp_path / "logs", CONFIG, RULES_PATH)
        self.floor_path = tmp_path / "baselines" / "noise_floor.json"
        self.result = ROUND
        self.reads = 0
        self.service = Service(CFG, load_rules(RULES_PATH), self.session, self.floor_path, self.read)

    def read(self, path, on_progress):
        assert path.is_file()
        self.reads += 1
        on_progress(0.5)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result

    def clip(self, name="clip"):
        path = self.tmp / f"{name}.subida"
        path.write_bytes(b"video")
        return path

    def send(self, clip_id, kind="round"):
        path = self.clip(clip_id)
        accepted = self.service.submit(clip_id, kind, path)
        self.service.run_once(0)
        return accepted, path

    def lines(self, stream):
        assert self.session.drain()
        path = self.session.dir / f"{stream}.jsonl"
        return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


@pytest.fixture
def rig(tmp_path):
    r = Rig(tmp_path)
    yield r
    r.session.close()


def test_initial_state(rig):
    s = rig.service.state()
    assert (s["job"], s["round"], s["floor_ready"], s["training"]["mode"]) == (None, None, False, None)


def test_round_flow(rig):
    rig.service.start("routine")
    rig.service.submit("a", "round", rig.clip())
    queued = rig.service.state()
    assert queued["job"]["status"] == "queued" and queued["round"] is None
    assert rig.service.run_once(0)
    s = rig.service.state()
    assert (s["job"]["clip_id"], s["job"]["status"], s["job"]["progress"]) == ("a", "done", 1.0)
    assert s["training"]["pending_round_id"] == "a"
    assert (s["round"]["round_id"], s["round"]["number"], s["round"]["target"]) == ("a", 1, "T20")
    assert len(s["round"]["throws"]) == 3 and len(s["round"]["trace"]) == len(ROUND)
    assert set(s["round"]["throws"][0]) == {"ok", "reason", "metrics", "start_ms", "end_ms", "figure"}
    assert s["round"]["advice"]["kind"] == "no_floor"
    assert s["revision"] > queued["revision"]
    json.dumps(s, allow_nan=False)
    assert not rig.service.run_once(0)


def test_progress_is_visible_while_analyzing(rig):
    rig.service.start("free")
    seen = []
    rig.service._read = lambda path, on_progress: (on_progress(0.25), seen.append(rig.service.state()["job"]), ROUND)[2]
    rig.send("a")
    assert (seen[0]["status"], seen[0]["progress"]) == ("analyzing", 0.25)


def test_round_keeps_its_target_after_hits(rig):
    rig.service.start("routine")
    rig.send("a")
    rig.service.set_hits("a", 2)
    s = rig.service.state()
    assert (s["training"]["round_number"], s["round"]["number"], s["round"]["target"]) == (2, 1, "T20")


def test_same_clip_twice_counts_once(rig):
    rig.service.start("free")
    assert rig.send("a")[0]
    accepted, path = rig.send("a")
    assert not accepted and not path.exists()
    assert rig.reads == 1 and rig.service.state()["training"]["round_number"] == 1


def test_same_clip_while_queued_is_not_busy(rig):
    rig.service.start("free")
    rig.service.submit("a", "round", rig.clip("uno"))
    assert not rig.service.submit("a", "round", rig.clip("dos"))
    assert rig.service.run_once(0) and not rig.service.run_once(0)


def test_failed_clip_can_be_retried(rig):
    rig.service.start("free")
    rig.result = RuntimeError("se rompió")
    rig.send("a")
    assert rig.service.state()["job"]["status"] == "failed"
    rig.result = ROUND
    assert rig.send("a")[0]
    assert rig.service.state()["job"]["status"] == "done"


def test_busy(rig):
    rig.service.start("routine")
    rig.service.submit("a", "round", rig.clip("a"))
    with pytest.raises(Busy):
        rig.service.submit("b", "round", rig.clip("b"))
    with pytest.raises(Busy):
        rig.service.start("free")


def test_round_needs_a_mode(rig):
    with pytest.raises(ValueError):
        rig.service.submit("a", "round", rig.clip())
    with pytest.raises(ValueError):
        rig.service.submit("a", "otra", rig.clip())


def test_round_after_finished_routine_is_refused_before_analyzing(rig):
    rig.service.start("routine")
    for n in range(9):
        rig.send(f"r{n}")
        rig.service.set_hits(f"r{n}", 1)
    with pytest.raises(ValueError):
        rig.service.submit("extra", "round", rig.clip())


def test_clip_problem_is_message(rig):
    rig.service.start("routine")
    rig.result = ClipProblem("No te veo en el video.")
    _, path = rig.send("a")
    s = rig.service.state()
    assert (s["job"]["status"], s["job"]["message"]) == ("failed", "No te veo en el video.")
    assert s["training"]["pending_round_id"] is None and not path.exists()
    rig.result = ROUND
    rig.send("b")
    assert rig.service.state()["job"]["status"] == "done"


def test_unexpected_exception(rig):
    rig.service.start("routine")
    rig.result = RuntimeError("se rompió algo interno")
    _, path = rig.send("a")
    job = rig.service.state()["job"]
    assert (job["status"], job["message"]) == ("failed", "No pude analizar el clip. Intenta de nuevo.")
    assert not path.exists()
    (line,) = [x for x in rig.lines("diagnostics") if x["event"] == "clip_failed"]
    assert "RuntimeError: se rompió algo interno" in line["traceback"]


def test_temp_file_removed(rig):
    rig.service.start("free")
    assert not rig.send("a")[1].exists()


def test_floor_job(rig):
    rig.result = STILL
    rig.send("f", "floor")
    s = rig.service.state()
    assert s["job"]["status"] == "done" and s["floor_ready"] and s["training"]["mode"] is None
    assert rig.floor_path.is_file()
    rig.service.start("free")
    rig.result = ROUND
    rig.send("a")
    assert rig.service.state()["round"]["advice"]["kind"] == "none"


def test_bad_floor_keeps_the_old_one(rig):
    rig.result = STILL
    rig.send("f", "floor")
    before = rig.floor_path.read_text()
    rig.result = ROUND
    rig.send("g", "floor")
    assert rig.service.state()["job"]["status"] == "failed"
    assert rig.service.state()["floor_ready"] and rig.floor_path.read_text() == before


def test_start_clears_last_round(rig):
    rig.service.start("free")
    rig.send("a")
    rig.service.start("routine")
    assert rig.service.state()["round"] is None


def test_logs(rig):
    rig.service.start("routine")
    rig.send("a")
    rig.service.set_hits("a", 2)
    throws = [x for x in rig.lines("throws") if x["event"] == "throw"]
    assert [t["throw_id"] for t in throws] == ["a-1", "a-2", "a-3"]
    t = throws[0]
    assert (t["round_id"], t["player_id"], t["target"]) == ("a", "jugador_1", "T20")
    assert (t["width"], t["height"]) == (1280, 720)
    assert len(t["frames"][0]["landmarks"]) == 33
    assert {"config_hash", "rules_hash", "peak_index", "phases", "gate", "metrics", "noise_floor", "rules", "advice"} <= set(t)
    (hits,) = [x for x in rig.lines("throws") if x["event"] == "round_hits"]
    assert (hits["round_id"], hits["target"], hits["hits"]) == ("a", "T20", 2)
    diag = {x["event"]: x for x in rig.lines("diagnostics")}
    assert diag["clip_received"]["bytes"] == 5
    assert diag["clip_analyzed"]["throws_found"] == 3 and diag["clip_analyzed"]["frames"] == len(ROUND)
    assert diag["clip_analyzed"]["analysis_ms"] >= 0
    assert diag["training_started"]["mode"] == "routine"


def test_state_from_other_thread_during_analysis(rig):
    rig.service.start("free")
    inside, go = threading.Event(), threading.Event()

    def slow(path, on_progress):
        inside.set()
        assert go.wait(5)
        return ROUND

    rig.service._read = slow
    rig.service.submit("a", "round", rig.clip())
    worker = threading.Thread(target=rig.service.run_once, args=(0,))
    worker.start()
    assert inside.wait(5)
    assert rig.service.state()["job"]["status"] == "analyzing"  # no se bloquea
    go.set()
    worker.join(5)
    assert rig.service.state()["job"]["status"] == "done"
