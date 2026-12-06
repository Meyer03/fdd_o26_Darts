"""Cableado de los dardos de `scoring/` en la app, con un lector falso y los fakes de `test_app_smoke`."""

import numpy as np
import pytest

from coach.app import App
from coach.impacts import DartFeed
from coach.logs import Session
from coach.types import Impact
from coach.config import load_config
from test_app_smoke import (
    CONFIG_PATH,
    RULES_PATH,
    FakeCapture,
    FakeClock,
    FakeDisplay,
    FakePose,
    SpySession,
    events,
    read_lines,
)

SPACE_T = 1000  # el pico manual cae en el último frame de la ventana: t_release = 1000


class FakeFeed:
    def __init__(self):
        self.state = "following"
        self.session_changes: list[dict] = []
        self.next: tuple[list, list, list] = ([], [], [])
        self.raises = False
        self.polls = 0

    def poll(self):
        self.polls += 1
        if self.raises:
            raise RuntimeError("lector roto")
        out, self.next = self.next, ([], [], [])
        return out


def dart(throw_id="s-0001", t=1500, player="jugador_1", source="detected", x=0.0, y=103.0) -> Impact:
    return Impact(throw_id, player, t, x, y, source, "T20", 60, 0.9)


@pytest.fixture
def irig(tmp_path):
    cfg = load_config(CONFIG_PATH)
    record: list = []
    clock = FakeClock(0)
    session = SpySession(Session(tmp_path / "logs", CONFIG_PATH, RULES_PATH), record)
    capture, pose, display = FakeCapture(), FakePose(clock), FakeDisplay(record, clock)
    feed = FakeFeed()
    app = App(cfg, session=session, capture=capture, pose=pose, display=display, clock=clock,
              sleep=lambda s: None, dart_feed=feed)

    class Rig:
        pass

    r = Rig()
    r.cfg, r.record, r.clock, r.session, r.capture = cfg, record, clock, session, capture
    r.display, r.app, r.feed, r.dir = display, app, feed, session.dir

    def frame_step(t):
        clock.t = t
        capture.frames.append((np.zeros((720, 1280, 3), dtype=np.uint8), t))
        return app.step()

    def throw():
        """Lanzamiento manual con t_release = 1000; deja el reloj en 1000 + 7 (render)."""
        app.start()
        frame_step(900)
        display.keys.append("space")
        frame_step(SPACE_T)

    r.frame_step, r.throw = frame_step, throw
    yield r
    session._s.close()


def impact_lines(rig):
    return [r for r in events(rig, "throws") if r["event"] == "throw_impact"]


def test_dart_in_window_draws_once_then_logs(irig):
    irig.throw()
    irig.feed.next = ([dart()], [], [])
    irig.clock.t = 2000
    irig.app.step()
    irig.app.step()  # el mismo dardo no se dibuja otra vez
    irig.app.shutdown("test")
    draws = [r for r in irig.record if r[0] == "add_impact"]
    assert len(draws) == 1
    (line,) = impact_lines(irig)
    assert line["throw_id"].endswith("-0001") and line["scoring_throw_id"] == "s-0001"
    assert line["impact"]["sector"] == "T20" and line["dt_ms"] == 500 and line["drawn"] is True
    assert line["usable_for_reference"] is True and line["distance_to_target_mm"] == pytest.approx(0.0)
    assert line["reason"] is None
    # Dibujo antes que log.
    i_draw = irig.record.index(draws[0])
    i_log = irig.record.index(("emit", "throws", "throw_impact"))
    assert i_draw < i_log


def test_segment_center_dart_logged_not_drawn(irig):
    irig.throw()
    irig.feed.next = ([dart(source="segment_center")], [], [])
    irig.clock.t = 2000
    irig.app.step()
    irig.app.shutdown("test")
    assert not [r for r in irig.record if r[0] == "add_impact"]
    (line,) = impact_lines(irig)
    assert line["drawn"] is False and line["usable_for_reference"] is False


def test_dart_outside_window_is_unmatched(irig):
    irig.throw()
    irig.feed.next = ([dart(t=9000)], [], [])
    irig.clock.t = 12000
    irig.app.step()
    irig.app.shutdown("test")
    (u,) = [r for r in events(irig) if r["event"] == "impact_unmatched"]
    assert u["scoring_throw_id"] == "s-0001" and u["age_ms"] == 3000 and u["sector"] == "T20"
    assert not [r for r in irig.record if r[0] == "add_impact"]
    assert [r["reason"] for r in impact_lines(irig)] == ["window_expired"]  # y el lanzamiento queda sin impacto


def test_undo_of_matched_dart_logs_null_without_touching_panel(irig):
    irig.throw()
    irig.feed.next = ([dart()], [], [])
    irig.clock.t = 2000
    irig.app.step()
    n_panel = len([r for r in irig.record if r[0] != "emit"])
    irig.feed.next = ([], ["s-0001"], [])
    irig.clock.t = 2200
    irig.app.step()
    assert len([r for r in irig.record if r[0] != "emit"]) == n_panel  # ni show_* ni add_impact
    irig.app.shutdown("test")
    lines = impact_lines(irig)
    assert [l["impact"] is None for l in lines] == [False, True]
    assert lines[1]["reason"] == "undone" and lines[1]["scoring_throw_id"] is None
    (u,) = [r for r in events(irig) if r["event"] == "impact_undone"]
    assert u["matched"] is True and u["scoring_throw_id"] == "s-0001" and u["throw_id"].endswith("-0001")


def test_player_mismatch_logged(irig):
    irig.throw()
    irig.feed.next = ([dart(player="jugador_2")], [], [])
    irig.clock.t = 2000
    irig.app.step()
    irig.app.shutdown("test")
    (m,) = [r for r in events(irig) if r["event"] == "player_mismatch"]
    assert (m["player_id"], m["scoring_player"], m["scoring_throw_id"]) == ("jugador_1", "jugador_2", "s-0001")
    assert len(impact_lines(irig)) == 1


def test_session_change_and_rejected_lines_logged(irig):
    irig.app.start()
    irig.feed.session_changes = [{"from": None, "to": "s1", "darts_path": "/x/darts.jsonl"}]
    irig.feed.next = ([], [], ["línea 2: no es JSON UTF-8 válido"])
    irig.clock.t = 100
    irig.app.step()
    irig.app.shutdown("test")
    diag = events(irig)
    (c,) = [r for r in diag if r["event"] == "scoring_session_changed"]
    assert (c["from"], c["to"], c["darts_path"]) == (None, "s1", "/x/darts.jsonl")
    (rej,) = [r for r in diag if r["event"] == "impact_line_rejected"]
    assert "línea 2" in rej["reason"]


def test_no_feed_still_registers_throws_and_reader_off(irig):
    app = irig.app
    app._dart_feed = None  # noqa: SLF001
    irig.throw()
    irig.clock.t = 7000
    app.step()
    irig.app.shutdown("test")
    assert [r["event"] for r in events(irig, "throws")][0] == "throw"
    s = [r for r in events(irig) if r["event"] == "perf_summary"]
    assert s and s[0]["impacts_reader"] == "off"


def test_real_feed_without_pointer_reports_state(tmp_path):
    cfg = load_config(CONFIG_PATH)
    clock, record = FakeClock(0), []
    session = SpySession(Session(tmp_path / "logs", CONFIG_PATH, RULES_PATH), record)
    feed = DartFeed(tmp_path / "no_existe.json", clock=clock)
    app = App(cfg, session=session, capture=FakeCapture(), pose=FakePose(clock), display=FakeDisplay(record, clock),
              clock=clock, sleep=lambda s: None, dart_feed=feed)
    app.start()
    for t in range(0, 7000, 1000):
        clock.t = t
        app.step()
    app.shutdown("test")
    summaries = [r for r in read_lines(session.dir / "diagnostics.jsonl") if r["event"] == "perf_summary"]
    assert summaries and summaries[0]["impacts_reader"] == "no_pointer"


def test_reader_exception_logged_and_loop_continues(irig):
    irig.app.start()
    irig.feed.raises = True
    irig.clock.t = 200
    assert irig.app.step() is True
    irig.feed.raises = False
    irig.display.keys.append("space")
    irig.frame_step(1000)
    irig.app.shutdown("test")
    assert [r["event"] for r in events(irig)].count("impacts_exception") == 1
    assert [r for r in events(irig, "throws") if r["event"] == "throw"]


def test_poll_ms_respected(irig):
    irig.app.start()
    interval = irig.cfg["impacts"]["poll_ms"]
    irig.clock.t = 1000
    irig.app.step()
    irig.clock.t = 1000 + interval - 1
    irig.app.step()
    assert irig.feed.polls == 1
    irig.clock.t = 1000 + interval
    irig.app.step()
    assert irig.feed.polls == 2
    irig.app.shutdown("test")


def test_display_add_impact_failure_does_not_stop(irig):
    irig.throw()

    def boom(impact):
        raise RuntimeError("panel roto")

    irig.display.add_impact = boom
    irig.feed.next = ([dart()], [], [])
    irig.clock.t = 2000
    assert irig.app.step() is True
    irig.app.shutdown("test")
    (line,) = impact_lines(irig)
    assert line["drawn"] is False and line["scoring_throw_id"] == "s-0001"
    assert "impacts_exception" in [r["event"] for r in events(irig)]


def test_shutdown_closes_open_throw_before_app_stop(irig):
    irig.throw()
    irig.app.shutdown("test")
    (line,) = impact_lines(irig)
    assert line["reason"] == "shutdown" and line["impact"] is None
    emits = [r[2] for r in irig.record if r[0] == "emit"]
    assert emits.index("throw_impact") < emits.index("app_stop")


def test_dart_before_throw_waits_and_matches(irig):
    irig.app.start()
    irig.feed.next = ([dart(t=1500)], [], [])
    irig.clock.t = 800
    irig.app.step()  # el dardo llega antes de que exista el lanzamiento
    irig.frame_step(900)
    irig.display.keys.append("space")
    irig.frame_step(SPACE_T)
    irig.clock.t = 1700
    irig.app.step()
    irig.app.shutdown("test")
    assert len([r for r in irig.record if r[0] == "add_impact"]) == 1


# --- Ronda 1 ---


def test_add_impact_called_once_across_undo_and_new_dart(irig):
    irig.throw()
    irig.feed.next = ([dart("a", t=1500)], [], [])
    irig.clock.t = 2000
    irig.app.step()
    irig.feed.next = ([], ["a"], [])
    irig.clock.t = 2100
    irig.app.step()
    irig.feed.next = ([dart("b", t=1600)], [], [])
    irig.clock.t = 2200
    irig.app.step()
    irig.app.shutdown("test")
    assert len([r for r in irig.record if r[0] == "add_impact"]) == 1
    assert [l["drawn"] for l in impact_lines(irig) if l["impact"]] == [True, False]


def test_reader_failure_does_not_stop_matcher_expiry(irig):
    irig.throw()
    irig.feed.raises = True
    irig.clock.t = 5000  # pasada la ventana (1000 + 2500)
    irig.app.step()
    irig.app.shutdown("test")
    assert [l["reason"] for l in impact_lines(irig)] == ["window_expired"]
    assert "impacts_exception" in [r["event"] for r in events(irig)]


def test_rejected_lines_capped_per_poll(irig):
    irig.app.start()
    irig.feed.next = ([], [], [f"línea {n}: mala" for n in range(50)])
    irig.clock.t = 200
    irig.app.step()
    irig.app.shutdown("test")
    diag = events(irig)
    assert len([r for r in diag if r["event"] == "impact_line_rejected"]) == 20
    (omitted,) = [r for r in diag if r["event"] == "impact_lines_rejected_omitted"]
    assert omitted["count"] == 30


def test_rejected_lines_at_cap_have_no_omitted_line(irig):
    irig.app.start()
    irig.feed.next = ([], [], [f"línea {n}: mala" for n in range(20)])
    irig.clock.t = 200
    irig.app.step()
    irig.app.shutdown("test")
    assert not [r for r in events(irig) if r["event"] == "impact_lines_rejected_omitted"]


def test_unmatched_uses_scoring_throw_id_key(irig):
    irig.app.start()
    irig.feed.next = ([dart("zz", t=100)], [], [])
    irig.clock.t = 5000
    irig.app.step()
    irig.app.shutdown("test")
    (u,) = [r for r in events(irig) if r["event"] == "impact_unmatched"]
    assert u["scoring_throw_id"] == "zz" and "throw_id" not in u and u["age_ms"] == 4900


def test_app_stop_counts_impact_exceptions(irig):
    irig.app.start()
    irig.feed.raises = True
    for t in (200, 300, 400):
        irig.clock.t = t
        irig.app.step()
    irig.app.shutdown("test")
    (stop,) = [r for r in events(irig) if r["event"] == "app_stop"]
    assert stop["impact_exceptions_total"] == 3 and stop["impact_exceptions_suppressed"] == 2
