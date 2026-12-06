"""Dardos de `scoring/`: `DartFeed`, funciones puras, `ImpactMatcher` y `scripts/fake_darts.py`."""

import importlib.util
import json
import math
import random
from datetime import datetime
from pathlib import Path

import pytest

from coach.impacts import (
    SEGMENTS,
    DartFeed,
    ImpactMatcher,
    distance_to_target,
    match_impact,
    usable_for_reference,
)
from coach.types import Impact

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "fake_darts.py"
SPEC = importlib.util.spec_from_file_location("fake_darts", SCRIPT)
fake_darts = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fake_darts)

# Línea literal de `docs/2026-12-03-formato-eventos-dardos.md`.
CONTRACT_LINE = (
    '{"schema_version": 1, "session_id": "20261203-181500", "ts": "2026-12-03T18:16:02.412-06:00", '
    '"t_mono_ms": 812350, "event": "dart_scored", "throw_id": "20261203-181500-0001", "player": "jugador_1", '
    '"turn": 1, "dart_number": 1, "board_x_mm": 0.0, "board_y_mm": 103.0, "position_source": "segment_center", '
    '"sector": "T20", "segment": 20, "multiplier": 3, "points": 60, "remaining_after": 441, "bust": false, '
    '"checkout": false, "turn_over": false, "confidence": null, "origin": "manual", "detected_t_mono_ms": 812345}'
)


def scored(throw_id="s-0001", t=1000, source="detected", x=0.0, y=103.0, player="jugador_1", **over):
    d = {
        "schema_version": 1, "session_id": "s", "ts": "x", "t_mono_ms": t, "event": "dart_scored",
        "throw_id": throw_id, "player": player, "board_x_mm": x, "board_y_mm": y, "position_source": source,
        "sector": "T20", "points": 60, "confidence": 0.9, "detected_t_mono_ms": t,
    }
    d.update(over)
    return {k: v for k, v in d.items() if v is not ...}


def impact(throw_id="s-0001", t=1000, source="detected", x=0.0, y=103.0, player="jugador_1") -> Impact:
    return Impact(throw_id, player, t, x, y, source, "T20", 60, 0.9)


class Files:
    """Carpeta de `scoring/` falsa en tmp_path: puntero + darts.jsonl."""

    def __init__(self, root: Path):
        self.root = root
        self.pointer = root / "current_session.json"

    def point_to(self, sid="s1", name="darts.jsonl") -> Path:
        darts = self.root / sid / name
        darts.parent.mkdir(parents=True, exist_ok=True)
        self.pointer.write_text(
            json.dumps({"schema_version": 1, "session_id": sid, "darts_path": str(darts), "started_at": "x"}),
            encoding="utf-8",
        )
        return darts


def write(path: Path, *lines, raw: bytes = b""):
    with open(path, "ab") as f:
        for line in lines:
            f.write((line if isinstance(line, str) else json.dumps(line)).encode() + b"\n")
        f.write(raw)


@pytest.fixture
def files(tmp_path):
    return Files(tmp_path)


class Clock:
    def __init__(self):
        self.t = 0

    def __call__(self):
        return self.t


# --- DartFeed ---


def test_missing_pointer_returns_empty(files):
    feed = DartFeed(files.pointer)
    assert feed.poll() == ([], [], [])
    assert feed.state == "no_pointer" and feed.session_id is None


def test_pointer_without_darts_file_returns_empty(files):
    files.point_to()
    feed = DartFeed(files.pointer)
    assert feed.poll() == ([], [], [])
    assert feed.state == "no_file"


def test_contract_line_parses_to_impact(files):
    write(files.point_to(), CONTRACT_LINE)
    impacts, undone, rejected = DartFeed(files.pointer).poll()
    assert impacts == [Impact("20261203-181500-0001", "jugador_1", 812345, 0.0, 103.0, "segment_center", "T20", 60, None)]
    assert undone == [] and rejected == []


def test_partial_line_waits_for_newline(files):
    darts = files.point_to()
    feed = DartFeed(files.pointer)
    line = json.dumps(scored()).encode()
    write(darts, raw=line[:30])
    assert feed.poll() == ([], [], [])
    write(darts, raw=line[30:] + b"\n")
    impacts, _, rejected = feed.poll()
    assert [i.throw_id for i in impacts] == ["s-0001"] and rejected == []


def test_invalid_json_rejected_and_reported(files):
    write(files.point_to(), "{no es json", scored())
    impacts, _, rejected = DartFeed(files.pointer).poll()
    assert len(impacts) == 1
    assert len(rejected) == 1 and "línea 1" in rejected[0]


def test_wrong_schema_version_rejected(files):
    write(files.point_to(), scored(schema_version=2), scored(throw_id="s-0002", schema_version=True))
    impacts, _, rejected = DartFeed(files.pointer).poll()
    assert impacts == [] and len(rejected) == 2 and all("schema_version" in r for r in rejected)


def test_unknown_event_ignored(files):
    ev = {"schema_version": 1, "session_id": "s", "ts": "x", "t_mono_ms": 1}
    write(
        files.point_to(),
        {**ev, "event": "game_started", "players": ["jugador_1"], "start_score": 501},
        {**ev, "event": "turn_ended", "player": "jugador_1", "turn": 1},
        {**ev, "event": "game_won", "player": "jugador_1", "turn": 2},
        {**ev, "event": "algo_nuevo"},
    )
    assert DartFeed(files.pointer).poll() == ([], [], [])


def test_session_change_reopens_from_start(files):
    write(files.point_to("s1"), scored("s1-0001"))
    clock = Clock()
    feed = DartFeed(files.pointer, pointer_poll_ms=1000, clock=clock)
    impacts, _, _ = feed.poll()
    assert [i.throw_id for i in impacts] == ["s1-0001"]
    assert feed.session_changes == [{"from": None, "to": "s1", "darts_path": str(files.root / "s1" / "darts.jsonl")}]
    write(files.point_to("s2"), scored("s2-0001"), scored("s2-0002"))
    clock.t = 1000
    impacts, _, _ = feed.poll()
    assert [i.throw_id for i in impacts] == ["s2-0001", "s2-0002"]
    assert feed.session_changes[0]["from"] == "s1" and feed.session_changes[0]["to"] == "s2"
    assert feed.poll()[0] == [] and feed.session_changes == []


def test_dart_undone_reported(files):
    darts = files.point_to()
    write(darts, scored(), {"schema_version": 1, "event": "dart_undone", "throw_id": "s-0001", "player": "jugador_1"})
    impacts, undone, rejected = DartFeed(files.pointer).poll()
    assert len(impacts) == 1 and undone == ["s-0001"] and rejected == []


def test_invalid_pointer_reported_once(files):
    files.pointer.write_text("{roto", encoding="utf-8")
    clock = Clock()
    feed = DartFeed(files.pointer, pointer_poll_ms=10, clock=clock)
    _, _, r1 = feed.poll()
    clock.t = 20
    _, _, r2 = feed.poll()
    assert len(r1) == 1 and r2 == [] and feed.state == "no_pointer"
    files.pointer.write_text('{"schema_version": 1, "session_id": 5}', encoding="utf-8")
    clock.t = 40
    assert len(feed.poll()[2]) == 1  # motivo distinto: se informa otra vez


def test_darts_file_disappears_and_truncation(files):
    darts = files.point_to()
    write(darts, scored(), scored(throw_id="s-0002"))
    feed = DartFeed(files.pointer)
    assert len(feed.poll()[0]) == 2 and feed.state == "following"
    darts.unlink()
    assert feed.poll() == ([], [], ["darts.jsonl ilegible: FileNotFoundError"])
    assert feed.state == "no_file"
    assert feed.poll() == ([], [], [])  # no se repite
    write(darts, scored(throw_id="s-0009"))  # recreado más corto que el offset anterior
    impacts, _, rejected = feed.poll()
    assert [i.throw_id for i in impacts] == ["s-0009"] and len(rejected) == 1 and "truncado" in rejected[0]
    assert feed.state == "following"


def test_truncated_file_rereads_from_start(files):
    darts = files.point_to()
    write(darts, scored(), scored(throw_id="s-0002"))
    feed = DartFeed(files.pointer)
    feed.poll()
    darts.write_bytes(b"")
    write(darts, scored(throw_id="s-0003"))
    impacts, _, rejected = feed.poll()
    assert [i.throw_id for i in impacts] == ["s-0003"] and len(rejected) == 1 and "truncado" in rejected[0]


def test_offset_kept_between_polls(files):
    darts = files.point_to()
    write(darts, scored())
    feed = DartFeed(files.pointer)
    assert len(feed.poll()[0]) == 1
    assert feed.poll() == ([], [], [])
    write(darts, scored(throw_id="s-0002"))
    assert [i.throw_id for i in feed.poll()[0]] == ["s-0002"]


def test_non_utf8_and_blank_lines(files):
    darts = files.point_to()
    write(darts, raw=b"\xff\xfe{}\n\n   \n")
    write(darts, scored())
    impacts, _, rejected = DartFeed(files.pointer).poll()
    assert len(impacts) == 1 and len(rejected) == 1 and "línea 1" in rejected[0]


@pytest.mark.parametrize(
    "over, field",
    [
        ({"throw_id": ...}, "throw_id"),
        ({"player": 3}, "player"),
        ({"detected_t_mono_ms": "1"}, "detected_t_mono_ms"),
        ({"detected_t_mono_ms": True}, "detected_t_mono_ms"),
        ({"position_source": "raro"}, "position_source"),
        ({"sector": None}, "sector"),
        ({"points": 1.5}, "points"),
        ({"board_x_mm": "0"}, "board_x_mm"),
        ({"board_y_mm": ...}, "board_y_mm"),
        ({"confidence": True}, "confidence"),
    ],
)
def test_missing_or_wrong_field_rejected(files, over, field):
    write(files.point_to(), scored(**over))
    impacts, _, rejected = DartFeed(files.pointer).poll()
    assert impacts == [] and len(rejected) == 1 and field in rejected[0]


def test_dart_without_position_is_valid(files):
    write(files.point_to(), scored(x=None, y=None, source="none", confidence=None))
    (i,), _, _ = DartFeed(files.pointer).poll()
    assert i.board_x_mm is None and i.position_source == "none" and i.confidence is None


def test_pointer_poll_ms_respected(files):
    darts = files.point_to("s1")
    write(darts, scored("s1-0001"))
    clock = Clock()
    feed = DartFeed(files.pointer, pointer_poll_ms=1000, clock=clock)
    feed.poll()
    write(files.point_to("s2"), scored("s2-0001"))
    clock.t = 500
    assert feed.poll() == ([], [], []) and feed.session_id == "s1"  # puntero aún sin releer
    write(darts, scored("s1-0002"))
    assert [i.throw_id for i in feed.poll()[0]] == ["s1-0002"]  # el archivo sí se sigue
    clock.t = 1000
    assert [i.throw_id for i in feed.poll()[0]] == ["s2-0001"] and feed.session_id == "s2"


def test_pointer_unreadable_does_not_raise(files):
    files.pointer.mkdir()  # leer un directorio da OSError
    feed = DartFeed(files.pointer)
    _, _, rejected = feed.poll()
    assert len(rejected) == 1 and feed.state == "no_pointer"


# --- funciones puras ---


def test_first_unused_in_window_wins():
    pending = [impact("a", 1200), impact("b", 1500), impact("c", 4000)]
    assert match_impact(1000, pending, set(), 100, 2500).throw_id == "a"
    assert match_impact(1000, pending, {"a"}, 100, 2500).throw_id == "b"
    assert match_impact(1000, pending, {"a", "b"}, 100, 2500) is None
    assert pending == [impact("a", 1200), impact("b", 1500), impact("c", 4000)]  # no modifica


def test_match_window_edges_included():
    assert match_impact(1000, [impact("a", 1100)], set(), 100, 2500) is not None
    assert match_impact(1000, [impact("a", 3500)], set(), 100, 2500) is not None
    assert match_impact(1000, [impact("a", 1099)], set(), 100, 2500) is None
    assert match_impact(1000, [impact("a", 3501)], set(), 100, 2500) is None


def test_impact_used_only_once():
    """Dos lanzamientos seguidos; el dardo tardío del primero no se asigna al segundo si cae fuera de su ventana."""
    late_of_first = [impact("a", 3400)]  # primer lanzamiento en 1000; segundo en 3600 (ventana 3700..6100)
    used: set[str] = set()
    first = match_impact(1000, late_of_first, used, 100, 2500)
    assert first.throw_id == "a"
    used.add("a")
    assert match_impact(3600, late_of_first, used, 100, 2500) is None
    assert match_impact(3600, late_of_first, set(), 100, 2500) is None  # ni sin marcarlo: fuera de ventana


def test_segment_center_not_usable_for_reference():
    sources = ["detected", "clicked"]
    assert usable_for_reference(impact(source="detected"), sources)
    assert usable_for_reference(impact(source="clicked"), sources)
    assert not usable_for_reference(impact(source="segment_center"), sources)
    assert not usable_for_reference(impact(source="none"), sources)


def test_distance_bull_zero():
    assert distance_to_target(impact(x=0.0, y=0.0), "bull") == 0.0
    assert distance_to_target(impact(x=3.0, y=4.0), "bull") == pytest.approx(5.0)


def test_t20_center_distance_zero():
    assert distance_to_target(impact(x=0.0, y=103.0), "T20") == pytest.approx(0.0, abs=1e-9)
    assert distance_to_target(impact(x=0.0, y=0.0), "T20") == pytest.approx(103.0)


def test_t19_angle_minus_108():
    assert SEGMENTS.index(19) == 11
    x, y = 103 * math.cos(math.radians(-108)), 103 * math.sin(math.radians(-108))
    assert (round(x, 2), round(y, 2)) == (-31.83, -97.96)  # a mano
    assert distance_to_target(impact(x=-31.83, y=-97.96), "T19") < 0.02
    assert distance_to_target(impact(x=0.0, y=103.0), "T19") == pytest.approx(
        math.hypot(31.83, 103 + 97.96), abs=0.02
    )


def test_distance_without_position_and_unknown_target():
    assert distance_to_target(impact(x=None, y=None, source="none"), "T20") is None
    with pytest.raises(ValueError):
        distance_to_target(impact(), "T5")
    with pytest.raises(ValueError):
        distance_to_target(impact(x=None, y=None), "T5")  # el objetivo se valida primero


# --- ImpactMatcher ---


def matcher(**kw):
    args = dict(min_ms=100, max_ms=2500, usable_sources=["detected", "clicked"], target="T20")
    args.update(kw)
    return ImpactMatcher(**args)


def kinds(events):
    return [e.kind for e in events]


def test_matcher_matches_by_detected_time_not_arrival():
    m = matcher()
    m.add_throw("c1", "jugador_1", 1000)
    m.add_darts([impact("a", 1800)])
    # La línea llega 2 s tarde (now=3000), pero su detected_t está en la ventana: empareja.
    (e,) = m.resolve(3000)
    assert e.kind == "matched" and e.throw_id == "c1" and e.impact.throw_id == "a" and e.dt_ms == 800


def test_matcher_matched_draw_flag_inside_window():
    m = matcher()
    m.add_throw("c1", "jugador_1", 1000)
    m.add_darts([impact("a", 1800)])
    (e,) = m.resolve(3000)
    assert e.draw is True and e.usable is True and e.distance_mm == pytest.approx(0.0)


def test_matcher_dart_before_throw_registered():
    m = matcher()
    m.add_darts([impact("a", 1800)])
    assert m.resolve(1850) == []  # aún sin lanzamiento y sin envejecer
    m.add_throw("c1", "jugador_1", 1000)
    assert kinds(m.resolve(1900)) == ["matched"]


def test_matcher_chronological_each_takes_first_unused():
    m = matcher()
    m.add_throw("c1", "jugador_1", 1000)
    m.add_throw("c2", "jugador_1", 2000)
    m.add_darts([impact("a", 2300), impact("b", 3000)])  # a cae en ambas ventanas; c1 primero
    events = m.resolve(3100)
    assert [(e.throw_id, e.impact.throw_id) for e in events] == [("c1", "a"), ("c2", "b")]


def test_matcher_dart_used_once():
    m = matcher()
    m.add_throw("c1", "jugador_1", 1000)
    m.add_throw("c2", "jugador_1", 1500)
    m.add_darts([impact("a", 1700)])
    events = m.resolve(1800)
    assert [(e.kind, e.throw_id) for e in events] == [("matched", "c1")]
    m.add_darts([impact("a", 1700)])  # duplicado de scoring: ignorado
    assert m.resolve(1900) == []


def test_matcher_throw_without_dart_expires_once_then_late_dart_matches():
    m = matcher()
    m.add_throw("c1", "jugador_1", 1000)
    assert m.resolve(3500) == []  # now == t + max: aún no
    (e,) = m.resolve(3501)
    assert (e.kind, e.throw_id, e.reason) == ("no_impact", "c1", "window_expired")
    assert m.resolve(4000) == []  # una sola vez
    m.add_darts([impact("a", 3000)])  # línea tardía con detected_t dentro de la ventana
    (e,) = m.resolve(9000)
    assert e.kind == "matched" and e.throw_id == "c1"
    assert e.draw is False  # fuera de la ventana de dibujo: se registra sin dibujar


def test_matcher_dart_without_throw_unmatched_once():
    m = matcher()
    m.add_darts([impact("a", 1000)])
    assert m.resolve(3500) == []
    (e,) = m.resolve(3501)
    assert e.kind == "unmatched" and e.impact.throw_id == "a" and e.age_ms == 2501
    assert m.resolve(5000) == []


def test_matcher_unmatched_tried_before_discard():
    m = matcher()
    m.add_throw("c1", "jugador_1", 1000)
    m.add_darts([impact("a", 3500)])
    assert kinds(m.resolve(6100)) == ["matched"]  # 6100-3500 > max, pero primero se empareja


def test_matcher_undo_pending():
    m = matcher()
    m.add_darts([impact("a", 1000)])
    m.undo(["a"])
    (e,) = m.resolve(1100)
    assert (e.kind, e.impact_id, e.matched) == ("undone", "a", False)
    m.add_throw("c1", "jugador_1", 800)
    assert kinds(m.resolve(1200)) == []  # el dardo deshecho no empareja


def test_matcher_undo_matched_reopens_throw():
    m = matcher()
    m.add_throw("c1", "jugador_1", 1000)
    m.add_darts([impact("a", 1500)])
    m.resolve(1600)
    m.undo(["a"])
    events = m.resolve(1700)
    assert [(e.kind, e.reason, e.throw_id) for e in events] == [("undone", None, "c1"), ("no_impact", "undone", "c1")]
    assert events[0].matched is True and events[0].impact_id == "a"
    assert m.resolve(9000) == []  # no vuelve a salir window_expired
    m.add_darts([impact("b", 1800)])
    (e,) = m.resolve(9100)
    assert e.kind == "matched" and e.throw_id == "c1" and e.impact.throw_id == "b"
    assert e.draw is False  # nunca se dibujan dos impactos para un lanzamiento (y ya fuera de ventana)


def test_matcher_undo_unknown_does_nothing():
    m = matcher()
    m.undo(["zzz"])
    assert m.resolve(1000) == []


def test_matcher_draw_only_last_usable_in_window_once():
    m = matcher()
    m.add_throw("c1", "jugador_1", 1000)
    m.add_throw("c2", "jugador_1", 1200)
    m.add_darts([impact("a", 1500)])  # c1 lo toma, pero no es el último lanzamiento
    (e,) = m.resolve(1600)
    assert e.throw_id == "c1" and e.draw is False
    m.add_darts([impact("b", 1700, source="segment_center")])  # c2: no usable
    (e,) = m.resolve(1800)
    assert e.throw_id == "c2" and e.draw is False and e.usable is False
    m2 = matcher()
    m2.add_throw("c1", "jugador_1", 1000)
    m2.add_darts([impact("a", 1500, source="none", x=None, y=None)])
    (e,) = m2.resolve(1600)
    assert e.draw is False and e.distance_mm is None


def test_matcher_player_mismatch_still_matches():
    m = matcher()
    m.add_throw("c1", "jugador_1", 1000)
    m.add_darts([impact("a", 1500, player="jugador_2")])
    (e,) = m.resolve(1600)
    assert e.kind == "matched" and e.player_mismatch is True and e.player_id == "jugador_1"


def test_matcher_distance_and_dt_with_target():
    m = matcher(target="bull")
    m.add_throw("c1", "jugador_1", 1000)
    m.add_darts([impact("a", 1500, x=3.0, y=4.0)])
    (e,) = m.resolve(1600)
    assert e.dt_ms == 500 and e.distance_mm == pytest.approx(5.0)


def test_matcher_set_target_changes_distance_and_validates():
    m = matcher(target="T20")
    m.set_target("bull")
    m.add_throw("c1", "jugador_1", 1000)
    m.add_darts([impact("a", 1500, x=3.0, y=4.0)])
    (e,) = m.resolve(1600)
    assert e.distance_mm == pytest.approx(5.0)  # contra el bull, ya no contra T20
    with pytest.raises(ValueError):
        m.set_target("T5")
    m.add_throw("c2", "jugador_1", 5000)
    m.add_darts([impact("b", 5500, x=3.0, y=4.0)])
    (e,) = m.resolve(5600)
    assert e.distance_mm == pytest.approx(5.0)  # un objetivo desconocido no cambia el que había


def test_matcher_open_throws():
    m = matcher()
    m.add_throw("c1", "jugador_1", 1000)
    m.add_throw("c2", "jugador_1", 1100)
    m.add_darts([impact("a", 1500)])
    m.resolve(1600)  # c1 emparejado
    assert m.open_throws() == ["c2"]
    m.resolve(9000)  # c2 caduca: ya tiene resultado
    assert m.open_throws() == []


# --- fake_darts: ida y vuelta con DartFeed ---


def make_fake(tmp_path):
    clock = Clock()
    clock.t = 5000
    fake = fake_darts.FakeScoring(
        tmp_path / "logs",
        clock=clock,
        rng=random.Random(1),
        now=lambda: datetime(2026, 12, 3, 18, 15, 0).astimezone(),
    )
    return fake, clock


def test_fake_darts_roundtrip(tmp_path):
    fake, clock = make_fake(tmp_path)
    sid = fake.new_session()
    assert sid == "20261203-181500"
    pointer = json.loads((tmp_path / "logs" / "current_session.json").read_text())
    assert Path(pointer["darts_path"]).is_absolute() and pointer["session_id"] == sid
    feed = DartFeed(tmp_path / "logs" / "current_session.json")
    assert feed.poll() == ([], [], [])  # game_started se ignora
    assert feed.state == "following"
    fake.dart("t")
    clock.t = 6000
    fake.dart("s")
    fake.dart("m")
    fake.undo()
    impacts, undone, rejected = feed.poll()
    assert rejected == [] and undone == [f"{sid}-0003"]
    t, s, m = impacts
    assert (t.sector, t.position_source, t.detected_t_mono_ms) == ("T20", "detected", 5000)
    assert math.hypot(t.board_x_mm, t.board_y_mm - 103) < 15 and t.confidence is not None
    assert (s.sector, s.detected_t_mono_ms) == ("S20", 6000) and s.board_y_mm > 125
    assert (m.position_source, m.board_x_mm, m.board_y_mm, m.sector, m.points) == ("none", None, None, "0", 0)
    assert [i.throw_id for i in impacts] == [f"{sid}-000{n}" for n in (1, 2, 3)]


def test_fake_darts_new_session_always_distinct(tmp_path):
    fake, _ = make_fake(tmp_path)
    first = fake.new_session()
    second = fake.new_session()  # mismo segundo
    assert second != first and second == "20261203-181501"
    feed = DartFeed(tmp_path / "logs" / "current_session.json")
    feed.poll()
    assert feed.session_id == second
    assert fake.undo() is None  # sin dardos en la sesión nueva


def test_fake_darts_run_keys_from_pipe(tmp_path):
    fake, _ = make_fake(tmp_path)
    out: list[str] = []
    fake_darts.run_keys(fake, "tsmux\nq" + "t", out.append)
    lines = (fake.darts_path).read_text().splitlines()
    events = [json.loads(l)["event"] for l in lines]
    assert events == ["game_started", "dart_scored", "dart_scored", "dart_scored", "dart_undone"]
    assert len(out) == 4


def test_fake_darts_main_with_pipe(tmp_path, monkeypatch, capsys):
    import io

    monkeypatch.setattr("sys.stdin", io.StringIO("tuq"))
    assert fake_darts.main(["fake_darts.py", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / "current_session.json").exists()
    assert "deshecho" in capsys.readouterr().out


# --- Ronda 1 ---


def test_matcher_draw_window_edges():
    for now, expected in ((3500, True), (3501, False)):  # t_release + max_ms = 3500
        m = matcher()
        m.add_throw("c1", "jugador_1", 1000)
        m.add_darts([impact("a", 1500)])
        (e,) = m.resolve(now)
        assert e.draw is expected, now


def test_matcher_never_draws_twice_for_one_throw():
    """Emparejar (dibuja) -> deshacer -> dardo nuevo usable DENTRO de la ventana: no se dibuja otra vez."""
    m = matcher()
    m.add_throw("c1", "jugador_1", 1000)  # sigue siendo el último lanzamiento
    m.add_darts([impact("a", 1500)])
    (e,) = m.resolve(2000)
    assert e.draw is True
    m.undo(["a"])
    m.resolve(2100)
    m.add_darts([impact("b", 1600)])
    (e,) = m.resolve(2200)  # now <= 3500, usable, último lanzamiento
    assert e.kind == "matched" and e.impact.throw_id == "b" and e.draw is False


def test_matcher_duplicate_dart_not_reported_unmatched():
    m = matcher()
    m.add_throw("c1", "jugador_1", 1000)
    m.add_darts([impact("a", 1500)])
    m.resolve(1600)
    m.add_darts([impact("a", 1500)])  # entregado otra vez (relectura)
    assert m.resolve(1700) == []
    assert m.resolve(9000) == []  # al envejecer tampoco sale "unmatched" ni nada


def test_matcher_repeated_undo_reported_once():
    m = matcher()
    m.add_throw("c1", "jugador_1", 1000)
    m.add_darts([impact("a", 1500)])
    m.resolve(1600)
    m.undo(["a"])
    assert kinds(m.resolve(1700)) == ["undone", "no_impact"]
    m.undo(["a"])  # relectura desde el byte 0
    assert m.resolve(1800) == []
    m.add_darts([impact("p", 5000)])
    m.undo(["p"])
    assert kinds(m.resolve(5100)) == ["undone"]
    m.undo(["p"])
    assert m.resolve(5200) == []


def test_offset_never_rereads_over_many_rounds(files):
    darts = files.point_to()
    feed = DartFeed(files.pointer)
    seen: list[str] = []
    write(darts, scored("s-0001"), scored("s-0002"))
    seen += [i.throw_id for i in feed.poll()[0]]
    write(darts, scored("s-0003"))
    seen += [i.throw_id for i in feed.poll()[0]]
    assert feed.poll() == ([], [], [])  # sin nada nuevo
    write(darts, scored("s-0004"), scored("s-0005"), scored("s-0006"))
    seen += [i.throw_id for i in feed.poll()[0]]
    write(darts, scored("s-0007"))
    seen += [i.throw_id for i in feed.poll()[0]]
    assert seen == [f"s-000{n}" for n in range(1, 8)]
    assert feed.poll() == ([], [], [])


def pathological_block(bad: bytes):
    return [json.dumps(scored("s-0001")).encode(), bad, json.dumps(scored("s-0002")).encode()]


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param(json.dumps(scored(x=10**400)).encode(), id="entero_enorme"),
        pytest.param(b"[" * 100_000, id="anidado"),
        pytest.param(json.dumps(scored()).encode().replace(b"103.0", b"NaN"), id="nan"),
        pytest.param(json.dumps(scored()).encode().replace(b"103.0", b"Infinity"), id="infinito"),
        pytest.param(json.dumps(scored(confidence=None)).encode().replace(b"null", b"-Infinity"), id="menos_inf"),
    ],
)
def test_pathological_line_rejected_others_delivered(files, bad):
    darts = files.point_to()
    with open(darts, "ab") as f:
        f.write(b"\n".join(pathological_block(bad)) + b"\n")
    impacts, _, rejected = DartFeed(files.pointer).poll()
    assert [i.throw_id for i in impacts] == ["s-0001", "s-0002"]
    assert len(rejected) == 1 and "línea 2" in rejected[0]


def test_pointer_darts_path_with_nul_does_not_raise(files):
    files.pointer.write_text(
        json.dumps({"schema_version": 1, "session_id": "s1", "darts_path": "/tmp/a\x00b"}), encoding="utf-8"
    )
    feed = DartFeed(files.pointer)
    impacts, undone, rejected = feed.poll()
    assert impacts == [] and undone == [] and len(rejected) == 1
    assert feed.poll() == ([], [], [])  # una sola vez


def test_fake_darts_three_sessions_same_second_distinct(tmp_path):
    fake, _ = make_fake(tmp_path)
    ids = [fake.new_session() for _ in range(3)]
    assert ids == ["20261203-181500", "20261203-181501", "20261203-181502"]


def test_fake_darts_main_ctrl_c_restores_and_exits_clean(tmp_path, monkeypatch, capsys):
    state = {"closed": False}

    def keys():
        try:
            yield "t"
            raise KeyboardInterrupt
        finally:
            state["closed"] = True

    monkeypatch.setattr(fake_darts, "_pipe_keys", keys)
    monkeypatch.setattr("sys.stdin", __import__("io").StringIO(""))
    assert fake_darts.main(["fake_darts.py", str(tmp_path / "out")]) == 130
    assert state["closed"] is True
    assert "Traceback" not in capsys.readouterr().err
