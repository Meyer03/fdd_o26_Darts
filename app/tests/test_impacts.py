# Copiado de coach/tests/test_impacts.py (2026-12-15), solo el lector.
"""Dardos de `scoring/`: `DartFeed` contra el formato de docs/2026-12-03-formato-eventos-dardos.md."""

import json
from pathlib import Path

import pytest

from dartapp.impacts import DartFeed
from dartapp.types import Impact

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
