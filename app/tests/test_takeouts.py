"""El aviso de `scoring/` de que se sacaron los dardos."""

from dartapp.takeouts import EventTimes
from test_impacts import Files, write


def event(name, t):
    return {"event": name, "t_mono_ms": t, "origin": "auto", "filled": 0}


def test_follows_the_session_and_survives_anything(tmp_path):
    files = Files(tmp_path)
    feed = EventTimes(files.pointer, "takeout", "diagnostics.jsonl")
    assert feed.poll() == []
    log = files.point_to().parent / "diagnostics.jsonl"
    assert feed.poll() == []
    write(log, event("startup", 1), event("takeout", 2), event("takeout_detected", 2), raw=b'{"event": "takeout", "t_mono')
    assert feed.poll() == [2] and feed.poll() == []
    write(log, raw=b'_ms": 5}\n')
    write(log, '{"event": "takeout"}', '["takeout"]', 'x "takeout"')
    assert feed.poll() == [5]
    write(files.point_to("s2").parent / "diagnostics.jsonl", event("takeout", 9))
    assert feed.poll() == [9]
    files.pointer.write_text("roto")
    assert feed.poll() == []
