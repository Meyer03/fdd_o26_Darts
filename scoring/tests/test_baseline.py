from dartscore.baseline import GameStats, manual_rate


def scored(tid, origin):
    return {"event": "dart_scored", "throw_id": tid, "origin": origin}


def test_undone_auto_replaced_by_manual_counts_manual():
    ev = [{"event": "game_started"}, scored("a", "auto"), {"event": "dart_undone", "throw_id": "a"}, scored("b", "manual")]
    assert manual_rate(ev) == [GameStats(1, 1, 0, 1, 100.0)]


def test_split_by_game():
    ev = [{"event": "game_started"}, scored("a", "auto"), {"event": "game_started"}, scored("b", "manual"), scored("c", "auto")]
    assert manual_rate(ev) == [GameStats(1, 1, 1, 0, 0.0), GameStats(2, 2, 1, 1, 50.0)]


def test_all_auto():
    ev = [{"event": "game_started"}] + [scored(str(i), "auto") for i in range(3)]
    assert manual_rate(ev)[0].manual_pct == 0.0


def test_game_without_darts_has_zero_pct():
    assert manual_rate([{"event": "game_started"}]) == [GameStats(1, 0, 0, 0, 0.0)]
