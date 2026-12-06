"""Panel pygame bajo SDL_VIDEODRIVER=dummy (nunca abre una ventana real)."""

import os
from pathlib import Path

import pytest

from coach.config import load_config
from coach.types import Feedback

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.toml"


def _feedback(**kw) -> Feedback:
    base = dict(
        kind="collecting",
        observation="Lanzamiento 1 registrado",
        suggestion="",
        label="",
        metric=None,
        joint=None,
        target_pose=None,
        z={},
        mode=None,
        case=None,
        rule_id=None,
        rules_evaluated=(),
        conflict=False,
        conflict_rules=(),
    )
    base.update(kw)
    return Feedback(**base)


@pytest.fixture
def display_mod(monkeypatch):
    assert os.environ["SDL_VIDEODRIVER"] == "dummy"
    import pygame

    from coach import display

    monkeypatch.setattr(pygame.display, "get_num_displays", lambda: 1)
    return display


@pytest.fixture
def disp(display_mod, tmp_path):
    d = display_mod.Display(load_config(CONFIG_PATH), tmp_path / "no_existe.local.toml")
    yield d
    d.close()


def test_single_display_falls_back_to_window(disp):
    assert disp.fallback is True
    assert disp.fallback_reason
    info = disp.info()
    assert info["fallback"] is True and info["fullscreen"] is False
    assert info["num_displays"] == 1


def test_draws_states_and_feedback(disp):
    disp.show_state("camera_lost", "JUGADOR 1 · objetivo: T20")
    lost = _pixels()
    disp.show_state("ready", "JUGADOR 1 · objetivo: T20")
    ready = _pixels()
    disp.show_feedback(_feedback(), None, None, None)
    collecting = _pixels()
    assert lost.any() and ready.any() and collecting.any()
    assert not (lost == ready).all() and not (ready == collecting).all()
    disp.show_feedback(
        _feedback(
            kind="deviation",
            observation="Tu codo se movió más que en tus mejores tiros, bastante más de lo normal",
            suggestion="Prueba: deja el codo quieto hasta soltar",
            label="comparado con tus mejores tiros",
        ),
        None,
        None,
        None,
    )
    deviation = _pixels()
    assert not (deviation == collecting).all()
    disp.add_impact(None)  # sin mini-diana ni impacto: no dibuja nada
    assert (deviation == _pixels()).all()


def test_poll_keys_translates_space_and_q(disp):
    import pygame

    for key in (pygame.K_SPACE, pygame.K_x, pygame.K_q):
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key))
    assert disp.poll_keys() == ["space", "q"]
    assert disp.poll_keys() == []


def test_window_close_means_quit(disp):
    import pygame

    pygame.event.post(pygame.event.Event(pygame.QUIT))
    assert disp.poll_keys() == ["q"]


def test_key_constants(display_mod):
    assert display_mod.KEY_SPACE == "space"
    assert display_mod.KEY_Q == "q"


def test_visible_texts_never_say_error(display_mod):
    for texts in display_mod.STATE_TEXTS.values():
        for text in texts:
            assert "error" not in text.lower()
    assert set(display_mod.STATE_TEXTS) >= {"ready", "camera_lost", "paused", "setup_mismatch", "baseline"}
    for text in (display_mod.CALIBRATION_TITLE, display_mod.CALIBRATION_HINT, display_mod.NO_IMPACT_TEXT):
        assert "error" not in text.lower()


def test_calibration_offset_and_scale(display_mod, tmp_path):
    cal = tmp_path / "calibration.local.toml"
    cal.write_text("[panel]\ndisplay_index = 1\nx = 10\ny = 20\nscale = 0.5\n", encoding="utf-8")
    d = display_mod.Display(load_config(CONFIG_PATH), cal)
    try:
        w, h = d.info()["screen_size"]
        assert d.panel_rect == (10, 20, int(w * 0.5), int(h * 0.5))
        d.show_state("ready", "cabecera")
    finally:
        d.close()


def test_close_is_idempotent(display_mod, tmp_path):
    d = display_mod.Display(load_config(CONFIG_PATH), tmp_path / "x.toml")
    d.close()
    d.close()


@pytest.fixture
def font(display_mod):
    import pygame

    pygame.font.init()
    yield pygame.font.Font(None, 40)
    pygame.font.quit()


def test_wrap_fits_width_and_truncates_with_ellipsis(display_mod, font):
    text = "uno dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce"
    width = font.size("uno dos tres")[0] + 5
    full = display_mod._wrap(font, text, width)
    assert len(full) > 2 and " ".join(full) == text
    assert all(font.size(line)[0] <= width for line in full)

    cut = display_mod._wrap(font, text, width, max_lines=2)
    assert len(cut) == 2
    assert cut[-1].endswith("…")
    assert all(font.size(line)[0] <= width for line in cut)

    assert display_mod._wrap(font, "uno dos", width, max_lines=2) == ["uno dos"]  # sin elipsis si cabe


def test_wrap_breaks_overwide_word(display_mod, font):
    word = "supercalifragilisticoespialidoso"
    width = font.size("supercali")[0]
    lines = display_mod._wrap(font, word, width)
    assert len(lines) > 1 and "".join(lines) == word
    assert all(font.size(line)[0] <= width for line in lines)
    one = display_mod._wrap(font, word, width, max_lines=1)
    assert len(one) == 1 and one[0].endswith("…") and font.size(one[0])[0] <= width


def _pixels():
    import pygame

    return pygame.surfarray.array3d(pygame.display.get_surface()).copy()


def test_drawing_is_visible_and_stays_fixed(disp):
    disp.show_state("ready", "JUGADOR 1 · objetivo: T20")
    ready = _pixels()
    assert ready.any()
    long_text = "Tu codo se movió más que en tus mejores tiros " * 5
    disp.show_feedback(
        _feedback(kind="deviation", observation=long_text, suggestion="Prueba: " + long_text, label=long_text),
        None,
        None,
        None,
    )
    first = _pixels()
    assert first.any()
    assert not (first == ready).all()
    disp.poll_keys()  # sin llamadas de dibujo: la imagen no cambia
    assert (first == _pixels()).all()


# --- tecla V y segunda ventana (tarea 8b) ----------------------------------------


def test_key_v_and_close_viewer_constants(display_mod):
    assert display_mod.KEY_V == "v"
    assert display_mod.KEY_CLOSE_VIEWER == "close_viewer"


def test_poll_keys_translates_v(disp):
    import pygame

    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_v))
    assert disp.poll_keys() == ["v"]


def test_poll_keys_translates_g(disp):
    import pygame

    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_g))
    assert disp.poll_keys() == ["g"]


def test_window_close_of_main_window_means_quit(disp):
    import pygame

    other = pygame.Window("otra", size=(100, 100))
    try:
        main_window = disp._main_window_id  # noqa: SLF001
        assert main_window is not None and main_window != other.id

        class FakeWindow:  # evento cuya ventana tiene el id de la principal
            id = main_window

        pygame.event.post(pygame.event.Event(pygame.WINDOWCLOSE, window=FakeWindow()))
        assert disp.poll_keys() == ["q"]
    finally:
        other.destroy()


def test_window_close_with_window_none_means_quit(disp):
    import pygame

    # El driver dummy manda `window=None` para la ventana principal: nunca debe tomarse por "otra ventana".
    pygame.event.post(pygame.event.Event(pygame.WINDOWCLOSE, window=None))
    assert disp.poll_keys() == ["q"]


def test_window_close_of_other_window_means_close_viewer(disp):
    import pygame

    other = pygame.Window("otra", size=(100, 100))
    try:
        pygame.event.post(pygame.event.Event(pygame.WINDOWCLOSE, window=other))
        assert disp.poll_keys() == ["close_viewer"]
    finally:
        other.destroy()


def test_keydown_from_other_window_is_translated_the_same(disp):
    import pygame

    other = pygame.Window("otra", size=(100, 100))
    try:
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE, window=other))
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_v, window=other))
        assert disp.poll_keys() == ["space", "v"]
    finally:
        other.destroy()


def test_creating_panel_emits_no_warnings_and_keeps_minimize_off(display_mod, tmp_path):
    import warnings

    assert os.environ["SDL_VIDEO_MINIMIZE_ON_FOCUS_LOSS"] == "0"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        d = display_mod.Display(load_config(CONFIG_PATH), tmp_path / "x.toml")
        d.close()


# --- ayuda de teclas ------------------------------------------------------------


def test_keys_help_mentions_v_and_is_in_cli_help(capsys):
    import coach
    from coach.__main__ import main

    assert coach.KEYS_HELP == (
        "Teclas: Espacio lanzamiento manual · G marcar el último tiro como bueno · 1/2/3 jugador · T objetivo · "
        "B base · C calibrar · P pausa · V visor en vivo · R grabación · L marca de lanzamiento (grabando) · Q salir"
    )
    with pytest.raises(SystemExit):
        main(["--help"])
    assert coach.KEYS_HELP in " ".join(capsys.readouterr().out.split())


# --- figura, flecha, mini-diana, estados y calibración (tarea 12b-1) ---------------

import math  # noqa: E402

import numpy as np  # noqa: E402

from coach.types import Impact, PoseKey, Reference  # noqa: E402


def _arm(elbow, wrist) -> np.ndarray:
    """Pose (3, 2) hombro, codo, muñeca con el hombro en el origen (como `PoseKey`)."""
    return np.array([[0.0, 0.0], elbow, wrist], dtype=float)


def _pose_key(**kw) -> PoseKey:
    poses = dict(
        aim=_arm((0.30, 0.95), (1.00, 0.40)),
        backswing=_arm((0.20, 0.98), (-0.30, 0.50)),
        release=_arm((0.40, 0.90), (1.30, 0.60)),
    )
    poses.update(kw)
    return PoseKey(**poses)


def _ref_pose_key() -> PoseKey:
    """Pose de referencia claramente distinta de `_pose_key()` en codo y muñeca."""
    return PoseKey(
        aim=_arm((0.10, 0.99), (0.90, 0.20)),
        backswing=_arm((-0.10, 0.99), (-0.60, 0.40)),
        release=_arm((0.00, 1.00), (1.00, 0.90)),
    )


def _reference(pose_key=None, impacts=((0.0, 103.0), (12.0, 96.0), (-8.0, 110.0))) -> Reference:
    return Reference(
        kind="impacts",
        label="tus mejores tiros",
        throw_ids=("a", "b", "c"),
        median={},
        scale={},
        pose_key=pose_key,
        impacts=impacts,
    )


def _empty_reference() -> Reference:
    return Reference(kind="none", label="", throw_ids=(), median={}, scale={}, pose_key=None, impacts=())


def _impact(x=5.0, y=100.0) -> Impact:
    return Impact("s-0001", "jugador1", 1000, x, y, "detected", "T20", 60, 0.9)


def _deviation(**kw) -> Feedback:
    base = dict(
        kind="deviation",
        observation="Tu codo se movió más que en tus mejores tiros",
        suggestion="Prueba: deja el codo quieto hasta soltar",
        label="Según tus mejores tiros",
        metric="elbow_drift",
        joint="elbow",
        target_pose="reference",
    )
    base.update(kw)
    return _feedback(**base)


def _rule(**kw) -> Feedback:
    base = dict(
        kind="rule",
        observation="Tu codo bajó antes de soltar",
        suggestion="Prueba: mantén el codo a la altura de apuntado hasta que salga el dardo",
        label="Recomendación de entrenadores",
        metric="elbow_drop",
        joint="elbow",
        target_pose="own_aim",
    )
    base.update(kw)
    return _feedback(**base)


def _count(pixels, color, rect=None) -> int:
    """Píxeles exactamente de `color`; con `rect` (x, y, w, h), solo dentro de ese rectángulo."""
    if rect is not None:
        x, y, w, h = rect
        pixels = pixels[x : x + w, y : y + h]
    return int(np.all(pixels == np.array(color), axis=-1).sum())


@pytest.fixture
def flips(monkeypatch):
    """Cuenta las llamadas a `pygame.display.flip` (una por dibujo)."""
    import pygame

    calls = []
    real = pygame.display.flip
    monkeypatch.setattr(pygame.display, "flip", lambda: (calls.append(1), real())[1])
    return calls


# figure_for ------------------------------------------------------------------------


def test_rule_feedback_draws_own_aim_pose(disp, display_mod):
    pk = _pose_key()
    fig = display_mod.figure_for(_rule(), pk, _reference(_ref_pose_key()))  # con regla, la referencia no cuenta
    assert np.array_equal(fig.recommended, pk.aim)
    assert np.array_equal(fig.current, pk.release)
    assert fig.joint == 1 and fig.arrow is True

    disp.show_feedback(_rule(), pk, None, None)
    assert _count(_pixels(), display_mod.RECOMMENDED_COLOR) > 0


def test_figure_reference_uses_backswing_for_elbow_min_angle(display_mod):
    pk, ref_pk = _pose_key(), _ref_pose_key()
    fb = _deviation(metric="elbow_min_angle_deg", observation="Retrocediste más que en tus mejores tiros")
    fig = display_mod.figure_for(fb, pk, _reference(ref_pk))
    assert np.array_equal(fig.recommended, ref_pk.backswing)
    assert np.array_equal(fig.current, pk.backswing)


@pytest.mark.parametrize("metric", ["elbow_drift", "follow_through_angle_deg", "throw_duration_ms", "trunk_drift"])
def test_figure_reference_uses_release_for_other_metrics(display_mod, metric):
    pk, ref_pk = _pose_key(), _ref_pose_key()
    fig = display_mod.figure_for(_deviation(metric=metric), pk, _reference(ref_pk))
    assert np.array_equal(fig.recommended, ref_pk.release)
    assert np.array_equal(fig.current, pk.release)


def test_figure_consistent_has_no_yellow_joint(display_mod):
    pk, ref_pk = _pose_key(), _ref_pose_key()
    fb = _feedback(kind="consistent", observation="Como en tus mejores tiros", target_pose="reference")
    fig = display_mod.figure_for(fb, pk, _reference(ref_pk))
    assert np.array_equal(fig.recommended, ref_pk.release)  # metric=None → suelta
    assert np.array_equal(fig.current, pk.release)
    assert fig.joint is None and fig.arrow is False
    # Aunque la retro trajera articulación, `consistent` nunca la señala.
    with_joint = _feedback(kind="consistent", joint="elbow", target_pose="reference")
    fig = display_mod.figure_for(with_joint, pk, _reference(ref_pk))
    assert fig.joint is None and fig.arrow is False


def test_figure_shoulder_gives_ring_not_arrow(display_mod):
    fb = _deviation(metric="trunk_drift", joint="shoulder", observation="Tu cuerpo se movió más")
    fig = display_mod.figure_for(fb, _pose_key(), _reference(_ref_pose_key()))
    assert fig.joint == 0 and fig.arrow is False  # el hombro es el origen de las dos poses
    fig = display_mod.figure_for(_rule(joint="shoulder", metric="trunk_drift"), _pose_key(), None)
    assert fig.joint == 0 and fig.arrow is False


def test_figure_displaced_elbow_gives_arrow(display_mod):
    pk = _pose_key()
    ref_pk = PoseKey(aim=pk.aim, backswing=pk.backswing, release=pk.release + np.array([[0, 0], [0.3, 0.0], [0, 0]]))
    fig = display_mod.figure_for(_deviation(), pk, _reference(ref_pk))
    assert fig.joint == 1 and fig.arrow is True
    assert math.dist(fig.current[1], fig.recommended[1]) >= display_mod.MIN_ARROW_UPPER_ARMS


def test_figure_elbow_closer_than_min_gives_ring(display_mod):
    assert display_mod.MIN_ARROW_UPPER_ARMS == 0.05
    pk = _pose_key()
    for shift, arrow in ((0.03, False), (0.049, False), (0.06, True)):
        ref_pk = PoseKey(pk.aim, pk.backswing, pk.release + np.array([[0, 0], [shift, 0.0], [0, 0]]))
        fig = display_mod.figure_for(_deviation(), pk, _reference(ref_pk))
        assert fig.joint == 1 and fig.arrow is arrow, shift


@pytest.mark.parametrize("kind", ["collecting", "insufficient", "no_eval"])
def test_figure_none_for_kinds_without_figure(display_mod, kind):
    fb = _feedback(kind=kind, target_pose="reference", joint="elbow", metric="elbow_drift")
    assert display_mod.figure_for(fb, _pose_key(), _reference(_ref_pose_key())) is None


def test_figure_none_without_current_or_with_nan_white_pose(display_mod):
    ref = _reference(_ref_pose_key())
    assert display_mod.figure_for(_deviation(), None, ref) is None
    nan_release = _pose_key(release=_arm((np.nan, 0.9), (1.3, 0.6)))
    assert display_mod.figure_for(_rule(), nan_release, None) is None
    assert display_mod.figure_for(_deviation(), nan_release, ref) is None
    nan_back = _pose_key(backswing=_arm((0.2, 0.98), (np.inf, 0.5)))
    assert display_mod.figure_for(_deviation(metric="elbow_min_angle_deg"), nan_back, ref) is None


def test_figure_white_only_without_reference_pose_or_with_nan_green(display_mod):
    pk = _pose_key()
    good = _ref_pose_key()
    nan_ref = PoseKey(aim=good.aim, backswing=good.backswing, release=_arm((np.nan, 1.0), (1.0, 1.0)))
    cases = [
        (_deviation(), _reference(None)),  # sin pose de referencia
        (_deviation(), None),  # sin referencia
        (_deviation(), _reference(nan_ref)),  # pose verde con NaN
        (_deviation(target_pose=None), _reference(good)),  # sin pose objetivo
    ]
    for fb, ref in cases:
        fig = display_mod.figure_for(fb, pk, ref)
        assert fig.recommended is None and fig.joint is None and fig.arrow is False
        assert np.array_equal(fig.current, pk.release)
    nan_aim = _pose_key(aim=_arm((np.nan, 0.95), (1.0, 0.4)))
    fig = display_mod.figure_for(_rule(), nan_aim, None)
    assert fig.recommended is None and fig.joint is None and fig.arrow is False
    assert np.array_equal(fig.current, nan_aim.release)


def test_figure_kinds_constant(display_mod):
    assert display_mod.FIGURE_KINDS == ("rule", "experiment", "corrective", "deviation", "consistent")
    pk = _pose_key()
    for kind in ("experiment", "corrective"):
        assert display_mod.figure_for(_rule(kind=kind), pk, None) is not None


# board_point -----------------------------------------------------------------------


def test_board_point_maps_mm_to_pixels(display_mod):
    assert display_mod.BOARD_RADIUS_MM == 170.0
    c, r = (200, 150), 85
    assert display_mod.board_point(0.0, 0.0, c, r) == c
    x, y = display_mod.board_point(0.0, 103.0, c, r)  # T20: arriba del centro
    assert x == 200 and y < 150 and y == round(150 - 103 / 170 * 85)
    x, y = display_mod.board_point(40.0, 0.0, c, r)  # x positivo a la derecha
    assert x > 200 and y == 150
    assert display_mod.board_point(170.0, 0.0, c, r) == (285, 150)  # 170 mm = borde
    assert display_mod.board_point(0.0, -170.0, c, r) == (200, 235)
    assert all(isinstance(v, int) for v in display_mod.board_point(1.3, 2.7, c, r))
    assert display_mod.board_point(1.9, -1.9, c, r) == (201, 151)  # 200,95 y 150,95: redondea, no trunca


# panel: figura, flecha, mini-diana --------------------------------------------------


def test_panel_static_between_throws(disp, display_mod, flips):
    pk, ref = _pose_key(), _reference(_ref_pose_key())
    disp.show_feedback(_deviation(), pk, ref, None, board=True)
    assert len(flips) == 1
    before = _pixels()
    rect = disp._board_rect  # noqa: SLF001
    assert rect is not None
    assert _count(before, display_mod.IMPACT_COLOR, rect) == 0
    assert _count(before, display_mod.SMALL_TEXT_COLOR, rect) > 0  # leyenda "sin dato de la diana"

    disp.poll_keys()  # sin lanzamiento nuevo: nada cambia solo
    assert (before == _pixels()).all() and len(flips) == 1

    disp.add_impact(_impact())
    assert len(flips) == 2
    after = _pixels()
    changed = np.any(before != after, axis=-1)
    assert changed.any()
    inside = np.zeros_like(changed)
    x, y, w, h = rect
    inside[x : x + w, y : y + h] = True
    assert not (changed & ~inside).any()  # figura, cabecera y texto idénticos
    assert _count(after, display_mod.IMPACT_COLOR, rect) > 0
    assert _count(after, display_mod.SMALL_TEXT_COLOR, rect) == 0  # la leyenda desapareció

    disp.add_impact(_impact(x=-30.0, y=60.0))  # un segundo impacto no dibuja nada
    assert (after == _pixels()).all() and len(flips) == 2

    # add_impact(None) e impacto sin coordenadas: nada.
    disp.show_feedback(_deviation(), pk, ref, None, board=True)
    drawn = _pixels()
    assert len(flips) == 3
    disp.add_impact(None)
    disp.add_impact(Impact("s-0002", "jugador1", 1, None, None, "none", "", 0, None))
    disp.add_impact(_impact(x=None))
    assert (drawn == _pixels()).all() and len(flips) == 3

    # Sin mini-diana (board=False): nada.
    disp.show_feedback(_deviation(), pk, ref, None)
    drawn = _pixels()
    disp.add_impact(_impact())
    assert (drawn == _pixels()).all() and len(flips) == 4

    # Tras un estado: nada.
    disp.show_feedback(_deviation(), pk, ref, None, board=True)
    disp.show_state("ready", "JUGADOR 1")
    drawn = _pixels()
    disp.add_impact(_impact())
    assert (drawn == _pixels()).all() and len(flips) == 6


def test_mini_board_draws_reference_impacts_only_with_board(disp, display_mod):
    fb = _feedback(kind="collecting", observation="Lanzamiento 2 registrado. Sin observaciones por ahora")
    disp.show_feedback(fb, None, _reference(None), None, board=True)
    with_dots = _pixels()
    rect = disp._board_rect  # noqa: SLF001
    assert rect is not None
    assert _count(with_dots, display_mod.RECOMMENDED_COLOR, rect) > 0
    assert _count(with_dots, display_mod.RECOMMENDED_COLOR) == _count(with_dots, display_mod.RECOMMENDED_COLOR, rect)

    disp.show_feedback(fb, None, _reference(None, impacts=()), None, board=True)
    assert _count(_pixels(), display_mod.RECOMMENDED_COLOR) == 0  # sin impactos de referencia, sin puntos

    disp.show_feedback(fb, None, _reference(None), None)  # board=False: no hay mini-diana
    no_board = _pixels()
    assert disp._board_rect is None  # noqa: SLF001
    assert _count(no_board, display_mod.RECOMMENDED_COLOR) == 0
    assert (no_board == _draw(disp, fb)).all()  # idéntico a no tener referencia: la franja no se reserva


def _draw(disp, fb):
    disp.show_feedback(fb, None, None, None)
    return _pixels()


def test_reference_impact_outside_board_is_clipped_to_edge(disp, display_mod):
    fb = _feedback(kind="collecting", observation="Lanzamiento 2 registrado")
    disp.show_feedback(fb, None, _reference(None, impacts=((900.0, -900.0),)), None, board=True)
    pixels = _pixels()
    rect = disp._board_rect  # noqa: SLF001
    assert _count(pixels, display_mod.RECOMMENDED_COLOR, rect) > 0
    assert _count(pixels, display_mod.RECOMMENDED_COLOR) == _count(pixels, display_mod.RECOMMENDED_COLOR, rect)


def test_feedback_with_impact_draws_cross_and_no_legend(disp, display_mod, flips):
    pk, ref = _pose_key(), _reference(_ref_pose_key())
    disp.show_feedback(_deviation(), pk, ref, _impact(), board=True)
    drawn = _pixels()
    rect = disp._board_rect  # noqa: SLF001
    assert _count(drawn, display_mod.IMPACT_COLOR, rect) > 0
    assert _count(drawn, display_mod.SMALL_TEXT_COLOR, rect) == 0
    disp.add_impact(_impact(x=-20.0))  # ya tiene impacto: nada
    assert (drawn == _pixels()).all() and len(flips) == 1

    disp.show_feedback(_deviation(), pk, ref, _impact(x=None, y=None), board=True)  # sin coordenadas: leyenda
    drawn = _pixels()
    assert _count(drawn, display_mod.IMPACT_COLOR, disp._board_rect) == 0  # noqa: SLF001
    assert _count(drawn, display_mod.SMALL_TEXT_COLOR, disp._board_rect) > 0  # noqa: SLF001


def test_no_eval_is_yellow_without_figure_or_board(disp, display_mod, flips):
    fb = _feedback(kind="no_eval", observation="No pude evaluar este lanzamiento: no se ve el codo")
    disp.show_feedback(fb, _pose_key(), _reference(_ref_pose_key()), None, board=True)
    drawn = _pixels()
    assert _count(drawn, display_mod.NO_EVAL_COLOR) > 0
    assert _count(drawn, display_mod.RECOMMENDED_COLOR) == 0
    assert disp._board_rect is None  # noqa: SLF001
    disp.add_impact(_impact())
    assert (drawn == _pixels()).all() and len(flips) == 1

    disp.show_feedback(_deviation(), None, None, None)  # el resto de retros: observación en blanco
    assert _count(_pixels(), display_mod.NO_EVAL_COLOR) == 0


def test_arrow_or_ring_in_yellow_and_none_for_consistent(disp, display_mod):
    pk = _pose_key()
    ref_pk = PoseKey(pk.aim, pk.backswing, pk.release + np.array([[0, 0], [0.4, 0.0], [0.2, 0.1]]))
    disp.show_feedback(_deviation(), pk, _reference(ref_pk), None)
    arrow = _pixels()
    assert _count(arrow, display_mod.ARROW_COLOR) > 0
    assert _count(arrow, display_mod.RECOMMENDED_COLOR) > 0 and _count(arrow, display_mod.TEXT_COLOR) > 0

    shoulder = _deviation(metric="trunk_drift", joint="shoulder", observation="Tu cuerpo se movió más")
    disp.show_feedback(shoulder, pk, _reference(ref_pk), None)
    assert _count(_pixels(), display_mod.ARROW_COLOR) > 0  # anillo en el hombro

    consistent = _feedback(
        kind="consistent", observation="Como en tus mejores tiros", label="Según tus mejores tiros",
        suggestion="Prueba: repite este mismo lanzamiento", target_pose="reference",
    )
    disp.show_feedback(consistent, pk, _reference(ref_pk), None)
    drawn = _pixels()
    assert _count(drawn, display_mod.ARROW_COLOR) == 0
    assert _count(drawn, display_mod.RECOMMENDED_COLOR) > 0  # la pose verde sí se dibuja


def _color_mask(pixels, color, rect=None):
    """Máscara (x, y) de los píxeles exactamente de `color`; con `rect`, solo dentro de él."""
    mask = np.all(pixels == np.array(color), axis=-1)
    if rect is not None:
        x, y, w, h = rect
        inside = np.zeros_like(mask)
        inside[x : x + w, y : y + h] = True
        mask &= inside
    return mask


def test_green_pose_is_drawn_below_white_pose(disp, display_mod):
    pk = _pose_key()
    fb = _feedback(kind="consistent", observation="Como en tus mejores tiros", target_pose="reference")
    disp.show_feedback(fb, pk, _reference(PoseKey(pk.aim, pk.backswing, pk.release.copy())), None)
    drawn = _pixels()
    box = disp._figure_rect  # noqa: SLF001
    assert box is not None
    # Poses idénticas, contadas DENTRO de la caja de la figura (la observación también es blanca):
    # la blanca queda encima (si la verde fuera después, la taparía entera) y la verde, más gruesa, asoma.
    white = _count(drawn, display_mod.TEXT_COLOR, box)
    green = _count(drawn, display_mod.RECOMMENDED_COLOR, box)
    assert white > 0 and green > 0
    assert green > white // 2  # el verde asoma por los dos lados de cada segmento


def test_figure_box_fits_both_poses(disp, display_mod):
    pk = _pose_key()
    # Pose verde mucho más abierta que la blanca (muñeca a 3 brazos superiores por debajo del hombro).
    ref_pk = PoseKey(pk.aim, pk.backswing, _arm((0.0, 1.0), (0.5, 3.0)))
    disp.show_feedback(_deviation(), pk, _reference(ref_pk), None)
    box = disp._figure_rect  # noqa: SLF001
    xs, ys = np.nonzero(_color_mask(_pixels(), display_mod.RECOMMENDED_COLOR, box))
    assert xs.size > 0
    x, y, w, h = box
    # Si la escala solo encajara la blanca, la verde se recortaría contra el borde de la caja.
    assert xs.min() > x and xs.max() < x + w - 1 and ys.min() > y and ys.max() < y + h - 1


def test_ring_is_not_clipped_by_figure_box(disp, display_mod):
    import pygame

    scratch = pygame.Surface((100, 100))
    ring_px, width_px = display_mod.RING_RADIUS_PX, display_mod.RING_WIDTH_PX  # escala 1: tamaños tal cual
    pygame.draw.circle(scratch, display_mod.ARROW_COLOR, (50, 50), ring_px, width_px)
    full_ring = _count(pygame.surfarray.array3d(scratch), display_mod.ARROW_COLOR)
    # El hombro queda en el borde superior de las poses: sin margen en la caja, el anillo se recortaría.
    disp.show_feedback(_rule(joint="shoulder", metric="trunk_drift", observation=""), _pose_key(), None, None)
    assert _count(_pixels(), display_mod.ARROW_COLOR, disp._figure_rect) == full_ring  # noqa: SLF001


def test_arrow_points_to_recommended_joint(disp, display_mod):
    pk = _pose_key()
    # Solo el codo cambia, en horizontal hacia la derecha: la flecha va de izquierda (este tiro) a derecha.
    ref_pk = PoseKey(pk.aim, pk.backswing, pk.release + np.array([[0, 0], [0.4, 0.0], [0, 0]]))
    disp.show_feedback(_deviation(), pk, _reference(ref_pk), None)
    yellow = _color_mask(_pixels(), display_mod.ARROW_COLOR)
    columns = np.nonzero(yellow.any(axis=1))[0]
    heights = yellow.sum(axis=1)
    mid = (columns.min() + columns.max()) // 2
    left, right = heights[columns.min() : mid].max(), heights[mid : columns.max() + 1].max()
    assert right > 2 * left  # la punta (más alta que el trazo) está del lado de la articulación recomendada


def test_text_rises_without_figure_or_board(disp, display_mod):
    fb = _deviation(label="", suggestion="")
    strip_h = int(disp.panel_rect[3] * display_mod.STRIP_HEIGHT_FRACTION)
    disp.show_feedback(fb, None, None, None)  # sin figura ni mini-diana: la franja no se reserva
    rows = np.nonzero(np.any(_pixels() != 0, axis=-1).any(axis=0))[0]
    assert rows.min() < disp.panel_rect[1] + strip_h // 2
    disp.show_feedback(fb, None, None, None, board=True)  # con mini-diana, el texto baja bajo la franja
    lit = np.any(_pixels() != 0, axis=-1)
    x, y, w, h = disp._board_rect  # noqa: SLF001
    lit[x : x + w, y : y + h] = False
    assert np.nonzero(lit.any(axis=0))[0].min() >= y + h


def test_figure_arrow_threshold_is_inclusive(display_mod):
    pk = _pose_key(release=_arm((0.0, 1.0), (1.0, 1.0)))
    ref_pk = PoseKey(pk.aim, pk.backswing, _arm((0.05, 1.0), (1.0, 1.0)))  # distancia exacta 0,05
    assert float(np.hypot(*(ref_pk.release[1] - pk.release[1]))) == display_mod.MIN_ARROW_UPPER_ARMS
    fig = display_mod.figure_for(_deviation(), pk, _reference(ref_pk))
    assert fig.joint == 1 and fig.arrow is True


def test_scale_panel_rebuilds_margin(disp, display_mod):
    disp.show_state("ready", "JUGADOR 1")
    old_left = int(np.nonzero(np.any(_pixels() != 0, axis=-1).any(axis=1))[0].min())
    old_margin = old_left - disp.panel_rect[0]
    disp.scale_panel(0.5)
    disp.show_state("ready", "JUGADOR 1")
    left = int(np.nonzero(np.any(_pixels() != 0, axis=-1).any(axis=1))[0].min())
    assert left - disp.panel_rect[0] <= old_margin // 2 + 2  # el margen también se escala


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_impact_is_ignored(disp, display_mod, flips, bad):
    pk, ref = _pose_key(), _reference(_ref_pose_key())
    disp.show_feedback(_deviation(), pk, ref, _impact(x=bad), board=True)
    drawn = _pixels()
    rect = disp._board_rect  # noqa: SLF001
    assert _count(drawn, display_mod.IMPACT_COLOR, rect) == 0
    assert _count(drawn, display_mod.SMALL_TEXT_COLOR, rect) > 0  # sigue la leyenda
    disp.add_impact(_impact(y=bad))
    assert (drawn == _pixels()).all() and len(flips) == 1


def test_header_argument_replaces_or_keeps_header(disp):
    fb = _deviation()
    disp.show_state("ready", "JUGADOR 1 · objetivo: T20")
    disp.show_feedback(fb, None, None, None)
    kept = _pixels()
    disp.show_feedback(fb, None, None, None, header="JUGADOR 2 · objetivo: BULL · tiro 3")
    replaced = _pixels()
    assert not (kept == replaced).all()
    disp.show_feedback(fb, None, None, None)  # None conserva la última cabecera
    assert (replaced == _pixels()).all()


def test_new_states_and_text_override(disp, display_mod, flips):
    from coach.feedback import STATE_TEXTS as FEEDBACK_TEXTS

    texts = display_mod.STATE_TEXTS
    assert texts["paused"] == ("En pausa", "P para continuar")
    assert texts["setup_mismatch"] == (FEEDBACK_TEXTS["setup_mismatch"], "B graba la base de nuevo")
    assert texts["baseline"] == ("Grabando base", "B termina la grabación")
    assert display_mod.NO_IMPACT_TEXT == FEEDBACK_TEXTS["no_impact"]

    seen = []
    for state in ("paused", "setup_mismatch", "baseline"):
        disp.show_state(state, "JUGADOR 1")
        seen.append(_pixels())
    assert not (seen[0] == seen[1]).all() and not (seen[1] == seen[2]).all()
    disp.show_state("baseline", "JUGADOR 1", text="Grabando base 7/20")
    assert not (seen[2] == _pixels()).all()
    assert len(flips) == 4


def test_show_calibration_draws_card_with_one_flip(disp, display_mod, flips):
    assert display_mod.CALIBRATION_TITLE == "Calibración"
    assert display_mod.CALIBRATION_HINT == "Flechas mueven · + y − escalan · C guarda"
    disp.show_calibration("JUGADOR 1")
    drawn = _pixels()
    assert len(flips) == 1
    assert _count(drawn, display_mod.BORDER_COLOR) > 0
    disp.show_test_card("JUGADOR 1", display_mod.CALIBRATION_TITLE, display_mod.CALIBRATION_HINT)
    assert (drawn == _pixels()).all()


def test_nudge_and_scale_panel(disp, display_mod, flips):
    w, h = disp.info()["screen_size"]
    assert (display_mod.MIN_PANEL_SCALE, display_mod.MAX_PANEL_SCALE) == (0.2, 3.0)
    disp.show_state("ready", "JUGADOR 1")
    drawn = _pixels()
    big = disp._font.get_height()  # noqa: SLF001

    disp.nudge_panel(30, 12)
    assert disp.panel_rect == (30, 12, w, h)
    disp.scale_panel(0.5)
    assert disp.panel_rect == (30, 12, int(w * 0.5), int(h * 0.5))
    assert disp.info()["panel_rect"] == [30, 12, int(w * 0.5), int(h * 0.5)]
    assert disp._font.get_height() < big  # noqa: SLF001  fuentes reconstruidas
    assert (drawn == _pixels()).all() and len(flips) == 1  # ni dibujan ni hacen flip

    disp.scale_panel(100.0)
    assert disp.panel_rect[2:] == (int(w * 3.0), int(h * 3.0))
    disp.scale_panel(1e-6)
    assert disp.panel_rect[2:] == (int(w * 0.2), int(h * 0.2))
    disp.scale_panel(2.5)  # 0.2 · 2.5 = 0.5
    assert disp.panel_rect == (30, 12, int(w * 0.5), int(h * 0.5))

    long_text = "Tu codo se movió más que en tus mejores tiros " * 4
    fb = _deviation(observation=long_text, suggestion="Prueba: " + long_text, label=long_text)
    disp.show_feedback(fb, _pose_key(), _reference(_ref_pose_key()), _impact(), header="JUGADOR 1 · objetivo: T20")
    lit = np.any(_pixels() != 0, axis=-1)
    assert lit.any()
    x, y, pw, ph = disp.panel_rect
    inside = np.zeros_like(lit)
    inside[x : x + pw, y : y + ph] = True
    assert not (lit & ~inside).any()  # todo, también la figura y la mini-diana, cabe en el panel
    disp.show_feedback(fb, _pose_key(), _reference(_ref_pose_key()), _impact(), board=True)
    lit = np.any(_pixels() != 0, axis=-1)
    assert not (lit & ~inside).any()


def test_save_calibration_round_trip(display_mod, tmp_path, flips):
    import tomllib

    cal = tmp_path / "sub" / "calibration.local.toml"
    cfg = load_config(CONFIG_PATH)
    d = display_mod.Display(cfg, cal)
    try:
        d.nudge_panel(40, 25)
        d.scale_panel(0.6)
        rect = d.panel_rect
        assert d.save_calibration() == cal
        assert len(flips) == 0  # guardar no dibuja
    finally:
        d.close()
    panel = tomllib.loads(cal.read_text(encoding="utf-8"))["panel"]
    assert panel["x"] == 40 and panel["y"] == 25
    assert panel["scale"] == pytest.approx(0.6)
    assert panel["display_index"] == display_mod.PROJECTOR_DISPLAY_INDEX  # el índice pedido
    d2 = display_mod.Display(cfg, cal)
    try:
        assert d2.panel_rect == rect
        assert d2.info()["panel_rect"] == list(rect)
    finally:
        d2.close()


def test_save_calibration_is_atomic(display_mod, tmp_path, monkeypatch):
    """Si guardar se corta, el archivo anterior queda entero y legible (el panel sigue arrancando)."""
    import tomllib

    cal = tmp_path / "calibration.local.toml"
    original = "[panel]\ndisplay_index = 1\nx = 7\ny = 9\nscale = 0.5\n"
    cal.write_text(original, encoding="utf-8")
    d = display_mod.Display(load_config(CONFIG_PATH), cal)
    try:
        d.nudge_panel(100, 100)

        def cut(*_args, **_kw):
            raise OSError("disco lleno")

        monkeypatch.setattr(display_mod.os, "replace", cut)
        with pytest.raises(OSError):
            d.save_calibration()
        assert cal.read_text(encoding="utf-8") == original
        assert tomllib.loads(cal.read_text(encoding="utf-8"))["panel"]["x"] == 7
        monkeypatch.undo()
        assert d.save_calibration() == cal  # sin fallo, se reemplaza
        assert tomllib.loads(cal.read_text(encoding="utf-8"))["panel"]["x"] == 107
        # El temporal del corte se reutilizó y se movió: solo queda el archivo, y todo cae en `*.local.toml`.
        assert sorted(p.name for p in tmp_path.iterdir()) == ["calibration.local.toml"]
    finally:
        d.close()


@pytest.mark.parametrize(("stored", "applied"), [(10.0, 3.0), (0.01, 0.2), (0.5, 0.5)])
def test_calibration_scale_from_file_is_clamped(display_mod, tmp_path, stored, applied):
    cal = tmp_path / "calibration.local.toml"
    cal.write_text(f"[panel]\ndisplay_index = 1\nx = 0\ny = 0\nscale = {stored}\n", encoding="utf-8")
    d = display_mod.Display(load_config(CONFIG_PATH), cal)
    try:
        w, h = d.info()["screen_size"]
        assert d.panel_rect == (0, 0, int(w * applied), int(h * applied))
    finally:
        d.close()


def test_legend_is_clipped_to_its_rect(disp, display_mod):
    import pygame

    # Una columna diminuta (solo pasa con paneles muy pequeños): la leyenda no puede salirse de ella.
    area = display_mod._Board(rect=(300, 300, 6, 12), center=(303, 303), radius=1, legend_rect=(300, 306, 6, 6))
    disp._screen.fill(display_mod.BACKGROUND)  # noqa: SLF001
    disp._draw_board(area, None, None)  # noqa: SLF001
    lit = np.any(pygame.surfarray.array3d(pygame.display.get_surface()) != 0, axis=-1)
    x, y, w, h = area.rect
    lit[x : x + w, y : y + h] = False
    assert not lit.any()


def test_failed_feedback_leaves_no_active_board(disp, display_mod, flips, monkeypatch):
    """Si show_feedback falla a medio dibujar, add_impact no puede enseñar ese fotograma a medias."""

    def broken(*_args, **_kw):
        raise RuntimeError("fallo de dibujo")

    monkeypatch.setattr(disp, "_draw_figure", broken)
    with pytest.raises(RuntimeError):
        disp.show_feedback(_deviation(), _pose_key(), _reference(_ref_pose_key()), None, board=True)
    assert disp._board_rect is None  # noqa: SLF001
    disp.add_impact(_impact())
    assert len(flips) == 0


def test_new_key_constants(display_mod):
    expected = dict(
        KEY_1="1", KEY_2="2", KEY_3="3", KEY_T="t", KEY_B="b", KEY_C="c", KEY_P="p", KEY_LEFT="left",
        KEY_RIGHT="right", KEY_UP="up", KEY_DOWN="down", KEY_PLUS="plus", KEY_MINUS="minus",
    )
    for name, value in expected.items():
        assert getattr(display_mod, name) == value


def test_poll_keys_translates_new_keys(disp):
    import pygame

    pairs = [
        (pygame.K_1, "1"), (pygame.K_KP1, "1"), (pygame.K_2, "2"), (pygame.K_KP2, "2"),
        (pygame.K_3, "3"), (pygame.K_KP3, "3"), (pygame.K_t, "t"), (pygame.K_b, "b"),
        (pygame.K_c, "c"), (pygame.K_p, "p"), (pygame.K_LEFT, "left"), (pygame.K_RIGHT, "right"),
        (pygame.K_UP, "up"), (pygame.K_DOWN, "down"), (pygame.K_PLUS, "plus"), (pygame.K_EQUALS, "plus"),
        (pygame.K_KP_PLUS, "plus"), (pygame.K_MINUS, "minus"), (pygame.K_KP_MINUS, "minus"),
    ]
    for key, _ in pairs:
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key))
    assert disp.poll_keys() == [name for _, name in pairs]


def test_show_feedback_calls_like_the_app_do_not_raise(disp):
    fb = _deviation()
    disp.show_feedback(fb, None, None, None)
    disp.show_feedback(fb, _pose_key(), _reference(_ref_pose_key()), None)
    disp.show_feedback(fb, _pose_key(), _empty_reference(), None)
    disp.show_feedback(_rule(), _pose_key(), _empty_reference(), None, board=True)
    disp.show_feedback(_feedback(), None, _empty_reference(), None, board=True)
    disp.add_impact(_impact())
