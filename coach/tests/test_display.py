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
    disp.add_impact(None)  # marcador: hoy no dibuja nada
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
    assert set(display_mod.STATE_TEXTS) >= {"ready", "camera_lost"}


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

    assert "V visor en vivo" in coach.KEYS_HELP and "Q salir" in coach.KEYS_HELP
    assert "G marcar el último tiro como bueno" in coach.KEYS_HELP
    with pytest.raises(SystemExit):
        main(["--help"])
    assert coach.KEYS_HELP in " ".join(capsys.readouterr().out.split())
