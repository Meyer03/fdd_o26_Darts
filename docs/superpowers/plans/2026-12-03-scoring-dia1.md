# Scoring — Día 1: partida de 501 jugable con captura por teclado

> **Para agentes:** SUB-SKILL REQUERIDO: superpowers:subagent-driven-development (recomendado) o superpowers:executing-plans para implementar este plan tarea por tarea. Los pasos usan casillas (`- [ ]`).
> **Reglas que mandan sobre este plan:** `AGENTS.md`, `docs/2026-12-03-ritual-git.md`, `docs/2026-12-03-principios-arquitectura.md`, `scoring/AGENTS.md`. El agente **nunca** ejecuta `git add/commit/push/merge/switch` ni instala dependencias: propone los comandos y la persona los corre.

**Objetivo:** al terminar el día se puede jugar una partida completa de 501 (1 o más jugadores, 3 dardos por turno) con el marcador correcto: el jugador anota sus dardos con el teclado. La cámara en vivo sirve para calibrar con 4 clics y para medir cuántos píxeles ocupa la diana.

**Arquitectura:** funciones puras (`board`, `calibration`, `game501`, `pipeline`) con pruebas, y un bucle principal de OpenCV (`app`) que las usa. Un hilo de captura deja el último cuadro en un buzón de un elemento. Todo dardo, venga del teclado hoy o de la detección mañana, entra por `pipeline.record_dart`, que actualiza la partida y produce el registro de dominio.

**Tecnología:** Python 3.12, `opencv-python==4.14.0.94` (se fija la 4.x porque su API está probada; la 5.x es nueva), `numpy==2.5.5`, `pytest==9.2.0`, `tomllib` (biblioteca estándar).

**Diseño (aprobado en la conversación del 2026-12-03, no hay documento aparte):**
- Corrige el **propio jugador, con el teclado, al terminar su turno**. Formato por dardo: `T20`, `D16`, `S5` o `5`, `25` o `B`, `50` o `DB`, `0` o `M` (fallo). Enter confirma, Backspace borra una letra y, si el texto está vacío, deshace el último dardo.
- Sin red neuronal y sin entrenar nada. No se graba video ni se guardan imágenes.
- El día 2 la detección propone los dardos y el jugador confirma con Enter o escribe encima. La tubería es la misma.

## Restricciones globales

- Solo se escribe dentro de `scoring/`, salvo este plan. No se importa nada de `coach/`.
- Python 3.12 con venv en `scoring/.venv`; `scoring/requirements.txt` con versiones exactas `==`.
- Logs en `scoring/logs/<session_id>/diagnostics.jsonl` y `scoring/logs/<session_id>/darts.jsonl` (ignorados por Git con `**/logs/`). Cada línea: `schema_version`, `session_id`, `ts` (ISO 8601 con zona), `t_mono_ms`, `event`.
- Nunca una escritura por cuadro: los eventos se guardan en un búfer y se escriben después de mostrar el cuadro, con `flush()` en cada línea.
- Jugadores con alias `jugador_1`, `jugador_2`, …
- Medidas del reglamento como constantes con nombre en `board.py`; umbrales en `scoring/config.toml` (solo lectura); cámara y calibración del salón en `scoring/settings.local.toml` (ignorado por `*.local.toml`).
- Tiempo con `time.monotonic_ns()`. Interfaz y lógica en el hilo principal.
- Una excepción en un cuadro se registra con traza y el bucle sigue. Sin cámara, la partida se juega igual por teclado.
- Commits `scoring: <qué cambió>`, una hipótesis por commit, `git add` por ruta.

## Foco de revisión

1. Texto inválido (`T25`, `D0`, `21`, `X`, vacío): se rechaza con un mensaje en pantalla y la partida no cambia → prueba en Tarea 2.
2. Bust: quedar en 1, pasarse de 0 o llegar a 0 sin doble devuelve el puntaje del inicio del turno y pasa al siguiente jugador → pruebas en Tarea 4.
3. `50` (bull doble) cierra la partida; `25` no → prueba en Tarea 4.
4. Deshacer después de un bust o de un cambio de turno deja exactamente el estado anterior → prueba en Tarea 5.
5. La cámara no abre o se cae: la ventana sigue, muestra "Sin cámara" y el teclado funciona → verificación manual en Tarea 6.

---

### Tarea 1: Andamiaje, configuración y STATUS

**Archivos:**
- Crear: `scoring/requirements.txt`, `scoring/pyproject.toml`, `scoring/config.toml`, `scoring/STATUS.md`, `scoring/src/dartscore/__init__.py`, `scoring/tests/test_smoke.py`

- [ ] **Paso 1:** `requirements.txt` con las tres versiones de arriba. `pyproject.toml` solo con `[tool.pytest.ini_options]`, `pythonpath = ["src"]` y `testpaths = ["tests"]`, para que `pytest scoring/tests` funcione desde la raíz.
- [ ] **Paso 2:** `config.toml` con `[camera] requested_width = 1920`, `requested_height = 1080`, `reconnect_interval_s = 2.0`; `[log] perf_summary_interval_s = 10.0`; `[ui] display_width_px = 1280`.
- [ ] **Paso 3:** `__init__.py` con `__version__ = "0.1.0"`. `test_smoke.py`: `import dartscore` y `assert dartscore.__version__`.
- [ ] **Paso 4 (persona):** crear el venv e instalar:
  ```bash
  python3.12 -m venv scoring/.venv
  ```
  ```bash
  scoring/.venv/bin/pip install -r scoring/requirements.txt
  ```
- [ ] **Paso 5:** `scoring/.venv/bin/pytest scoring/tests -v` → 1 passed.
- [ ] **Paso 6:** `STATUS.md` con la sección "Día 1" (qué funciona, qué no, qué falta y evidencia), vacía por ahora.
- [ ] **Paso 7 (persona):** commit `scoring: andamiaje del paquete, config y STATUS`.

### Tarea 2: Diana — medidas, puntaje por punto y lectura del teclado

**Archivos:** Crear `scoring/src/dartscore/board.py`, `scoring/tests/test_board.py`

**Interfaces producidas:**
- Constantes (mm, radios desde el centro, BDO/WDF): `R_BULL_INNER_MM = 6.35`, `R_BULL_OUTER_MM = 15.9`, `R_TREBLE_INNER_MM = 99.0`, `R_TREBLE_OUTER_MM = 107.0`, `R_DOUBLE_INNER_MM = 162.0`, `R_DOUBLE_OUTER_MM = 170.0`. `SECTOR_ORDER = (20, 1, 18, 4, 13, 6, 10, 15, 2, 17, 3, 19, 7, 16, 8, 11, 14, 9, 12, 5)` en sentido horario desde arriba; `SECTOR_WIDTH_DEG = 18.0`.
- `CALIBRATION_POINTS_MM: tuple[tuple[float, float], ...]`: los cruces 20/5, 13/6, 17/3 y 8/11 sobre `R_DOUBLE_OUTER_MM`, en ángulos 99°, 9°, −81° y 189° (ejes: x a la derecha, y hacia arriba, 0° = derecha, antihorario).
- `@dataclass(frozen=True) class Hit: segment: int; multiplier: int`. `segment` vale 0 (fallo), 1–20 o 25 (bull), y `multiplier` vale 0, 1, 2 o 3. Propiedades: `points -> int` y `label -> str` (`"T20"`, `"D16"`, `"S5"`, `"25"`, `"50"`, `"0"`). `is_double -> bool` (incluye el bull de 50).
- `score_point(x_mm: float, y_mm: float) -> Hit`.
- `parse_hit(text: str) -> Hit`, que lanza `ValueError` con un mensaje en español si el texto no es válido.

- [ ] **Paso 1: pruebas que fallan**
  ```python
  def test_center_is_double_bull(): assert score_point(0, 0) == Hit(25, 2)
  def test_outer_bull(): assert score_point(10, 0).points == 25
  def test_top_treble_is_t20(): assert score_point(0, 103).label == "T20"
  def test_right_double_is_d6(): assert score_point(166, 0).label == "D6"
  def test_bottom_single_is_3(): assert score_point(0, -50).label == "S3"
  def test_left_single_is_11(): assert score_point(-130, 0).label == "S11"
  def test_outside_board_is_miss(): assert score_point(0, 175).points == 0
  def test_sector_boundary_side(): assert score_point(*polar(80, 98.9)).segment == 20 and score_point(*polar(80, 99.1)).segment == 5
  def test_calibration_points_on_double_outer(): assert all(abs(math.hypot(x, y) - 170) < 1e-9 for x, y in CALIBRATION_POINTS_MM)
  @pytest.mark.parametrize("txt,exp", [("T20", 60), ("t20", 60), ("D16", 32), ("S5", 5), ("5", 5), ("25", 25), ("B", 25), ("50", 50), ("DB", 50), ("0", 0), ("M", 0)])
  def test_parse_valid(txt, exp): assert parse_hit(txt).points == exp
  def test_parse_50_is_double(): assert parse_hit("50").is_double
  @pytest.mark.parametrize("txt", ["T25", "D0", "21", "X", "", "T", "D50"])
  def test_parse_invalid(txt): with pytest.raises(ValueError): parse_hit(txt)
  ```
  (`polar(r, deg)` es una función auxiliar de la prueba.)
- [ ] **Paso 2:** `scoring/.venv/bin/pytest scoring/tests/test_board.py -v` → FAIL (no existe el módulo).
- [ ] **Paso 3:** implementar. Ángulo: `deg = degrees(atan2(y, x))`; índice `int(((90 - deg + 9) % 360) // 18)` sobre `SECTOR_ORDER`. Radio: `≤ 6.35` → 50; `≤ 15.9` → 25; `< 99` → sencillo; `≤ 107` → triple; `< 162` → sencillo; `≤ 170` → doble; mayor → fallo.
- [ ] **Paso 4:** misma prueba → PASS.
- [ ] **Paso 5 (persona):** commit `scoring: puntaje por distancia y ángulo con medidas BDO/WDF`.

### Tarea 3: Calibración por homografía

**Archivos:** Crear `scoring/src/dartscore/calibration.py`, `scoring/tests/test_calibration.py`

**Interfaces:**
- Consume: `board.CALIBRATION_POINTS_MM`.
- Produce: `compute_homography(image_pts: list[tuple[float, float]]) -> np.ndarray` (3×3, imagen px → diana mm, con `cv2.getPerspectiveTransform`; los puntos van en el orden 20/5, 13/6, 17/3, 8/11; lanza `ValueError` si no son 4). `image_to_board(H, u, v) -> tuple[float, float]`. `board_to_image(H, x_mm, y_mm) -> tuple[float, float]` (usa la inversa). `board_diameter_px(image_pts) -> float` (promedio de las distancias entre puntos opuestos 0–2 y 1–3). `save_calibration(path, image_pts, frame_w, frame_h)` y `load_calibration(path) -> list[tuple[float, float]] | None`: sección `[calibration]` de `settings.local.toml` con `points_px`, `frame_width_px`, `frame_height_px` y `saved_at`. Escribe solo esa sección y conserva `[camera]` si existe.

- [ ] **Paso 1: pruebas que fallan.** Puntos sintéticos: `u = 500 + 2*x`, `v = 400 - 2*y` (2 px/mm, eje y invertido).
  ```python
  def test_center_maps_to_origin(): assert np.allclose(image_to_board(H, 500, 400), (0, 0), atol=1e-6)
  def test_roundtrip(): assert np.allclose(image_to_board(H, *board_to_image(H, 30, -70)), (30, -70), atol=1e-6)
  def test_t20_scores_through_homography(): assert score_point(*image_to_board(H, 500, 400 - 2*103)).label == "T20"
  def test_diameter_px(): assert board_diameter_px(pts) == pytest.approx(680)
  def test_wrong_count_raises(): with pytest.raises(ValueError): compute_homography(pts[:3])
  def test_save_load_roundtrip(tmp_path): ...  # conserva [camera] index = 1
  def test_load_missing_returns_none(tmp_path): assert load_calibration(tmp_path / "x.toml") is None
  ```
- [ ] **Paso 2:** correr → FAIL. **Paso 3:** implementar. **Paso 4:** correr → PASS.
- [ ] **Paso 5 (persona):** commit `scoring: calibración por 4 clics con homografía`.

### Tarea 4: Reglas de 501

**Archivos:** Crear `scoring/src/dartscore/game501.py`, `scoring/tests/test_game501.py`

**Interfaces:**
- Consume: `board.Hit`.
- Produce:
  - `@dataclass(frozen=True) class GameState: players: tuple[str, ...]; remaining: tuple[int, ...]; current: int; turn: int; darts: tuple[Hit, ...]; turn_start: int; winner: str | None`. `turn` es la ronda (empieza en 1 y sube cuando termina el último jugador); `darts` son los dardos del turno en curso; `turn_start` es lo que tenía el jugador actual al empezar su turno.
  - `new_game(players: list[str], start: int = 501) -> GameState`, que lanza `ValueError` si la lista está vacía.
  - `@dataclass(frozen=True) class DartOutcome: player: str; turn: int; dart_number: int; points: int; remaining_after: int; bust: bool; checkout: bool; turn_over: bool`.
  - `apply_dart(state, hit) -> tuple[GameState, DartOutcome]`, que lanza `GameOverError` si ya hay ganador.
- Reglas: tras restar, `r < 0`, `r == 1` o (`r == 0` y no `hit.is_double`) es bust: el jugador vuelve a `turn_start` y termina su turno. `r == 0` con doble gana. El turno termina al tercer dardo, por bust o al ganar.

- [ ] **Paso 1: pruebas que fallan**
  ```python
  def test_three_darts_then_next_player(): # 2 jugadores, T20 x3 → remaining (321, 501), current 1, turn 1
  def test_round_increments_after_last_player(): # 2 jugadores, 6 dardos → current 0, turn 2
  def test_bust_over_zero_reverts(): # remaining 40, dardo S20 luego T20 → bust, remaining 40, turno pasa
  def test_bust_on_one(): # remaining 3, S2 → bust, remaining 3
  def test_bust_zero_without_double(): # remaining 20, S20 → bust
  def test_checkout_double(): # remaining 32, D16 → checkout, winner jugador_1
  def test_checkout_bull_50(): # remaining 50, parse_hit("50") → checkout
  def test_25_does_not_checkout(): # remaining 25, parse_hit("25") → bust
  def test_dart_after_win_raises(): with pytest.raises(GameOverError): ...
  def test_single_player_turns(): # 1 jugador, 3 dardos → current 0, turn 2
  ```
  (Para fijar un `remaining` usar `dataclasses.replace(state, remaining=(40,), turn_start=40)`.)
- [ ] **Paso 2:** correr → FAIL. **Paso 3:** implementar. **Paso 4:** correr → PASS.
- [ ] **Paso 5 (persona):** commit `scoring: reglas de 501 con bust y cierre con doble`.

### Tarea 5: Registro JSONL y tubería única de dardos

**Archivos:** Crear `scoring/src/dartscore/eventlog.py`, `scoring/src/dartscore/pipeline.py`, `scoring/tests/test_eventlog.py`, `scoring/tests/test_pipeline.py`

**Interfaces:**
- `SCHEMA_VERSION = 1`. `new_session_id(now: datetime) -> str` con formato `YYYYMMDD-HHMMSS`.
- `class EventLog(path: Path, session_id: str, clock_ns=time.monotonic_ns, now=lambda: datetime.now().astimezone())`: `emit(event: str, t_mono_ns: int | None = None, **fields)` solo agrega al búfer; `flush()` escribe las líneas pendientes con `f.flush()` y deja el búfer vacío; `close()`. Crea las carpetas.
- `pipeline.record_dart(state, hit, *, session_id, throw_seq, origin, confidence, board_xy_mm, t_mono_ns) -> tuple[GameState, dict]`. El dict es el registro `dart_scored` sin los campos comunes: `throw_id` (provisional: `f"{session_id}-{throw_seq:04d}"`, hasta acordarlo con `coach/`), `player`, `turn`, `dart_number`, `board_x_mm`, `board_y_mm`, `position_source` (formato completo en `docs/2026-12-03-formato-eventos-dardos.md`), `sector` (label), `segment`, `multiplier`, `points`, `remaining_after`, `bust`, `checkout`, `turn_over`, `confidence`, `origin` (`"auto"` o `"manual"`; si no, `ValueError`).
- Deshacer: la app guarda una pila de `GameState`. `pipeline.undo(history: list[GameState]) -> GameState`, que quita el último estado y devuelve el anterior; con un solo estado lo devuelve sin cambios.

- [ ] **Paso 1: pruebas que fallan**
  ```python
  def test_emit_buffers_until_flush(tmp_path): # tras emit el archivo no existe o está vacío; tras flush tiene 1 línea
  def test_line_has_common_fields(tmp_path): # schema_version, session_id, ts con zona (+/-HH:MM), t_mono_ms int, event
  def test_t_mono_override(tmp_path): # emit(..., t_mono_ns=5_000_000) → t_mono_ms == 5
  def test_record_manual_dart(): # record_dart(new_game(["jugador_1"]), parse_hit("T20"), origin="manual", confidence=None, board_xy_mm=None, ...) → points 60, remaining_after 441, dart_number 1, origin "manual", board_x_mm None
  def test_record_rejects_bad_origin(): with pytest.raises(ValueError): ...
  def test_undo_after_bust_restores_previous(): # historia con bust → undo devuelve el estado previo al dardo del bust, igual con ==
  def test_undo_across_turn_change(): # tras el 3er dardo, undo vuelve al jugador anterior con 2 dardos
  ```
- [ ] **Paso 2:** correr → FAIL. **Paso 3:** implementar. **Paso 4:** correr → PASS.
- [ ] **Paso 5 (persona):** commit `scoring: registro JSONL y tubería única de dardos`.

### Tarea 6: Aplicación — cámara, calibración en pantalla y captura por teclado

**Archivos:** Crear `scoring/src/dartscore/camera.py`, `scoring/src/dartscore/ui.py`, `scoring/src/dartscore/app.py`, `scoring/src/dartscore/__main__.py`

**Interfaces:**
- `camera.CameraThread(index: int, width: int, height: int, reconnect_interval_s: float)`: `start()`, `latest() -> tuple[np.ndarray, int] | None` (cuadro y `t_mono_ns` tomado al recibirlo), `status -> str` (`"ok"`, `"lost"`, `"off"`), `actual_size -> tuple[int, int] | None`, `stop()`. Usa `cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)`. Buzón de un elemento protegido con `threading.Lock`; reintenta si la cámara se cae. No hace nada más.
- `ui.render(frame | None, state, input_text, message, calib_pts, calibrating_step, H) -> np.ndarray`: a la izquierda la cámara escalada con los anillos y las líneas de sector dibujados con `board_to_image` (si hay calibración), o "Sin cámara"; a la derecha el marcador (jugadores y restantes, jugador y ronda actuales, dardos del turno, texto en curso, mensaje de error o ayuda).
- `app.main(argv)`: `--players N` (por defecto 1). Lee `config.toml` y `settings.local.toml` (`[camera] index`, por defecto 0). Al arrancar emite a diagnostics `startup` con las versiones de Python, OpenCV y numpy, la config completa y su `config_sha256`, y el índice de cámara; luego `camera_opened` con `actual_width_px` y `actual_height_px`, o `camera_lost`/`camera_recovered`, y `perf_summary` (`fps`, `loop_ms_p50`) cada `perf_summary_interval_s`. Cada excepción de un cuadro va a `frame_error` con traza y el bucle sigue.
- Teclas: los caracteres válidos (`0-9 T D S B M`, sin distinguir mayúsculas) se agregan al texto; Enter → `parse_hit` → `record_dart(origin="manual", confidence=None)` → muestra → `darts.jsonl` (`dart_scored`); Backspace con texto vacío → `undo` y `dart_undone` con el `throw_id` deshecho; `k` → modo calibración (4 clics en orden 20/5, 13/6, 17/3, 8/11, con el siguiente cruce indicado en pantalla), guarda y emite `calibration_saved` con `board_diameter_px`, `frame_width_px` y `frame_height_px`; `n` → partida nueva (`game_started`); Esc dos veces → salir. También van a `darts.jsonl`: `game_started`, `turn_ended` y `game_won`.
- Orden en cada vuelta: leer el cuadro → procesar la tecla → `cv2.imshow` → `flush()` de los logs.
- Al arrancar escribe `scoring/logs/current_session.json` con `eventlog.write_current_session` (puntero para `coach/`). Al deshacer emite `dart_undone` con `pipeline.undone_record`.
- Arranque: `cd scoring && PYTHONPATH=src .venv/bin/python -m dartscore --players 2`.

- [ ] **Paso 1:** implementar `camera.py`, `ui.py`, `app.py` y `__main__.py`.
- [ ] **Paso 2:** `scoring/.venv/bin/pytest scoring/tests -v` → todo pasa (sin regresiones).
- [ ] **Paso 3 (persona, sin cámara):** arrancar con el iPhone desconectado → la ventana dice "Sin cámara"; jugar 3 turnos por teclado, probar `T25` (rechazado), un bust y Backspace. Revisar que `darts.jsonl` y `diagnostics.jsonl` tengan esos eventos.
- [ ] **Paso 4 (persona):** commit `scoring: app con captura por teclado, cámara y calibración`.

### Tarea 7: Prueba física y cierre del día

- [ ] **Paso 1 (persona):** montar el iPhone fijo, viendo la diana completa, fuera de la trayectoria de los dardos y con un ángulo de hasta ~40° (regla S2; punto de partida: posición D1, ~2.33 m de la diana, ~2.07 m de alto). Más cerca da más píxeles. **Center Stage apagado** (Centro de control → Efectos de video). Si el índice 0 no es el iPhone, poner `[camera] index = 1` en `scoring/settings.local.toml`.
- [ ] **Paso 2 (persona):** `k` y 4 clics. Anotar `actual_width_px`, `actual_height_px`, `board_diameter_px`, `board_minor_px` y `viewing_angle_deg` de los logs; si el ángulo pasa de `max_viewing_angle_deg` (config), la app avisa. Criterio para el día 2: con menos de ~400 px de diámetro, probar el zoom 2x/3x (otra app de streaming) antes de programar la detección.
- [ ] **Paso 3 (persona):** jugar una partida completa de 501 con 2 jugadores, anotando por teclado. Comparar el marcador final con la suma a mano.
- [ ] **Paso 4:** actualizar `STATUS.md` con la evidencia: pruebas que pasaron (número), partida jugada (dardos, turnos, ganador), píxeles de la diana y lo que falló.
- [ ] **Paso 5 (persona):** Bloque C: `git add` de `scoring/STATUS.md` y este plan por ruta, commit `scoring: estado del día 1`, push y PR. Avisar al compañero/a que el PR toca `docs/superpowers/plans/`.

## Pendiente de acordar con `coach/` (no bloquea el día 1)

- Cómo se genera `throw_id` (hoy provisional, `<session_id>-<nnnn>`) y quién lo crea.
- El reloj común: `t_mono_ms` solo sirve dentro de la misma computadora; entre dos computadoras hay que alinear con `ts` y `chrony`/NTP, o con un evento de sincronización.
- Si compartimos computadora y proyector.
- El documento del formato de eventos en `docs/` se escribe cuando esto esté acordado, con aviso previo.
