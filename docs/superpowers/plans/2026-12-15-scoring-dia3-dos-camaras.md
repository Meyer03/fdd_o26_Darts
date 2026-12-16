# Scoring — Día 3: dos cámaras de la diana — Plan de implementación

> **Para agentes:** SUB-SKILL REQUERIDA: usa superpowers:subagent-driven-development (recomendado) o superpowers:executing-plans para ejecutar este plan tarea por tarea. Los pasos usan casillas (`- [ ]`).
>
> **Regla del repo:** la persona ejecuta **todos** los comandos de Git (`AGENTS.md`). En cada paso "Commit", el agente **propone** los comandos en bloques listos para copiar, con `git add` por ruta y sin `Co-Authored-By` ni pie de Claude, y espera a que la persona los corra. Los pasos 🧍 los hace la persona (cámara, lanzar dardos, marcar puntas); el agente le da el comando y le recuerda pulsar `R` al ir por los dardos y otra vez al volver.

**Meta:** ≥ 90 % de dardos automáticos correctos en partida (% corregido a mano ≤ 10 % con `dartscore.baseline`), combinando dos cámaras de la diana.

**Arquitectura:** la cámara 1 conserva el vigilante de hoy y manda el ritmo. La cámara 2 tiene su propia referencia y se analiza con la misma `analyze_change` cuando la cámara 1 detecta un dardo. Un módulo puro, `fusion.py`, calcula tres pistas en mm (punta de la cámara 1, punta de la cámara 2 y cruce de los ejes) y decide con el método de `[fusion] method`. El método se elige midiendo sobre pares de capturas con la punta real marcada a mano.

**Stack:** Python 3.12, OpenCV 4.14, numpy y pytest (entorno en `scoring/.venv`). Sin dependencias nuevas.

**Diseño:** `docs/superpowers/specs/2026-12-15-scoring-dos-camaras-design.md`. Léelo antes de empezar, junto con `AGENTS.md`, `scoring/AGENTS.md`, `docs/2026-12-03-principios-arquitectura.md` y `scoring/STATUS.md`.

**Comandos** (desde `scoring/`):
- Pruebas: `.venv/bin/pytest tests -q` (hoy: 213 passed; anótalo antes de empezar).
- App: `PYTHONPATH=src .venv/bin/python -m dartscore --camera 1 --camera2 <n> --capture`

## Restricciones globales

- Sin modelos entrenados ni DeepDarts. Sin dependencias nuevas. Solo 501.
- `scoring/` no importa nada de `coach/`. El formato de eventos (`docs/2026-12-03-formato-eventos-dardos.md`) **no cambia**: los detalles de las dos cámaras van a `diagnostics.jsonl`.
- Sin `--camera2` y sin `[camera_2]` en `settings.local.toml`, la app se comporta exactamente como hoy. `tests/fixtures/` y `baseline.json` no se tocan, y `test_fixtures_do_not_regress` debe seguir pasando en cada tarea.
- Lo que decide son funciones puras con pruebas (S3). Los umbrales nuevos van en `config.toml [fusion]`; cada salón los puede sobrescribir en `settings.local.toml [fusion]`, y una clave desconocida es un error.
- Un hilo de captura por cámara; el resto, en el hilo principal (principio 6). Una falla de la cámara 2 nunca detiene la partida (S4).
- Una hipótesis por commit (S6): el antes y el después, sobre los pares fijos **y** sobre todas las capturas de pares.
- Textos en pantalla sin tildes (fuentes Hershey de OpenCV).

## Foco de revisión

1. **Cámara 2 perdida a media partida** (Iriun por Wi-Fi): el dardo sale con la cámara 1 sola, el aviso "Camara 2 perdida" queda en pantalla y `dart_pair` registra `camera2_kind="unavailable"`. Prueba en la Tarea 5.
2. **Cámara 2 que no se aquieta** (el jugador pasa por delante solo en esa vista): a los `pair_wait_s` se decide con la cámara 1 y queda `camera2_kind="not_quiet"`. Prueba en la Tarea 5.
3. **Clic de corrección en la vista de la cámara 2 sin calibrarla:** no anota nada, muestra "Camara 2 sin calibrar: pulsa K y da los clics en su vista" y no lanza excepción. Prueba en la Tarea 2.
4. **Calibración de la cámara 2 a otra resolución** (Iriun cambia de 1080p a 720p): aviso de recalibrar para esa cámara y la fusión desactivada hasta recalibrar. Prueba en la Tarea 4.
5. **Ejes casi paralelos** (cámaras de un mismo lado o dardo alineado con una cámara): `cross` y `cross_checked` caen a `best`; nunca un cruce lejano. Prueba en la Tarea 6.

---

## Tarea 0 🧍: abrir la rama y fijar las reglas nuevas

- [ ] **Paso 1 (persona):** bloque B del ritual, con `main` ya al día (bloque A hecho el 2026-12-15, en `8e684b7`).
  ```bash
  git switch -c scoring-dos-camaras-dia3
  ```
- [ ] **Paso 2:** en `scoring/AGENTS.md`:
  - **S2:** "Hardware: … Cámara: iPhone 13 Pro Max" pasa a "Cámaras: una o dos de la diana (iPhone 13 Pro Max por Continuity Camera y un teléfono con Iriun Webcam)". Agregar: "Con dos cámaras, las dos de lado, más arriba que el centro (entre las 10 y las 2 vistas desde la diana); cada una se calibra con `K`".
  - **S5:** agregar "Los casos de dos cámaras van en `scoring/tests/fixtures_pair/` con la misma regla de privacidad; `scoring/tests/fixtures/` no se modifica".
  - En `scoring/STATUS.md`, cambiar "Plan vigente" a este plan.
- [ ] **Paso 3:** `.venv/bin/pytest tests -q` → anotar el número de pruebas que pasan (punto de partida).
- [ ] **Paso 4 (persona): commit.**
  ```bash
  git add docs/superpowers/specs/2026-12-15-scoring-dos-camaras-design.md docs/superpowers/plans/2026-12-15-scoring-dia3-dos-camaras.md scoring/AGENTS.md scoring/STATUS.md
  ```
  ```bash
  git commit -m "scoring: diseño y plan del día 3 (dos cámaras); S2 y S5 admiten dos cámaras"
  ```

---

## Fase 1 — Dos cámaras abiertas y calibradas, con detección igual que hoy (Tareas 1–5)

### Tarea 1: Calibración por cámara, separación entre cámaras y `[fusion]`

**Archivos:**
- Modificar: `scoring/src/dartscore/calibration.py`, `scoring/src/dartscore/detection_config.py` y `scoring/config.toml`.
- Pruebas: `scoring/tests/test_calibration.py` y `scoring/tests/test_detection_config.py`.

**Interfaces:**
- Produce:
  - `save_calibration(path, image_pts, frame_w, frame_h, section: str = "calibration") -> None` y `load_calibration(path, section: str = "calibration") -> list[Point] | None`. Las otras secciones del archivo se conservan.
  - `view_azimuth_deg(H: np.ndarray) -> float`, en [0, 180): ángulo sobre la diana (grados; x a la derecha, y hacia arriba, antihorario desde +x) del diámetro proyectado **más corto** del aro de dobles. Es la dirección desde donde mira la cámara. Reusa el muestreo de `viewing_geometry` (`VIEW_SAMPLES`).
  - `camera_separation_deg(H1, H2) -> float`, en [0, 180]: diferencia entre `camera_direction_deg` de las dos (de qué lado está cada cámara, en [0, 360), por el gradiente de la escala de área de la homografía en el centro).
  - `dart_lines_angle_deg(H1, H2) -> float`, en [0, 90]: `d = abs(view_azimuth_deg(H1) - view_azimuth_deg(H2)) % 180; return min(d, 180 - d)`.
  - *Corrección (2026-12-15, tras la sesión `20261215-174606`):* la versión original de `camera_separation_deg` era la fórmula que hoy es `dart_lines_angle_deg`; no distinguía izquierda de derecha y dio 6° con cámaras enfrentadas.
  - `FusionConfig` (dataclass congelada, en `detection_config.py`) con `method: str`, `pair_wait_s: float`, `min_camera_separation_deg: float`, `min_cross_deg: float`, `max_cross_shift_mm: float`, `agree_mm: float`, `uncertainty_mm: float` y `as_dict()`.
  - `FUSION_METHODS = ("cam1", "best", "mean", "cross", "cross_checked")`.
  - `load_fusion_config(config: dict, settings: dict) -> tuple[FusionConfig, list[str]]`, con las mismas reglas que `load_detection_config` y además `ValueError` si `method` no está en `FUSION_METHODS`.
- Valores iniciales en `config.toml`:
  ```toml
  [fusion]
  # Dos cámaras de la diana (plan del día 3). agree_mm y method se fijan midiendo (Tarea 8).
  method = "cam1"
  pair_wait_s = 0.6
  min_camera_separation_deg = 40.0
  min_cross_deg = 25.0
  max_cross_shift_mm = 100.0
  agree_mm = 5.0
  uncertainty_mm = 2.0
  ```
  - *Agregado después de la Tarea 6 (sesión `20261215-174606`, 8 pares marcados):* método `mean_agree` y clave `mean_max_spread_mm = 12.0`. Hipótesis: promediar solo cuando las dos puntas coinciden evita que una cámara 2 muy equivocada arrastre el promedio. Medido sobre esos 8 pares: error de la punta (mediana / p90) 6.0 / 9.5 mm con `cam1` → 4.4 / 8.6 mm con `mean_agree`; aciertos 7/8 en los dos. Pruebas: `test_mean_agree_*` en `test_fusion.py` y `test_fusion_config_has_mean_agree`.

- [ ] **Paso 1: pruebas que fallan.** En `test_calibration.py`, un helper `_squashed_H(theta_deg, c=math.cos(math.radians(32)))` que comprime los `CALIBRATION_POINTS_MM` por el factor `c` a lo largo de la dirección `theta` (en mm de la diana), voltea y para pasarlos a la imagen y desplaza a (800, 500), y llama a `compute_homography`.
  - `test_view_azimuth_follows_squashed_direction`: `view_azimuth_deg(_squashed_H(90))` ≈ 90 y `view_azimuth_deg(_squashed_H(45))` ≈ 45 (tolerancia 2°).
  - `test_dart_lines_angle_from_squash_axes` (antes `test_camera_separation`), con `dart_lines_angle_deg`: `camera_separation_deg(_squashed_H(135), _squashed_H(45))` ≈ 90; `(_squashed_H(10), _squashed_H(170))` ≈ 20; `(_squashed_H(0), _squashed_H(0))` ≈ 0 (tolerancia 2°).
  - `test_second_calibration_section_keeps_first`: `save_calibration(p, pts1, 1920, 1080)`, después `save_calibration(p, pts2, 1280, 720, section="calibration_2")`. `load_calibration(p) == pts1` y `load_calibration(p, "calibration_2") == pts2`.
  - En `test_detection_config.py`:
    - `test_fusion_config_loads_and_overrides`: `load_fusion_config` con `config.toml` real y `{"fusion": {"method": "mean"}}` → `method == "mean"`, overrides `["method"]`.
    - `test_fusion_config_rejects_unknown_method_and_keys`: `method="magic"` → `ValueError`; clave `"foo"` → `ValueError`.
- [ ] **Paso 2:** `.venv/bin/pytest tests/test_calibration.py tests/test_detection_config.py -q` → FAIL (no existen las funciones).
- [ ] **Paso 3:** implementar las interfaces de arriba y agregar `[fusion]` a `config.toml`.
- [ ] **Paso 4:** `.venv/bin/pytest tests -q` → todo pasa, incluida la regresión de casos fijos.
- [ ] **Paso 5 (persona): commit.**
  ```bash
  git add scoring/src/dartscore/calibration.py scoring/src/dartscore/detection_config.py scoring/config.toml scoring/tests/test_calibration.py scoring/tests/test_detection_config.py
  ```
  ```bash
  git commit -m "scoring: calibración por cámara, separación entre cámaras y configuración [fusion]"
  ```

### Tarea 2: Controller con dos cámaras (`K` calibra la cámara donde se da el primer clic; clic de corrección en cualquiera)

**Archivos:**
- Modificar: `scoring/src/dartscore/controller.py`.
- Pruebas: `scoring/tests/test_controller.py`.

**Interfaces:**
- Consume: `save_calibration`, `load_calibration`, `camera_separation_deg` y `board_to_image` (Tarea 1).
- Produce:
  - `Controller.__init__(..., min_camera_separation_deg: float = 40.0)`. Carga `self.calib_pts2` y `self.H2` de la sección `calibration_2`, y tiene `self.frame_size2: tuple[int, int] | None = None`, `self.calibrating_camera: int | None = None` y `self.camera_separation_deg: float | None`.
  - `ctrl.H` y `ctrl.calib_pts` siguen siendo **de la cámara 1** y todo el marcador sigue en píxeles de la cámara 1, incluidos `DartInput.tip_px` y `click_snap_px`.
  - `start_calibration()` (tecla `K`) empieza a calibrar sin fijar la cámara. Mensaje: "Calibrar: da los 4 clics en la vista de la camara que quieres calibrar (cruce 20/5 primero). Esc cancela."
  - `handle_click(u, v, camera: int = 1)` recibe píxeles **del cuadro de esa cámara**:
    - **Calibrando:** el primer clic fija `calibrating_camera`. Los clics en la otra cámara se ignoran con el aviso "Sigue en la camara N". Al cuarto clic se guarda en `calibration` o en `calibration_2`, según la cámara, con el tamaño de `frame_size` o de `frame_size2`. El diag `calibration_saved` gana el campo `camera: 1 | 2`. Al guardar cualquiera de las dos se pone `watch_reset_needed = True`.
    - **Corrigiendo, en la cámara 2:**
      - sin calibrar → mensaje "Camara 2 sin calibrar: pulsa K y da los clics en su vista";
      - calibrada → `xy = image_to_board(H2, u, v)` y luego `click_dart(*board_to_image(H, *xy))`;
      - si la cámara 1 no está calibrada, el clic se ignora con "Camara 1 sin calibrar: pulsa K".
  - Tras guardar una calibración con las dos presentes: calcula `camera_separation_deg`, emite el diag `camera_separation` (`separation_deg`, `camera1_direction_deg`, `camera2_direction_deg`, `dart_lines_angle_deg`) y, si queda bajo `min_camera_separation_deg`, avisa con error: "Las camaras miran casi desde el mismo lado (N grados). Sube una o muevela al otro lado y pulsa K."

- [ ] **Paso 1: pruebas que fallan** (usa el `Controller` de las pruebas existentes con `tmp_path` para los settings):
  - `test_first_calibration_click_picks_camera_2`: `frame_size2 = (1280, 720)`, `K` y 4 clics con `camera=2` → `load_calibration(settings, "calibration_2")` es igual a los clics, `ctrl.H` no cambia, `ctrl.H2` no es `None` y el diag `calibration_saved` trae `camera == 2`.
  - `test_calibration_ignores_clicks_on_other_camera`: `K`, el primer clic en la cámara 1 y luego un clic en la cámara 2 → `len(ctrl.calibrating) == 1` y el mensaje contiene "Sigue en la camara 1".
  - `test_click_on_camera_2_maps_to_camera_1_pixels`: la H de la cámara 1 es `synth.H` y H2 es otra homografía conocida. Un clic con `camera=2` sobre la imagen de T20 en la cámara 2 anota `T20`, con `inputs[-1].tip_px` ≈ `board_to_image(synth.H, *xy)` (tolerancia 0.5 px).
  - `test_click_on_camera_2_without_calibration_is_ignored` (Foco 3): sin H2, un clic con `camera=2` → no se anota nada, el mensaje contiene "Camara 2 sin calibrar" y no hay excepción.
  - `test_close_cameras_warn_on_calibration`: con cámaras de perspectiva (`synth.camera_pts`) a 100° y 80°, el diag registra una separación ≈ 20 y `message_is_error` es True.
  - `test_opposite_cameras_do_not_warn`: cámaras a 180° y 330° → separación ≈ 150, líneas ≈ 30, sin aviso.
  - `test_single_camera_calibration_unchanged`: sin `frame_size2`, `K` y 4 clics (sin `camera`) → se guarda en `calibration`, como hoy.
- [ ] **Paso 2:** `.venv/bin/pytest tests/test_controller.py -q` → FAIL.
- [ ] **Paso 3:** implementar.
- [ ] **Paso 4:** `.venv/bin/pytest tests -q` → todo pasa.
- [ ] **Paso 5 (persona): commit.**
  ```bash
  git add scoring/src/dartscore/controller.py scoring/tests/test_controller.py
  ```
  ```bash
  git commit -m "scoring: controller con dos cámaras; K calibra la del primer clic y el clic corrige desde cualquiera"
  ```

### Tarea 3: `dartscore.cameras` — qué número tiene cada cámara

**Archivos:**
- Crear: `scoring/src/dartscore/cameras.py`.
- Pruebas: `scoring/tests/test_cameras.py`.

**Interfaces:**
- Produce:
  - `CameraProbe` (dataclass congelada): `index: int`, `ok: bool`, `width: int | None`, `height: int | None`.
  - `probe(max_index: int = 5, opener=None) -> list[tuple[CameraProbe, np.ndarray | None]]`. `opener(index) -> (ok, frame)`; por defecto abre `cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)`, pide 1920×1080, lee un cuadro y libera.
  - `format_table(probes: list[CameraProbe]) -> str`.
  - `main()`: imprime la tabla y guarda `logs/cameras/<index>.jpg` de las que respondieron. `logs/` no se sube.
- Uso: `PYTHONPATH=src .venv/bin/python -m dartscore.cameras`

- [ ] **Paso 1: pruebas que fallan.**
  - `test_probe_reports_each_index`: con un `opener` falso que responde en 0 (1920×1080) y en 2 (1280×720) → `[p.ok for p, _ in probe(3, opener)] == [True, False, True, False]`, con las resoluciones correctas.
  - `test_format_table_marks_missing`: la tabla contiene `"0"`, `"1920x1080"` y, para el 1, `"no responde"`.
- [ ] **Paso 2:** `.venv/bin/pytest tests/test_cameras.py -q` → FAIL.
- [ ] **Paso 3:** implementar.
- [ ] **Paso 4:** `.venv/bin/pytest tests -q` → todo pasa.
- [ ] **Paso 5 (persona): commit.**
  ```bash
  git add scoring/src/dartscore/cameras.py scoring/tests/test_cameras.py
  ```
  ```bash
  git commit -m "scoring: herramienta para ver qué índice tiene cada cámara"
  ```

### Tarea 4: App y pantalla con las dos cámaras a la vez

**Archivos:**
- Modificar: `scoring/src/dartscore/app.py` y `scoring/src/dartscore/ui.py`.
- Pruebas: `scoring/tests/test_ui.py` y `scoring/tests/test_app_detection.py`.

**Interfaces:**
- Consume: la Tarea 2 (`ctrl.H2`, `ctrl.frame_size2`, `ctrl.calibrating_camera` y `handle_click(u, v, camera)`) y `load_fusion_config` (Tarea 1).
- Produce:
  - `parse_args`: `--camera2 INT`, por defecto `settings["camera_2"]["index"]` o `None`. Con `None` no se crea el segundo `CameraThread` y la pantalla y todo lo demás son como hoy.
  - `startup` registra `camera2_index` y `fusion_config`. `perf_summary` agrega `camera2_fps` y `camera2_status`.
  - La revisión del tamaño de la calibración se hace por cámara (`_check_calibration_size(ctrl, fields, diag, camera)`), leyendo `calibration` o `calibration_2` de `ctrl.settings_path`, no de la constante `SETTINGS_PATH`, para poder probarla con `tmp_path`. Si no coincide en la cámara 2: diag `calibration_size_mismatch` con `camera: 2`, el aviso "La calibracion de la camara 2 es de otra resolucion. Pulsa K y da los clics en su vista." y `ctrl.H2 = None` hasta recalibrar.
  - `ui.View` (dataclass congelada): `camera: int`, `x0: int`, `y0: int` (dónde empieza en la ventana), `src: tuple[int, int, int, int]` (el rectángulo del cuadro que se muestra, en px del cuadro) y `scale: float`.
  - `ui.view_source(H: np.ndarray | None, frame_size, margin_mm: float = 20.0) -> tuple[int, int, int, int]`: sin H, el cuadro completo; con H, el rectángulo que encierra el círculo de 280 mm (`sentinel_outer_mm`) más `margin_mm`, recortado al cuadro.
  - `ui.layout2(frame_sizes: list[tuple[int, int] | None], Hs: list[np.ndarray | None], display_width_px: int) -> list[View]`: con una cámara, una vista igual a la de `layout` de hoy (cuadro completo, todo el ancho menos `PANEL_W`); con dos, dos vistas lado a lado, cada una de `(display_width_px - PANEL_W) // 2` de ancho, con la misma altura y centradas.
  - `ui.window_to_frame(views, x, y) -> tuple[int, float, float] | None`: `(cámara, u, v)` en px del cuadro de esa cámara, o `None` si el clic cae fuera de las vistas. El `on_mouse` de la app lo usa y llama a `ctrl.handle_click(u, v, camera)`.
  - `ui.render(frames: list[np.ndarray | None], ctrl, views: list[View], overlays: list[dict | None], statuses: list[str], info: dict) -> np.ndarray`: dibuja cada vista con sus anillos (el overlay de su H) y sus dardos.
  - `ui.dart_point(ctrl, tip_px_cam1, camera: int) -> tuple[float, float] | None`: en la cámara 1 devuelve el mismo punto; en la 2, `board_to_image(H2, *image_to_board(H, *tip_px_cam1))`, o `None` si falta alguna H. `_draw_darts` lo usa en cada vista.
  - Mientras se calibra, la vista de `calibrating_camera` (o las dos, antes del primer clic) muestra el cuadro completo.
  - `info` lleva una línea por cámara: `"cam 1: 1920x1080 (ok), 610 px, 31 grados"`, `"cam 2: …"` y `"separacion: 78 grados"`.

- [ ] **Paso 1: pruebas que fallan.**
  - `test_layout2_single_camera_matches_today`: `layout2([(1920, 1080)], [None], 1280)` da una sola vista en (0, 0) con `scale == (1280 - PANEL_W) / 1920` y `src == (0, 0, 1920, 1080)`, igual que la pantalla de hoy.
  - `test_layout2_two_cameras_side_by_side`: con dos cámaras calibradas, las dos vistas no se enciman, la segunda empieza donde termina la primera y su ancho suma `1280 - PANEL_W` (± 1 px).
  - `test_view_source_crops_to_board`: con `synth.H` y un cuadro de 800×700, el rectángulo contiene los 4 puntos de calibración y es más chico que el cuadro; sin H, es el cuadro completo.
  - `test_window_to_frame_maps_each_view`: un clic en el centro de la segunda vista da `camera == 2` y el centro de su `src`, y un clic sobre el panel da `None`.
  - `test_render_two_views_draws_both`: `render` con dos cuadros distintos devuelve una imagen de `display_width_px` de ancho en la que las dos mitades difieren.
  - `test_dart_point_on_camera_2_projects_through_board`: con H y H2 conocidas, el punto de T20 en la cámara 1 se convierte en el punto de T20 en la cámara 2 (tolerancia 0.5 px). Sin H2 → `None`.
  - `test_parse_args_camera2_defaults_to_none`: `parse_args([])` da `camera2 is None` y `parse_args(["--camera2", "2"])` da `camera2 == 2`.
  - `test_size_mismatch_on_camera_2_disables_it`: con `_check_calibration_size(ctrl, {"actual_width_px": 1280, "actual_height_px": 720}, diag, camera=2)` y `calibration_2` guardada a 1920×1080 → `ctrl.H2 is None` y hay un diag con `camera == 2`.
- [ ] **Paso 2:** `.venv/bin/pytest tests/test_ui.py tests/test_app_detection.py -q` → FAIL.
- [ ] **Paso 3:** implementar. En el bucle: leer las dos cámaras, pasar `ctrl.frame_size` y `ctrl.frame_size2`, armar las vistas con `layout2` y dibujar con `render`. `layout` y `render` de hoy se reemplazan por los nuevos; las pruebas existentes de `test_ui.py` que los usan se adaptan a la firma nueva sin cambiar lo que comprueban, y el cambio se justifica en el PR (S5). La detección todavía usa solo la cámara 1 (la Tarea 5 conecta la 2).
- [ ] **Paso 4:** `.venv/bin/pytest tests -q` → todo pasa.
- [ ] **Paso 5 🧍 (persona, prueba corta sin dardos):**
  1. Instalar y abrir Iriun en la Mac y en el teléfono.
  2. Correr `PYTHONPATH=src .venv/bin/python -m dartscore.cameras` y decirle al agente los índices.
  3. Montar las dos cámaras (diseño §5) y correr `PYTHONPATH=src .venv/bin/python -m dartscore --camera 1 --camera2 <n>`.
  4. `K` con los 4 clics en la vista de la cámara 1; otra vez `K` con los 4 clics en la vista de la cámara 2.
  5. Ver que las dos dianas quedan lado a lado y se distinguen bien los anillos.
  6. El agente revisa en `diagnostics.jsonl`: `camera_opened` de las dos (¿qué resolución da Iriun?), `calibration_saved` con `board_minor_px` ≥ 400 en ambas, `camera_separation`, y que no haya marca de Iriun sobre la diana.
- [ ] **Paso 6 (persona): commit.**
  ```bash
  git add scoring/src/dartscore/app.py scoring/src/dartscore/ui.py scoring/tests/test_ui.py scoring/tests/test_app_detection.py
  ```
  ```bash
  git commit -m "scoring: app con las dos cámaras a la vez, cada una recortada a la diana"
  ```

### Tarea 5: Seguir la cámara 2 junto a la 1, con `dart_pair` y captura de pares (método `cam1`)

**Archivos:**
- Crear: `scoring/src/dartscore/pairing.py`.
- Modificar: `scoring/src/dartscore/tip.py`, `scoring/src/dartscore/analyze.py`, `scoring/src/dartscore/fixtures.py` y `scoring/src/dartscore/app.py`.
- Pruebas: `scoring/tests/test_pairing.py`, `scoring/tests/test_tip.py` y `scoring/tests/test_fixtures.py`.

**Interfaces:**
- Produce:
  - `TipEstimate` gana `axis: tuple[float, float]`: vector unitario del eje, que apunta de la aleta a la punta (hacia el extremo elegido), y `center: tuple[float, float]`: la media de los píxeles. Los dos van en px del recorte.
  - `ChangeResult` gana el último campo `axis_px: tuple[tuple[float, float], tuple[float, float]] | None = None`, con `(centro en px del cuadro completo, dirección unitaria)`. **No cambia ninguna decisión:** la regresión de casos fijos debe dar exactamente lo mismo.
  - `pairing.SecondView(geom: BoardGeometry, cfg: DetectionConfig)`:
    - `feed(gray_crop: np.ndarray, t_ns: int) -> None`: guarda el último cuadro y mide el movimiento contra el anterior, con la misma `motion_fraction` a `work_scale` y el mismo umbral que el vigilante.
    - `quiet_for_ns(t_ns: int) -> int`: cuánto lleva quieta (0 si se mueve o no hay cuadros).
    - `set_reference() -> None`: la referencia pasa a ser el último cuadro.
    - `observe() -> ChangeResult`: `analyze_change(ref, último, geom, cfg)`, o `ChangeResult("none", ...)` si falta la referencia o el cuadro.
    - `reference_stale: bool`: se pide renovar la referencia y se aplica en el siguiente cuadro quieto.
  - `pairing.PairDecision` (dataclass congelada): `cam1: ChangeResult`, `cam2: ChangeResult | None`, `camera2_kind: str` (`"dart"`, `"none"`, `"occluded"`, …, `"not_quiet"` o `"unavailable"`) y `waited_ms: float`.
  - `pairing.PairWaiter(cfg: FusionConfig, quiet_ns: int)`:
    - `start(cam1: ChangeResult, t_ns: int) -> None`
    - `poll(second: SecondView | None, t_ns: int) -> PairDecision | None`. Resuelve cuando la cámara 2 lleva `quiet_ns` quieta: `observe`, luego `set_reference`. También resuelve al pasar `pair_wait_s` (`"not_quiet"`) o en el acto si `second is None` (`"unavailable"`).
  - `CaptureWriter.add_pair(cam1: tuple[before, after, calib_pts, roi_origin, tip_px], cam2: tuple[...] | None, record_index, detected_sector, extra: dict) -> Path` escribe en `<root>/<nnnn>/`:
    - `pair.json`: `kind`, `expected_sector`, `source_session`, `notes`, `waited_ms`, `camera2_kind`;
    - `cam1/` y `cam2/`: cada una un caso de una cámara completo, con `write_case`.
    - `finalize` pone `expected_sector` en `pair.json` y en los dos `case.json`. Si el dardo se corrigió con clic, ese clic va a `cam1/case.json` como `expected_tip_px`.
  - `fixtures.list_pairs(root) -> list[Path]`: carpetas con `pair.json`.
  - En `app._Detection`, con cámara 2:
    - `DartLanded` de la cámara 1 → `PairWaiter.start`.
    - Cada cuadro → `SecondView.feed` y `PairWaiter.poll`.
    - Con la decisión: la propuesta sigue siendo la de hoy, `propose(r.tip_px, ctrl.H, …)` (método `cam1`). Se emite el diag `dart_pair` con `throw_id`, `waited_ms`, `camera2_kind`, `cam2_tip_px`, `cam2_area_mm2` y `cam2_quality`. Con `--capture` se guarda el par en `logs/<sesión>/captures_pair/`.
    - Cada vez que cambia `watcher.reference` por otra causa (none, retiro, reinicio) → `SecondView.set_reference()`, o `reference_stale = True` si la cámara 2 se mueve.
    - La cámara 2 perdida → `second = None` y el aviso "Camara 2 perdida: sigo con la camara 1". Al recuperarse → `set_reference` en el siguiente cuadro quieto.

- [ ] **Paso 1: pruebas que fallan** (con `synth.board_frame` y `synth.draw_dart`):
  - `test_tip_axis_points_to_tip`: un dardo sintético con la punta en (300, 200) y ángulo 30° → el `axis` de `locate_tip` apunta de `center` hacia la punta (producto punto con `tip - center` > 0.95·|tip − center|).
  - `test_change_result_axis_is_in_full_frame`: `analyze_change` de un dardo sintético → `axis_px[0]` cerca del centro del dardo en px del cuadro (≤ 3 px).
  - `test_pair_waiter_waits_for_quiet_second_view`: la cámara 2 se mueve durante 0.3 s y luego se aquieta. `poll` devuelve `None` hasta que lleva `quiet_ns` quieta, y la decisión trae `camera2_kind == "dart"` y `waited_ms` > 0.
  - `test_pair_waiter_times_out_not_quiet`: la cámara 2 se mueve siempre → a `pair_wait_s` sale `camera2_kind == "not_quiet"` con `cam2 is None`.
  - `test_pair_waiter_without_second_camera`: `poll(None, t)` sale en el acto con `"unavailable"`.
  - `test_add_pair_writes_two_loadable_cases`: `add_pair` + `finalize` → `load_case(d / "cam1")` y `load_case(d / "cam2")` cargan, y `pair.json["expected_sector"]` es el del record.
- [ ] **Paso 2:** `.venv/bin/pytest tests/test_pairing.py tests/test_tip.py tests/test_fixtures.py -q` → FAIL.
- [ ] **Paso 3:** implementar.
- [ ] **Paso 4:** `.venv/bin/pytest tests -q` → todo pasa. Comprobar además que la regresión de casos fijos da lo mismo que `baseline.json`: `PYTHONPATH=src .venv/bin/python -m dartscore.evaluate tests/fixtures` → el mismo resumen (dardos 15/28).
- [ ] **Paso 5 (persona): commit.**
  ```bash
  git add scoring/src/dartscore/pairing.py scoring/src/dartscore/tip.py scoring/src/dartscore/analyze.py scoring/src/dartscore/fixtures.py scoring/src/dartscore/app.py scoring/tests/test_pairing.py scoring/tests/test_tip.py scoring/tests/test_fixtures.py
  ```
  ```bash
  git commit -m "scoring: la cámara 2 acompaña a la 1 (dart_pair) y se guardan pares de capturas"
  ```

---

## Fase 2 — Medir cuál decisión acierta más (Tareas 6–8)

> *Cambio posterior a las Tareas 2 y 4 (2026-12-15, pedido de la persona):* la calibración va de una cámara a la vez (`K`: 1 → 2; `1`/`2` eligen; `Esc` cancela lo que falta), la vista de la cámara que se calibra ocupa todo el ancho (`ui.screen_views`), con lupa (`LOUPE_ZOOM` = 6) y guía (`calibration_guide`). Pruebas: `test_calibration_goes_camera_1_then_camera_2`, `test_esc_on_camera_2_keeps_camera_1`, `test_key_1_restarts_on_camera_1`, `test_key_2_without_second_camera_does_nothing`, `test_calibration_starts_on_camera_2_when_camera_1_missing`, `test_calibration_shows_only_the_calibrating_camera_full`, `test_loupe_magnifies_around_cursor` y `test_guide_marks_next_calibration_point`. `test_first_calibration_click_picks_camera_2` pasó a `test_calibration_key_2_switches_to_camera_2`, y las dos pruebas de separación ya no pulsan `K` otra vez.

### Tarea 6: `fusion.py` (las pistas y los métodos) y `evaluate_pair`

**Archivos:**
- Crear: `scoring/src/dartscore/fusion.py` y `scoring/src/dartscore/evaluate_pair.py`.
- Modificar: `scoring/src/dartscore/proposal.py` y `scoring/src/dartscore/label_tips.py`.
- Pruebas: `scoring/tests/test_fusion.py`, `scoring/tests/test_evaluate_pair.py`, `scoring/tests/test_proposal.py` y `scoring/tests/test_label_tips.py`.

**Interfaces:**
- Consume: `ChangeResult.axis_px` y `quality` (Tarea 5), `FusionConfig` (Tarea 1) y `list_pairs` y `load_case` (Tarea 5 y día 2).
- Produce:
  - `BoardLine = tuple[tuple[float, float], tuple[float, float]]`: un punto en mm y una dirección unitaria en mm.
  - `board_line(H, center_px, dir_px, half_len_px: float = 20.0) -> BoardLine`: lleva `center ± half_len·dir` con `image_to_board` y normaliza.
  - `intersect(a: BoardLine, b: BoardLine) -> tuple[tuple[float, float], float] | None`: `(punto, ángulo entre líneas en [0, 90])`, o `None` si el ángulo es < 0.5°.
  - `ViewTip` (dataclass congelada): `tip_mm`, `line: BoardLine | None` y `quality: float`.
  - `view_tip(result: ChangeResult, H) -> ViewTip | None`: `None` si `result.kind != "dart"`.
  - `Fused` (dataclass congelada): `board_xy_mm`, `source: str` (`"cam1"`, `"cam2"`, `"mean"` o `"cross"`), `spread_mm: float | None` (distancia entre las dos puntas), `cross_deg: float | None` y `candidates: dict[str, tuple[float, float]]` (las claves presentes de `cam1`, `cam2`, `best`, `mean` y `cross`).
  - `fuse(v1: ViewTip | None, v2: ViewTip | None, cfg: FusionConfig) -> Fused | None`, con estas reglas exactas:
    - las dos `None` → `None`;
    - una sola → esa, con `source` `"cam1"` o `"cam2"`;
    - `cam1` → `v1`;
    - `best` → la de mayor `quality`, y si empatan, `cam1`;
    - `mean` → el punto medio;
    - `cross` → el cruce si existe y `cross_deg ≥ min_cross_deg`; si no, `best`;
    - `cross_checked` → como `cross`, pero además el cruce debe quedar a ≤ `max_cross_shift_mm` de **las dos** puntas; si no, `best`.
  - `proposal.propose_board(xy_mm, H, uncertainty_mm, quality=1.0, method="pair", samples=16) -> Proposal`: la misma confianza y alternativa que `propose`, pero muestreando un círculo de `uncertainty_mm` en la diana. `tip_px = board_to_image(H, *xy_mm)`.
  - `evaluate_pair.PairResult`: `name`, `expected_sector`, `truth_mm: tuple | None` (el promedio de las puntas marcadas en `cam1` y `cam2`, llevadas a mm; si solo hay una, esa), `label_gap_mm: float | None` (la distancia entre las dos marcas) y `methods: dict[str, tuple[str | None, float | None]]` (método → sector obtenido y error en mm).
  - `evaluate_pair.run_pair(pair_dir, det_cfg, fus_cfg) -> PairResult`: corre `analyze_change` en cada vista con su recorte y su H, y luego `fuse` con **cada** método de `FUSION_METHODS`.
  - `evaluate_pair.summarize(results) -> dict`: por método, `accuracy_pct`, `err_mm_median`, `err_mm_p90` y `n`, más `label_gap_mm_max`.
  - CLI: `PYTHONPATH=src .venv/bin/python -m dartscore.evaluate_pair <raíz> [--json out.json]`. La raíz puede ser `tests/fixtures_pair` o `logs/<sesión>/captures_pair`. Imprime una tabla por caso y otra por método.
  - `label_tips --pairs`: la raíz contiene pares y se marcan `cam1` y `cam2` de cada uno. El encabezado dice qué cámara es.

- [ ] **Paso 1: pruebas que fallan** (geometría en mm, sin imágenes, salvo donde se indica):
  - `test_intersect_perpendicular_lines`: las líneas ((0, 0), (1, 0)) y ((10, −5), (0, 1)) dan el punto (10, 0) y un ángulo de 90.
  - `test_intersect_parallel_is_none`: dos líneas con la misma dirección → `None`.
  - `test_board_line_passes_through_mapped_points`: con `synth.H`, la línea de `center_px` = imagen de (0, 100) mm y `dir_px` = (1, 0) pasa por (0, 100) mm con dirección (±1, 0).
  - `test_fuse_cross_recovers_tip_behind_both`: la punta real está en (0, 100). La cámara 1 da `tip_mm` (−20, 100) con su línea por (0, 100) a 135°, y la cámara 2 da (20, 100) con su línea a 45°. `cross` → (0, 100) ± 0.01 y `source == "cross"`; `mean` → (0, 100); `best` con `quality` 0.9 contra 0.5 → (−20, 100).
  - `test_fuse_falls_back_to_best_when_lines_nearly_parallel` (Foco 5): líneas con un ángulo de 10° y `min_cross_deg` = 25 → `cross` y `cross_checked` dan la punta de `best`, nunca el cruce lejano.
  - `test_fuse_cross_checked_rejects_far_cross`: el cruce queda a 150 mm de una punta y `max_cross_shift_mm` = 100 → `source` sale de `best`.
  - `test_fuse_single_view`: `fuse(None, v2, cfg)` → `source == "cam2"` en todos los métodos.
  - `test_propose_board_matches_propose_at_center`: `propose_board((0, 0), synth.H, 2.0).hit.label == "50"`, y en (0, 103) da `"T20"`.
  - `test_run_pair_on_synthetic_pair` (con imágenes): un par sintético hecho con `synth.draw_dart` en dos cuadros y la misma `synth.H`, escrito con `add_pair` → `run_pair` da el sector esperado en `cam1` y en `mean`, y `truth_mm` no es `None` tras fijar `expected_tip_px`.
  - `test_label_tips_pairs_lists_both_cameras`: para dos pares, la lista de casos a marcar tiene 4 rutas, `…/cam1` y `…/cam2` de cada uno.
- [ ] **Paso 2:** `.venv/bin/pytest tests/test_fusion.py tests/test_evaluate_pair.py tests/test_proposal.py tests/test_label_tips.py -q` → FAIL.
- [ ] **Paso 3:** implementar.
- [ ] **Paso 4:** `.venv/bin/pytest tests -q` → todo pasa.
- [ ] **Paso 5 (persona): commit.**
  ```bash
  git add scoring/src/dartscore/fusion.py scoring/src/dartscore/evaluate_pair.py scoring/src/dartscore/proposal.py scoring/src/dartscore/label_tips.py scoring/tests/test_fusion.py scoring/tests/test_evaluate_pair.py scoring/tests/test_proposal.py scoring/tests/test_label_tips.py
  ```
  ```bash
  git commit -m "scoring: pistas de dos cámaras (puntas y cruce) y evaluación de pares por método"
  ```

### Tarea 7 🧍: sesión de pares y puntas reales

- [ ] **Paso 1:** el agente le da a la persona el comando y le recuerda `R` al ir por los dardos y `R` al volver:
  ```bash
  cd scoring && PYTHONPATH=src .venv/bin/python -m dartscore --players 1 --camera 1 --camera2 <n> --capture
  ```
  Meta de la sesión: ≥ 45 dardos (15 tandas), con proyector en fondo negro, incluyendo dardos cerca del centro, en triples y dobles, y alguno tapado por otro.
- [ ] **Paso 2:** el agente revisa la sesión como siempre:
  1. clasifica cada dardo con `darts.jsonl`, `diagnostics.jsonl` y `dart_pair`;
  2. anota `waited_ms` (p50 y máximo) y cuántos `not_quiet` o `unavailable` hubo;
  3. anota `perf_summary` (`camera_fps` y `camera2_fps`).
- [ ] **Paso 3 (persona):** revisar a ojo cada par en `logs/<sesión>/captures_pair/`: solo la diana, sin personas. Los aprobados se copian a `scoring/tests/fixtures_pair/<sesión>-<nnnn>/`. Para que la medición no dependa solo de los errores, entran **todos** los dardos aprobados, también los que salieron bien.
- [ ] **Paso 4 (persona):** marcar las puntas reales en las dos vistas:
  ```bash
  cd scoring && PYTHONPATH=src .venv/bin/python -m dartscore.label_tips tests/fixtures_pair --pairs
  ```
- [ ] **Paso 5:** crear `scoring/tests/fixtures_pair/README.md` con el formato de `pair.json`, `cam1/` y `cam2/`, la regla de privacidad y cómo se crean, siguiendo el README de `tests/fixtures/`.
- [ ] **Paso 6 (persona): commit.**
  ```bash
  git add scoring/tests/fixtures_pair
  ```
  ```bash
  git commit -m "scoring: casos fijos de pares de cámaras con la punta real marcada"
  ```

### Tarea 8: elegir el método con los números (una hipótesis por commit)

- [ ] **Paso 1:** correr y guardar la tabla:
  ```bash
  cd scoring && PYTHONPATH=src .venv/bin/python -m dartscore.evaluate_pair tests/fixtures_pair --json tests/fixtures_pair/baseline_pair.json
  ```
  Correr lo mismo sobre las capturas de pares de **todas** las sesiones de dos cámaras (`logs/<sesión>/captures_pair`), sin `--json`.
- [ ] **Paso 2:** revisar `label_gap_mm`. Si un caso pasa de 5 mm, la calibración o la marca están mal: se revisa con la persona antes de usarlo. No se cambian casos para que pasen (S5).
- [ ] **Paso 3:** presentar a la persona la tabla por método (aciertos por sector, mediana y p90 del error en mm), sobre los fijos y sobre todas las capturas, con `cam1` como control. **La persona aprueba el método.** Se gana solo con más aciertos y sin romper dardos que `cam1` acertaba; cada uno de esos se lista. Si ninguno supera a `cam1`, se para aquí y se discute; no se pasa a la Tarea 9.
- [ ] **Paso 4:** fijar `agree_mm` con los datos: el valor que separa mejor los casos en que las dos puntas aciertan de aquellos en que el método falla. Mostrar el conteo para 3, 5, 8 y 12 mm y que la persona elija.
- [ ] **Paso 5:** escribir `[fusion] method` y `agree_mm` en `config.toml`. Agregar `scoring/tests/test_fixtures_pair_regression.py` con `test_pair_fixtures_do_not_regress`, igual que `test_fixtures_regression.py` pero con `evaluate_pair`, `baseline_pair.json` y el método de `config.toml`. Si no hay pares, la prueba se salta.
- [ ] **Paso 6:** `.venv/bin/pytest tests -q` → todo pasa. Anotar la tabla en `scoring/STATUS.md` (día 3).
- [ ] **Paso 7 (persona): commit.**
  ```bash
  git add scoring/config.toml scoring/tests/fixtures_pair/baseline_pair.json scoring/tests/test_fixtures_pair_regression.py scoring/STATUS.md
  ```
  ```bash
  git commit -m "scoring: método de fusión elegido por medición (tabla antes/después en STATUS)"
  ```

---

## Fase 3 — En la app y en la partida (Tareas 9–11)

### Tarea 9: la decisión con las dos cámaras en vivo

**Archivos:**
- Modificar: `scoring/src/dartscore/app.py` (en `_Detection`).
- Pruebas: `scoring/tests/test_app_detection.py`.

**Interfaces:**
- Consume: `PairDecision` (Tarea 5), y `view_tip`, `fuse` y `propose_board` (Tarea 6).
- Produce, con la `PairDecision` resuelta:
  - `v1 = view_tip(d.cam1, ctrl.H)`, `v2 = view_tip(d.cam2, ctrl.H2)` si hay cámara 2 calibrada y `d.cam2`, y `f = fuse(v1, v2, fus_cfg)`;
  - `p = propose_board(f.board_xy_mm, ctrl.H, fus_cfg.uncertainty_mm, quality, method=f"pair_{f.source}")`, con `quality` la del `ViewTip` usado (o la mayor si es `mean` o `cross`);
  - si `v1` y `v2` existen y `f.spread_mm > agree_mm`, `p` se rehace con `confidence = round(det_cfg.confidence_low - 0.01, 2)` (sale naranja);
  - `ctrl.auto_dart(p, ev.t_ns)`. El `detected_t` sigue siendo el inicio del quieto de la cámara 1;
  - el diag `dart_detected` gana `fusion_method`, `fusion_source`, `spread_mm`, `cross_deg` y `camera2_kind`;
  - sin cámara 2, o con `method == "cam1"` y `v2` ausente, el camino es **exactamente** el de hoy: `propose(r.tip_px, ctrl.H, tip_uncertainty_px, quality)`.

- [ ] **Paso 1: pruebas que fallan** (con `_Detection` alimentado con cuadros sintéticos, como en las pruebas actuales de `test_app_detection.py`):
  - `test_pair_detection_uses_fused_point`: con `method="mean"`, dos vistas sintéticas del mismo dardo con su `tip_px` corrido a lados opuestos → el `board_xy_mm` anotado está entre las dos puntas y `dart_detected.fusion_source == "mean"`.
  - `test_disagreeing_views_are_marked_for_review`: puntas a 20 mm y `agree_mm` = 5 → `records[-1]["confidence"] < confidence_low`.
  - `test_single_camera_path_unchanged`: sin cámara 2, la propuesta y el diag son iguales a los de hoy (`method == "heuristic_v0"`).
  - `test_camera2_lost_mid_game_falls_back` (Foco 1): la cámara 2 pasa a `lost` tras el primer dardo → el segundo dardo sale con `fusion_source == "cam1"` y `camera2_kind == "unavailable"`, y el mensaje contiene "Camara 2 perdida".
- [ ] **Paso 2:** `.venv/bin/pytest tests/test_app_detection.py -q` → FAIL.
- [ ] **Paso 3:** implementar.
- [ ] **Paso 4:** `.venv/bin/pytest tests -q` → todo pasa, incluidas las dos regresiones de casos fijos.
- [ ] **Paso 5 (persona): commit.**
  ```bash
  git add scoring/src/dartscore/app.py scoring/tests/test_app_detection.py
  ```
  ```bash
  git commit -m "scoring: la app decide cada dardo con las dos cámaras"
  ```

### Tarea 10 🧍: partidas para medir el 90 %, y la M1

- [ ] **Paso 1:** partidas de 501 con 2 jugadores, detección, proyector en fondo negro y las dos cámaras, hasta sumar ≥ 60 dardos. Comando:
  ```bash
  cd scoring && PYTHONPATH=src .venv/bin/python -m dartscore --players 2 --camera 1 --camera2 <n> --capture
  ```
  Recordar a la persona `R` al ir por los dardos y `R` al volver.
- [ ] **Paso 2:** `PYTHONPATH=src .venv/bin/python -m dartscore.baseline logs/<sesión>/darts.jsonl` → % corregido a mano por partida. Comparar el marcador final con la suma hecha a mano. **Meta: ≤ 10 % a mano.**
- [ ] **Paso 3:** clasificar cada dardo mal o perdido, como en cada revisión. Los errores nuevos entran como pares fijos (revisados a ojo) y se vuelve a correr `evaluate_pair`.
- [ ] **Paso 4 🧍:** en la M1, una sesión de 2 min con las dos cámaras → `camera_fps`, `camera2_fps` (≥ 15 cada una) y `detect_ms_p95`.
- [ ] **Paso 5:** si no se llega al 90 %, se presenta a la persona la clasificación de los errores (por qué falló cada uno) antes de proponer otra hipótesis. No se ajustan umbrales sin medir.

### Tarea 11: cierre del día 3

- [ ] **Paso 1:** `.venv/bin/pytest tests -q` → anotar el número.
- [ ] **Paso 2:** en `scoring/STATUS.md`, sección "Día 3":
  - qué funciona, qué no y qué falta;
  - la tabla de métodos de la Tarea 8;
  - el % a mano por partida y si se llegó al 90 %;
  - `waited_ms`, fps de las dos cámaras y `detect_ms_p95` en la Intel y en la M1;
  - la resolución real de Iriun y la separación entre cámaras usada.
- [ ] **Paso 3 (persona):** bloque C del ritual.
  ```bash
  git add scoring/STATUS.md
  ```
  ```bash
  git commit -m "scoring: estado del día 3 (dos cámaras)"
  ```
  ```bash
  git push -u origin scoring-dos-camaras-dia3
  ```
  Después abrir el PR en el navegador (base `main`), que revisa el compañero. Avisarle de que el PR toca `docs/superpowers/` y de que el formato de eventos no cambió.

---

## Supuestos

- La cámara 2 entrega al menos 15 fps y una diana de ≥ 400 px de lado corto. Se confirma en la Tarea 4, paso 5.
- Las dos cámaras quedan fijas durante la partida. Si una se mueve, se recalibra esa (`K` y los clics en su vista).
- El retraso de la cámara 2 es menor que `pair_wait_s` (0.6 s). Se mide como `waited_ms`.
- La línea del eje en cada vista pasa por la punta aunque la punta no se vea. Vale si el componente es el cuerpo del dardo: si la aleta domina el componente o este une dos cosas (casos 0005 y 0009 del día 2), la línea sale mal y lo atrapa `cross_checked`.

## Exclusiones

- La cámara de `coach/` y la interfaz común de conexión: diseño aparte, con el compañero.
- Rondas de entrenamiento y otros modos.
- Más de dos cámaras de la diana.
- Cambiar el formato de eventos.
- Detectar con la cámara 2 un dardo que la cámara 1 no vio (limitación aceptada en el diseño §7).
- Pendientes del día 2: Tarea 16, las dos marcas dudosas, el retiro en la evaluación y los 6 detalles menores.

## Entregables

- Código: `cameras.py`, `pairing.py`, `fusion.py` y `evaluate_pair.py`; cambios en `calibration.py`, `detection_config.py`, `controller.py`, `tip.py`, `analyze.py`, `fixtures.py`, `proposal.py`, `label_tips.py`, `app.py`, `ui.py` y `config.toml`. Todo con pruebas.
- Pares fijos en `scoring/tests/fixtures_pair/` con `baseline_pair.json` y su prueba de regresión.
- La tabla de métodos y el % a mano por partida en `scoring/STATUS.md`.
- `scoring/AGENTS.md` con S2 y S5 actualizados.
