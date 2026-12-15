# Scoring — Día 2: detección automática de dardos con la cámara

> **Para agentes:** SUB-SKILL REQUERIDO: superpowers:subagent-driven-development (recomendado) o superpowers:executing-plans para implementar este plan tarea por tarea. Los pasos usan casillas (`- [ ]`).
> **Reglas que mandan sobre este plan:** `AGENTS.md`, `docs/2026-12-03-ritual-git.md`, `docs/2026-12-03-principios-arquitectura.md`, `scoring/AGENTS.md`. El agente **nunca** ejecuta `git add/commit/push/merge/switch` ni instala nada: propone los comandos y la persona los corre. 🧍 = paso que necesita a una persona con la diana, la cámara o el proyector.

**Objetivo:** la partida de 501 avanza sola con dardos reales: la cámara detecta cada dardo nuevo, lo anota por `pipeline.record_dart` con `origin="auto"` y el jugador lo confirma con Enter o lo corrige en segundos (clic, sector tecleado o tecla `A` para la alternativa del borde). La partida nunca se detiene.

**Arquitectura:** el hilo principal recorta la región de la diana de cada cuadro. Un vigilante (`watcher`, máquina de estados pura) decide **cuándo** comparar: espera a que la imagen esté quieta. Una función pura (`analyze_change`) decide **qué** cambió frente a la referencia: dardo, nada, tapado o cambio grande. La heurística de punta (`tip`) solo da un píxel. `proposal` lo pasa por `image_to_board` y `score_point` y calcula la confianza y la alternativa del borde. El `Controller` anota, confirma, reemplaza y detecta el retiro. Los casos fijos usan exactamente las mismas funciones puras que la app.

**Tecnología:** la misma del día 1 (`opencv-python==4.14.0.94`, `numpy==2.5.5`, `pytest==9.2.0`). **No hay dependencias nuevas** y no hay nada que instalar.

**Spec:** el pedido del 2026-12-06 (sección "scoring/ — Día 2" de la conversación), más `scoring/AGENTS.md` (S1–S9) y el plan del día 1 `docs/superpowers/plans/2026-12-03-scoring-dia1.md`.

---

## Montaje medido (sesión `20261206-135723`, `diagnostics.jsonl`)

| Dato | Valor | De dónde |
|---|---|---|
| Computadora | **Intel** (`platform: macOS-14.8.9-x86_64`), la Mac de desarrollo | `startup` |
| Cámara | iPhone 13 Pro Max, `--camera 1`, 1920×1080 reales | `camera_opened` |
| Diana: los "320 px" | son **`board_minor_px` = 320.4** (eje menor). `board_diameter_px` = 335.7, `board_major_px` = 350.7 | `calibration_saved` de las 13:59:41 |
| Ángulo | `viewing_angle_deg` = 24.0 | ídem |
| Rendimiento actual | `camera_fps` ≈ 21, `loop_ms_p50` ≈ 43–46 ms | `perf_summary` |

Escala: 340 mm de diámetro del doble ocupan 320–351 px, o sea **0.94–1.03 px/mm (1 px ≈ 1.0–1.06 mm)**. Los anillos de doble y triple (8 mm) miden **7.5–8.3 px**.

Hallazgo extra: los clics de calibración se hacen sobre la vista reducida (840 px de ancho para 1920, escala 0.4375). **Cada clic queda redondeado a 2.29 px del cuadro (≈ 2.3 mm).** Se ve en los puntos guardados (948.57 = 415/0.4375). Hoy esto pesa más que la resolución.

## Decisiones (con su justificación)

**D1. Resolución: opción (a), seguir con 320 px.** El zoom 2x se reconsidera el día 3 solo si se cumple el criterio de abajo.
- El píxel no es lo que más limita. Si un dardo cae al azar dentro de un anillo de ancho W = 8 mm y el error radial tiene media absoluta E|e|, se clasifica mal ≈ E|e|/W de las veces. Solo por cuantizar a 1 px (σ ≈ 0.3 mm) eso da ~3 %. Con error total de 1, 2 o 3 mm da ~10 %, ~20 % o ~30 %. El error de la punta heurística (varios px) y el de los clics de calibración (±1.1 px de redondeo) son mayores que el del píxel.
- **Precisión esperada con 320 px** (hipótesis, se mide con los casos fijos en la Tarea 11):
  - Sencillos: ≥ 90 % correctos. Los anillos sencillos miden 55 y 83 mm, y un sector mide ~31 mm de ancho a la altura del triple.
  - Triples y dobles: **60–80 %** con la heurística v0, porque se espera un error de punta de 2–3 mm.
  - Lo que falle se corrige con un clic o con `A` (S4).
- El zoom tiene costo y riesgo. Continuity Camera no expone el zoom a OpenCV. Usar el teleobjetivo exige instalar otra app de streaming en el iPhone y en la Mac (instalación humana, posible red, otro proceso). Eso pone en riesgo el día por una ganancia que todavía no está medida.
- **Criterio para probar (b) el día 3:** si después de H1–H3 los triples y dobles siguen por debajo del 80 % en los casos fijos **y** la mediana del error de punta es ≥ 2 px (es decir, el error está en píxeles), se hace una prueba de 30 min. Consiste en grabar los mismos tipos de caso con el zoom y comparar `tip_error_px × mm/px` y la exactitud sobre el mismo protocolo.

**D2. Punta: heurística geométrica sobre la región que cambió, no DeepDarts.**
- Razones para no usar DeepDarts:
  - Bajar los pesos (CC BY 4.0) necesita la cuenta IEEE de la persona.
  - Habría que convertir TF 2.3 a ONNX. TF 2.3 solo corre con Python ≤ 3.8, así que haría falta un entorno aparte.
  - D1 se entrenó de frente, con la diana recortada y escalada a 800 px. Aquí la diana mide ~350 px y la vista tiene 24°. Su propio paper reporta 84 % en D2 (ángulos variados) incluso tras reentrenar, y aquí no se puede reentrenar (S2).
  - Su código no tiene licencia (principio 2).
- La heurística corre igual en Intel y en M1, sin dependencias nuevas.
- Se revisaría solo el día 3 y solo si el error de la punta es el cuello de botella medido. En ese caso iría con un límite de 2 h, un criterio de aceptación (≥ 5 puntos más de exactitud sobre los mismos casos fijos) y la heurística como respaldo.

**D3. Luz del proyector (cae sobre la diana y fuera de ella): combinación de cuatro medidas, en este orden.**
1. **Enmascarar:** solo se analiza el disco de la diana (`mask_radius_mm`). Lo que se proyecta fuera de ese disco no cuenta.
2. **Normalizar la iluminación:** se compara `I / blur(I)` (σ en mm). Así se cancelan la luz difusa, el autoexposición del iPhone y la sombra suave del jugador, que son cambios de baja frecuencia. El dardo es un objeto pequeño y nítido y sobrevive a la normalización.
3. **Comparar solo cuadros quietos:** el vigilante compara solo cuando la imagen lleva `quiet_s` sin moverse, contra la última referencia quieta. La retro de `coach/` es fija y aparece ~0.5 s después de soltar. Si cae sobre la diana, produce un cambio "grande o raro" que no tiene forma de dardo: se rechaza y, si persiste `rebaseline_s`, se vuelve a tomar la referencia sin proponer nada.
4. **Anillo centinela** (hipótesis H4, medida): si cambia a la vez la pared alrededor de la diana, fue la proyección. Solo se conservan los componentes con forma clara de dardo.

Lo que quede sin resolver se mide con casos fijos negativos (proyección sin dardo) y se corrige a mano. Si la tasa de falsos dardos es alta, se pedirá a `coach/` que proyecte negro sobre el disco de la diana. Eso es un acuerdo entre las dos partes y no se impone desde aquí.

**D4. Umbrales:** todos van en `[detection]` de `scoring/config.toml`. `settings.local.toml` puede sobrescribir claves de `[detection]` para cada salón. Las claves desconocidas son un error y los valores efectivos y sus fuentes se registran en `startup`.

**D5. Formato de eventos: no se cambia.** `origin` (`auto`/`manual`), `confidence` y `position_source` (`detected`/`clicked`) ya existen. El método, el píxel de la punta, la alternativa del borde y las confirmaciones van a `diagnostics.jsonl` (`dart_detected`, `dart_confirmed`), que es diagnóstico y no contrato.
- Una corrección es `dart_undone` + `dart_scored` nuevo, igual que hoy.
- Se avisa a `coach/` (sin cambiar el formato) de dos cosas:
  - Corregir un dardo anterior del turno re-emite los dardos posteriores con `throw_id` nuevo.
  - Un dardo reemplazado conserva el `detected_t_mono_ms` de la detección original, para que su emparejamiento (ventana 100–2500 ms en `coach/config.toml`) siga funcionando.

**D6. Anotar al instante y confirmar después.** El dardo detectado se anota en cuanto se detecta. Esperar el Enter impediría que la partida "avance sola", y `coach/` empareja dentro de 2.5 s.
- Enter con el texto vacío confirma el dardo seleccionado (`dart_confirmed` en diagnostics).
- Teclear un sector, hacer clic o pulsar `A` reemplaza el dardo seleccionado por la misma tubería, con `origin="manual"`.
- Línea base (S5) = % de dardos netos con `origin="manual"` por partida.

**D7. Computadora:** hoy se midió en la Intel de desarrollo. S2 dice que el equipo final es la M1.
- La heurística son unas pocas operaciones de OpenCV sobre un recorte de ~450×450 px a media escala.
- Criterio: `detect_ms_p95 ≤ 15` y que `camera_fps` no baje más de 10 % frente al día 1, medido en la Intel (el peor caso).
- 🧍 Se confirma en la M1 antes de la demo.

## Restricciones globales

- Solo se escribe en `scoring/` y en este plan. No se importa nada de `coach/`.
- Python 3.12, venv `scoring/.venv`; pruebas desde la raíz: `scoring/.venv/bin/pytest scoring/tests -v`.
- La red/heurística **solo localiza un píxel**; puntos y reglas salen de `image_to_board` → `score_point` → `game501` (S3).
- Todo dardo, automático o corregido, entra por `pipeline.record_dart` (o `pipeline.replay`, que lo llama).
- Umbrales en `scoring/config.toml [detection]`; nunca números mágicos de detección en el código. Lo propio de cada salón va en `settings.local.toml`.
- Sin imágenes por defecto. Solo con `--capture` se guardan recortes de la diana en `scoring/logs/<sesión>/captures/` (ignorado por Git). A `scoring/tests/fixtures/` entran solo recortes revisados por una persona, sin personas en la imagen. Los casos fijos suman como máximo 25 MB (2026-12-12: la persona quitó el límite mientras se hacen pruebas; ver `scoring/tests/fixtures/README.md`).
- Logs con búfer: primero se muestra y luego se hace `flush()`. Nunca se escribe por cuadro.
- Una excepción en un cuadro se registra en `frame_error` y el bucle sigue. Si la detección falla, el teclado sigue funcionando.
- Una hipótesis por commit, con el antes y el después sobre los mismos casos fijos (S6). No se modifican pruebas ni casos para que pasen (S5).
- Textos en pantalla sin tildes (fuentes Hershey).
- Branch: `scoring-deteccion-dia2`. Commits `scoring: <qué cambió>`, con `git add` por ruta.

## Foco de revisión

1. **La retro proyectada aparece sobre la diana justo después de un dardo:** debe salir un solo dardo, nunca un segundo dardo fantasma. Pruebas: `test_projection_text_is_not_a_dart` (Tarea 3), `test_persistent_big_change_rebaselines_without_dart` (Tarea 5) y casos negativos (Tarea 11).
2. **El dardo cae mientras el brazo o el cuerpo todavía tapan parte de la vista:** se propone una sola vez, cuando se aquieta. Pruebas: `test_occlusion_then_dart_yields_one_event` y `test_transient_occlusion_yields_nothing` (Tarea 5).
3. **Un dardo rebota o cae fuera de la diana:** al retirar los dardos se completa el turno con fallos y la partida avanza. Prueba: `test_takeout_fills_misses` (Tarea 7).
4. **El jugador corrige el dardo 1 después de lanzar el 3:** bust, cierre y restantes se recalculan y el log queda coherente. Pruebas: `test_replay_recomputes_bust` (Tarea 6) y `test_replace_first_of_three_emits_undone_and_new` (Tarea 7).
5. **Se recalibra con K, se cae la cámara o se empieza partida nueva:** el salto de imagen no produce un dardo. Pruebas: `test_reset_takes_new_reference_without_event` (Tarea 5) y `test_calibration_requests_watch_reset` (Tarea 7).

---

## Bloques A y B (persona, una vez al empezar)

```bash
git switch main
```
```bash
git fetch origin && git merge origin/main
```
```bash
git switch -c scoring-deteccion-dia2
```

---

## Fase 1 — De punta a punta (Tareas 1–8)

### Tarea 1: Configuración de detección con sobrescritura por salón

**Archivos:** Modificar `scoring/config.toml`, `scoring/src/dartscore/app.py` (solo el `startup`). Crear `scoring/src/dartscore/detection_config.py`, `scoring/tests/test_detection_config.py`.

**Interfaces:**
- Produce: `@dataclass(frozen=True) class DetectionConfig` con exactamente estas claves, y en `config.toml` estos valores iniciales, todos marcados con un comentario "inicial, se ajusta con casos fijos":

  | clave | valor | significado |
  |---|---|---|
  | `enabled` | `true` | apaga toda la detección (respaldo: teclado) |
  | `work_scale` | `0.5` | escala del recorte para medir movimiento |
  | `mask_radius_mm` | `200.0` | disco analizado (incluye el anillo de números) |
  | `sentinel_inner_mm` / `sentinel_outer_mm` | `230.0` / `280.0` | anillo centinela (H4) |
  | `illum_sigma_mm` | `25.0` | σ del desenfoque para normalizar la luz |
  | `diff_threshold` | `0.12` | cambio relativo por píxel para contar como cambio |
  | `motion_threshold_frac` | `0.002` | fracción del disco que cambia entre cuadros = movimiento |
  | `quiet_s` | `0.35` | tiempo quieto antes de comparar |
  | `rebaseline_s` | `3.0` | cambio grande persistente → nueva referencia |
  | `min_dart_area_mm2` / `max_dart_area_mm2` | `80.0` / `5000.0` | tamaño de un dardo visto a ≤ 40° |
  | `occlusion_frac` | `0.25` | más de esto del disco = tapado |
  | `takeout_residual_frac` | `0.003` | diferencia máxima con la diana vacía para dar por hecho el retiro |
  | `min_elongation` | `1.8` | largo/ancho mínimo para calidad 1 |
  | `tip_uncertainty_px` | `3.0` | radio para alternativas y confianza |
  | `confidence_low` | `0.7` | por debajo se resalta para revisar |
  | `click_snap_px` | `25.0` | un clic a esta distancia de un dardo detectado lo reemplaza |
  | `miss_fill_confidence` | `0.5` | confianza de un fallo puesto al retirar |
- Produce: `load_detection_config(config: dict, settings: dict) -> tuple[DetectionConfig, list[str]]`. Devuelve la configuración y las claves sobrescritas por `settings["detection"]`. Lanza `ValueError` si una clave es desconocida (en cualquiera de los dos) o si falta una en `config.toml`.
- `startup` agrega `detection_config` (dict efectivo) y `detection_overrides` (lista).

- [ ] **Paso 1: pruebas que fallan**
  ```python
  def test_defaults_from_config(): cfg, ov = load_detection_config(load("config.toml"), {}); assert cfg.quiet_s == 0.35 and ov == []
  def test_local_override(): cfg, ov = load_detection_config(base, {"detection": {"diff_threshold": 0.2}}); assert cfg.diff_threshold == 0.2 and ov == ["diff_threshold"]
  def test_unknown_local_key_raises(): with pytest.raises(ValueError): load_detection_config(base, {"detection": {"difthreshold": 0.2}})
  def test_missing_key_in_config_raises(): # quitar "quiet_s" de base → ValueError
  def test_repo_config_loads(): # el config.toml real del repo carga sin error
  ```
- [ ] **Paso 2:** `scoring/.venv/bin/pytest scoring/tests/test_detection_config.py -v` → FAIL (no existe el módulo).
- [ ] **Paso 3:** implementar y agregar `[detection]` a `config.toml`; en `app.py` emitir los dos campos nuevos en `startup`.
- [ ] **Paso 4:** `scoring/.venv/bin/pytest scoring/tests -v` → todo PASS.
- [ ] **Paso 5 (persona):**
  ```bash
  git add scoring/config.toml scoring/src/dartscore/detection_config.py scoring/src/dartscore/app.py scoring/tests/test_detection_config.py
  ```
  ```bash
  git commit -m "scoring: configuración de detección con sobrescritura por salón"
  ```

### Tarea 2: Máscara de la diana, normalización de luz y mapa de cambio

**Archivos:** Crear `scoring/src/dartscore/vision.py`, `scoring/tests/test_vision.py`

**Interfaces:**
- Consume: `calibration.board_to_image`, `calibration.viewing_geometry`, `board.R_DOUBLE_OUTER_MM`.
- Produce:
  - `@dataclass(frozen=True) class BoardGeometry: H: np.ndarray; roi: tuple[int, int, int, int]; px_per_mm: float`. `roi = (x0, y0, x1, y1)` en px del cuadro es la caja del círculo de radio `sentinel_outer_mm` recortada al cuadro. `px_per_mm = minor_px / (2 * R_DOUBLE_OUTER_MM)` (conservador).
  - `board_geometry(H, frame_size: tuple[int, int], cfg: DetectionConfig) -> BoardGeometry`.
  - `crop_gray(frame_bgr, geom, scale: float = 1.0) -> np.ndarray` (uint8, recorte `roi` en gris, escalado).
  - `disk_mask(geom, r_mm: float, scale: float = 1.0) -> np.ndarray` (bool, mismo tamaño que `crop_gray`). Se hace con un polígono de `board_to_image` sobre el círculo, desplazado por `roi` y escalado.
  - `ring_mask(geom, r_in_mm, r_out_mm, scale=1.0) -> np.ndarray` (bool).
  - `normalize_illumination(gray, sigma_px: float) -> np.ndarray` (float32, `gray / (GaussianBlur(gray, sigma) + 1)`).
  - `change_mask(ref_n, cur_n, mask, threshold: float) -> np.ndarray` (bool: `|cur_n − ref_n| > threshold` dentro de `mask`, con una apertura morfológica 3×3).
  - `motion_fraction(prev_gray, cur_gray, mask, threshold) -> float` (fracción de `mask` que cambió, con la misma normalización).

- [ ] **Paso 1: pruebas que fallan.** Imágenes sintéticas 400×400: textura de "diana" (sectores claros y oscuros + ruido gaussiano σ = 2) y un "dardo" (línea de 5 px de grueso y 50 px de largo con un triángulo de 30 px en un extremo).
  ```python
  def test_disk_mask_area_matches_ellipse(): # área del disco ≈ π·a·b de la elipse proyectada, ±3 %
  def test_global_brightness_change_is_not_change(): # cur = ref × 1.5 → change_mask(...).sum() == 0
  def test_linear_light_ramp_is_not_change(): # cur = ref × rampa 0.7→1.3 de izquierda a derecha → 0 px de cambio
  def test_dart_is_change(): # cur = ref + dardo → ≥ 80 % de los píxeles del dardo dentro de change_mask
  def test_change_outside_mask_ignored(): # dardo fuera del disco → 0
  def test_motion_fraction_identical_is_zero(): assert motion_fraction(a, a, m, 0.12) == 0.0
  ```
- [ ] **Paso 2:** correr `test_vision.py` → FAIL. **Paso 3:** implementar. **Paso 4:** correr → PASS.
- [ ] **Paso 5 (persona):** `git add` de los dos archivos; commit `scoring: máscara de la diana, normalización de luz y mapa de cambio`.

### Tarea 3: Análisis del cambio y punta v0

**Archivos:** Crear `scoring/src/dartscore/tip.py`, `scoring/src/dartscore/analyze.py`, `scoring/tests/test_tip.py`, `scoring/tests/test_analyze.py`

**Interfaces:**
- Consume: Tarea 2 completa; `DetectionConfig`.
- Produce:
  - `@dataclass(frozen=True) class TipEstimate: u: float; v: float; elongation: float; area_px: int` (u, v en px del recorte).
  - `locate_tip(component: np.ndarray) -> TipEstimate | None`. **Regla v0 ("extremo angosto"):**
    1. Eje principal por PCA de los píxeles del componente.
    2. Los dos extremos a lo largo del eje.
    3. Ancho medio en el 20 % de largo de cada extremo.
    4. La punta es el extremo más angosto (la aleta es ancha); su posición es el píxel del componente más lejano sobre el eje en ese lado.
    5. Devuelve `None` si el área es 0.
  - `@dataclass(frozen=True) class ChangeResult: kind: str; tip_px: tuple[float, float] | None; area_mm2: float; changed_frac: float; elongation: float | None; quality: float`. `kind` ∈ `"dart"`, `"none"`, `"occluded"`, `"too_big"`. `tip_px` va en px del **cuadro completo** (se suma el origen de `roi`). `quality = clip((elongation − 1) / (cfg.min_elongation − 1), 0, 1)`.
  - `analyze_change(ref_gray, cur_gray, geom, cfg) -> ChangeResult`. Ambos son recortes a escala 1. Pasos:
    1. Normaliza con σ = `illum_sigma_mm · px_per_mm`.
    2. Calcula `change_mask` en el disco `mask_radius_mm`.
    3. Si `changed_frac > occlusion_frac` → `occluded`.
    4. Toma el componente más grande. Por debajo de `min_dart_area_mm2` → `none`; por encima de `max_dart_area_mm2` → `too_big`.
    5. Si no, `dart` con `locate_tip`.
  - `is_empty_board(empty_gray, cur_gray, geom, cfg) -> tuple[bool, float]`: `(changed_frac ≤ takeout_residual_frac, changed_frac)`.

- [ ] **Paso 1: pruebas que fallan** (mismas imágenes sintéticas de la Tarea 2; el ayudante `draw_dart(img, tip, angle_deg)` vive en `tests/synth.py` y lo comparten las pruebas)
  ```python
  def test_tip_found_at_narrow_end(): # dardo con punta en (200, 220) → |tip − (200, 220)| ≤ 3 px, para ángulos 0, 45, 120, 250
  def test_tip_none_on_empty(): assert locate_tip(np.zeros((50, 50), bool)) is None
  def test_analyze_dart(): r = analyze_change(ref, ref_con_dardo, geom, cfg); assert r.kind == "dart" and dist(r.tip_px, tip_frame) <= 3
  def test_analyze_noise_is_none(): # solo ruido nuevo σ=2 → "none"
  def test_analyze_big_blob_is_occluded(): # rectángulo oscuro sobre 40 % del disco → "occluded"
  def test_projection_text_is_not_a_dart(): # Foco 1: 6 líneas de "texto" claras (aditivas, +60) sobre la diana → kind != "dart"
  def test_empty_board_after_takeout(): # empty vs empty × 1.2 → (True, ~0)
  ```
- [ ] **Paso 2:** correr → FAIL. **Paso 3:** implementar. **Paso 4:** correr → PASS. Si `test_projection_text_is_not_a_dart` no pasa con la regla de tamaño (las líneas suman más de `max_dart_area_mm2`, o salen varios componentes), se agrega a `analyze_change` la regla mínima que lo rechace: más de 3 componentes por encima de `min_dart_area_mm2` → `too_big`. Se documenta en el docstring.
- [ ] **Paso 5 (persona):** `git add` de los 4 archivos y `scoring/tests/synth.py`; commit `scoring: análisis del cambio y punta por extremo angosto`.

### Tarea 4: Propuesta — puntaje, confianza y alternativa del borde

**Archivos:** Crear `scoring/src/dartscore/proposal.py`, `scoring/tests/test_proposal.py`

**Interfaces:**
- Consume: `calibration.image_to_board`, `board.score_point`, `board.Hit`.
- Produce:
  - `@dataclass(frozen=True) class Proposal: hit: Hit; board_xy_mm: tuple[float, float]; confidence: float; alternative: Hit | None; tip_px: tuple[float, float]; method: str`.
  - `propose(tip_px, H, uncertainty_px: float, quality: float = 1.0, method: str = "heuristic_v0", samples: int = 16) -> Proposal`. Pasos:
    1. `hit = score_point(*image_to_board(H, *tip_px))`.
    2. Puntúa `samples` puntos en un círculo de radio `uncertainty_px` alrededor de la punta, en la imagen.
    3. `alternative` = la etiqueta distinta más frecuente entre esos puntos, o `None` si todos coinciden.
    4. `confidence = round(acuerdo · quality, 2)`, donde acuerdo = fracción de puntos (centro incluido) con la misma etiqueta que `hit`.

- [ ] **Paso 1: pruebas que fallan** (H sintética de 1 px/mm: `u = 960 + x`, `v = 540 − y`)
  ```python
  def test_center_of_t20(): p = propose((960, 540 - 103), H, 3.0); assert p.hit.label == "T20" and p.alternative is None and p.confidence == 1.0
  def test_sector_line_20_1_gives_alternative(): # punto a 80 mm sobre el borde 20/1 → {p.hit.label, p.alternative.label} == {"S20", "S1"}
  def test_treble_inner_edge_gives_alternative(): # r = 99.5 mm en el 20 → alternativa S20 o T20 distinta del hit
  def test_quality_scales_confidence(): assert propose(c, H, 3.0, quality=0.5).confidence == 0.5
  def test_hit_matches_score_point(): # para 50 puntos al azar, p.hit == score_point(*p.board_xy_mm)  (S3: la propuesta no decide puntos)
  ```
- [ ] **Paso 2:** correr → FAIL. **Paso 3:** implementar. **Paso 4:** correr → PASS.
- [ ] **Paso 5 (persona):** commit `scoring: propuesta con confianza y alternativa del borde`.

### Tarea 5: Vigilante de la diana (cuándo comparar, cuándo hubo retiro)

**Archivos:** Crear `scoring/src/dartscore/watcher.py`, `scoring/tests/test_watcher.py`

**Interfaces:**
- Consume: `vision.crop_gray`, `vision.disk_mask`, `vision.motion_fraction`, `analyze.analyze_change`, `analyze.is_empty_board`, `analyze.ChangeResult`.
- Produce:
  - Eventos: `@dataclass(frozen=True) class DartLanded: result: ChangeResult; t_ns: int`; `Takeout: t_ns: int; residual_frac: float`; `Rejected: result: ChangeResult; t_ns: int; rebaselined: bool`.
  - `class BoardWatcher(geom: BoardGeometry, cfg: DetectionConfig)`:
    - `update(gray_full: np.ndarray, t_ns: int, darts_on_board: int) -> list[DartLanded | Takeout | Rejected]`: `gray_full` es el recorte a escala 1; el movimiento se mide sobre una copia a `work_scale`.
    - `reset(gray_full: np.ndarray, empty: bool) -> None`.
    - Propiedad `reference -> np.ndarray`.
  - Lógica:
    1. El primer cuadro es la referencia y, además, la diana vacía.
    2. Hay movimiento si `motion_fraction > motion_threshold_frac`. Al quedar quieto se anota `quiet_start_ns`.
    3. Tras `quiet_s` quieto, se evalúa **una sola vez** por periodo quieto:
       - Con `darts_on_board > 0` e `is_empty_board` verdadero → `Takeout`, y la referencia y la diana vacía pasan a ser el cuadro actual.
       - Si no, `analyze_change(reference, actual)`:
         - `dart` → `DartLanded(t_ns=quiet_start_ns)` y nueva referencia.
         - `none` → nueva referencia (absorbe la deriva lenta).
         - `occluded` → `Rejected` sin cambiar la referencia.
         - `too_big` → `Rejected`. Si el mismo periodo quieto llega a `rebaseline_s`, nueva referencia y `Rejected(rebaselined=True)`.
  - `t_ns` de `DartLanded` es el inicio del periodo quieto, que se acerca al impacto y es lo que `coach/` empareja.

- [ ] **Paso 1: pruebas que fallan.** Secuencias sintéticas a 20 fps, con `t_ns` = 50 ms por cuadro.
  ```python
  def test_dart_appears_one_event(): # 10 vacíos, 10 con dardo → exactamente 1 DartLanded con t_ns del primer cuadro con dardo (± 1 cuadro)
  def test_transient_occlusion_yields_nothing(): # Foco 2: 5 cuadros con rectángulo grande, luego vacío → []
  def test_occlusion_then_dart_yields_one_event(): # Foco 2: rectángulo grande 5 cuadros, después dardo quieto → 1 DartLanded
  def test_second_dart_compared_to_first(): # dardo1 quieto, luego dardo1+dardo2 → 2 DartLanded y el 2.º con la punta del dardo2
  def test_takeout_detected(): # dardo, oclusión, vacío; darts_on_board=1 → 1 Takeout
  def test_global_light_change_no_event(): # el cuadro pasa a ×1.4 de brillo → []
  def test_persistent_big_change_rebaselines_without_dart(): # Foco 1: "texto" proyectado fijo 4 s → Rejected(rebaselined=True) y ningún DartLanded; después un dardo → 1 DartLanded
  def test_reset_takes_new_reference_without_event(): # Foco 5: reset(otra_imagen) → el siguiente update sin cambio da []
  ```
- [ ] **Paso 2:** correr → FAIL. **Paso 3:** implementar. **Paso 4:** correr → PASS.
- [ ] **Paso 5 (persona):** commit `scoring: vigilante de la diana con cuadros quietos y retiro`.

### Tarea 6: Tubería — reemplazar un dardo del turno y re-aplicar los siguientes

**Archivos:** Modificar `scoring/src/dartscore/pipeline.py`, `scoring/tests/test_pipeline.py`

**Interfaces:**
- Consume: `record_dart` (sin cambios en su firma ni en su registro).
- Produce:
  - `@dataclass(frozen=True) class DartInput: hit: Hit; origin: str; confidence: float | None; board_xy_mm: tuple[float, float] | None; detected_t_ns: int; tip_px: tuple[float, float] | None = None; alternative: Hit | None = None`.
  - `replay(base: GameState, inputs: list[DartInput], *, session_id: str, first_seq: int) -> tuple[list[GameState], list[dict]]`. Llama a `record_dart` por cada entrada, con `throw_seq = first_seq + i` y `t_mono_ns = detected_t_ns`. Se detiene sin lanzar error si la partida ya tiene ganador: las entradas sobrantes se descartan y la lista devuelta es más corta.

- [ ] **Paso 1: pruebas que fallan**
  ```python
  def test_replay_matches_sequential_record(): # 3 entradas → mismos registros que 3 record_dart seguidos
  def test_replay_recomputes_bust(): # Foco 4: remaining 40; [S20, S10, S5] luego reemplazar el 1.º por T20 → el 1.º ya es bust y el turno pasa
  def test_replay_keeps_detected_time_and_origin(): # registros re-aplicados conservan origin "auto", confidence y detected_t_mono_ms
  def test_replay_stops_after_checkout(): # remaining 32; [D16, S1] → 1 registro, checkout True
  ```
- [ ] **Paso 2:** correr → FAIL. **Paso 3:** implementar. **Paso 4:** correr → PASS.
- [ ] **Paso 5 (persona):** commit `scoring: reemplazo de dardos del turno por la misma tubería`.

### Tarea 7: Controller — dardos automáticos, confirmar, corregir y retiro

**Archivos:** Modificar `scoring/src/dartscore/controller.py`, `scoring/tests/test_controller.py`

**Interfaces:**
- Consume: `DartInput`, `replay`, `Proposal`, `DetectionConfig`, `image_to_board`, `score_point`, `MISS_HIT`.
- Produce (atributos y métodos nuevos; lo del día 1 no cambia):
  - Constructor: parámetro opcional `detection: DetectionConfig | None = None`.
  - `inputs: list[DartInput]` en paralelo a `records`. `history[k]` sigue siendo el estado anterior a `records[k]`.
  - `visible() -> list[int]`: índices de los dardos del último turno, del primer dardo de ese turno al último registro. Se vacía al anotar el primer dardo de un turno nuevo.
  - `selected: int | None`: al anotar un dardo automático pasa a ser ese dardo.
  - `darts_since_takeout: int`: sube con cada dardo nuevo (automático o manual, pero no con los reemplazos) y vuelve a 0 en `takeout`. El vigilante lo recibe como `darts_on_board`. No se usa `len(visible())` porque `visible()` sigue lleno después del retiro y haría que el retiro se detectara una y otra vez.
  - `watch_reset_needed: bool`: se pone en verdadero al guardar la calibración, al empezar partida nueva y con `R`. La app lo pone en falso después de llamar a `watcher.reset`.
  - `auto_dart(p: Proposal, detected_t_ns: int) -> None`: anota de inmediato con `origin="auto"`. Se ignora si hay ganador o si se está calibrando.
  - `takeout(t_ns: int, origin: str) -> int`: si el turno en curso tiene de 1 a 2 dardos, lo completa con fallos (`MISS_HIT`; con `auto`, confianza `miss_fill_confidence`; con `manual`, `None`). Emite `takeout` a diagnostics con `filled` y devuelve cuántos puso.
  - Reemplazo interno `_replace(index: int, new: DartInput)`:
    1. Emite `dart_undone` por `records[index:]`, del último al primero.
    2. Llama a `replay(history[index], [new] + inputs[index + 1:], ...)`.
    3. Emite los `dart_scored` nuevos y los `turn_ended`/`game_won` que correspondan, igual que `submit`.
  - Teclas:
    - Enter con el texto vacío: confirma `selected` (`dart_confirmed` en diagnostics con `throw_id`) y deja `selected` en `None`.
    - Enter con texto y `selected`: reemplaza el seleccionado (`origin="manual"`). Enter con texto sin `selected`: anota un dardo nuevo, como el día 1.
    - `Tab` (9): recorre `selected` por `visible()`.
    - `A`: reemplaza el seleccionado por su `alternative` (`manual`, sin posición).
    - `R`: `takeout(origin="manual")` y `watch_reset_needed = True`.
  - Clic fuera de la calibración: `score_point(image_to_board(H, u, v))`, con `origin="manual"` y la posición del clic (`position_source="clicked"`).
    - Si cae a ≤ `click_snap_px` del `tip_px` de un dardo visible, lo reemplaza.
    - Si no, anota un dardo nuevo.
    - Sin calibración: mensaje de error y no pasa nada.

- [ ] **Paso 1: pruebas que fallan** (con el `env` actual de `test_controller.py` más `detection=cfg` y un `Proposal` hecho a mano)
  ```python
  def test_auto_dart_logged_as_auto(): # dart_scored con origin "auto", position_source "detected", confidence de la propuesta
  def test_enter_confirms_selected(): # Enter vacío → diagnostics dart_confirmed con el throw_id; selected None
  def test_typed_text_replaces_selected(): # auto T20 seleccionado, teclear "S20" Enter → dart_undone(T20) + dart_scored(S20, manual); remaining correcto
  def test_alternative_key(): # auto con alternative S1 → "a" → último dart_scored es S1 manual
  def test_replace_first_of_three_emits_undone_and_new(): # Foco 4: 3 autos, Tab hasta el 1.º, teclear → 3 dart_undone + 3 dart_scored; los dos re-aplicados siguen "auto"
  def test_click_near_dart_replaces_it(): # clic a 5 px del tip → reemplazo con position_source "clicked"
  def test_click_far_adds_dart(): # clic a 200 px de todo → dardo nuevo
  def test_takeout_fills_misses(): # Foco 3: 1 dardo auto y luego takeout(t, "auto") → 2 dart_scored "0" auto con confidence 0.5; turno del siguiente jugador
  def test_takeout_after_three_fills_nothing(): # devuelve 0
  def test_darts_since_takeout_counts_new_not_replaced(): # 2 autos + 1 reemplazo → 2; takeout → 0
  def test_auto_ignored_after_win(): # con ganador, auto_dart no emite nada
  def test_calibration_requests_watch_reset(): # Foco 5: tras 4 clics de calibración, watch_reset_needed is True
  ```
- [ ] **Paso 2:** correr → FAIL. **Paso 3:** implementar. **Paso 4:** `scoring/.venv/bin/pytest scoring/tests -v` → todo PASS (las 106 pruebas del día 1 siguen pasando).
- [ ] **Paso 5 (persona):** commit `scoring: dardos automáticos con confirmación, corrección y retiro`.

### Tarea 8: App y pantalla — conectar la detección (de punta a punta)

**Archivos:** Modificar `scoring/src/dartscore/app.py`, `scoring/src/dartscore/ui.py`, `scoring/tests/test_ui.py`

**Interfaces:**
- Consume: todo lo anterior.
- En cada vuelta de `app.main`, tras leer el cuadro y antes de dibujar:
  - Si hay `H`, `enabled` y cámara `ok`: `crop_gray` → `watcher.update(..., darts_on_board=ctrl.darts_since_takeout)`.
    - `DartLanded` → `propose(result.tip_px, H, tip_uncertainty_px, result.quality)` → `ctrl.auto_dart(p, ev.t_ns)`.
    - `Takeout` → `ctrl.takeout(ev.t_ns, "auto")`.
  - El `BoardWatcher` se crea o recrea al tener `H`, cuando `ctrl.watch_reset_needed` está activo y con `camera_recovered`.
  - El tiempo de detección se mide por vuelta.
- Diagnostics nuevos:
  - `detector_ready` con `roi`, `px_per_mm` y `mask_radius_mm`.
  - `dart_detected` con `throw_id`, `tip_px`, `area_mm2`, `elongation`, `quality`, `confidence`, `alternative`, `method` y `detect_ms`.
  - `detection_rejected` con `kind`, `changed_frac`, `area_mm2` y `rebaselined`.
  - `takeout_detected` con `residual_frac` y `filled`.
  - `watcher_reset` con `reason` (`calibration`, `new_game`, `manual`, `camera_recovered`).
  - `perf_summary` suma `detect_ms_p50` y `detect_ms_p95`.
- `ui.render`:
  - Sobre la vista, cada dardo de `visible()` que tenga `tip_px` lleva un círculo y su etiqueta: verde si `confidence ≥ confidence_low`, naranja si no y amarillo grueso si es el seleccionado.
  - En el panel, una línea `Auto: T20 76%  Enter ok | A: S20 | Tab cambia | clic corrige`.
  - En la ayuda de abajo, `R retiro`.

- [ ] **Paso 1: prueba que falla**
  ```python
  def test_render_draws_detected_darts(tmp_path): # ctrl con un dardo auto con tip_px (960, 400) → hay píxeles amarillos alrededor de (960·s, 400·s) en la vista
  ```
- [ ] **Paso 2:** correr → FAIL. **Paso 3:** implementar. **Paso 4:** `scoring/.venv/bin/pytest scoring/tests -v` → todo PASS.
- [ ] **Paso 5 (🧍 de punta a punta):** colgar la diana, iPhone fijo, `cd scoring && PYTHONPATH=src .venv/bin/python -m dartscore --players 1 --camera 1`. Pulsar `K` y recalibrar. Lanzar 3 dardos, uno a la vez.
  - Debe aparecer cada uno con su etiqueta. Confirmar uno con Enter, corregir otro tecleando y otro con un clic.
  - Al retirar, el turno debe cerrarse solo.
  - Revisar en los logs: `darts.jsonl` con 3 `dart_scored` `auto` (más los reemplazos) y `diagnostics.jsonl` con `detector_ready`, `dart_detected`, `takeout_detected` y `perf_summary.detect_ms_p95`.
- [ ] **Paso 6 (persona):** commit `scoring: detección conectada a la app con marcas en pantalla`.

---

## Fase 2 — Medir (Tareas 9–11)

### Tarea 9: Línea base desde los eventos

**Archivos:** Crear `scoring/src/dartscore/baseline.py`, `scoring/tests/test_baseline.py`

**Interfaces:**
- Produce:
  - `@dataclass(frozen=True) class GameStats: game_index: int; darts: int; auto: int; manual: int; manual_pct: float`.
  - `manual_rate(events: list[dict]) -> list[GameStats]`:
    - Se separa por `game_started`.
    - Dardos netos = los `dart_scored` cuyo `throw_id` no aparece después en un `dart_undone`.
    - `manual_pct` = manual / netos × 100, redondeado a 1 decimal.
  - CLI: `python -m dartscore.baseline <darts.jsonl>...` imprime una tabla por partida y el total.

- [ ] **Paso 1: pruebas que fallan**
  ```python
  def test_undone_auto_replaced_by_manual_counts_manual(): # auto T20, undone, manual S20 → darts 1, manual 1, 100.0
  def test_split_by_game(): # dos game_started → 2 GameStats
  def test_all_auto(): # 3 auto → manual_pct 0.0
  ```
- [ ] **Paso 2–4:** FAIL → implementar → PASS.
- [ ] **Paso 5 (persona):** commit `scoring: línea base de dardos corregidos a mano`.

### Tarea 10: Captura, casos fijos y evaluación repetible

**Archivos:** Crear `scoring/src/dartscore/fixtures.py`, `scoring/src/dartscore/evaluate.py`, `scoring/tests/test_fixtures.py`, `scoring/tests/test_fixtures_regression.py`, `scoring/tests/fixtures/README.md`. Modificar `scoring/src/dartscore/app.py` (`--capture`).

**Interfaces:**
- Formato de un caso: `scoring/tests/fixtures/<caso>/before.png`, `after.png` (recorte `roi` en color, PNG sin pérdida) y `case.json`:
  ```json
  {"kind": "dart", "calibration_points_px": [[u, v], ...], "expected_sector": "T20", "expected_tip_px": [u, v], "notes": "borde 20/1", "source_session": "20261206-..."}
  ```
  - `kind` ∈ `dart` | `no_dart` | `takeout`.
  - Los puntos se dan en px **del recorte**.
  - `expected_tip_px` puede ser `null`.
  - Para `no_dart`, `expected_sector` es `null`.
- `--capture` (app): por cada `DartLanded`, `Rejected` o `Takeout` guarda en `logs/<sesión>/captures/<nnnn>/` los recortes de la referencia y del cuadro actual. Guarda también un `case.json` con lo detectado y, al cerrarse el turno, el sector final confirmado o corregido. Si la corrección fue con clic, el `expected_tip_px` es ese clic.
- `fixtures.load_case(dir: Path) -> Case`; `Case` con `before`, `after` (BGR), `H` (de `compute_homography` sobre los puntos del recorte), `kind`, `expected_sector` y `expected_tip_px`.
- `evaluate.run_case(case, cfg) -> CaseResult(name, passed: bool, got_sector: str | None, tip_error_px: float | None, kind_got: str)`. Usa `analyze_change` → `propose`, o `is_empty_board` para `takeout`. Un caso `dart` pasa si el sector coincide; uno `no_dart` si `kind_got != "dart"`; uno `takeout` si el resultado es verdadero.
- `evaluate.summarize(results) -> dict`: `n`, `accuracy_pct`, `accuracy_td_pct` (casos con T o D esperados), `false_dart_pct` (sobre `no_dart`) y `tip_error_px_median`.
- CLI: `python -m dartscore.evaluate scoring/tests/fixtures [--json out.json]` imprime una tabla por caso y el resumen. Así se lee el antes y el después en S6.
- `test_fixtures_regression.py`:
  - Si no hay casos, `pytest.skip`.
  - Si los hay, compara con `scoring/tests/fixtures/baseline.json` (resultado por caso y resumen). **Falla si un caso que pasaba deja de pasar.**
  - Una mejora se acepta actualizando `baseline.json` en el mismo commit de la hipótesis, con la tabla antes/después en el PR.

- [ ] **Paso 1: pruebas que fallan.** En `test_fixtures.py` se genera un caso sintético en `tmp_path` con las imágenes de `tests/synth.py`.
  ```python
  def test_load_case_roundtrip(tmp_path): # escribir caso sintético y leerlo → misma H (allclose) y mismo expected
  def test_run_case_dart_passes(tmp_path): # dardo sintético en T20 → passed True, tip_error_px ≤ 3
  def test_run_case_no_dart(tmp_path): # solo cambio de luz → passed True
  def test_summarize_counts(tmp_path): # 2 pasan, 1 falla → accuracy_pct 66.7
  ```
- [ ] **Paso 2–4:** FAIL → implementar → PASS. `README.md` de fixtures explica el formato, la regla de privacidad (solo diana, sin personas, revisado a ojo) y el límite de 25 MB.
- [ ] **Paso 5 (persona):** commit `scoring: captura, casos fijos y evaluación repetible`.

### Tarea 11 🧍: Sesión con dardos reales — casos fijos y línea base v0

- [ ] **Paso 1 🧍:** montaje final y proyector encendido mostrando la retro de `coach/` (o, si `coach/` no corre, una imagen que cambie sobre la diana cada lanzamiento). Pulsar `K` y recalibrar. Anotar `board_minor_px` y `viewing_angle_deg`.
- [ ] **Paso 2 🧍:** jugar con `--capture` hasta reunir al menos:
  - 40 dardos: ≥ 12 en triples o dobles, ≥ 8 a ≤ 3 mm de una línea de sector o de anillo, ≥ 3 tapados en parte por otro dardo y ≥ 2 fuera del doble;
  - ≥ 6 casos `no_dart` (la retro proyectada cambia sin que haya dardo nuevo);
  - ≥ 4 retiros.

  Corregir cada error en el momento con un clic **sobre la punta**: así el caso guarda la punta verdadera.
- [ ] **Paso 3 🧍:** revisar cada recorte a ojo: sin personas ni partes de personas. Copiar los buenos a `scoring/tests/fixtures/<sesión>-<nnnn>/` (≤ 25 MB en total).
- [ ] **Paso 4:** `cd scoring && PYTHONPATH=src .venv/bin/python -m dartscore.evaluate tests/fixtures --json tests/fixtures/baseline.json` → guardar la tabla v0.
- [ ] **Paso 5:** `PYTHONPATH=src .venv/bin/python -m dartscore.baseline logs/<sesión>/darts.jsonl` → % corregido a mano (línea base v0). Anotar `detect_ms_p95` y `camera_fps` (criterio D7).
- [ ] **Paso 6 (persona):** commit `scoring: casos fijos reales y línea base v0`. El PR debe incluir las dos tablas.

---

## Fase 3 — Precisión: una hipótesis por commit (Tareas 12–15)

Cada tarea se ejecuta en el mismo orden:
1. Prueba sintética que falla.
2. Implementación.
3. `pytest scoring/tests` en verde, incluida la regresión de casos fijos.
4. `python -m dartscore.evaluate tests/fixtures`: tabla **antes/después** (n, exactitud, T/D, falsos dardos, mediana del error de punta).
5. Si mejora sin regresiones, se actualiza `baseline.json`. Si no mejora, **no se hace commit del cambio**: se anota el resultado en `STATUS.md`.

El orden va de mayor a menor ganancia esperada. Cada nuevo umbral entra en `[detection]`.

### Tarea 12 — H1: calibración con lupa

- **Hipótesis:** clicar sobre una ampliación ×4 alrededor del cursor quita el redondeo de 2.29 px. Así baja la dispersión de los puntos de calibración y sube la exactitud en T/D.
- **Archivos:** `ui.py` (inserto ampliado mientras se calibra), `app.py` y `controller.py` (el clic dentro del inserto se traduce a coordenadas finas del cuadro).
- **Prueba:** `test_click_in_loupe_maps_to_subpixel` (un clic en el inserto corresponde a un punto con resolución de 0.25 px).
- **Medida (🧍):** calibrar 5 veces sin mover la cámara, antes y después, y comparar la desviación estándar de cada punto (px), sacada de `calibration_saved`. Los casos fijos guardan su propia calibración, así que esta hipótesis se mide por dispersión y no con `evaluate`.

### Tarea 13 — H2: separar la sombra del dardo por cromaticidad

- **Hipótesis:** la sombra propia del dardo se pega a la punta y engaña al PCA. Una sombra baja la luminancia y conserva la cromaticidad `(r, g, b) / (r + g + b)`. Quitar de la máscara los píxeles que solo se oscurecieron baja la mediana del error de punta.
- **Archivos:**
  - `analyze.py`: recibe recortes en color y aplica el filtro antes de buscar componentes.
  - `watcher.py` y `app.py`: pasan el recorte en color además del gris (`vision.crop_bgr(frame, geom)`, nueva).
  - `evaluate.py`: ya lee en color.
  - Umbral nuevo: `shadow_chroma_tol`.
- **Prueba:** `test_shadow_removed_tip_unchanged` (dardo sintético con una sombra gris adosada → la punta queda a ≤ 3 px).

### Tarea 14 — H3: punta por la dirección de la normal de la diana

- **Hipótesis:** con 24°, todos los dardos se proyectan más o menos en la misma dirección de la imagen. Esa dirección se aprende como la mediana de (aleta − punta) de los dardos confirmados de la sesión. Usarla para elegir el extremo cuando los dos tienen ancho parecido baja los errores de extremo invertido.
- **Archivos:** `tip.py` (`locate_tip(component, prior_dir: tuple[float, float] | None = None)`) y `controller.py`/`app.py` (mantienen `prior_dir` con los dardos confirmados).
- **Prueba:** `test_prior_dir_breaks_tie` (blob simétrico + `prior_dir` → elige el extremo correcto).

### Tarea 15 — H4: anillo centinela contra la proyección

- **Hipótesis:** si el anillo `sentinel_inner_mm`–`sentinel_outer_mm` cambia a la vez que el disco, el cambio vino del proyector. En ese caso solo se acepta un componente con `quality ≥ 0.8` y área dentro del rango. Esto baja `false_dart_pct` sin bajar la exactitud.
- **Archivos:** `analyze.py`. Umbral nuevo: `sentinel_change_frac`.
- **Pruebas:** `test_projection_with_sentinel_rejected` y `test_dart_plus_projection_still_found`.
- **Medida:** casos `no_dart` y `dart` grabados con el proyector (Tarea 11).

---

## Tarea 16: Cierre del día

- [ ] **Paso 1:** `scoring/.venv/bin/pytest scoring/tests -v` → anotar el número de pruebas que pasan.
- [ ] **Paso 2 🧍:** partida completa de 501 con 2 jugadores, con detección y proyector. Sacar el % corregido a mano con `dartscore.baseline` y comparar el marcador final con la suma a mano.
- [ ] **Paso 3 🧍:** si hay acceso a la M1, una sesión de 2 min con detección para anotar `detect_ms_p95` y `camera_fps` (D7).
- [ ] **Paso 4:** actualizar `scoring/STATUS.md` con la sección "Día 2":
  - qué funciona, qué no y qué falta;
  - las tablas de `evaluate` (v0 y después de cada hipótesis aceptada o descartada);
  - la línea base por partida;
  - `detect_ms_p95` en Intel (y en M1 si se midió);
  - la decisión D1 revisada con los números: ¿se cumple el criterio para probar el zoom el día 3?;
  - si hace falta pedir a `coach/` que proyecte negro sobre el disco de la diana (D3).
- [ ] **Paso 5 (persona):** Bloque C.
  ```bash
  git add scoring/STATUS.md docs/superpowers/plans/2026-12-06-scoring-dia2.md
  ```
  ```bash
  git commit -m "scoring: estado del día 2"
  ```
  ```bash
  git push -u origin scoring-deteccion-dia2
  ```
  Después, abrir el PR en el navegador y avisar a `coach/` de que toca `docs/superpowers/plans/` y de las dos notas de D5.

---

## Supuestos

- La cámara no se mueve durante la partida. Si se mueve, se pulsa `K` (S2).
- El jugador no está entre la cámara y la diana mientras apunta. Solo la tapa al recoger los dardos o, de paso, al lanzar.
- La retro proyectada queda fija entre lanzamientos (`coach/`: retro terminal, breve y fija). Si se anima sobre la diana, el vigilante nunca ve un periodo quieto: no hay propuestas y se anota a mano. Se registra como `detection_rejected` y queda en `STATUS.md`.
- El iPhone entrega ~20–30 fps. Con `quiet_s = 0.35` el dardo se propone ~0.4–0.6 s después del impacto, dentro de la ventana de `coach/` (≤ 2.5 s).
- Un dardo que golpea a otro y lo mueve puede salir como un solo cambio. Se corrige a mano y no se modela.

## Exclusiones

- DeepDarts y cualquier red (D2). Entrenar (S2). Dependencias nuevas.
- Zoom o teleobjetivo el día 2 (D1).
- Corregir dardos de turnos ya cerrados y retirados (para eso queda Backspace del día 1).
- Detectar que un dardo se cayó de la diana después de anotarlo.
- Cambiar el formato de eventos (D5).
- Semáforo de posición de cámara y ayuda con `H` (queda para el día 3).

## Entregables

- Código: `detection_config.py`, `vision.py`, `analyze.py`, `tip.py`, `proposal.py`, `watcher.py`, `baseline.py`, `fixtures.py` y `evaluate.py`; cambios en `pipeline.py`, `controller.py`, `app.py`, `ui.py` y `config.toml`. Todo con pruebas.
- Casos fijos reales en `scoring/tests/fixtures/` con `baseline.json` y la prueba de regresión.
- Tablas antes/después por hipótesis y la línea base de % corregido a mano.
- `scoring/STATUS.md` con la sección "Día 2" y su evidencia.
