# AI Darts Coach (`coach/`) — Plan de implementación del MVP

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **Regla del repo:** el agente **nunca** ejecuta `git add/commit/push/merge/switch`, no abre PRs, no instala paquetes ni descarga archivos. Los pasos marcados **(usuario)** los ejecuta Meyer; el agente le da los comandos en bloques `bash` separados.

**Goal:** Entrenador de dardos interactivo: detecta cada lanzamiento con la cámara, proyecta el movimiento realizado contra el recomendado con una sugerencia para el siguiente tiro, decidida por un motor híbrido (reglas de entrenadores con fuentes + mejores tiros del jugador), y relaciona la técnica con dónde cayó el dardo (vía `scoring/`).

**Architecture:** Un proceso Python: hilo de captura (buzón de 1 frame), hilo escritor de logs, y el hilo principal con MediaPipe, detector, métricas, reglas, referencia, motor híbrido y pygame-ce. Reglas externas en `coach/rules.toml` versionado. Integración con `scoring/` solo leyendo `scoring/logs/current_session.json` → `darts.jsonl` (formato de `scoring/`). Funciones puras para todo lo evaluable, para que `replay` reproduzca la decisión y el texto.

**Tech Stack:** Python 3.12, mediapipe 1.2.3 (Tasks API), numpy 2.5.4, opencv-contrib-python 5.0.0.93, pygame-ce 2.5.8, pytest 9.2.0, `json`/`tomllib` estándar.

**Spec:** `docs/superpowers/specs/2026-12-03-ai-darts-coach-design.md` · Contrato: `docs/2026-12-03-formato-eventos-dardos.md` (el antiguo `2026-12-03-contrato-coach-scoring.md` está reemplazado) · Reglas: `docs/2026-12-03-principios-arquitectura.md`, `coach/AGENTS.md`.

## Cómo ejecutar este plan (léelo primero en una sesión nueva)

**Estado:** Meyer aprobó la spec (revisión 3) y este plan el 2026-12-03, y eligió **subagent-driven-development**. No pidas otra aprobación del plan. Esta sección manda sobre la skill cuando choquen, porque las reglas del repo (`AGENTS.md`, principios §0) están por encima de las skills.

**Antes de la Tarea 1** (pasos de Meyer; el controlador le da los comandos y espera):
1. **Crear la rama** desde `main` actualizado. Nunca trabajes en `main` ni en ramas `docs-*`.
   ```bash
   git switch main
   ```
   ```bash
   git fetch origin
   ```
   ```bash
   git merge origin/main
   ```
   ```bash
   git switch -c coach-mvp
   ```
2. **Instalar el entorno y los modelos** (Tarea 1, Step 1). Si `pip` falla o falta un paquete, el controlador **se detiene** y avisa; ni él ni los subagentes instalan, descargan ni cambian versiones.

**Adaptación de la skill a las reglas del repo:**
- **Commits.** Los implementadores y revisores **nunca** ejecutan `git add/commit/push/merge/switch/stash/reset`, ni instalan o descargan nada. Cada tarea empieza con el árbol limpio, porque Meyer hizo el commit de la anterior. El paquete de revisión es el **árbol de trabajo contra `HEAD`**:
  - `git status --short`;
  - `git diff HEAD`;
  - el contenido de los archivos nuevos sin seguimiento.

  Se redirige a un archivo con esos tres. En el ledger, BASE es `HEAD` antes de la tarea.
- **Al cerrar cada tarea** (revisión limpia o hallazgos aparcados con ruling), el controlador:
  - lista los archivos creados o modificados;
  - da a Meyer el bloque C del ritual: `git status`, `git add` **por ruta**, `git status`, `git commit -m "coach: …"`;
  - **espera** a que Meyer confirme el commit antes de la siguiente tarea.

  Un commit por tarea basta: la regla de "una hipótesis por commit" se cumple con la evidencia del PR. El push y el PR se hacen al final del día o cuando Meyer lo pida.
- **Pasos "(usuario)" y pasos que necesitan hardware** (cámara, proyector, lanzar dardos, `lsof`): el controlador hace primero toda la parte de código y pruebas de la tarea, luego se detiene y le da a Meyer las instrucciones exactas y el resultado esperado. Sigue cuando Meyer reporta el resultado. Si un paso de hardware no es posible todavía (p. ej. no hay grabaciones), registra en el ledger qué queda pendiente y pasa a la siguiente tarea que no dependa de él.
- **Cada dispatch** a un subagente incluye las rutas de:
  - `AGENTS.md`, `docs/2026-12-03-principios-arquitectura.md` y `coach/AGENTS.md`;
  - el brief de la tarea;
  - la spec, citando la sección relevante.

  Los subagentes no cargan solos `coach/CLAUDE.md`.
- **Nombres con fecha** (`YYYY-MM-DD-…`, regla del usuario): solo para documentos nuevos en `docs/`. El código, las pruebas, la configuración y los scripts usan nombres normales.
- **Rutas y comandos.** Todo se corre desde la raíz del repo:
  - pruebas: `coach/.venv/bin/pytest coach/tests`;
  - app: `cd coach && PYTHONPATH=src .venv/bin/python -m coach`; scripts: `cd coach && PYTHONPATH=src .venv/bin/python scripts/<x>.py`;
  - las rutas relativas dentro de `config.toml` se resuelven **relativas a la carpeta de `config.toml`** (`coach/`).
- **Registro de decisiones.** La Tarea 1 crea `docs/2026-12-03-decisiones-coach.md` con las secciones "Rendimiento", "Umbrales del detector", "Rulings de la implementación", "Integración" y "Aceptación". Las demás tareas solo agregan contenido ahí. Como `docs/` es compartido, el PR avisa al compañero.
- **Datos reales.** Las pruebas de cada tarea usan datos **sintéticos** y no esperan a las grabaciones. Lo que necesita grabaciones reales se hace cuando existan (Tarea 5): el ajuste del detector (Tarea 7, Steps 3–4) y el piso de ruido real (Tarea 8). "Replay con 0 diferencias" (C5) significa:
  - `replay detector` sobre `tests/fixtures/tuning/` y `holdout/`, en cuanto existan;
  - `replay throws` sobre `tests/fixtures/session_synthetic/`, que crea la Tarea 13, y sobre sesiones reales cuando las haya.
- **Dependencia de `scoring/`.** Su app escribe `darts.jsonl` solo desde su Tarea 6, y sus dardos se emparejan solo con su detección automática (spec §14). Hasta entonces se prueba con `fake_darts.py`. Si el día 3 `scoring/` no tiene detección automática, la Tarea 14 se completa con `fake_darts.py`, el criterio 8 queda "no medido" en el registro de decisiones y la demo usa marcas `G`.

## Global Constraints

- Dependencias exactas en `coach/requirements.txt` (verificadas en PyPI el 2026-12-03, wheel macOS arm64 + cp312): `mediapipe==1.2.3`, `numpy==2.5.4`, `opencv-contrib-python==5.0.0.93`, `pygame-ce==2.5.8`, `pytest==9.2.0`. Ninguna otra. No instalar `opencv-python` ni `pygame`.
- MediaPipe solo por Tasks API (`mediapipe.tasks.python.vision.PoseLandmarker`), delegado CPU, `RunningMode.VIDEO`, `num_poses=1`, modelo `.task` local en `coach/models/`. Prohibido `mp.solutions`.
- Timestamps hacia MediaPipe: `time.monotonic_ns()//1_000_000`, estrictamente crecientes. El mismo reloj monotónico se usa para emparejar con `detected_t_mono_ms` de `scoring/` (misma Mac).
- Ninguna escritura de log por frame; `recording.jsonl` en bloques de ~1 s. Dibujar la retro **antes** de escribir su log.
- Toda línea JSONL: `schema_version`, `session_id`, `ts` (ISO), `t_mono_ms`, `event`. Serializar con `allow_nan=False` tras convertir `NaN`/`inf` a `null`.
- Texto visible: sin la palabra "error"; sugerencias empiezan por "Prueba:"; frases exactas de la spec §10.
- `coach/` no importa nada de `scoring/` ni al revés.
- Brazo derecho: hombro 12, codo 14, muñeca 16, cadera 24, hombro opuesto 11, cadera opuesta 23. Izquierdo: 11, 13, 15, 23 (opuestos 12, 24).
- Escala robusta = `max(1.4826*MAD, noise_floor)`; escala 0 ⇒ métrica "sin datos suficientes", nunca "consistente".
- Umbrales del detector se ajustan **solo** con `tests/fixtures/tuning/`; los criterios se miden en `tests/fixtures/holdout/`.
- Reglas externas: ningún umbral técnico inventado. Umbral de regla = `noise_floor_multiplier × piso`; sin piso medido la regla no se evalúa. Solo R1 y R2 `active`; R3 `disputed` (se registra, nunca se muestra). La regla nunca se impone sobre los mejores tiros (spec §10).
- Sin modelos adicionales ni LLMs; sin análisis de videos de profesionales.
- Objetivo de la demo: partida de 501 de `scoring/`, el coach mide contra `T20` (valor por defecto de `target`).

## Review Focus

1. **`scoring/` apagado, `current_session.json` o `darts.jsonl` inexistente, sesión nueva a mitad de partida, línea a medio escribir:** el coach sigue funcionando sin mini-diana y con referencia por marcas o tiro típico. Test en Tarea 9.
2. **MAD = 0 y piso = 0 (pocos tiros idénticos o piso sin medir):** nunca "consistente". Test en Tarea 11.
3. **Cámara desconectada a mitad de partida:** estado `camera_lost`, reconexión, sin congelar pygame. Test en Tarea 3.
4. **Hilo escritor falla (disco lleno, permiso):** se ve en terminal y en `health()`, la app no se cae. Test en Tarea 2.
5. **Dos impactos dentro de una ventana o impacto tardío del tiro anterior:** cada impacto se usa una sola vez, el primero no usado gana. Test en Tarea 9.
6. **Piso de ruido sin medir o `rules.toml` con una regla mal escrita:** las reglas no se evalúan (o la app se niega a arrancar con un mensaje claro si el archivo no valida), y nunca se muestra una regla sin fuente. Tests en Tarea 10.
7. **Los mejores tiros del jugador rompen una regla:** conflicto registrado, retro `experiment`, nunca `corrective` con la regla. Test en Tarea 11.

---

## Estructura de archivos

```
coach/requirements.txt  config.toml  rules.toml  models/  scripts/  tests/
coach/src/coach/
  types.py       dataclasses compartidas
  config.py      carga, hash y snapshot de config
  logs.py        Session: hilo escritor JSONL + health
  capture.py     hilo de captura con buzón
  pose.py        envoltorio PoseLandmarker
  kinematics.py  ángulos, velocidades, One Euro
  buffer.py      anillo de FrameSample
  detector.py    máquina de estados
  phases.py      fases de la ventana
  metrics.py     métricas, compuerta de calidad, pose clave
  impacts.py     lector incremental + emparejamiento + distancia al objetivo
  rules.py       carga/validación de rules.toml + evaluación de reglas
  reference.py   selección de referencia (impactos / marcas / típico)
  feedback.py    motor híbrido: z robusto, tabla de decisión, frases, motivo
  display.py     panel pygame (figura, flecha, mini-diana, texto, calibración)
  recording.py   modo grabación
  replay.py      replay de detector y de throws
  evaluate.py    pipeline puro ventana → ThrowResult
  app.py         bucle principal
```

## Tipos compartidos (`coach/src/coach/types.py`)

```python
@dataclass(frozen=True)
class FrameSample: t_capture_ms: int; width: int; height: int; landmarks: np.ndarray  # (33,5) x,y,z,vis,presence crudos
@dataclass(frozen=True)
class ThrowWindow: frames: tuple[FrameSample, ...]; peak_index: int; trigger: Literal["auto", "manual"]
@dataclass(frozen=True)
class Phases: aim_end: int; backswing_end: int; release: int; follow_end: int
@dataclass(frozen=True)
class PoseKey: aim: np.ndarray; backswing: np.ndarray; release: np.ndarray  # (3,2) hombro,codo,muñeca; hombro=(0,0), escala=brazo superior
@dataclass(frozen=True)
class Impact: throw_id: str; player: str; detected_t_mono_ms: int; board_x_mm: float | None; board_y_mm: float | None
              position_source: Literal["detected", "clicked", "segment_center", "none"]; sector: str; points: int; confidence: float | None
@dataclass(frozen=True)
class ThrowRecord: throw_id: str; player_id: str; metrics: dict[str, float]; pose_key: PoseKey; impact: Impact | None; marked_good: bool
@dataclass(frozen=True)
class Reference: kind: Literal["impacts", "marked", "typical", "none"]; label: str; throw_ids: tuple[str, ...]
                 median: dict[str, float]; scale: dict[str, float]; pose_key: PoseKey | None; impacts: tuple[tuple[float, float], ...]
@dataclass(frozen=True)
class Source: id: str; type: Literal["coach", "science", "video"]; title: str; url: str
@dataclass(frozen=True)
class Rule: id: str; metric: str; status: Literal["active", "disputed"]; observation: str; suggestion: str
            joint: Literal["elbow", "shoulder"]; evidence_summary: str; sources: tuple[Source, ...]
@dataclass(frozen=True)
class RuleResult: rule_id: str; value: float | None; threshold: float | None; fired: bool; evaluated: bool
@dataclass(frozen=True)
class Feedback: kind: Literal["no_eval", "collecting", "insufficient", "consistent", "deviation", "rule", "experiment", "corrective"]
                observation: str; suggestion: str; label: str; metric: str | None; joint: Literal["elbow", "shoulder"] | None
                target_pose: Literal["reference", "own_aim"] | None; z: dict[str, float | None]
                mode: Literal["general", "hybrid"] | None; case: str | None; rule_id: str | None
                rules_evaluated: tuple[RuleResult, ...]; conflict: bool; conflict_rules: tuple[str, ...]
class RuleSet(NamedTuple): version: int; hash: str; rules: tuple[Rule, ...]
class ThrowResult(NamedTuple): phases: Phases | None; gate: tuple[bool, str | None]; metrics: dict[str, float] | None
                               pose_key: PoseKey | None; reference: Reference; feedback: Feedback
```

**Definiciones geométricas** (en píxeles, tras `to_pixels`):
- **Brazo superior:** hombro→codo. **Antebrazo:** codo→muñeca.
- **Tronco:** del punto medio de los hombros al punto medio de las caderas. **Longitud de cada segmento:** su mediana en la ventana.
- **`smoothed`:** arreglo `(T, 33, 2)` con todos los landmarks en píxeles, suavizados con One Euro reiniciado por ventana.
- **Fases (`find_phases`):**
  - `release` = `peak_index`, el pico de velocidad de la muñeca en antebrazos/s;
  - `backswing_end` = el mínimo del ángulo del codo en `[release − elbow_min_lookback_s, release]`;
  - `aim_end` = el último frame antes de `backswing_end` con velocidad de muñeca < `aim_wrist_speed_max`;
  - `follow_end` = el máximo del ángulo del codo en `[release, fin]`;
  - si alguna no existe, devuelve `None`, lo que lleva a `no_eval` con el motivo "no reconocí las fases del lanzamiento".
- **`throw_duration_ms`** = `t(follow_end) − t(aim_end)`.
- **Disparo manual** (Espacio en `t_press`): ventana = `[t_press − 1.5 s, t_press]`. `peak_index` = argmax de la velocidad de muñeca en la ventana; en la Tarea 4, antes de existir `kinematics`, es el último frame. `t_release_ms` = `t_capture_ms` del frame del pico.
- **Disparo automático:** ventana = `[pico − window_before_s, pico + window_after_s]`. El detector la entrega `post_peak_s` después del pico; el presupuesto de latencia restante (≤ 0,5 s) es para métricas, decisión y render (criterio 5).

---

### Task 0 (usuario): Subir los documentos — hecho

- [x] PR 5 (`docs-diseno`) mergeado; el compañero publicó `docs/2026-12-03-formato-eventos-dardos.md` (PR 6), adoptado como contrato. La línea `shared/` de `.gitignore` quedó sin uso (inofensiva).

### Task 1: Entorno y configuración

**Files:** Create `docs/2026-12-03-decisiones-coach.md` (plantilla con las 5 secciones de "Cómo ejecutar este plan"), `coach/requirements.txt`, `coach/config.toml`, `coach/rules.toml` (solo `rules_version = 1` y lista vacía; se llena en la Tarea 10), `coach/src/coach/__init__.py`, `coach/src/coach/config.py`, `coach/pyproject.toml` (solo `[tool.pytest.ini_options] pythonpath=["src"]`), `coach/tests/test_config.py`.

**Interfaces — Produces:** `load_config(path: Path) -> dict`, `config_hash(cfg: dict) -> str` (sha256 de `json.dumps(cfg, sort_keys=True)`, primeros 12 hex), `snapshot_config(src: Path, session_dir: Path, name: str) -> Path` (copia byte a byte a `session_dir/name`).

`config.toml` incluye estas secciones. Los valores de cámara, búfer, detector, suavizado y calidad son **iniciales del implementador** (no técnicos ni de la evidencia). Se ajustan solo con `tests/fixtures/tuning/` y cada cambio se anota en el registro de decisiones.
- `[camera]`: `index=0`, `width=1280`, `height=720`, `lost_after_failed_reads=30`, `reopen_interval_s=1.0`.
- `[buffer]`: `seconds=3.0`.
- `[detector]`: `aim_still_s=0.3`, `aim_wrist_speed_max=0.5`, `throw_wrist_speed_min=3.0` (los dos en antebrazos/s), `elbow_min_lookback_s=1.0`, `post_peak_s=0.5`, `refractory_s=1.0`, `window_before_s=1.0`, `window_after_s=0.5`, `manual_window_s=1.5`.
- `[smoothing]`: `min_cutoff=1.0`, `beta=0.05`.
- `[quality]`: `min_visibility=0.5`, `min_frame_fraction=0.9`.
- `[pose]`: `model="models/pose_landmarker_full.task"`.
- `[diagnostics]`: `summary_interval_s=5.0`.
- `[metrics]` (`noise_floor_multiplier=2.0`, `z_threshold=2.0`), `[reference]` (`top_fraction=0.30`, `min_impacts=5`, `min_marked=3`, `min_history=3`), `[impacts]` (`pointer_path="../scoring/logs/current_session.json"`, `poll_ms=100`, `pointer_poll_ms=1000`, `match_min_ms=100`, `match_max_ms=2500`, `usable_position_sources=["detected","clicked"]`), `[session]` (`target="T20"`), `[display]` (`font_px=96`, `small_font_px=40`; el resto lo elige el implementador), `[arm]` (`side="right"`).

`calibration.local.toml` (lo escribe la calibración `C`, Tarea 12): `[panel]` con `display_index`, `x`, `y` y `scale`.

- [ ] **Step 1 (usuario):** `python3.12 -m venv coach/.venv`, `coach/.venv/bin/pip install -r coach/requirements.txt`, descargar `pose_landmarker_full.task` y `pose_landmarker_lite.task` a `coach/models/` (URLs `https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_{full,lite}/float16/latest/pose_landmarker_{full,lite}.task`).
- [ ] **Step 2:** Tests: `test_hash_stable_across_key_order`, `test_hash_changes_with_value`, `test_snapshot_is_byte_identical`, `test_relative_paths_resolve_against_config_dir`.
- [ ] **Step 3:** Ejecutar `coach/.venv/bin/pytest coach/tests/test_config.py -v` → FAIL. Implementar. → PASS.
- [ ] **Step 4 (usuario):** commit `coach: entorno y config`.

### Task 2: Logs JSONL con salud del escritor

**Files:** Create `coach/src/coach/logs.py`, `coach/tests/test_logs.py`.

**Interfaces — Produces:** `class Session(log_root: Path, config_path: Path, rules_path: Path)` con `.session_id: str`, `.dir: Path`, `.emit(stream: Literal["diagnostics","throws","recording"], event: str, **fields) -> None` (no bloquea: encola), `.health() -> dict` (`{"ok": bool, "errors": int, "last_error": str|None, "queued": int}`), `.close() -> None` (vacía la cola). Al crear: copia `config.toml` y `rules.toml` con `snapshot_config` (a `config.snapshot.toml` y `rules.snapshot.toml`) y emite `session_start` en `diagnostics` con la config completa, `config_hash`, el contenido de reglas, `rules_version`, `rules_hash`, versiones de Python/mediapipe/numpy/cv2/pygame. `to_jsonable(obj)` convierte numpy, dataclasses y `NaN`/`inf`→`None`.

- [ ] **Step 1:** Tests:
  - `test_every_line_is_valid_json_with_common_fields` (escribe `float("nan")` y `np.inf`; cada línea parsea con `json.loads` y el valor es `None`).
  - `test_session_start_contains_full_config_and_snapshot_exists`.
  - `test_writer_error_is_reported_not_silent` (monkeypatch de la escritura para lanzar `OSError`; tras `emit`, `health()["ok"] is False`, `errors >= 1` y `capsys` muestra el error en stderr; `emit` posteriores no lanzan).
  - `test_flush_per_line` (leer el archivo antes de `close()` tras esperar la cola).
- [ ] **Step 2:** FAIL → implementar (hilo daemon con `queue.Queue`, `json.dumps(..., allow_nan=False)`, `f.flush()` por línea, `try/except` alrededor de cada escritura que actualiza health e imprime en `sys.stderr`) → PASS.
- [ ] **Step 3 (usuario):** commit `coach: logs JSONL con salud del escritor`.

### Task 3: Captura y pose (con verificación sin red)

**Files:** Create `coach/src/coach/capture.py`, `coach/src/coach/pose.py`, `coach/scripts/camera_probe.py`, `coach/scripts/bench_pose.py`, `coach/tests/test_capture.py`, `coach/tests/test_pose.py`.

**Interfaces — Produces:**
- `class Capture(index: int, width: int, height: int)` con `.start()`, `.latest() -> tuple[np.ndarray, int] | None` (frame, `t_capture_ms`; consume el buzón), `.alive() -> bool`, `.stop()`. Si `read()` falla 30 veces seguidas, libera y reintenta abrir cada 1 s.
- `class PoseEstimator(model_path: Path)` con `.detect(frame_bgr, t_ms: int) -> np.ndarray | None` (33×5). Si `t_ms <= último`, usa `último+1`.

- [ ] **Step 1:** Tests con un `VideoCapture` falso inyectado: `test_mailbox_keeps_only_latest`, `test_camera_lost_then_recovers` (el falso falla 30 lecturas y luego vuelve: `alive()` pasa a False y luego a True, sin excepción), `test_pose_timestamps_strictly_increasing` (llamar con t repetidos; no lanza). El test de pose real se marca `@pytest.mark.skipif` si falta el modelo.
- [ ] **Step 2:** FAIL → implementar → PASS.
- [ ] **Step 3:** `camera_probe.py` imprime resolución y fps reales del iPhone; `bench_pose.py` mide fps y latencia p50/p95 de `full` y `lite` 30 s.
- [ ] **Step 4 (usuario):** Con internet desconectado (Wi-Fi y Bluetooth encendidos): correr `bench_pose.py` y en otra terminal `lsof -i -P -p <pid>` durante 2 min. Esperado: ninguna línea de red. Anotar fps en `docs/2026-12-03-decisiones-coach.md`.
- [ ] **Step 5 (usuario, temprano por riesgo):** Conectar **los dos iPhones a la vez** por Continuity Camera (el iPhone 15 de `coach/` y el iPhone 13 Pro Max de `scoring/`) y abrir ambos con `camera_probe.py --index N` en dos terminales. Esperado: los dos dan imagen al mismo tiempo. Si macOS solo permite uno, anotarlo en el registro de decisiones y avisar al compañero **el mismo día**: cambia el plan de la demo (spec §15).
- [ ] **Step 5 (usuario):** commit `coach: captura y pose`.

### Task 4: Esqueleto de punta a punta (Espacio → retro fija → log)

Objetivo del día 1 por la mañana: jugar ya, aunque la retro sea mínima.

**Files:** Create `coach/src/coach/buffer.py`, `coach/src/coach/display.py` (versión mínima), `coach/src/coach/app.py`, `coach/src/coach/__main__.py`, `coach/scripts/display_probe.py`, `coach/tests/test_buffer.py`, `coach/tests/test_app_smoke.py`.

**Interfaces — Produces:**
- `class RingBuffer(seconds: float)` con `.push(s: FrameSample)`, `.window(t_center_ms: int, before_ms: int, after_ms: int) -> tuple[FrameSample, ...]`.
- `class Display(cfg: dict, calibration_path: Path)` con `.show_state(state: str, header: str)`, `.show_feedback(fb: Feedback, current: PoseKey | None, ref: Reference | None, impact: Impact | None)`, `.add_impact(impact: Impact | None)`, `.poll_keys() -> list[str]`. Abre fullscreen en la pantalla 2 si existe (`pygame.display.get_num_displays()`), si no ventana en la 1 y emite `display_fallback`.
- `app.run(cfg_path: Path)`: bucle principal. En este task, `Espacio` toma la ventana manual (definición en "Tipos compartidos") del búfer, muestra "Lanzamiento n registrado" y emite `throw` en `throws.jsonl` con frames crudos, `trigger="manual"`, `t_release_ms` (monotónico) y `release_to_display_ms`.
  - Comprueba `session.health()` cada 1 s.
  - Cada `summary_interval_s` emite `perf_summary` en diagnostics, con `fps`, `pose_latency_ms_p50`, `pose_latency_ms_p95`, `low_confidence_pct` y `impacts_reader` (`"off"` hasta la Tarea 9).
  - Emite `camera_lost` y `camera_recovered` cuando cambia `capture.alive()`, y muestra el estado `camera_lost`.

- [ ] **Step 1:** Tests: `test_window_bounds` del búfer; `test_app_smoke` con captura y pose falsas y `SDL_VIDEODRIVER=dummy`: inyectar la tecla Espacio y comprobar una línea `throw` válida en `throws.jsonl`, con el render antes del log (el display falso registra el orden de llamadas); `test_perf_summary_emitted` (reloj falso que avanza 5 s → una línea `perf_summary` con los 5 campos); `test_camera_lost_event_emitted`.
- [ ] **Step 2:** FAIL → implementar → PASS.
- [ ] **Step 3 (usuario):** `cd coach && .venv/bin/python -m coach`, lanzar 3 dardos con Espacio y revisar `logs/<sesión>/throws.jsonl` y `diagnostics.jsonl`.
- [ ] **Step 4 (usuario):** commit `coach: esqueleto de punta a punta`.

### Task 5: Modo grabación y datos de ajuste / reserva

**Files:** Create `coach/src/coach/recording.py`, `coach/tests/test_recording.py`; Modify `coach/src/coach/app.py` (teclas `R`, `L`).

**Interfaces — Produces:** `class Recorder(session: Session)` con `.toggle()`, `.add(s: FrameSample)` (acumula y emite un bloque `frames` cada ~1 s), `.mark(t_capture_ms: int)` (evento `throw_mark`). `load_recording(path: Path) -> tuple[list[FrameSample], list[int]]`.

- [ ] **Step 1:** Tests: `test_blocks_not_per_frame` (60 frames a 30 fps → 2 líneas `frames`), `test_roundtrip_load`.
- [ ] **Step 2:** FAIL → implementar → PASS.
- [ ] **Step 3 (usuario):** Grabar con `R`/`L` y copiar a fixtures **antes de mirarlas**:
  - `tests/fixtures/tuning/`: `throws_jugador_1.jsonl`, `throws_jugador_2.jsonl` (20 lanzamientos cada uno, con marcas `L`) e `idle.jsonl` (5 min sin lanzar).
  - `tests/fixtures/holdout/`: otra toma, mismos nombres (10 lanzamientos cada uno) e `idle.jsonl` (3 min sin lanzar).
  - `tests/fixtures/noise/`: 10 s con el brazo quieto.

  Los fixtures llevan alias (`jugador_1`, `jugador_2`) y nunca video.
- [ ] **Step 4 (usuario):** commit `coach: modo grabación y fixtures`.

### Task 6: Cinemática y One Euro

**Files:** Create `coach/src/coach/kinematics.py`, `coach/tests/test_kinematics.py`.

**Interfaces — Produces:** `to_pixels(lm: np.ndarray, w: int, h: int) -> np.ndarray` (33×2), `angle_deg(a, b, c) -> float` (en b), `speeds(points: np.ndarray, t_ms: np.ndarray) -> np.ndarray`, `class OneEuro(min_cutoff: float, beta: float)` con `.reset()` y `.filter(x: np.ndarray, t_ms: int) -> np.ndarray`, `smooth_window(frames, cfg) -> np.ndarray` (crea un filtro nuevo por ventana).

- [ ] **Step 1:** Tests: `test_angle_right_angle_is_90`, `test_aspect_ratio_corrected` (mismo ángulo en 1920×1080 que en coordenadas reales), `test_one_euro_reset_gives_identical_output` (filtrar dos veces la misma ventana → arrays idénticos).
- [ ] **Step 2:** FAIL → implementar → PASS → commit (usuario) `coach: cinemática y One Euro`.

### Task 7: Detector automático

**Files:** Create `coach/src/coach/detector.py`, `coach/src/coach/replay.py` (subcomando `detector`), `coach/tests/test_detector.py`.

**Interfaces — Produces:** `class Detector(cfg: dict, side: str)` con `.update(s: FrameSample) -> int | None` (devuelve `t_capture_ms` del pico al pasar a ENFRIAMIENTO), `.manual(t_ms: int) -> int | None` (respeta el refractario), `.state: str`. Estados y transiciones exactas de la spec §7. Cada cambio de estado emite `detector_state` (`from`, `to`, `t_capture_ms`) en diagnostics; la app hace la emisión y el detector solo expone el cambio. `python -m coach.replay detector <recording.jsonl>` imprime detectados, marcas, aciertos (pico a ≤ 300 ms de una marca) y falsos positivos. En `idle.jsonl` todo detectado es falso positivo (criterio 4); en `throws_*.jsonl`, aciertos / marcas (criterio 3). Test extra: `test_state_changes_reported`.

- [ ] **Step 1:** Tests sintéticos: `test_single_throw_detected_once`, `test_double_peak_counts_once` (dos picos a 400 ms), `test_refractory_blocks_manual_after_auto`, `test_no_throw_when_only_walking` (muñeca bajo el codo).
- [ ] **Step 2:** FAIL → implementar → PASS.
- [ ] **Step 3:** Ajustar umbrales **solo** con `tests/fixtures/tuning/`. Registrar valores y resultados en `docs/2026-12-03-decisiones-coach.md`.
- [ ] **Step 4:** Medir una sola vez en `tests/fixtures/holdout/`. Esperado: ≥ 90 % detectados y ≤ 1 falso positivo en 3 min. Si falla, se vuelve a ajustar con tuning y se documenta que la reserva ya se usó una vez.
- [ ] **Step 5:** Conectar en `app.py`: el detector dispara la misma ruta que Espacio con `trigger="auto"`. Commit (usuario) `coach: detector automático` con la evidencia antes/después en el PR (C5).

### Task 8: Fases, métricas, compuerta de calidad y pose clave

**Files:** Create `coach/src/coach/phases.py`, `coach/src/coach/metrics.py`, `coach/scripts/noise_floor.py`, `coach/tests/test_phases.py`, `coach/tests/test_metrics.py`.

**Interfaces — Produces:**
- `find_phases(window: ThrowWindow, smoothed: np.ndarray, cfg) -> Phases | None`.
- `quality_gate(window, phases, side, min_vis) -> tuple[bool, str | None]` (motivo: `"no veo tu codo"`, `"no veo tu hombro"`, `"no veo tu muñeca"`, `"no veo tu cadera"`).
- `compute_metrics(window, phases, smoothed, side) -> dict[str, float]` con las 6 claves de la spec §8 (incluida `elbow_drop`, positiva cuando el codo baja: `(y_release − y_aim) / brazo_superior` en píxeles, `y` hacia abajo).
- `pose_key(smoothed, phases, side) -> PoseKey` con los instantes `aim`, `backswing` y `release`.
- `noise_floor.py <recording>` → `{metric: float}` guardado en `coach/baselines/noise_floor.json`.

- [ ] **Step 1:** Tests: `test_phases_order` (aim_end < backswing_end < release < follow_end), `test_quality_gate_reports_worst_joint` (codo con vis 0.2 en 30 % de frames → `"no veo tu codo"`), `test_metrics_scale_invariant` (escalar todos los puntos ×2 → mismas métricas normalizadas), `test_elbow_drop_positive_when_elbow_goes_down` (codo baja 0,1 brazos → `elbow_drop ≈ 0.1`; sube → negativo), `test_pose_key_shoulder_at_origin_and_unit_upper_arm`.
- [ ] **Step 2:** FAIL → implementar → PASS → commit (usuario) `coach: fases, métricas y pose clave`.

### Task 9: Dardos de `scoring/` (formato de eventos)

**Files:** Create `coach/src/coach/impacts.py`, `coach/scripts/fake_darts.py`, `coach/tests/test_impacts.py`.

Lee **`docs/2026-12-03-formato-eventos-dardos.md`** antes de empezar; es el contrato. Spec §14.

**Interfaces — Produces:**
- `class DartFeed(pointer_path: Path)` con `.poll() -> tuple[list[Impact], list[str], list[str]]` (dardos nuevos de `dart_scored`, `throw_id` deshechos por `dart_undone`, motivos de líneas rechazadas). Relee el puntero `current_session.json` cada `pointer_poll_ms`; si cambia `session_id`, abre el nuevo `darts_path` desde el byte 0 y emite `scoring_session_changed`. Guarda el offset; no consume una línea sin `\n` final; ignora `event` desconocidos; rechaza JSON inválido o `schema_version != 1`.
- `match_impact(t_release_ms: int, pending: list[Impact], used: set[str], min_ms: int, max_ms: int) -> Impact | None` (compara con `detected_t_mono_ms`).
- `usable_for_reference(impact: Impact, sources: list[str]) -> bool` (`position_source` en la lista de config).
- `distance_to_target(impact: Impact, target: Literal["bull","T20","T19"]) -> float | None` (bull = (0,0); triple = radio 103 mm y ángulo `90° − 18°·i`, con `i` el índice del número en `SEGMENTS = [20,1,18,4,13,6,10,15,2,17,3,19,7,16,8,11,14,9,12,5]` (sentido horario desde arriba, vista de frente). T20 → (0, 103); T19 → ángulo −108°).
- `fake_darts.py <dir>`: escribe `<dir>/current_session.json` (atómico: temporal + `os.replace`) y `<dir>/<sesión>/darts.jsonl` con líneas `dart_scored` del formato exacto (campos comunes incluidos, `position_source="detected"`, `detected_t_mono_ms = time.monotonic_ns()//1_000_000`). Teclas: `t` T20 cerca del centro, `s` S20 lejos, `m` fuera (`none`), `u` `dart_undone` del último, `n` sesión nueva.

- [ ] **Step 1:** Tests (con archivos en `tmp_path` escritos según el formato):
  - `test_missing_pointer_returns_empty` (sin excepción) y `test_pointer_without_darts_file_returns_empty`.
  - `test_partial_line_waits_for_newline`.
  - `test_invalid_json_rejected_and_reported` y `test_wrong_schema_version_rejected`.
  - `test_unknown_event_ignored` (`game_started`, `turn_ended`, `game_won` no producen dardos).
  - `test_session_change_reopens_from_start`.
  - `test_dart_undone_reported`.
  - `test_first_unused_in_window_wins` y `test_impact_used_only_once` (dos lanzamientos seguidos; un dardo tardío del primero no se asigna al segundo si cae fuera de la ventana del segundo).
  - `test_segment_center_not_usable_for_reference`.
  - `test_distance_bull_zero` y `test_t20_center_distance_zero`.
- [ ] **Step 2:** FAIL → implementar → PASS.
- [ ] **Step 3:** Conectar en `app.py`: sondeo cada `poll_ms`; al emparejarse el dardo del último lanzamiento, `display.add_impact(...)` (si es usable) y emitir `throw_impact` en `throws.jsonl` con el `throw_id` de coach y el de scoring. `dart_undone` de un dardo emparejado → `throw_impact` con `null`, sin redibujar el panel. Dardos fuera de ventana → `impact_unmatched`; `player` distinto del elegido → `player_mismatch` (ambos en diagnostics). Commit (usuario) `coach: lectura de dardos de scoring`.

### Task 10: Reglas técnicas externas (`rules.toml`)

**Files:** Modify `coach/rules.toml`; Create `coach/src/coach/rules.py`, `coach/tests/test_rules.py`.

**Interfaces — Produces:**
- `RuleSet = NamedTuple(version: int, hash: str, rules: tuple[Rule, ...])`.
- `load_rules(path: Path) -> RuleSet`: valida con `tomllib`. Lanza `ValueError` con el id y el campo si a una regla le falta `id`, `metric`, `status`, `observation`, `suggestion`, `joint`, `evidence_summary` o al menos una fuente con `type`, `title` y `url`, o si `metric` no es una de las 6 de la spec §8.
- `evaluate_rules(metrics: dict[str, float], rules: RuleSet, noise_floor: dict[str, float], multiplier: float) -> tuple[RuleResult, ...]`: una entrada por regla, en el orden del archivo. `threshold = multiplier × noise_floor[metric]`. Si no hay piso o vale 0 → `evaluated=False, fired=False`. `disputed` se evalúa y registra pero nunca `fired=True`. Dirección: se activa si `value > threshold`.

Contenido de `rules.toml`, copiado de la spec §9.1 y `research.md` §12.1: R1 (`elbow_drop`, `active`, joint `elbow`), R2 (`trunk_drift`, `active`, joint `shoulder`), R3 (`follow_through_angle_deg`, `disputed`). Textos literales de la spec §10.2. Fuentes:
- `sources` lista **solo las que respaldan la regla**, con sus URLs de `research.md` §12.5 y `type="coach"`:
  - R1: [B] DPC, [D] Bolo, [A] Smith;
  - R2: [C] Speedyhire, [D] Bolo;
  - R3: [C] Speedyhire, más [A] Smith como postura contraria (por eso es `disputed`).
- La **contraevidencia científica** va solo como texto dentro de `evidence_summary`, con su DOI:
  - R1: Tran et al. 2019, https://doi.org/10.1371/journal.pone.0223837 (`research.md` §11);
  - R2: Lohse et al. 2010, https://doi.org/10.1016/j.humov.2010.05.001 (§12.5).

  Nunca va en `sources`, para que no parezca respaldo.

- [ ] **Step 1:** Tests:
  - `test_repo_rules_file_loads` (R1–R3, `version == 1`).
  - `test_rule_without_source_rejected`.
  - `test_unknown_metric_rejected`.
  - `test_rule_not_evaluated_without_noise_floor`.
  - `test_rule_fires_only_above_noise_threshold` (piso 0,01, multiplier 2 → 0,019 no, 0,021 sí).
  - `test_disputed_rule_never_fires`.
  - `test_rules_text_has_no_error_word`.
- [ ] **Step 2:** FAIL → implementar → PASS → commit (usuario) `coach: reglas técnicas externas con fuentes`.

### Task 11: Referencia personal y motor híbrido

**Files:** Create `coach/src/coach/reference.py`, `coach/src/coach/feedback.py`, `coach/tests/test_reference.py`, `coach/tests/test_feedback.py`.

**Interfaces — Produces:**
- `select_reference(history: list[ThrowRecord], target: str, noise_floor: dict[str, float], cfg) -> Reference`, siguiendo el orden exacto de la spec §9.2 (impactos ≥ 5 → 30 % más cercano, mínimo 5; solo cuentan impactos con `usable_for_reference` o `position_source="none"`, que cuenta como el más lejano (spec §14); marcas ≥ 3; típico; < 3 válidos → `kind="none"`). `label` exactos: `"tus mejores tiros"`, `"tus tiros marcados como buenos"`, `"tu tiro típico"`. `scale[m] = max(1.4826*MAD, noise_floor.get(m, 0.0))`. `pose_key` = mediana por coordenada.
- `make_feedback(metrics: dict | None, gate: tuple[bool, str|None], ref: Reference, ref_metrics: list[dict[str, float]], rule_results: tuple[RuleResult, ...], rules: RuleSet, noise_floor: dict, cfg) -> Feedback`, con el orden de decisión **exacto** de la spec §10.2 (modo general / modo híbrido, tabla E × P, `corrective` coincidente o no) y la tabla `MESSAGES[(metric, "mayor"|"menor")] = (observación, sugerencia)` copiada **literalmente** de la spec §10.3. Conflicto: para la regla activada, re-evaluar con `evaluate_rules` cada dict de `ref_metrics`; conflicto si se activa en más de la mitad. Etiquetas literales de la spec §10.2. En `experiment`, sustituir el prefijo `"Prueba:"` por `"Experimento opcional:"`. `target_pose="own_aim"` para `rule` y `experiment`; `"reference"` para `deviation`, `consistent` híbrido y `corrective`; `None` sin figura. `joint="shoulder"` para `trunk_drift`, `"elbow"` para el resto.
  - `elbow_drop` **no participa** en la evaluación personal P (solo en R1): no tiene frases en `MESSAGES`.
  - **`corrective` coincidente** = `Rule.joint == joint(métrica personal)`, la desviación personal es en dirección `"mayor"` y la regla no está en conflicto.
  - Los textos de estado (`no_eval`, `collecting`, `insufficient` y los de la spec §11 como "Grabando base 7/20" o "La cámara se movió: graba la base otra vez") viven en `STATE_TEXTS` en `feedback.py`, copiados literalmente de la spec.
  - `z[m] = None` si `scale[m] == 0`. Una métrica solo cuenta como desviación si `|z| > z_threshold` **y** `|valor − mediana| > noise_floor_multiplier × piso` (C3 de `coach/AGENTS.md`).

- [ ] **Step 1:** Tests:
  - `test_reference_prefers_impacts` (10 tiros con impacto → `kind="impacts"`, 5 ids, los más cercanos).
  - `test_reference_falls_back_to_marked_then_typical_then_none`.
  - `test_impacts_without_xy_not_used_for_selection`.
  - `test_zero_mad_and_zero_floor_is_insufficient_not_consistent` (3 tiros idénticos, piso vacío → `kind="insufficient"`).
  - `test_zero_mad_uses_noise_floor` (MAD 0, piso 0.01 → z finito).
  - `test_largest_abs_z_wins_and_text_exact` (`elbow_drift` z=3.1 → observación `"Tu codo se movió más que en tus mejores tiros"`, sugerencia `"Prueba: deja el codo quieto hasta soltar"`).
  - `test_gate_fail_is_no_eval_with_reason`.
  - `test_no_visible_text_contains_error` (recorre `MESSAGES` y las plantillas).
  - Motor híbrido, uno por celda:
    - `test_general_mode_rule_fires` (ref `typical`, R1 activada → `kind="rule"`, `label="Recomendación de entrenadores"`, `target_pose="own_aim"`).
    - `test_general_mode_no_rule_typical_deviation`.
    - `test_hybrid_both_ok_is_consistent`.
    - `test_hybrid_rule_fails_personal_ok_is_experiment` (sugerencia empieza por `"Experimento opcional:"`).
    - `test_hybrid_conflict_logged_and_labeled` (R2 activada en 4 de 5 tiros de referencia → `conflict=True`, `conflict_rules=("R2",)`, etiqueta `"Tus mejores tiros no siguen esta regla: es opcional"`).
    - `test_hybrid_personal_fails_rule_ok_is_deviation`.
    - `test_hybrid_both_fail_agree_is_corrective_with_rule` (R1 + `elbow_drift` mayor → observación de R1 + sugerencia personal, `label="Entrenadores y tus mejores tiros coinciden"`).
    - `test_hybrid_both_fail_disagree_personal_wins` (R2 + `elbow_min_angle_deg` → texto personal, `rule_id` registrado como secundario).
    - `test_hybrid_conflict_never_corrective_with_rule`.
    - `test_feedback_carries_full_reason` (`mode`, `case`, `rules_evaluated` siempre presentes).
- [ ] **Step 2:** FAIL → implementar → PASS → commit (usuario) `coach: referencia personal y motor híbrido`.

### Task 12: Pipeline puro y panel interactivo

**Files:** Create `coach/src/coach/evaluate.py`, `coach/tests/test_evaluate.py`; Modify `coach/src/coach/display.py`, `coach/src/coach/app.py` (teclas `1/2/3 T B G C P Q`).

**Interfaces — Produces:**
- `evaluate(window: ThrowWindow, history: list[ThrowRecord], target: str, noise_floor: dict, rules: RuleSet, cfg: dict) -> ThrowResult`, con `ThrowResult` un `NamedTuple(phases, gate, metrics, pose_key, reference, feedback)`; función pura, sin I/O. `app.py` emite el `throw` con todos los campos de decisión de la spec §12.
- `Display.show_feedback` dibuja: brazo actual (blanco) y movimiento recomendado (verde, grueso) según `feedback.target_pose` (`"reference"` → `reference.pose_key` en el instante de la spec §11; `"own_aim"` → `current.aim`), flecha amarilla en `feedback.joint` (sin flecha si `consistent`), mini-diana con puntos de `reference.impacts` y espacio para la cruz del impacto, etiqueta de origen (`feedback.label`), observación y sugerencia, cabecera `JUGADOR n · objetivo · tiro k`. Estados de la spec §11. Calibración con `C` en `calibration.local.toml`.
- Bases: `B` graba 15–20 tiros a `coach/baselines/<player_id>.jsonl`. Cada tiro es un `ThrowRecord`, y el archivo lleva una primera línea `setup` con `width`, `height`, `upper_arm_px` y `trunk_px` (medianas). Al cambiar de jugador se comparan esas longitudes con ±15 % → `setup_mismatch`.
- El piso de ruido se mide con `scripts/noise_floor.py` (Tarea 8), no con una tecla. La app lo lee de `coach/baselines/noise_floor.json` al arrancar. Si no existe, emite `noise_floor_missing` y las reglas no se evalúan. Es por montaje: se vuelve a medir en el salón.
- `G` marca como bueno el último tiro evaluado **del jugador actual**. Si ese jugador todavía no tiene tiros, no hace nada.

- [ ] **Step 1:** Tests: `test_evaluate_is_pure` (misma entrada dos veces → resultados iguales), `test_rule_feedback_draws_own_aim_pose` (display dummy registra la pose verde = `current.aim`), `test_panel_static_between_throws` (con display dummy, tras `show_feedback` sin nuevo lanzamiento no se vuelve a dibujar salvo `add_impact` una vez), `test_setup_mismatch_detected`, `test_marked_good_updates_history`.
- [ ] **Step 2:** FAIL → implementar → PASS.
- [ ] **Step 3 (usuario):** Probar con proyector: `display_probe.py` y una sesión real con `fake_darts.py` en otra terminal.
- [ ] **Step 4 (usuario):** commit `coach: panel interactivo con comparación visual`.

### Task 13: Replay determinista de lanzamientos

**Files:** Modify `coach/src/coach/replay.py` (subcomando `throws`), `coach/src/coach/app.py` (el registro `throw` guarda todo lo que `evaluate` necesita); Create `coach/tests/test_replay.py`.

**Interfaces — Produces:** `python -m coach.replay throws <session_dir>` usa `config.snapshot.toml` y `rules.snapshot.toml` de la sesión y la referencia guardada en cada registro (`reference` completo, incluidas las métricas de los tiros de referencia para el conflicto, + `noise_floor`) para recalcular con `evaluate`; imprime `idénticos N/N`. Tolerancia 1e-9 en métricas; `kind`, `case`, `rule_id`, `conflict` y texto idénticos.

- [ ] **Step 1:** Tests: `test_replay_matches_live_session` (sesión sintética escrita por `app` con fakes → `N/N`; esa sesión se guarda como fixture en `coach/tests/fixtures/session_synthetic/` y es la que usa C5), `test_replay_uses_snapshot_not_current_config` (cambiar `config.toml` **y** `rules.toml` tras la sesión → sigue `N/N`).
- [ ] **Step 2:** FAIL → implementar → PASS → commit (usuario) `coach: replay determinista`.

### Task 14: Integración con `scoring/` y benchmark de dos cámaras (día 3, mañana)

**Files:** Create `coach/scripts/acceptance.py`, `coach/tests/test_acceptance.py`; Modify `docs/2026-12-03-decisiones-coach.md`.

**Interfaces — Produces:** `summarize(session_dir: Path) -> dict` con estas claves:
- `fps_p10` (criterio 2, de `perf_summary`);
- `latency_p95_ms` (criterio 5);
- `replay_identical` (criterio 7, llama a `replay throws`);
- `match_rate` (criterio 8);
- `unexplained_feedback` (criterio 10: retros sin `mode`/`case` o `rule`/`experiment` sin fuentes; debe ser 0).

`python scripts/acceptance.py <session_dir>` imprime cada criterio con PASA o NO PASA. Test: `test_summarize_synthetic_session` sobre `tests/fixtures/session_synthetic/`.

- [ ] **Step 1 (usuario + compañero):** En la laptop del proyector, los dos procesos desde el mismo clon del repo (`coach/` apunta a `scoring/logs/current_session.json`), con `scoring/` en detección automática. Lanzar 15 dardos.
- [ ] **Step 2:** `python coach/scripts/acceptance.py coach/logs/<sesión>` → ≥ 90 % emparejados; contar a mano 0 emparejamientos equivocados.
- [ ] **Step 3:** Benchmark de dos cámaras (criterio 11): fps y `release_to_display_ms` de `coach/` con `scoring/` corriendo. Si < 25 fps: bajar resolución de `coach/`, luego `lite`. Si sigue sin alcanzar: demo sin impactos en vivo (marcas `G`) y decidir con el compañero. Documentar.
- [ ] **Step 4 (usuario):** commit `coach: integración con scoring` (+ ajustes de ventana si hicieron falta).

### Task 15: Aceptación en el salón (día 3, tarde)

- [ ] **Step 1 (usuario):** Montaje: marcas en el piso, calibración `C`, `noise_floor.py` con 10 s quieto, bases `B` de cada jugador.
- [ ] **Step 2:** Criterios 1–11 de la spec §13; anotar resultados en `docs/2026-12-03-decisiones-coach.md`.
  - Criterio 1: repetir `lsof` con la app completa.
  - Criterio 6: 5 lanzamientos con el codo tapado, contando a mano que todos digan "No pude evaluar".
  - Criterios 2, 5, 7, 8 y 10: con `acceptance.py`.
- [ ] **Step 3:** Ensayo: partida de 501 de `scoring/` con 2–3 jugadores, coach con objetivo `T20`.
- [ ] **Step 4 (usuario):** commit final; animaciones solo si todo pasa.

---

## Calendario

| Día | Tareas |
|---|---|
| 1 mañana | 0, 1, 2, 3, 4 (esqueleto jugable con Espacio) |
| 1 tarde | 3 (verificación sin red), 5 (grabaciones de ajuste y reserva) |
| 2 | 6, 7, 8, 9, 10, 11, 12 |
| 3 mañana | 13, 14 (integración + benchmark de dos cámaras) |
| 3 tarde | 15 (salón) |

Si el día 2 se atrasa, el orden de recorte es: mini-diana → referencia por impactos (queda marcas `G` + típico) → detector automático (queda Espacio). Las reglas R1/R2 y el modo general se mantienen porque dan retro desde el primer tiro. El esqueleto con logs nunca se recorta.
