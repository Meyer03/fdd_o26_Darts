# App de entrenamiento para iPhone (`app/`) — plan de implementación

> **Para agentes:** SUB-SKILL REQUERIDO: superpowers:subagent-driven-development o superpowers:executing-plans para implementar este plan tarea por tarea. Los pasos usan casillas (`- [ ]`).
> **Reglas que mandan sobre este plan:** `AGENTS.md`, `docs/2026-12-03-ritual-git.md` y `docs/2026-12-03-principios-arquitectura.md`. El agente **nunca** ejecuta `git add/commit/push/merge/switch` ni instala dependencias: deja los comandos listos y Meyer los corre.

**Objetivo:** que Meyer grabe con el iPhone una ronda de 3 dardos, vea el análisis de su brazo en el teléfono y en el proyector, y complete una rutina de 27 tiros.

**Arquitectura:** un proceso Python en la Mac. Un hilo atiende el servidor web; el hilo principal analiza los clips de uno en uno. El análisis son funciones puras (frames → tiros → medidas → consejo), separadas del video y de la red. Dos páginas HTML leen el mismo estado en JSON.

**Tecnología:** Python 3.12, `mediapipe==1.2.3`, `numpy==2.5.4`, `opencv-contrib-python==5.0.0.93`, `pytest==9.2.0`, `http.server` y HTML/JS sin librerías.

**Diseño:** `docs/superpowers/specs/2026-12-15-app-entrenador-iphone-design.md` (aprobado el 2026-12-15)

## Restricciones globales

- Solo se escribe dentro de `app/` y `docs/`. `app/` no importa código de `coach/`; sí lee `coach/models/pose_landmarker_full.task` y `coach/rules.toml`.
- Python 3.12 en `app/.venv`. Ninguna dependencia fuera de las cuatro de arriba.
- El video no se guarda: copia temporal que se borra al terminar el análisis, también si falla.
- Umbrales en `app/config.toml`, de solo lectura. Clave y datos locales en archivos ignorados por Git (`settings.local.toml`, `baselines/`, `logs/`).
- Logs con `flush()` por línea, jugador `jugador_1`; nunca una escritura por frame.
- El texto que ve el jugador está en español, no usa la palabra "error" y no presenta las medidas como validadas.
- Los tiempos de un clip salen del video; las latencias, de `time.monotonic_ns()`.
- Commits `app: <qué cambió>`, `git add` por ruta. Segundo `-m` de cada commit: `Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>`.
- Todos los comandos de prueba se corren desde `app/`: `.venv/bin/python -m pytest`.

## Foco de revisión

1. **Se corta el envío y se reintenta con el mismo clip:** la ronda cuenta una sola vez (Tarea 5).
2. **Llega un archivo que no es video, o un video sin persona o sin tiros:** mensaje claro y la app sigue (Tareas 2 y 5).
3. **Clip grabado en vertical:** el brazo se mide y se dibuja en la orientación en que se ve (Tarea 2).
4. **Se graba otro clip antes de marcar los aciertos:** reemplaza la ronda pendiente, no salta un objetivo (Tarea 4).
5. **Clip de más de 60 s:** se rechaza antes de analizarlo (Tarea 2).

## Archivos

| Archivo en `app/` | Responsabilidad |
|---|---|
| `src/dartapp/{types,kinematics,phases,metrics,rules,pose,config,logs}.py` | Copias de `coach/`, con nota de origen |
| `src/dartapp/video.py` | Archivo de video → frames con pose |
| `src/dartapp/throws.py` | Encontrar los tiros de un clip |
| `src/dartapp/analyze.py` | Medidas, consejo, piso de ruido y comando de terminal |
| `src/dartapp/training.py` | Rutina, rondas, aciertos y resumen |
| `src/dartapp/service.py` | Un trabajo a la vez, estado y logs |
| `src/dartapp/server.py`, `__main__.py` | Rutas HTTP, clave y arranque |
| `src/dartapp/web/phone.html`, `web/projector.html` | Las dos páginas, cada una con su CSS y JS |
| `config.toml`, `requirements.txt`, `pyproject.toml`, `README.md` | Configuración y cómo se usa |

## Antes de empezar (Meyer)

- [ ] **Rama nueva y documentos** (los dos archivos sin commit pasan contigo a la rama):

```bash
git switch main
```
```bash
git fetch origin && git merge origin/main
```
```bash
git switch -c app-entrenador-iphone
```
```bash
git add docs/superpowers/specs/2026-12-15-app-entrenador-iphone-design.md docs/superpowers/plans/2026-12-15-app-entrenador-iphone.md
```
```bash
git commit -m "docs: diseño y plan de la app para iPhone" -m "Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>"
```

- [ ] **Dos clips de prueba** con la app Cámara, iPhone de lado y en horizontal, de la cabeza a la cadera: una ronda de 3 dardos y 30 s con el brazo quieto en posición de apuntar. Se pasan por AirDrop a `app/clips/` como `ronda.mov` y `quieto.mov` (`*.mov` ya está en `.gitignore`). Se necesitan al final de la Tarea 3; no bloquean las anteriores.

---

### Task 1: Base del proyecto y código copiado

**Archivos:** crear `requirements.txt`, `pyproject.toml`, `config.toml`, `src/dartapp/__init__.py`, los ocho módulos copiados, `tests/synthetic.py`, `tests/test_{kinematics,phases,metrics,rules}.py` y `tests/test_setup.py`.

**Produce:** los mismos nombres y firmas que en `coach`, bajo `dartapp`: `FrameSample`, `ThrowWindow`, `Phases`, `smooth_window`, `find_phases`, `quality_gate`, `compute_metrics`, `noise_floor_from_frames`, `load_rules`, `evaluate_rules`, `PoseEstimator`, `load_config`, `resolve_path`, `Session`.

- [ ] **Paso 1:** crear `requirements.txt` con las cuatro versiones y `pyproject.toml` igual al de `coach/`. Meyer instala:

```bash
python3.12 -m venv app/.venv
```
```bash
app/.venv/bin/pip install -r app/requirements.txt
```

- [ ] **Paso 2:** copiar los ocho módulos, `synthetic.py` y las cuatro pruebas, cambiando solo `coach` por `dartapp` en los imports. Primera línea de cada módulo: `# Copiado de coach/src/coach/<archivo> (2026-12-15). Los cambios de fórmula se hacen primero allá.` En `logs.py`, además, quitar `pygame` de `_versions` y llamar al hilo `app-log-writer`. En las pruebas, la ruta de reglas apunta a `coach/rules.toml`.
- [ ] **Paso 3:** crear `config.toml`. `[smoothing]`, `[quality]` y `[phases]`, con los valores de `coach/config.toml`. De `[detector]`, solo `aim_wrist_speed_max`, `elbow_min_lookback_s`, `elbow_min_rise_deg`, `window_before_s` y `window_after_s`. Más:

```toml
[arm]
side = "right"

[coach]                      # se leen, no se copian; relativas a esta carpeta
model = "../coach/models/pose_landmarker_full.task"
rules = "../coach/rules.toml"

[video]
max_seconds = 60.0
max_side_px = 1280           # misma escala que coach/: el suavizado depende de la resolución
min_frame_interval_ms = 25.0 # deja ~30 fps aunque el iPhone grabe a 60

[search]                     # elegidos con UNA grabación (20261204-104827); revisar con clips del iPhone
min_wrist_speed = 8.0        # antebrazos/s
max_elbow_min_deg = 90.0
max_duration_ms = 500.0
min_separation_s = 1.0
refine_frames = 3
max_throws = 3

[metrics]
noise_floor_multiplier = 2.0
min_noise_windows = 12       # ~18 s utilizables de los 30 s

[advice]
min_throws = 2

[server]
port = 8000
max_upload_mb = 500
```

- [ ] **Paso 4:** `test_setup.py`: `test_coach_files_resolve` (el modelo y las reglas de `[coach]` existen) y `test_no_import_from_coach` (ningún `.py` de `src/` contiene `from coach` ni `import coach`).
- [ ] **Paso 5:** correr `pytest`. Esperado: todo pasa. Una prueba copiada que dependa de una clave que no está en `config.toml` se arregla agregando la clave, no cambiando la prueba.
- [ ] **Paso 6: commit** — rutas: `app/requirements.txt app/pyproject.toml app/config.toml app/src/dartapp app/tests`; mensaje: `app: base del proyecto con las fórmulas de coach`.

---

### Task 2: Leer el video y encontrar los tiros

**Archivos:** crear `src/dartapp/video.py`, `src/dartapp/throws.py`, `tests/test_video.py`, `tests/test_throws.py`.

**Produce:**
```python
class ClipProblem(Exception): ...            # su texto se muestra al jugador
def read_clip(path: Path, pose, cfg: dict, on_progress: Callable[[float], None] = lambda p: None) -> list[FrameSample]

@dataclass(frozen=True)
class FoundThrow:
    window: ThrowWindow
    smoothed: np.ndarray
    phases: Phases
    metrics: dict[str, float]
    gate: tuple[bool, str | None]
def find_throws(frames: Sequence[FrameSample], cfg: dict, max_throws: int | None = None) -> list[FoundThrow]
```

- [ ] **Paso 1: pruebas de `throws`** (fallan):

```python
def test_finds_three_throws_and_ignores_lowering():
    frames, truth, t0 = [], [], 0
    for seed in range(3):
        s = synthetic_throw(t0_ms=t0, jitter_px=1.0, seed=seed)
        frames += s.frames; truth.append(s.peak_t_ms); t0 = s.frames[-1].t_capture_ms + 33
    frames += aim_then_lower(0.3, t0_ms=t0)
    found = find_throws(frames, CFG)
    peaks = [f.window.frames[f.window.peak_index].t_capture_ms for f in found]
    assert len(found) == 3 and all(abs(p - t) <= 70 for p, t in zip(peaks, truth))

@pytest.mark.parametrize("frames", [aim_then_lower(0.2), aim_then_lower(0.5), walking_sequence(6), idle_sequence(6), []])
def test_no_throw(frames):
    assert find_throws(frames, CFG) == []
```

  Además: `test_max_throws_keeps_fastest_in_time_order`; `test_frames_without_pose` (tres tiros con 5 frames de landmarks NaN entre tiros: siguen siendo 3); `test_hidden_hip_fails_gate` (visibilidad de la cadera 0,1 → el tiro aparece con `gate == (False, "no veo tu cadera")`); y `test_real_recording`, que se omite si no existe `coach/logs/20261204-104827/recording.jsonl` y espera 12 tiros en los segundos 3.35, 17.82, 22.98, 28.55, 33.48, 38.55, 42.92, 46.95, 51.45, 56.12, 60.52 y 64.22 (±0.15).

- [ ] **Paso 2: implementar `find_throws`.** Es el algoritmo ya probado sobre esa grabación:
  1. Suavizar todo el clip y calcular la rapidez de la muñeca en antebrazos/s; lo no finito vale 0.
  2. Candidatos: máximos locales ≥ `min_wrist_speed`, del más rápido al más lento. Saltar los que estén a menos de `min_separation_s` de uno ya aceptado.
  3. Por candidato: ventana `[-window_before_s, +window_after_s]`, suavizado **nuevo** de esa ventana y pico refinado a ±`refine_frames`.
  4. Descartar si `find_phases` da `None`, si el codo mínimo supera `max_elbow_min_deg`, si la duración supera `max_duration_ms` o si en `release` la muñeca no está por encima del codo. Este último filtro es el que separa bajar el brazo: los tiros reales dieron de 0,79 a 0,97 antebrazos por encima y bajar el brazo, −0,5 o menos.
  5. Quedarse con los `max_throws` más rápidos y devolverlos en orden de tiempo.

- [ ] **Paso 3: pruebas de `video`** (fallan), con videos cortos hechos en `tmp_path` con `cv2.VideoWriter` y una pose falsa que anota la forma y el tiempo de cada frame:
  - `test_resizes_and_keeps_video_time`: 1920×1080 a 30 fps → frames de 1280×720 con tiempos estrictamente crecientes y separados ~33 ms.
  - `test_drops_to_30fps`: 60 fps, 1 s → entre 29 y 31 frames.
  - `test_vertical_clip`: un video de 1080×1920 → `width=720`, `height=1280`.
  - `test_missing_pose_becomes_nan`: pose `None` → landmarks (33, 5) de NaN.
  - `test_rejects_not_a_video`: bytes cualquiera → `ClipProblem("No pude leer ese archivo. Elige un video.")`.
  - `test_rejects_long_clip`: con `max_seconds=1.0` y un video de 2 s → `ClipProblem("El clip dura más de 1 s. Graba una ronda a la vez.")`, sin llamar a la pose. El número sale de la configuración: con la real dice 60 s.
  - `test_rejects_no_person`: ningún frame con pose → `ClipProblem("No te veo en el video. Pon el iPhone de lado, de la cabeza a la cadera.")`.

- [ ] **Paso 4: implementar `read_clip`** con `cv2.VideoCapture` y `CAP_PROP_POS_MSEC`. OpenCV ya aplica la rotación del iPhone (comprobado con HEVC). `on_progress` recibe de 0 a 1, como mucho una vez por cada 1 %.
- [ ] **Paso 5:** `pytest`. Esperado: todo pasa.
- [ ] **Paso 6: commit** — rutas: los cuatro archivos; mensaje: `app: lee un clip y encuentra los tiros de la ronda`.

---

### Task 3: Análisis, consejo y piso de ruido

**Archivos:** crear `src/dartapp/analyze.py`, `tests/test_analyze.py`.

**Consume:** `read_clip`, `find_throws`, `evaluate_rules`, `noise_floor_from_frames`.

**Produce:**
```python
@dataclass(frozen=True)
class ThrowView:
    ok: bool; reason: str | None                 # "no veo tu codo", …
    metrics: dict[str, float] | None             # None si ok es False
    rules: tuple[RuleResult, ...]
    start_ms: int; end_ms: int                   # aim_end y follow_end, en tiempo del video
    figure: dict | None                          # {"arm": 3×[x,y], "wrist_path": n×[x,y]}
    found: FoundThrow
@dataclass(frozen=True)
class Advice:
    kind: Literal["rule", "none", "no_floor", "insufficient"]
    observation: str; suggestion: str; rule_id: str | None
@dataclass(frozen=True)
class RoundAnalysis:
    throws: tuple[ThrowView, ...]; advice: Advice
    trace: list[list]                            # por frame: [t_ms, hx, hy, cx, cy, mx, my] normalizado, o [t_ms] sin pose
def analyze_frames(frames, cfg: dict, rules: RuleSet, floor: dict | None) -> RoundAnalysis
def round_advice(throws: Sequence[ThrowView], rules: RuleSet, floor: dict | None, min_throws: int) -> Advice
def measure_floor(frames, cfg: dict) -> dict[str, float]   # ClipProblem si no sirve
def load_floor(path: Path) -> dict | None
def save_floor(path: Path, floor: dict) -> None
```

- [ ] **Paso 1: pruebas** (fallan). Textos exactos del consejo:

| Caso | `kind` | Texto |
|---|---|---|
| Sin piso medido | `no_floor` | "Para darte consejos, primero mide tu brazo quieto en Ajustes." |
| Menos de 2 tiros evaluados | `insufficient` | "Necesito al menos 2 tiros bien grabados para darte un consejo." |
| Ninguna regla en ≥ 2 tiros | `none` | "Nada que destacar en esta ronda." |
| Regla en ≥ 2 tiros | `rule` | `observation` y `suggestion` de `rules.toml` |

  - Una prueba por fila, más `test_two_rules_pick_largest_excess`: si R1 y R2 se repiten, gana la de mayor mediana de valor ÷ umbral. Una regla activada en 1 de 3 tiros da `none`.
  - `test_elbow_drop_gives_r1`: tres `synthetic_throw(upper_arm_drop_deg=10.0)` y piso 0,01 en las seis medidas → `rule_id == "R1"`.
  - `test_gate_failure_has_no_metrics`: `ok is False`, `metrics is None`, `reason` con texto.
  - `test_figure_scale`: el hombro de `arm` está en (0, 0) y la distancia hombro–codo es 1 ± 0,1.
  - `test_no_throws`: `throws == ()` y consejo `insufficient` si hay piso.
  - `test_floor_roundtrip`: 30 s de `idle_sequence(sway_deg=0, jitter_px=1.0)` → seis valores > 0 que se guardan y se leen iguales.
  - `test_floor_rejects_throw_or_short`: un clip con un tiro, o de 10 s → `ClipProblem("Necesito 30 s con el brazo quieto. Intenta de nuevo.")`.

- [ ] **Paso 2: implementar.** `arm` es hombro, codo y muñeca en `release`; `wrist_path`, la muñeca de `backswing_end` a `follow_end`; ambos restan el hombro de `release` y se dividen entre el largo del brazo superior. El piso se guarda en `app/baselines/noise_floor.json` con temporal y renombrado.
- [ ] **Paso 3: comando** `python -m dartapp.analyze <video> [--floor]`: imprime los tiros con su segundo, medidas y motivo, el consejo y cuánto tardó. Con `--floor` mide y muestra el piso, sin guardarlo.
- [ ] **Paso 4:** `pytest`. Esperado: todo pasa.
- [ ] **Paso 5: clips reales.** `PYTHONPATH=src .venv/bin/python -m dartapp.analyze clips/ronda.mov` debe encontrar 3 tiros, y `clips/quieto.mov --floor` debe dar seis valores. Anotar resolución, fps y tiempo de análisis en el README. **Si no salen 3, parar aquí:** revisar los filtros de `[search]` con las medidas del clip antes de construir las páginas.
- [ ] **Paso 6: commit** — rutas: `analyze.py`, `test_analyze.py`, `README.md` y `config.toml` si cambió; mensaje: `app: analiza la ronda y da un consejo`.

---

### Task 4: Rutina

**Archivos:** crear `src/dartapp/training.py`, `tests/test_training.py`.

**Produce:**
```python
TARGETS = ("T20", "T20", "T20", "BULL", "BULL", "BULL", "D20", "D16", "D8")
class Training:
    def start(self, mode: Literal["routine", "free"]) -> None
    def add_round(self, round_id: str, throws: Sequence[dict[str, float] | None]) -> None  # medidas; None = no evaluado
    def set_hits(self, round_id: str, hits: int) -> None      # ValueError si no es la ronda pendiente o no es 0..3
    def snapshot(self) -> dict
```
`snapshot()` → `{"mode": "routine"|"free"|None, "round_number", "rounds_total", "target", "pending_round_id", "finished", "summary"}`. `summary` es `None` hasta terminar; después, `{"hits": [{"label": "T20"|"Bull"|"Dobles", "hits", "darts": 9}], "metrics": {nombre: {"median", "spread", "n"}}}`, con `spread` = 1,4826 × MAD.

- [ ] **Paso 1: pruebas** (fallan):
  - `test_full_routine`: 9 rondas con aciertos 1,0,2,0,1,0,3,0,1 → `finished`, T20 3/9, Bull 1/9, Dobles 4/9.
  - `test_target_advances_only_after_hits`.
  - `test_new_clip_replaces_pending_round`: dos `add_round` seguidos → sigue en la ronda 1, vale el segundo `round_id` y el resumen no cuenta las medidas del primero.
  - `test_round_without_throws_counts`.
  - `test_hits_rejects_bad_values`: -1, 4 y un `round_id` viejo → `ValueError`.
  - `test_free_mode`: sin objetivo, no pide aciertos y cada clip es otra ronda.
  - `test_start_resets`.
- [ ] **Paso 2: implementar** y correr `pytest`. Esperado: todo pasa.
- [ ] **Paso 3: commit** — rutas: los dos archivos; mensaje: `app: rutina de 27 tiros con resumen`.

---

### Task 5: Servicio y servidor

**Archivos:** crear `src/dartapp/service.py`, `src/dartapp/server.py`, `src/dartapp/__main__.py`, `tests/test_service.py`, `tests/test_server.py`.

**Produce:**
```python
class Busy(Exception): ...
class Service:
    def __init__(self, cfg: dict, rules: RuleSet, session: Session, floor_path: Path, read: Callable)  # read(path, on_progress) -> frames
    def submit(self, clip_id: str, kind: Literal["round", "floor"], path: Path) -> None
        # Busy si hay otro en curso; ValueError si es "round" y no se eligió rutina o tiro libre
    def run_once(self, timeout_s: float) -> bool      # lo llama el hilo principal
    def start(self, mode: str) -> None                # Busy si hay un análisis en curso
    def set_hits(self, round_id: str, hits: int) -> None
    def state(self) -> dict
def make_server(service: Service, key: str, cfg: dict, upload_dir: Path) -> ThreadingHTTPServer
```
`state()` → `{"revision", "job": {"clip_id", "kind", "status": "queued"|"analyzing"|"done"|"failed", "progress", "message"} | None, "training": snapshot(), "round": {"round_id", "target", "throws": [{"ok", "reason", "metrics", "start_ms", "end_ms", "figure"}], "advice", "trace"} | None, "floor_ready"}`. `revision` sube con cada cambio. `round_id` es el `clip_id`.

| Ruta, siempre bajo `/<clave>` | Respuesta |
|---|---|
| `GET /` y `GET /proyector` | Las páginas |
| `GET /api/state` | 200 con el estado |
| `POST /api/clip?id=<clip_id>&kind=round\|floor` (cuerpo: el archivo) | 202; 400 sin modo elegido; 409 ocupado; 411 sin tamaño; 413 si pasa de `max_upload_mb` |
| `POST /api/start` `{"mode"}` · `POST /api/hits` `{"round_id","hits"}` | 200; 400 si no es válido; 409 si `start` llega durante un análisis |
| Cualquier otra, o clave incorrecta | 404 |

- [ ] **Paso 1: pruebas del servicio** (fallan), con `read` falso que devuelve frames sintéticos:
  - `test_round_flow`: `submit` + `run_once` → `job.status == "done"`, 3 tiros, `training.pending_round_id == clip_id`.
  - `test_same_clip_twice_counts_once`: repetir `submit` con el mismo `clip_id` ya recibido no encola nada ni cambia la rutina; si el anterior quedó en `failed`, sí se vuelve a analizar.
  - `test_busy`: otro `clip_id`, o `start`, con un análisis en curso → `Busy`.
  - `test_clip_problem_is_message` y `test_unexpected_exception`: el primero muestra su texto; el segundo, "No pude analizar el clip. Intenta de nuevo.", con la traza en `diagnostics.jsonl`. En los dos, el siguiente clip funciona.
  - `test_temp_file_removed`: el archivo no existe tras terminar bien ni tras fallar.
  - `test_floor_job`: `floor_ready` pasa a `True` y la rutina no cambia.
  - `test_logs`: `throws.jsonl` tiene una línea `throw` por tiro con `throw_id`, `round_id`, `player_id`, `target`, `config_hash`, `rules_hash`, frames crudos, `width`, `height`, `phases`, `gate`, `metrics`, `noise_floor`, `rules` y `advice`; y una línea `round_hits` al marcar aciertos. `diagnostics.jsonl` tiene `clip_received` (bytes), `clip_analyzed` (`frames`, `throws_found`, `analysis_ms`) y `clip_failed`.
- [ ] **Paso 2: pruebas del servidor** (fallan), en `127.0.0.1` con puerto 0: cada fila de la tabla; `test_wrong_key_is_404`; `test_truncated_upload` (se cierra la conexión a medias: no se encola nada, no queda archivo y el reintento con el mismo id da 202).
- [ ] **Paso 3: implementar.** El cuerpo se escribe por bloques de 1 MB. Estado con un solo `Lock`. El estado se publica antes de escribir los logs.
- [ ] **Paso 4: `__main__`.** Carga la configuración, crea la clave con `secrets.token_urlsafe(6)` en `settings.local.toml` la primera vez, abre la sesión de logs y una carpeta temporal, arranca el servidor en un hilo y llama a `run_once` en el principal. Crea un `PoseEstimator` nuevo por clip y lo cierra siempre. Imprime la dirección del iPhone con `<LocalHostName>.local` (`scutil --get LocalHostName`), la misma con la IP de `en0` como respaldo, y la del proyector con `localhost`. `Ctrl+C` cierra todo. Si el puerto está ocupado o falta el modelo, un mensaje de una línea y salida con código 2.
- [ ] **Paso 5:** `pytest`. Esperado: todo pasa.
- [ ] **Paso 6: commit** — rutas: los cinco archivos; mensaje: `app: servidor local que recibe y analiza clips`.

---

### Task 6: Página del iPhone

**Archivos:** crear `src/dartapp/web/phone.html`; agregar a `tests/test_server.py` la prueba de que la página se sirve como `text/html; charset=utf-8` y no contiene `http://` ni `https://` (sin recursos externos).

**Consume:** las rutas y `state()` de la Tarea 5.

- [ ] **Paso 1: pantallas**, en una sola página que se redibuja según `state()` (consulta cada 1 s):
  - **Inicio:** "Empezar rutina", "Tiro libre" y "Ajustes".
  - **Ronda:** "Ronda 4 de 9 · Bull", botón grande "Grabar" (`accept="video/*" capture="environment"`) y otro menor "Elegir video" (sin `capture`).
  - **Analizando:** barra de envío (`XMLHttpRequest.upload`) y luego de análisis.
  - **Resultado:** video con el brazo encima, selector Tiro 1/2/3, cuatro medidas y el consejo. En la rutina, "¿Cuántos acertaste?" con 0, 1, 2 y 3; en tiro libre, "Siguiente ronda". Con menos de 3 tiros: "Encontré 2 de 3".
  - **Resumen:** aciertos por objetivo, y mediana y variación de cada medida. Botón "Nueva rutina".
  - **Ajustes:** instrucciones y botón para el clip de 30 s con el brazo quieto, y si ya está medido.
- [ ] **Paso 2: medidas en pantalla:** "Codo doblado" (`elbow_min_angle_deg`, "41°"), "Extensión final" (`follow_through_angle_deg`, "157°"), "Movimiento del codo" (`elbow_drift`, "6 % del brazo") y "Duración" (`throw_duration_ms`, "297 ms"). Un tiro no evaluado muestra "No pude evaluar este tiro: no veo tu codo".
- [ ] **Paso 3: video con el brazo.** El video se reproduce desde el propio iPhone (`URL.createObjectURL`, `playsinline muted`), en bucle entre `start_ms − 300` y `end_ms + 300` del tiro elegido. Un `canvas` encima dibuja el punto de `trace` más cercano al tiempo actual. Si la página se recargó y ya no tiene el clip, se muestra la figura sin video.
- [ ] **Paso 4: reintento.** Cada archivo recibe un `clip_id` al elegirse. Si el envío falla, se conserva y aparece "Se cortó el envío. Reintentar", que usa el mismo id. Con 409: "Hay un análisis en curso", con el mismo botón.
- [ ] **Paso 5: uso.** Fondo oscuro, botones de al menos 56 px, sin zoom al tocar, respeta las zonas seguras del iPhone y trae las etiquetas para la pantalla de inicio.
- [ ] **Paso 6: revisar** en el navegador de la Mac a 390×844 y 844×390 con `clips/ronda.mov` y "Elegir video": ronda, resultado, aciertos, recarga a mitad del análisis y resumen. Sin mensajes en la consola.
- [ ] **Paso 7: prueba en el iPhone (Meyer):** abrir la dirección, grabar con "Grabar" y ver el resultado. Anotar en el README la resolución y los fps que llegan por ese botón. Si Safari entrega menos calidad que la app Cámara y por eso se pierden tiros, la vía recomendada pasa a ser "Elegir video".
- [ ] **Paso 8: commit** — rutas: `phone.html`, `test_server.py`, `README.md`; mensaje: `app: página del iPhone`.

---

### Task 7: Página del proyector

**Archivos:** crear `src/dartapp/web/projector.html`; ampliar en `tests/test_server.py` la prueba de la Tarea 6 a esta página.

- [ ] **Paso 1: contenido.** Fondo negro puro. Arriba, en gris tenue, "Ronda 4 · Bull". A la izquierda, la `figure` de cada tiro: el último evaluado en blanco y con trazo grueso, los anteriores en gris. A la derecha, codo doblado y extensión final del último, y debajo el consejo en grande.
- [ ] **Paso 2: comportamiento.** Consulta el estado cada 1 s y redibuja solo si cambia `round.round_id`; nada se anima ni muestra avance. Sin rondas: "Graba tu primera ronda". Si ningún tiro se evaluó: "No pude evaluar esta ronda" y el motivo. Al terminar la rutina, los aciertos por objetivo. Si se pierde la conexión, deja lo último que mostró.
- [ ] **Paso 3: revisar** en la Mac a 1920×1080 y 1280×720: la figura no se corta y el consejo más largo de `rules.toml` cabe. Correr `pytest`. Esperado: todo pasa.
- [ ] **Paso 4: commit** — rutas: `projector.html`, `test_server.py`; mensaje: `app: página del proyector`.

---

### Task 8: README y prueba real

**Archivos:** completar `app/README.md`.

- [ ] **Paso 1: README:** instalar, arrancar (`cd app && PYTHONPATH=src .venv/bin/python -m dartapp`), colocar el iPhone, agregar a la pantalla de inicio, medir el brazo quieto, usar el punto de acceso del iPhone, aceptar el aviso del firewall de macOS, dónde quedan los logs y qué no hace la app. Incluir las dos excepciones a los principios para el PR y el aviso de que los filtros de `[search]` salieron de una sola grabación.
- [ ] **Paso 2: prueba completa (Meyer),** con proyector y diana: medir el brazo quieto y hacer la rutina de 9 rondas hasta el resumen.
- [ ] **Paso 3: comprobar con los logs:** 9 rondas, tiros encontrados de 27, ninguna excepción en `diagnostics.jsonl` y ningún video en `app/logs/` ni en la carpeta temporal. Anotar los números en el README, también los malos.
- [ ] **Paso 4:** `pytest` completo y `git status`. Esperado: todo pasa y solo hay archivos de `app/` y `docs/`.
- [ ] **Paso 5: commit, push y PR (Meyer)** — ruta: `app/README.md`; mensaje: `app: instrucciones y resultados de la prueba real`. Después, `git push -u origin app-entrenador-iphone`. El PR lo revisa el compañero y lleva las dos excepciones y los números del Paso 3.

## Si falta tiempo hoy

El orden ya deja algo usable en cada corte: tras la Tarea 3 se analizan clips desde la terminal, tras la 6 funciona la app en el iPhone y tras la 7, el proyector. Lo primero que se recorta es el video con el brazo encima (Tarea 6, Paso 3): se muestra solo la figura.
