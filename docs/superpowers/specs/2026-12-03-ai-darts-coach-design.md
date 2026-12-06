# AI Darts Coach — Diseño del MVP (parte "coach")

Fecha: 2026-12-03 · Estado: revisión 3 (motor híbrido), **aprobada por Meyer el 2026-12-03** (con los ajustes posteriores: 501/T20 y formato de eventos de `scoring/`) · Autor del proyecto: Meyer · Investigación: `docs/research.md`
Reglas que aplican siempre: `docs/2026-12-03-principios-arquitectura.md`, `coach/AGENTS.md` y `docs/2026-12-03-ritual-git.md`. Contrato con `scoring/`: `docs/2026-12-03-formato-eventos-dardos.md` (escrito por `scoring/`, adoptado por `coach/`).

> **Cambio respecto a la revisión 1:** la versión anterior era un sistema de medición (compara cada lanzamiento con la mediana del jugador). Esta revisión lo convierte en un **entrenador interactivo**: muestra visualmente cómo ajustar el movimiento, sugiere qué probar en el siguiente lanzamiento y relaciona la técnica con dónde cae el dardo.
>
> **Cambio de la revisión 3:** la retro sale de un **motor híbrido** con dos referencias:
> - reglas técnicas externas, tomadas de entrenadores, versionadas y con sus fuentes (§9.1);
> - tus mejores tiros (§9.2).
>
> La viabilidad está en `docs/research.md` §12.

---

## 1. Intención

Un entrenador de dardos interactivo. Una cámara lateral observa al jugador, el sistema detecta cada lanzamiento sin que nadie toque nada y, justo después de soltar el dardo, proyecta en la pared junto a la diana:

1. **Cómo lanzaste:** tu brazo en este lanzamiento.
2. **Cómo ajustarlo:** tu brazo dibujado encima de tus **mejores lanzamientos**, con una flecha hacia donde estaba tu articulación en ellos, y una sugerencia concreta para el siguiente tiro.
3. **Dónde cayó:** el impacto de este dardo comparado con los impactos de tus mejores lanzamientos.

El diferenciador frente a Dart Motion y mydart es doble: la retro aparece **donde el jugador ya está mirando**, y combina dos referencias:
- **recomendaciones de entrenadores** que se pueden medir y que tienen fuentes;
- **tus propios tiros que mejor cayeron**.

Ninguna de las dos se presenta como una técnica "ideal" universal, porque la evidencia no la respalda.

**Dos referencias, un motor.**
- **Antes de tener tus mejores tiros:** el sistema usa las reglas técnicas generales (codo que no baja antes de soltar, cuerpo quieto).
- **Conforme se juntan tiros con impacto:** pesan más las características de tus mejores lanzamientos.
- **Si chocan** (tus mejores tiros rompen una regla de entrenador): no se impone la regla. Se registra el conflicto y se ofrece como experimento opcional.

**Por qué "mejores lanzamientos" y no la mediana.** La mediana de tus lanzamientos es tu tiro típico. Compararte con ella dice si este tiro fue distinto de lo habitual, pero no si fue mejor. Para sugerir cómo mejorar hace falta saber qué tiros salieron bien, y eso lo dice la diana. Por eso la referencia son **tus lanzamientos que cayeron más cerca del objetivo**, y la integración con `scoring/` es parte del núcleo del producto. Si todavía no hay datos de la diana, el sistema compara con tu tiro típico y lo dice abiertamente.

**Para qué y cuándo:** demostración en el salón de clases la próxima semana; hay **3 días de desarrollo**; hay acceso al salón antes de la demo; hay proyector, diana y el compañero para grabar.

**Éxito (palabras del usuario):** poder jugar una partida y que todo funcione bien: lanzar y recibir la retro. Las animaciones van después, solo si sobra tiempo.

**Quién lanza:** Meyer, su compañero y posiblemente el profesor (diestros).

**División del trabajo:** este diseño cubre `coach/`. `scoring/` (impacto y puntaje) lo construye el compañero. Las dos partes son independientes y se comunican solo mediante el contrato de la §14.

## 2. Objetivos, no-objetivos y anti-objetivos

**Objetivos (en orden de prioridad)**
1. Detectar automáticamente cada lanzamiento en vivo, con disparo manual de respaldo.
2. Mostrar tras cada lanzamiento la comparación visual del movimiento realizado contra el recomendado, y una sugerencia para el siguiente tiro.
3. Relacionar cada lanzamiento con su impacto mediante el contrato con `scoring/`, y usar los impactos para elegir la referencia personal.
4. Decidir la retro con un motor híbrido determinista (reglas externas con fuentes + mejores tiros) y registrar qué referencia, regla y evidencia la produjo.
5. Registrar todo en JSONL desde el primer día, con replay determinista.
6. Funcionar 100 % local, sin internet ni telemetría.

**No-objetivos (excluidos del MVP)**
- Detectar el dardo o calcular el puntaje (lo hace `scoring/`), marcador de juego, bot.
- Instante y ángulo exacto de suelta, velocidad de muñeca o del dardo, pronosupinación, agarre y dedos.
- Comparación contra una "técnica correcta" universal, umbrales técnicos inventados o ángulos objetivo.
- Analizar videos de profesionales: no es viable (tomas oblicuas, clips recomprimidos, términos de YouTube y copyright; `research.md` §12.3).
- Modelos adicionales o LLMs en tiempo real.
- Hand Landmarker, DTW, projection mapping automático.
- Esqueleto en vivo durante el gesto **en el panel proyectado**, animaciones (extra si sobra tiempo), cámara lenta, comparación entre sesiones, cuentas, nube, app móvil.
- Comunicación por red entre laptops.

**Extras aprobados (fuera de los objetivos, no bloquean la demo)**
- **Visor en vivo** (aprobado por Meyer el 2026-12-05): una segunda ventana en la pantalla de la laptop, para quien opera, con el frame de la cámara, el brazo dibujado y números en vivo (§11). No se proyecta, así que no rompe la regla de que nada se mueve junto a la diana (`coach/AGENTS.md` C4). Sustituye a la idea de un script `live_view.py` aparte.

**Anti-objetivos (fracaso aunque "funcione")**
- Una retro o sugerencia inventada cuando la pose no es fiable o no hay datos suficientes.
- Algo que se mueva o aparezca junto a la diana mientras el jugador apunta.
- Presentar una sugerencia como una mejora biomecánica comprobada, usar la palabra "error" o prometer resultados.
- Que el sistema se caiga o se congele durante la partida del salón.
- Cualquier conexión saliente o imagen guardada sin que el usuario lo decida.

## 3. Restricciones

- MacBook Apple M1, 8 GB. Python **3.12** (`/opt/homebrew/bin/python3.12`) en `coach/.venv`.
- Versiones verificadas en PyPI el 2026-12-03, todas con wheel para macOS arm64 y Python 3.12: `mediapipe==1.2.3` (2026-11-11), `numpy==2.5.4`, `opencv-contrib-python==5.0.0.93` (la arrastra MediaPipe; no instalar además `opencv-python`), `pygame-ce==2.5.8`, `pytest==9.2.0`. MediaPipe también arrastra `matplotlib`, `sounddevice`, `absl-py` y `flatbuffers`. Se evita `mediapipe==1.3.0` porque salió el mismo día.
- Cámara: **iPhone 15 vía Continuity Camera**, de lado, del lado del brazo de lanzamiento, a la altura del hombro, a 2,5–4 m, fija con marcas en el piso. Fps reales por medir el día 1. Sin control manual de exposición.
- Proyector conectado como **pantalla extendida** a la laptop de Meyer.
- Iluminación: lámpara focalizada y sin parpadeo sobre el jugador; pared en penumbra.
- MediaPipe Pose Landmarker con todo local y verificado con `lsof`. Apple Vision solo si aparece una limitación técnica justificada.
- Sin dependencias nuevas fuera de la lista anterior.
- 3 días.

## 4. Enfoques considerados

| | A. `ai-gym-coach` como base | B. Fusionar piezas de varios repos | **C. Integración mínima con librerías** |
|---|---|---|---|
| Idea | Partir del coach de gimnasio en vivo | Filtro/DTW de uno, métricas de otro, ventana de otro | MediaPipe + OpenCV + NumPy + pygame-ce + JSONL, con código propio |
| Problema | Sin licencia; FSM y filtro de gimnasio (descarta gestos < 0,8 s) | Sin licencia × 3 autores; supuestos incompatibles | La detección de lanzamientos hay que escribirla (igual que en A y B) |
| Tiempo | Medio + esperar permiso | Alto | Bajo-medio |
| Riesgo | Alto | Muy alto | Bajo |

**Elegido: C** (decisión del usuario). De los repos solo se toman ideas, citadas en comentarios: temblor del codo tras quitar tendencia lineal y pico de velocidad de muñeca como suelta aproximada (`darts-throw-analysis`), filtro One Euro (`ai-gym-coach`), esqueleto de referencia superpuesto ("ghost overlay", `sports-video-analysis`).

## 5. Arquitectura

Un solo proceso Python con un hilo de captura, un hilo escritor de logs y el hilo principal (pose, lógica y pygame).

```
 iPhone (Continuity Camera)                       scoring/ (proceso del compañero)
        │ frames                                         │ escribe
        ▼                                                ▼
 [captura] hilo aparte, buzón de 1 frame           scoring/logs/<sesión>/darts.jsonl  (§14)
        │ frame + t_capture_ms (monotónico)              │ lee (sondeo cada 100 ms)
        ▼                                                │
 [pose] MediaPipe PoseLandmarker, CPU, VIDEO             │
        ▼                                                │
 [búfer] anillo de ~3 s (crudos)                         │
        ▼                                                │
 [detector] REPOSO → APUNTANDO → LANZANDO → ENFRIAMIENTO (o Espacio = manual)
        ▼                                                │
 [calidad] ¿articulaciones fiables? ── no ──► "No pude evaluar" + motivo
        ▼ sí                                             │
 [fases + métricas + pose clave normalizada]             │
        ▼                                                ▼
 [reglas externas] rules.toml (versionado, con fuentes)
        │                                                ▼
        │     [referencia personal] mejores tiros ◄── [emparejar impacto] (ventana de tiempo)
        ▼                 ▼
 [motor híbrido] reglas × referencia personal → una retro + motivo (regla, referencia, evidencia)
        ▼
 [proyector] movimiento realizado vs. recomendado + flecha + impacto vs. impactos de referencia
        ▼
 [logs] diagnostics.jsonl · throws.jsonl · recording.jsonl (desarrollo)

 [replay] throws.jsonl + configuración original → mismas métricas, referencia y retro
```

El impacto de un dardo llega después que la retro técnica (vuela ~0,3–0,5 s y `scoring/` tarda en detectarlo). Por eso el panel se dibuja en dos tiempos: primero la técnica (≤ 1 s tras la suelta) y, cuando llega el impacto (hasta 2,5 s), se añade el punto en la mini-diana. Ambos son cambios **después** de soltar; mientras el jugador apunta el panel no cambia.

### Estructura de carpetas (`coach/`)

```
coach/
  AGENTS.md / CLAUDE.md    reglas propias de coach/
  requirements.txt
  config.toml              umbrales (solo lectura)
  rules.toml               reglas técnicas externas, versionadas, con fuentes (solo lectura)
  calibration.local.toml   generado en el salón (ignorado)
  models/pose_landmarker_full.task, pose_landmarker_lite.task
  src/coach/
    types.py config.py logs.py capture.py pose.py kinematics.py buffer.py
    detector.py phases.py metrics.py rules.py reference.py feedback.py
    impacts.py display.py recording.py evaluate.py app.py replay.py __main__.py
  scripts/ camera_probe.py bench_pose.py display_probe.py fake_darts.py acceptance.py
  tests/ (+ fixtures/tuning/, fixtures/holdout/)
scoring/logs/current_session.json + <sesión>/darts.jsonl   los escribe scoring/ (ignorados por Git)
```

## 6. Componentes: reutilizar vs. construir

| Componente | Fuente | Por qué construirlo (si aplica) |
|---|---|---|
| Captura de cámara | OpenCV `VideoCapture` | — |
| Pose | MediaPipe Pose Landmarker | — |
| Suavizado | One Euro (reimplementación de ~30 líneas) | El de `ai-gym-coach` no tiene licencia y está ajustado a movimientos lentos |
| Detector de lanzamientos | **Propio** | No existe librería que segmente lanzamientos desde keypoints |
| Fases, métricas, pose clave | **Propio**, NumPy | Específicas de dardos |
| Referencia y comparación | **Propio**, NumPy | Mediana/MAD de un subconjunto: pocas líneas |
| Reglas externas y motor híbrido | **Propio**, `tomllib` + funciones puras | Tabla de decisión de la §10; sin modelos ni LLMs |
| Lectura de impactos | `json` estándar | — |
| Panel, figura del brazo, mini-diana | pygame-ce (líneas y círculos) | — |
| Logs | `json` estándar | — |

## 7. Detección del lanzamiento y fases

Lado del brazo: derecho por defecto (configurable). Coordenadas convertidas a píxeles antes de medir (corrige la relación de aspecto).

**Máquina de estados (umbrales iniciales; se ajustan con grabaciones de ajuste, nunca con las de reserva):**
- `REPOSO` → `APUNTANDO`: muñeca por encima del codo y velocidad de muñeca baja durante ≥ 0,3 s.
- `APUNTANDO` → `LANZANDO`: velocidad de muñeca (normalizada por la longitud del antebrazo) supera un umbral **y** el codo pasó por un mínimo de ángulo en el último segundo.
- `LANZANDO` → `ENFRIAMIENTO`: 0,5 s después del pico de velocidad de muñeca.
- `ENFRIAMIENTO` → `REPOSO`: 1,0 s refractario.
- `Espacio` produce el mismo evento con `trigger: manual`; el refractario aplica a ambos.

**Ventana:** de 1,0 s antes del pico a 0,5 s después.

**Fases:** apuntado (muñeca quieta) → retroceso (hasta el mínimo del ángulo del codo) → aceleración → suelta aproximada (pico de velocidad de muñeca, ±1 frame; no se muestra como métrica) → acompañamiento (hasta la extensión máxima del codo).

## 8. Qué se mide

**Métricas escalares** (desviaciones observables, nunca "errores"):

| Métrica | Definición |
|---|---|
| `elbow_drift` | Desplazamiento del codo entre fin del apuntado y suelta aproximada, normalizado por la longitud del brazo superior |
| `trunk_drift` | Desplazamiento del punto medio de los hombros en el mismo intervalo, normalizado por la longitud del tronco |
| `elbow_min_angle_deg` | Ángulo mínimo del codo en el retroceso |
| `follow_through_angle_deg` | Ángulo máximo del codo tras la suelta |
| `throw_duration_ms` | Del fin del apuntado al fin del acompañamiento |
| `elbow_drop` | Componente vertical del desplazamiento del codo entre fin del apuntado y suelta aproximada, normalizada por la longitud del brazo superior; **positivo = el codo bajó** (en imagen, `y` crece hacia abajo). Es la única métrica nueva, para la regla R1 |

**Pose clave normalizada** (para dibujar): posiciones de hombro, codo y muñeca del brazo de lanzamiento en tres instantes, **fin del apuntado**, **fin del retroceso** y **suelta aproximada**. Se trasladan para que el hombro quede en el origen y se escalan por la longitud del brazo superior. La orientación se conserva porque la cámara es fija.

**Compuerta de calidad:** en el intervalo apuntado–acompañamiento, hombro, codo, muñeca y cadera del brazo deben tener visibilidad ≥ umbral en al menos el 90 % de los frames. Si no, "No pude evaluar" con el motivo de la articulación peor ("no veo tu codo").

**Piso de ruido:** el día de montaje se graban 10 s con el brazo quieto; la variabilidad de cada métrica en esa grabación es su piso.

## 9. Las dos referencias

### 9.1 Referencia técnica externa: reglas de entrenadores

**Qué dice la investigación** (`research.md` §12):
- Los entrenadores coinciden en un par de recomendaciones que se pueden medir con la cámara lateral, pero **ninguno da un umbral numérico**.
- La ciencia revisada por pares no respalda una dirección universal para ninguna de nuestras métricas.
- Analizar videos de profesionales no es viable.

Por eso las reglas cumplen tres condiciones:
1. **Son de estabilidad dentro del propio lanzamiento** y no fijan ángulos objetivo.
2. **Su umbral es de medición, no técnico.** La regla se activa solo cuando el movimiento supera lo que la cámara distingue del ruido: `valor > noise_floor_multiplier × piso_de_ruido`. Si no hay piso de ruido medido, la regla no se evalúa.
3. **Viven en `coach/rules.toml`**, versionado, con `rules_version`. Cada regla guarda:
   - `id`, métrica, dirección y texto;
   - fuentes, con tipo `coach` / `science` / `video`, título y URL;
   - `evidence_summary`: una línea honesta sobre el nivel de evidencia;
   - `status`: `active` o `disputed`.

| id | Regla | Métrica | Se activa si | Fuentes | Estado |
|---|---|---|---|---|---|
| R1 | El codo no baja antes de soltar | `elbow_drop` | `elbow_drop > k × piso` | DPC, Bolo, Smith (entrenadores). Tran 2019 no encontró relación del codo con la precisión | `active` |
| R2 | El cuerpo se mantiene quieto durante el lanzamiento | `trunk_drift` | `trunk_drift > k × piso` | Speedyhire, Bolo (entrenadores). Lohse 2010 encontró mejor precisión con más variabilidad del hombro | `active` |
| R3 | Extender el brazo por completo al final | `follow_through_angle_deg` | — | Speedyhire a favor, Smith en contra | `disputed`: se carga y se registra, nunca se muestra |

`evidence_summary` de R1 y R2: "Recomendación común de entrenadores; sin umbral publicado; la evidencia científica no muestra una relación universal con la precisión".

### 9.2 Referencia personal: tus mejores lanzamientos

- **Jugadores:** `jugador_1` (Meyer), `jugador_2` (compañero), `invitado` (profesor). Teclas `1`/`2`/`3`.
- **Objetivo de la sesión:** tecla `T` alterna `T20` → `bull` → `T19`; por defecto `T20`. Se muestra en el panel. **En la demo se juega 501 (la partida de `scoring/`) y el coach mide contra `T20`** (decisión del usuario), porque en 501 casi todos los dardos van ahí. Los dardos de cierre a dobles cuentan como "lejos"; son pocos y se acepta.
- **Historial del jugador:** los lanzamientos de su base más los de la sesión, cada uno con sus métricas, pose clave y, si existe, su impacto.
- **Selección de referencia** (en orden):
  1. **Con impactos:** si hay ≥ 5 lanzamientos del jugador con impacto, la referencia es el 30 % más cercano al objetivo (mínimo 5). Etiqueta en el panel: "tus mejores tiros".
  2. **Con marcas manuales:** si no hay impactos pero el jugador marcó tiros como buenos con `G` (≥ 3), esos son la referencia. Etiqueta: "tus tiros marcados como buenos".
  3. **Sin datos de resultado:** la referencia es la mediana de todo su historial. Etiqueta: "tu tiro típico". Solo dice si fuiste consistente, así que en el motor híbrido **no cuenta como base personalizada suficiente** (§10).
  4. **Historial con < 3 lanzamientos válidos:** no hay comparación; el panel dice "Lanzamiento n registrado: necesito más tiros para comparar".
- **Referencia de las métricas:** mediana y MAD de cada métrica en el conjunto de referencia. **Referencia visual:** mediana por coordenada de la pose clave de ese conjunto. **Referencia de impactos:** sus puntos en la mini-diana.
- **Base previa:** en el salón, tecla `B` graba 15–20 lanzamientos por jugador antes de la partida. Cada base guarda un resumen del montaje (resolución, longitudes medias de brazo y tronco en píxeles); si al elegir el jugador no coincide (±15 %), el panel avisa "La cámara se movió: graba la base otra vez".

## 10. Motor híbrido de retroalimentación

Función pura y determinista. Recibe las métricas del lanzamiento, las reglas, la referencia personal y el piso de ruido. Devuelve **una** retro y el **motivo** completo: modo, caso, regla, referencia y evidencia.

### 10.1 Dos evaluaciones

**Evaluación externa (E):**
- Las reglas `active` de `rules.toml` se evalúan en el orden del archivo (R1, R2).
- E **cumple** si ninguna se activa. Si se activan varias, cuenta la primera.
- Si no hay piso de ruido medido, ninguna regla se evalúa y E queda como "sin evaluar".

**Evaluación personal (P):**
- `escala = max(1,4826·MAD_ref, piso_de_ruido)`.
- **Si la escala es 0** (MAD y piso valen 0), esa métrica queda como "sin datos suficientes" y no participa. **Nunca se clasifica como consistente por falta de escala.**
- `z = (valor − mediana_ref) / escala`.
- Una métrica es desviación si `|z| > z_threshold` (2 en `config.toml`) **y** `|valor − mediana_ref| > noise_floor_multiplier × piso` (C3).
- P **cumple** si ninguna métrica es desviación. Si hay varias, cuenta la de mayor `|z|`.

**Conflicto:** la regla activada también se activa en **más de la mitad de los tiros de referencia personal**. Es decir, tus mejores tiros también rompen esa regla de entrenadores. Se calcula con las métricas guardadas de esos tiros.

### 10.2 Orden de decisión

1. La compuerta de calidad falla → `no_eval`: "No pude evaluar este lanzamiento: {motivo}".

2. **Modo general** (todavía no hay base personal suficiente: la referencia es `typical` o `none`):
   - **a.** Se activa una regla → `rule`: la observación y la sugerencia de la regla. Etiqueta: "Recomendación de entrenadores".
   - **b.** Ninguna regla se activa, la referencia es `typical` y hay desviación → `deviation`, con `{ref}` = "tu tiro típico".
   - **c.** Ninguna regla se activa y hay menos de 3 tiros válidos → `collecting`: "Lanzamiento n registrado. Sin observaciones por ahora".
   - **d.** Ninguna métrica tiene escala > 0 → `insufficient`.
   - **e.** En cualquier otro caso → `consistent`.

3. **Modo híbrido** (la referencia es `impacts` o `marked`):

| E (reglas) | P (mejores tiros) | Retro | Texto | Etiqueta |
|---|---|---|---|---|
| Cumple | Cumple | `consistent`: reforzar | "Como en {ref}" · "Prueba: repite este mismo lanzamiento" | "Según tus mejores tiros" |
| No cumple | Cumple | `experiment` | Observación de la regla · "Experimento opcional: …" | "Recomendación de entrenadores". Si hay conflicto, en su lugar: "Tus mejores tiros no siguen esta regla: es opcional" |
| Cumple | No cumple | `deviation`: recuperar tus mejores tiros | Tabla de la §10.3 | "Según tus mejores tiros" |
| No cumple | No cumple | `corrective` | Tabla de la §10.3 (ver los dos casos abajo) | Según el caso |

   Cuando las dos evaluaciones fallan (`corrective`):
   - **Si coinciden** (la desviación personal es en la métrica pareja de la regla: R1 con `elbow_drift`, R2 con `trunk_drift`; en la dirección "mayor", y no hay conflicto): observación de la regla + sugerencia personal. Etiqueta: "Entrenadores y tus mejores tiros coinciden".
   - **Si no coinciden o hay conflicto:** gana la desviación personal, porque está ligada a tus resultados. La regla queda registrada como secundaria.

**La regla externa nunca se impone sobre tus mejores tiros.** Todo conflicto se registra (`conflict: true` y la lista de reglas en conflicto) y solo se muestra como experimento.

**Textos de las reglas** (`rules.toml`):
- R1: "Tu codo bajó antes de soltar" · "Prueba: mantén el codo a la altura de apuntado hasta que salga el dardo".
- R2: "Tu cuerpo se movió durante el lanzamiento" · "Prueba: quédate quieto hasta que el dardo llegue a la diana".
- En `experiment`, "Prueba:" se cambia por "Experimento opcional:".

**Articulación ligada a cada métrica:**
- Codo: R1, `elbow_drop`, `elbow_drift`, `elbow_min_angle_deg` y `follow_through_angle_deg`.
- Hombro: R2 y `trunk_drift`.

### 10.3 Frases de la referencia personal

La métrica con mayor |z| produce una **observación** y una **sugerencia** fijas, según la métrica y la dirección:

| Métrica y dirección (vs. referencia) | Observación | Sugerencia |
|---|---|---|
| `elbow_drift` mayor | Tu codo se movió más que en {ref} | Prueba: deja el codo quieto hasta soltar |
| `elbow_drift` menor | Tu codo se movió menos que en {ref} | Prueba: repite este codo firme |
| `trunk_drift` mayor | Tu cuerpo se movió más que en {ref} | Prueba: mantén el cuerpo quieto hasta que salga el dardo |
| `trunk_drift` menor | Tu cuerpo se movió menos que en {ref} | Prueba: repite esta postura |
| `elbow_min_angle_deg` menor | Retrocediste más que en {ref} | Prueba: lleva la mano un poco menos atrás |
| `elbow_min_angle_deg` mayor | Retrocediste menos que en {ref} | Prueba: lleva la mano un poco más atrás |
| `follow_through_angle_deg` menor | Acompañaste menos que en {ref} | Prueba: termina con la mano apuntando a la diana |
| `follow_through_angle_deg` mayor | Acompañaste más que en {ref} | Prueba: termina el gesto como en {ref} |
| `throw_duration_ms` mayor | Lanzaste más lento que en {ref} | Prueba: un ritmo un poco más ágil |
| `throw_duration_ms` menor | Lanzaste más rápido que en {ref} | Prueba: tómate un instante más al apuntar |

`{ref}` es la etiqueta de la §9.2 ("tus mejores tiros", "tus tiros marcados como buenos" o "tu tiro típico").

`elbow_drop` no tiene frases personales propias y no participa en la evaluación personal P: se usa solo en R1.

**Honestidad de las sugerencias:**
- Las de la referencia personal son propuestas para acercarte a **tus propios** tiros de referencia.
- Las de las reglas son recomendaciones comunes de entrenadores, sin umbral publicado ni evidencia científica de que sirvan a todos.
- Ninguna es una corrección biomecánica probada. Se formulan como "Prueba: …" y, cuando es posible, apuntan al efecto o a la diana (foco externo) en vez de a la articulación. El documento de la demo y el panel de ayuda lo dicen explícitamente.

## 11. Interfaz proyectada

Panel fijo a un lado de la diana (nunca encima), fondo negro (el negro no proyecta luz), elementos grandes.

```
        pared
  ┌──────────────────────────────────────────────────────────────┐
  │                                                              │
  │   ┌───────┐     ┌──────────────────────────────────────────┐ │
  │   │ diana │     │ JUGADOR 1 · objetivo: BULL · tiro 7      │ │
  │   │  (●)  │     │                                          │ │
  │   └───────┘     │   brazo en la suelta        dónde cayó   │ │
  │                 │      ●───●                    ╭─────╮     │ │
  │                 │     ╱  ↗ ●  (verde: ref.)     │ · ∴ │     │ │
  │                 │    ●───────● (blanco: este)   │  ✕  │     │ │
  │                 │                               ╰─────╯     │ │
  │                 │   Tu codo se movió más que en tus         │ │
  │                 │   mejores tiros                           │ │
  │                 │   Prueba: deja el codo quieto hasta soltar│ │
  │                 └──────────────────────────────────────────┘ │
  └──────────────────────────────────────────────────────────────┘
```

**Elementos:**
- **Figura del brazo** (hombro–codo–muñeca) en blanco: este lanzamiento. El **movimiento recomendado** va encima, en verde y grueso, y depende de qué produjo la retro:
  - **Mejores tiros** (`deviation`, `consistent`, y `corrective` que coincide): la pose de referencia personal, en el instante ligado a la métrica (fin del retroceso para `elbow_min_angle_deg`, suelta aproximada para las demás).
  - **Regla** (`rule`, `experiment`): tu propio brazo al **fin del apuntado**. Para R1 y R2 el movimiento recomendado es "quedarte donde estabas al apuntar". No hace falta pose de profesionales.

  Es una sola figura, para respetar el límite de 2 elementos secundarios de `coach/AGENTS.md` C4 (figura y mini-diana).
- **Flecha** amarilla desde la articulación de este tiro hasta su posición recomendada, en la articulación de la §10.2. Sin flecha si la retro es `consistent`.
- **Etiqueta de origen:** una línea pequeña sobre el texto con la etiqueta de la §10.2. Forma parte del bloque de texto, no es un elemento aparte.
- **Mini-diana:** puntos verdes = impactos de referencia; cruz blanca = este impacto. Si el impacto no llegó, "sin dato de la diana". Si `scoring/` no está corriendo, la mini-diana no se dibuja.
- **Texto:** observación (máx. 2 líneas) y sugerencia "Prueba: …" (1 línea). Altura mínima ~8 cm proyectados.

**Estados:** `ready` (cabecera en gris tenue) · `feedback` (todo lo anterior; incluye `rule`, `experiment`, `corrective`, `deviation`, `consistent`) · `no_eval` (texto amarillo, sin figura) · `collecting` · `insufficient` · `baseline` ("Grabando base 7/20") · `camera_lost` · `setup_mismatch` · `paused`.

**Tiempos:** la retro técnica aparece al terminar el acompañamiento; el impacto se añade cuando llega. Después **todo queda fijo** hasta el siguiente lanzamiento. Sin animaciones en el MVP.

**Calibración manual (`C`):** flechas mueven el panel, `+`/`−` lo escalan; se guarda en `calibration.local.toml`. La inclinación se corrige con el keystone/4 esquinas del proyector.

**Teclado:** `1`/`2`/`3` jugador · `T` objetivo · `B` base · `G` marcar el último tiro como bueno · `C` calibrar · `Espacio` disparo manual · `P` pausa · `R` grabación · `L` marca de lanzamiento (grabación) · `V` visor en vivo · `Q` salir. Las teclas valen con cualquiera de las dos ventanas enfocada.

### Visor en vivo (ventana de quien opera; no se proyecta)

Extra aprobado el 2026-12-05 (§2). `V` abre y cierra una segunda ventana; al arrancar está cerrada.

- **Dónde:** en la pantalla de la laptop, nunca en la del proyector. Con dos pantallas y el panel en pantalla completa, va en la que no usa el panel; con una sola pantalla, o si el panel quedó en una ventana, va en la pantalla principal.
- **Qué muestra:** el frame de la cámara con puntos y líneas en hombro, codo, muñeca y cadera del brazo de `arm.side`, y estos números en vivo:
  - ángulo del codo;
  - altura del codo respecto al hombro, en brazos superiores, positivo = codo abajo (mismo signo y normalización que `elbow_drop`, §8);
  - visibilidad de cada articulación;
  - fps y latencia de pose.
- **Colores:** cada articulación va en verde si su visibilidad es ≥ `quality.min_visibility` y en rojo si no. Es solo calidad de detección: el texto dice "se ve" o "no se ve", nunca "bien" o "mal". Un número que depende de una articulación que no se ve se muestra como "—".
- **Tras cada lanzamiento** (cuando exista el motor de retro, §10): la articulación de la retro se resalta en amarillo, con el mismo caso y texto que el panel, hasta el siguiente lanzamiento. `consistent` deja todo en verde; "No pude evaluar", en gris. Sin umbrales nuevos.
- **Datos:** usa el frame y los landmarks que el bucle principal ya tiene; no abre la cámara otra vez ni corre la pose dos veces. Los números salen de los landmarks crudos, sin suavizar, con las mismas funciones que las métricas.
- **El panel no cambia:** abrir, cerrar o dibujar el visor no redibuja el panel proyectado.
- **Logs:** `viewer_opened` y `viewer_closed` en `diagnostics.jsonl`; nada por frame. No guarda imágenes.
- **Rendimiento:** con el visor abierto la pose sigue en ~30 fps y `release_to_display_ms` no empeora; si no se cumple, `[viewer] max_fps` lo limita a 15 fps.

## 12. Estrategia de logging

Cumple los principios comunes (§1) y `coach/AGENTS.md` (C1–C2). En `coach/logs/<session_id>/`:

- `config.snapshot.toml` y `rules.snapshot.toml`: copias exactas de `config.toml` y `rules.toml` al arrancar.
- `diagnostics.jsonl`:
  - al arrancar: versiones, configuración completa, `config_hash`, reglas completas, `rules_version`, `rules_hash`, cámara, resolución y fps;
  - cada 5 s: fps, latencia de pose p50/p95, % de frames con baja confianza, estado del lector de impactos;
  - eventos: estados del detector, cámara perdida o recuperada, impactos sin emparejar, `setup_mismatch`, visor abierto o cerrado, errores con traza.
- `throws.jsonl`, una línea por lanzamiento:
  - identidad y captura: `throw_id`, `player_id`, `target`, `trigger`, `config_hash`, `width`, `height`, frames crudos con `t_capture_ms`, `t_release_ms` (monotónico);
  - evaluación: fases, calidad, métricas, pose clave;
  - referencia usada completa: tipo, ids, medianas, escalas, pose de referencia, impactos de referencia;
  - **decisión** (por qué se mostró esta retro):
    - `mode` (`general`/`hybrid`), `case` (`E_ok_P_ok`, `E_fail_P_ok`, …) y `kind`;
    - `rules_version`, `rules_hash`;
    - `rules_evaluated`: por cada regla, valor, umbral, activada sí o no;
    - `rule_id` mostrada (o `null`), `conflict` y `conflict_rules`;
    - `evidence_summary` y los ids de fuentes de la regla;
    - `noise_floor` usado;
  - resultado: z, observación, sugerencia y etiqueta mostradas, `release_to_display_ms`;
  - el impacto llega después y va en su propia línea `throw_impact` con el mismo `throw_id` (o `null` si no llegó).
- `recording.jsonl`: solo en modo grabación (`R`), landmarks de todos los frames en bloques de ~1 s y marcas `L`.

**Validez y salud:**
- Todo se serializa con `allow_nan=False`; `NaN` e `inf` se convierten a `null` antes de escribir.
- Si el hilo escritor falla, el error se imprime en la terminal, se cuenta y queda disponible en `session.health()`. La app lo comprueba cada segundo y lo muestra en la terminal; nunca pasa en silencio.

**Replay:** usa `config.snapshot.toml` y `rules.snapshot.toml` de la sesión, y la referencia y el piso de ruido guardados en cada registro. Debe dar métricas idénticas (tolerancia 1e-9), la misma decisión y el mismo texto.

Sin video ni imágenes. Logs y bases en `.gitignore`.

## 13. Evaluación y criterios de aceptación

**Datos de ajuste y de reserva:** las grabaciones del día 1 se dividen antes de mirarlas.
- **Ajuste:** 20 lanzamientos de cada jugador y 5 min sin lanzar.
- **Reserva (holdout):** 10 lanzamientos más de cada jugador, grabados en otra toma, y 3 min sin lanzar.

Los umbrales del detector solo se ajustan con el conjunto de ajuste. Los criterios 3 y 4 se miden en la reserva y otra vez en el salón.

| # | Criterio | Cómo se mide |
|---|---|---|
| 1 | Sin red: no abre conexiones (internet desconectado; Wi-Fi encendido para Continuity) | `lsof -i -P -p <pid>` durante 2 min |
| 2 | Pose ≥ 25 fps sostenidos | `diagnostics.jsonl` (p10 de los resúmenes) |
| 3 | Detección: ≥ 90 % de los lanzamientos de reserva detectados | `replay detector` sobre la reserva |
| 4 | Falsos positivos: ≤ 1 en los 3 min de reserva sin lanzar | `replay detector` |
| 5 | Latencia suelta → retro técnica ≤ 1,0 s (p95) | `release_to_display_ms` |
| 6 | Degradación: con el brazo tapado, siempre "No pude evaluar" | 5 lanzamientos con oclusión |
| 7 | Replay determinista con la configuración original | `replay throws` → idénticos N/N |
| 8 | Integración: ≥ 90 % de los lanzamientos con impacto emparejado, y 0 emparejamientos con el lanzamiento equivocado | Sesión de 15 tiros con `scoring/` en detección automática (o `fake_darts.py`) contados a mano |
| 9 | Partida de 501 completa con `scoring/`: 2–3 jugadores sin caída ni congelamiento de `coach/` | Ensayo en el salón |
| 10 | Explicabilidad: cada retro de la sesión tiene `mode`, `case`, regla o referencia y evidencia en su registro; 0 retros `rule`/`experiment` sin fuente | `acceptance.py` sobre `throws.jsonl` |
| 11 | Dos cámaras en la misma laptop: `coach/` mantiene el criterio 2 y la latencia del criterio 5 con `scoring/` corriendo | Benchmark del día 3 (si falla, ver §15) |

Estos indicadores miden si el sistema funciona, no la calidad biomecánica de la técnica.

## 14. Contrato de integración con `scoring/`

El contrato único es `docs/2026-12-03-formato-eventos-dardos.md`. Lo escribió `scoring/` y `coach/` lo adoptó el 2026-12-03; reemplaza a `docs/2026-12-03-contrato-coach-scoring.md`. Lo que hace `coach/` con él:

- **Independencia:** ninguna parte importa código de la otra; `coach/` solo lee archivos.
- **Encontrar el archivo:** se lee `scoring/logs/current_session.json` (ruta configurable). Su `darts_path` dice dónde está el `darts.jsonl`. Se vuelve a leer cada 1 s: si cambia `session_id`, se empieza a seguir el archivo nuevo desde el principio. Si el puntero no existe, `coach/` sigue sin impactos.
- **Leer:** se sigue `darts_path` como `tail -f`, sondeando cada 100 ms. Las líneas sin `\n` final se dejan para la próxima vuelta. Los `event` desconocidos se ignoran, y las líneas que no son JSON válido o tienen otra `schema_version` se descartan y quedan en diagnostics.
- **Dardos:**
  - `dart_scored` da un dardo pendiente, con `throw_id`, `player`, `board_x_mm`, `board_y_mm`, `position_source`, `sector`, `points` y `detected_t_mono_ms`.
  - `dart_undone` quita el dardo con ese `throw_id`. Si ya estaba emparejado, el lanzamiento queda sin impacto: se registra `throw_impact` con `null` y el panel **no se vuelve a dibujar** (C4), pero el historial ya no usa ese dardo.
- **Emparejamiento:** los dos procesos corren en la misma Mac, así que el reloj monotónico es común. A cada lanzamiento le corresponde el primer dardo no usado con `detected_t_mono_ms` entre `t_release_ms + 100` y `t_release_ms + 2500` (ventana configurable). Los dardos sin lanzamiento quedan como `impact_unmatched` y los lanzamientos sin dardo, con `impact: null`.
- **Posición exacta o aproximada:**
  - para elegir los mejores tiros y dibujar la mini-diana solo cuentan `position_source` `detected` o `clicked`;
  - `segment_center` (tecleado) se registra pero no se usa: un T20 tecleado caería justo en el centro y contaría como tiro perfecto sin serlo;
  - `none` (fuera de la diana) cuenta como el más lejano para la selección, pero no se dibuja.
- **Jugador:** si el `player` del dardo no coincide con el jugador elegido en `coach/`, se registra `player_mismatch` en diagnostics. No se cambia el jugador automáticamente.
- **Distancia al objetivo:** `coach/` la calcula con `board_x_mm`, `board_y_mm` y el centro del objetivo: `T20` = (0, 103) mm, `bull` = (0, 0), `T19` = triple a −108°.
- **Demo:** los dos procesos corren en la laptop del proyector, cada uno con su cámara, si el benchmark lo confirma (criterio 11).
- **Desarrollo:** cada quien en su laptop. `coach/scripts/fake_darts.py` escribe un `current_session.json` y un `darts.jsonl` falsos con el mismo formato, controlados por teclado.
- **Limitación:** mientras `scoring/` anote los dardos con el teclado al final del turno, su `detected_t_mono_ms` llega tarde y casi ningún dardo se empareja. La integración depende de su detección automática. Sin ella, la referencia personal usa las marcas `G`.

## 15. Riesgos técnicos

| Riesgo | Mitigación |
|---|---|
| Detección de lanzamientos frágil | Esqueleto con disparo manual el día 1; ajuste con grabaciones; medición en reserva |
| `scoring/` no está listo o falla en la demo | Referencia por marcas `G` o tiro típico; la mini-diana desaparece; el resto funciona |
| macOS no permite dos iPhones por Continuity Camera a la vez | Probarlo el día 1 (plan, Tarea 3, Step 5). Si no se puede: una de las partes usa otra cámara (webcam USB) o la demo corre `coach/` sin impactos en vivo; se decide con el compañero ese día |
| Dos cámaras y dos procesos en la M1 de 8 GB | Benchmark el día 3 (criterio 11). Si no alcanza: primero bajar la resolución de `coach/`, luego `lite`. Si aun así no alcanza: la demo corre `coach/` sin impactos en vivo (referencia por marcas `G`) y se decide con el compañero; nada de red sin enmendar el principio 5 |
| Reglas de entrenadores que molestan o contradicen al jugador | Umbral = ruido de medición, no técnico; nunca se imponen sobre los mejores tiros; conflicto registrado y mostrado como experimento opcional |
| El piso de ruido no se midió | Las reglas no se evalúan y el panel queda en referencia personal o `collecting`; se registra en diagnostics |
| Emparejamiento equivocado por retrasos de `scoring/` | Ventana 0,1–2,5 s configurable; criterio 8; impactos sin emparejar registrados |
| Continuity Camera a 30 fps o con poca luz | Lámpara sobre el jugador; métricas elegidas para tolerar 30 fps |
| MediaPipe abre conexiones o falla offline | Prueba el día 1; plan B Apple Vision solo con justificación |
| pygame-ce fullscreen en segunda pantalla falla | Probar el día 1; fallback a ventana en la pantalla principal |
| Pocos tiros "buenos" para una referencia estable | Mínimo 5 (impactos) o 3 (marcas); si no, tiro típico, con etiqueta honesta |
| Ruido del estimador mayor que las diferencias reales | Piso de ruido en la escala; métricas sin escala quedan fuera |
| La cámara se mueve entre montaje y demo | Marcas en el piso; aviso automático |

## 16. Plan de 3 días (prioridad: de punta a punta primero)

**Día 1 — prototipo de punta a punta y datos**
- Mañana:
  - entorno con versiones fijadas y modelo local;
  - logs con prueba de salud;
  - esqueleto completo: cámara → pose → `Espacio` → panel con figura del brazo → `throws.jsonl`.
- Tarde:
  - verificación sin red y fps;
  - robustez de cámara y proyector;
  - modo grabación;
  - grabar los conjuntos de ajuste y de reserva.

**Día 2 — entrenador**
- Detector automático (ajuste + reserva).
- Fases, métricas (con `elbow_drop`) y pose clave.
- `rules.toml` con R1–R3 y sus fuentes.
- Referencia por tiro típico y por marcas `G`.
- Motor híbrido con sugerencia y registro de la decisión.
- Comparación visual con flecha.
- Lectura de `darts.jsonl` con `fake_darts.py`, referencia por mejores tiros y mini-diana.

**Día 3 — integración y salón**
- Mañana:
  - integración real con `scoring/` en la laptop del proyector (criterio 8);
  - rendimiento con dos cámaras.
- Tarde, en el salón:
  - montaje y calibración;
  - piso de ruido y bases;
  - criterios 1–11;
  - ensayo de partida.
- Animaciones solo si todo pasa.

## 17. Decisiones tomadas por el diseñador (para revisar)

- Referencia = 30 % de tiros más cercanos al objetivo (mín. 5); respaldo con marcas `G` y tiro típico.
- **Decidido por el usuario:**
  - en la demo se juega 501 y el coach mide contra `T20`;
  - las dos cámaras van en la misma laptop si el benchmark lo confirma;
  - se adopta el formato de eventos de `scoring/` como contrato único.
- Solo cuentan las posiciones `detected`/`clicked` para la referencia; el aviso `player_mismatch` es solo diagnóstico.
- Ventana de emparejamiento de 0,1 a 2,5 s.
- Las 6 métricas de la §8 (incluida `elbow_drop`) y las frases de la §10.
- Reglas externas: solo R1 y R2 activas, R3 `disputed`. Umbral de regla = `noise_floor_multiplier × piso`, porque ninguna fuente publica uno.
- Modo híbrido solo con referencia `impacts` o `marked`. Conflicto = la regla se activa en más de la mitad de los tiros de referencia.
- En `corrective` gana la referencia personal, salvo que coincida con la regla.
- Sin videos de profesionales. Grabar con consentimiento a alguien de buen nivel queda como mejora futura.
- Escala robusta = max(1,4826·MAD, piso); escala 0 → "sin datos suficientes".
- Si el modelo `full` no llega a 25 fps: primero bajar la resolución, luego `lite`.
- Panel por teclado; sin homografía salvo necesidad.

## 18. Lo que queda al implementador

El plan fija valores iniciales para los umbrales del detector. Al implementador le queda ajustar esos valores con el conjunto de ajuste, parámetros del One Euro, tamaños y colores exactos del panel, nombres internos y la geometría de dibujo de la figura y la mini-diana.
