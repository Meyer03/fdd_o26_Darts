# Decisiones de coach/

Registro de decisiones, mediciones y ajustes de `coach/` durante la implementación del MVP.

> **Nota (2026-12-16):** la entrega final es `app/`, que copia de `coach/` la pose, las métricas, las reglas y el lector de dardos. Los pendientes de abajo se quedaron en `coach/`; lo que se probó después está en `app/README.md` ("Límites conocidos y resultados").

## Rendimiento

### 2026-12-03 — Pose con cámara real (plan, Tarea 3, Step 4)

`scripts/bench_pose.py --index 1 --seconds 60`, iPhone 15 Pro Max por Continuity Camera, 1280×720, MacBook M1 de 8 GB, internet desconectado. MediaPipe en CPU (XNNPACK).

| modelo | frames | fps | p50 ms | p95 ms | con pose |
|---|---|---|---|---|---|
| full | 1781 | 29.7 | 18.9 | 27.7 | 100% |
| lite | 1798 | 30.0 | 12.6 | 13.1 | 100% |

- **Decisión:** se queda `pose_landmarker_full`. Los fps los limita la cámara (30 fps), no el modelo, y cumple el criterio 2 (≥ 25 fps) con un solo proceso. Falta medirlo con `scoring/` corriendo (criterio 11, Tarea 14).
- **Sin red (criterio 1, primera medición):** `lsof -a -i -P -p <pid>` a los 20 s y a los 80 s de la corrida: ninguna línea de red. Se repite con la app completa en el salón (Tarea 15).
- **Comando correcto:** hace falta `-a`. Sin él, `lsof -i -P -p <pid>` lista la red de todos los procesos, no solo la del pid. Los principios (§5) y la spec (§13) lo escriben sin `-a`.
- **Cámara:** el índice del iPhone no es estable. En el benchmark del 2026-12-03 fue el 1; el 2026-12-04, tras reiniciar la Mac, OpenCV lo numera 0 (1 = FaceTime), y ffmpeg numera distinto. `config.toml` queda en `index = 0`. Antes de cada sesión se comprueba con `scripts/camera_probe.py --index N`; el evento `camera_info` de `diagnostics.jsonl` registra el índice usado. Puede cambiar otra vez al conectar el segundo iPhone.
- **Incidencia:** la cámara abría pero no entregaba frames en ningún proceso de terminal (OpenCV 4 y 5, ffmpeg), mientras Photo Booth sí funcionaba. Se arregló reiniciando la Mac. Si pasa en el salón: reiniciar.

### 2026-12-04 — Esqueleto de punta a punta con cámara real (plan, Tarea 4, Step 3)

Sesión `20261204-100624`: 6 min, 3 lanzamientos con `Espacio`, salida con `Q`. Una sola pantalla (ventana 1280×720, `display_fallback`).

- **Pose en la app:** 30 fps sostenidos en los resúmenes de 5 s; latencia p50 12–19 ms, p95 ≤ 29 ms.
- **Latencia `Espacio` → panel (`release_to_display_ms`):** 169 ms el primer lanzamiento, 20 y 23 ms los siguientes.
- **SDL2 duplicado:** `opencv-contrib-python` y `pygame-ce` traen cada uno su `libSDL2`; macOS avisa de clases duplicadas al arrancar. En esta sesión no hubo caída ni congelamiento. Se vuelve a vigilar con el proyector (pantalla completa) y en el ensayo.
- **Encuadre:** en la sesión `20261204-100624` la prueba fue de cerca y la cadera quedó fuera de cuadro (visibilidad < 0,5 en casi todos los frames); con ese encuadre la compuerta de calidad diría "no veo tu cadera". Corregido en la sesión `20261204-102910` (cámara índice 0, 1280×720 a 30 fps, 0 lecturas fallidas, 3 lanzamientos con `Espacio`, 0 excepciones): en las tres ventanas hombro, codo, muñeca y cadera tienen visibilidad ≥ 0,5 en el 100 % de los frames (media: codo 0,95, muñeca 0,90, cadera 0,99) y la muñeca queda dentro del cuadro todo el movimiento. `release_to_display_ms`: 100, 47 y 22 ms.

Pendiente: Step 5 de la Tarea 3 (dos iPhones a la vez por Continuity Camera).

## Umbrales del detector

### 2026-12-04 — Mecanismo del detector (plan, Tarea 7, Steps 1, 2 y 5)

Los valores de `[detector]` en `config.toml` siguen siendo los **iniciales del plan**. El ajuste con `tests/fixtures/tuning/` (Step 3) y la medición en `holdout/` (Step 4) están **pendientes**: los fixtures aún no se han grabado.

Decisiones tomadas al implementar (la spec §7 no las fijaba):

- **Vuelta de APUNTANDO a REPOSO.** Si la muñeca deja de estar sobre el codo (o el brazo no se ve) durante `aim_still_s` seguidos, el detector vuelve a REPOSO. Sin esto, APUNTANDO sería permanente. Coste si está mal: quitar la transición.
- **"El codo pasó por un mínimo".** En la ventana `elbow_min_lookback_s`: el codo se cerró al menos `elbow_min_dip_deg` antes del mínimo y se abrió al menos `elbow_min_rise_deg` después. Claves nuevas, iniciales 5,0° y 10,0°; `elbow_min_dip_deg = 0` desactiva la primera condición. Motivo: sin el cierre previo, apuntar y bajar el brazo se detectaba como lanzamiento.
- **Un solo evento por gesto.** `Espacio` durante un lanzamiento en curso cancela el automático; el refractario (`refractory_s`) cuenta desde que se registra el lanzamiento y aplica a los dos disparadores. Ojo en la demo: `Espacio` pulsado más de ~1,5 s después de un lanzamiento ya detectado registra un segundo lanzamiento.
- **Cámara perdida.** Un hueco de más de 1 s entre frames devuelve el detector a REPOSO y reinicia su filtro.
- **Filtro propio.** El detector usa un One Euro continuo solo para detectar; las métricas siguen con un filtro reiniciado por ventana (C2). `beta` está en px/s: hay que reajustarlo si cambia la resolución de captura.

**Cómo se mide (`python -m coach.replay detector`).** Una detección es acierto de una marca `L` si `marca − 3000 ms ≤ pico ≤ marca + 300 ms` (`--max-lag-ms`, `--tolerance-ms`), uno a uno. El plan decía ±300 ms; se cambió porque en la grabación real las marcas llegan 1–2,2 s después de la suelta. Los falsos positivos (criterio 4) se cuentan solo en archivos sin marcas.

**Protocolo de grabación de fixtures** (lo exige la regla anterior):

- `R` al menos 2 s antes del primer lanzamiento; una grabación por archivo; sin `Espacio` mientras se graba.
- Lanzamientos separados 4 s o más; una sola `L` por lanzamiento, después de soltar y antes del siguiente.
- Tomas sin lanzar: sin `L`, e incluir los gestos "apuntar y bajar el brazo" y "mano a la cara y bajarla".

**Evidencia preliminar (no es ajuste).** Grabación informal `20261204-104827`: 68 s, 14 marcas (una doble y una sin lanzamiento), antebrazo ≈ 100 px.

| Configuración | Detectados | Aciertos | Omitidas | Falsos positivos |
|---|---|---|---|---|
| Valores iniciales | 1 | 1 | 13 | 0 |
| `aim_still_s = 0,1` (solo en memoria) | 10 | 10 | 4 | 0 |

- La compuerta REPOSO → APUNTANDO es lo que bloquea: la quietud real antes de lanzar dura 130–270 ms, menos que `aim_still_s = 0,3`.
- Los lanzamientos reales alcanzan 10–16 antebrazos/s en la muñeca y el codo va de ~40° a ~160°.
- Retraso marca − pico: mediana ≈ 1,9 s.
- La regla del cierre previo pierde un lanzamiento real en el que el jugador se quedó plegado más de 0,5 s (el cierre salió de la ventana de 1 s).

**Para el Step 3, mirar primero:** `aim_still_s` y `aim_wrist_speed_max`; `elbow_min_lookback_s` o `elbow_min_dip_deg` por la pausa plegada; y subir `throw_wrist_speed_min` (bajar el brazo da ~2–5 antebrazos/s, un lanzamiento 10–16) como defensa contra falsos positivos.

**Corrección del 2026-12-05 (al mirar las series cuadro por cuadro en la Tarea 8).** De los 10 picos de la fila `aim_still_s = 0,1`, 7 son lanzamientos reales y 3 son **el brazo bajando** unos 0,7 s después de un lanzamiento real que no se detectó (≈ 47,7 s, 52,3 s y 56,8 s). Cuentan como acierto porque caen dentro de la ventana de la marca.

- Bajar el brazo después de lanzar alcanza 8–10 antebrazos/s (un lanzamiento, 10–12): `throw_wrist_speed_min` **no** los separa. La cifra de ~2–5 de arriba vale para bajar el brazo sin haber lanzado.
- Causa: el lanzamiento real no llegó a APUNTANDO a tiempo, y el brazo extendido del acompañamiento hizo de "apuntado". Si el lanzamiento real se detecta, el refractario cubre la bajada.
- Candidatos para el Step 3: subir `aim_wrist_speed_max` hacia ~1,0 (en la pausa plegada la muñeca marca 0,5–0,8), y exigir extensión del codo después del pico (real: 144–160°; bajada: 115–139°).

## Fases y métricas

### 2026-12-05 — Definiciones de fases y métricas (plan, Tarea 8)

Las definiciones del plan fallaron con la grabación informal `20261204-104827`. Esa grabación **no es fixture**: se usó para entender por qué fallaban, no para ajustar umbrales. Todo lo de esta sección se revalida con `tests/fixtures/tuning/` (dos jugadores) cuando exista.

**Lo que se vio.** El jugador no tiene un apuntado con el brazo extendido. Sube el brazo doblando el codo (110–130° → ~40° en ~1 s), se queda quieto y doblado 0,2–0,5 s, y extiende en ~6 frames (40° → 150°). Con las definiciones del plan, el mínimo del codo caía en cualquier punto de esa pausa y `aim_end` caía en el frame 0 o en el fondo del retroceso.

**Fases** (`coach/src/coach/phases.py`):

- `release`: pico de rapidez de la muñeca (sin cambio).
- `backswing_end`: el **último** frame antes de la suelta con ángulo del codo ≤ mínimo + `[phases] backswing_end_tolerance_deg` (clave nueva, 3,0°). Es el inicio de la extensión; el mínimo simple no es estable cuando hay pausa.
- `aim_end`: el último frame antes de `backswing_end` (dentro de `elbow_min_lookback_s`) con rapidez de muñeca medida menor que `aim_wrist_speed_max`. El frame 0 nunca cuenta: su rapidez es 0 por convención, no por medición. Es "el último instante quieto antes de acelerar", con el brazo doblado o extendido según el estilo.
- `follow_end`: el primer frame posterior a la suelta con ángulo ≥ máximo − `[phases] follow_end_tolerance_deg` (clave nueva, 2,0°). Con el máximo simple, la duración variaba 126 ms de desviación estándar por puro ruido cuando el brazo se queda extendido.
- **Sin extensión no hay fases.** Si el codo no se abre al menos `[detector] elbow_min_rise_deg` entre el mínimo y el máximo tras la suelta, el resultado es "no reconocí las fases". Cubre el brazo quieto, el lado mal configurado y `Espacio` sin lanzamiento (C3).

**Métricas** (`coach/src/coach/metrics.py`):

- Las cuatro de intervalo se miden desde `backswing_end`, no desde `aim_end`: `elbow_drift`, `trunk_drift` y `elbow_drop` entre `backswing_end` y `release`; `throw_duration_ms` = `follow_end` − `backswing_end`.
  - Motivo: `aim_end` significa cosas distintas según el estilo. Un jugador que mezcla estilos daría dos grupos de valores (desplazamiento 0,07 contra 0,003; duración 530 contra 267 ms) sin cambiar su mecánica.
  - Coste si está mal: volver a `aim_end` es una línea por métrica.
- `elbow_min_angle_deg` es el mínimo real entre `aim_end` y `release`; `follow_through_angle_deg`, el máximo real desde `release` hasta el fin de la ventana.
- `elbow_drop` positivo = el codo baja.

**Piso de ruido** (`coach/scripts/noise_floor.py`, sale a `coach/baselines/noise_floor.json`):

- La toma del brazo quieto se corta en pseudo-ventanas del tamaño de una ventana de lanzamiento, con pseudo-fases en N/4, N/2, 3N/4 y N−1. Se evita el primer frame, que sale del filtro sin suavizar.
- Piso = 1,4826 × mediana(|valor − centro|); centro 0 para los tres desplazamientos y la mediana para los ángulos.
- `throw_duration_ms`: piso = 2 × el intervalo entre frames (~67 ms a 30 fps). La duración es la resta de dos instantes cuantizados a un frame; la dispersión medida (3–4 ms) no significa nada.
- **La toma de ruido dura 30 s, no 10 s.** Con 10 s el piso varía un 30–45 % entre tomas; con 30 s, un 15–22 %.

**Evidencia preliminar (no es ajuste).** Los 7 lanzamientos reales de la grabación informal: los 7 obtienen fases y pasan la compuerta de calidad.

| Métrica | Mediana | 1,4826 × MAD |
|---|---|---|
| `elbow_drift` | 0,065 | 0,023 |
| `trunk_drift` | 0,009 | 0,003 |
| `elbow_drop` | −0,002 | 0,016 |
| `elbow_min_angle_deg` | 40,8 | 1,2 |
| `follow_through_angle_deg` | 157,5 | 3,6 |
| `throw_duration_ms` | 297 | 4,4 |

- La duración ocupa 7–9 frames: toma valores de 33 en 33 ms (232, 297…). Cuidado con cualquier estadística sobre ella en la Tarea 11.
- Los dos picos de "brazo bajando" que obtienen fases dan `elbow_drift` > 0,55 y duración > 900 ms. No son lanzamientos; se arreglan en el detector (Step 3 de la Tarea 7), no aquí.

**Pendiente:** piso de ruido real (falta `tests/fixtures/noise/arm_still.jsonl`) y revalidar estas definiciones con el conjunto de ajuste.

## Visor en vivo

### 2026-12-05 — Segunda ventana para quien opera (cambio de alcance, Tarea 8b)

Meyer aprobó el 2026-12-05 un visor en vivo dentro de la app, en lugar de un script `live_view.py` aparte. La spec lo recoge en §2 (extras) y §11.

Decisiones:

- **Cerrado al arrancar; `V` lo abre y lo cierra.** Sin pedirlo, la app se comporta igual que antes, y con una sola pantalla el visor no tapa la ventana Coach. Coste si está mal: abrirlo al arrancar es una línea.
- **Pantalla.** Con dos pantallas y el panel en pantalla completa, va centrado en la que no usa el panel. Con una sola pantalla, o si el panel quedó en una ventana (`display_fallback`), va en la esquina superior izquierda de la pantalla principal. No hay clave nueva en `config.toml`.
- **Teclas y cierre.** Las teclas valen con cualquiera de las dos ventanas enfocada. Cerrar el visor con el botón de la ventana equivale a `V`; cerrar la ventana Coach equivale a `Q`.
- **Landmarks crudos.** Los números del visor no pasan por el One Euro: el filtro de las métricas se reinicia por ventana de lanzamiento (C2) y en vivo no hay ventana. Por eso tiemblan más que las métricas de un lanzamiento.
- **Número oculto si la articulación no se ve.** El ángulo del codo y la altura del codo se muestran como "—" cuando una articulación de la que dependen está por debajo de `quality.min_visibility` (C3).
- **Altura del codo** = (y del codo − y del hombro) ÷ brazo superior de ese frame; positivo = codo abajo, como `elbow_drop`.
- **Límite de fps.** `[viewer] max_fps = 0` dibuja cada frame de la cámara; con otro valor, el visor dibuja en promedio esos fps. Si con el visor abierto `perf_summary` baja de ~30 fps o `release_to_display_ms` empeora, se pone en 15 y se anota aquí.
- **Ayuda de teclas.** La app imprime las teclas en la terminal al arrancar y en `python -m coach --help`.
- **Foco y pantalla completa.** Al arrancar se fija `SDL_VIDEO_MINIMIZE_ON_FOCUS_LOSS=0` para que el panel en pantalla completa no se minimice cuando el visor o la terminal reciben el foco.

**Medición con cámara real (2026-12-05, sesión `20261205-090535`).** iPhone por Continuity Camera, una sola pantalla (panel en ventana), 9 min; visor abierto 5 min seguidos (9122 frames dibujados) con `max_fps = 0`.

| | fps (resúmenes de 5 s) | latencia de pose p50 | p95 |
|---|---|---|---|
| Visor abierto | 30,0 (mínimo 28,8, al abrir) | 12–19 ms | ≤ 29 ms |
| Visor cerrado | 30,0 (mínimo 28,2) | 11–13 ms | ≤ 30 ms |

- **Decisión:** `max_fps` se queda en 0. El visor no baja los fps ni sube la latencia de pose.
- **Lanzamientos:** 4, todos del detector automático, con el visor abierto. `release_to_display_ms` 521–556 ms: 500 ms son la espera `post_peak_s` del detector y 21–56 ms el cálculo y el dibujo, igual que sin visor (20–50 ms con `Espacio` en las sesiones del 2026-12-04).
- 0 excepciones. El aviso de SDL2 duplicado no dio problemas con dos ventanas.
- Los 4 lanzamientos fueron gestos de prueba frente al escritorio, no lanzamientos reales: el detector sigue con los umbrales iniciales (falta el Step 3 de la Tarea 7).

**Comprobado con cámara real (2026-12-05, sesión `20261205-092348`, una pantalla, 83 s).** 8 lanzamientos: 5 del detector automático y 3 con `Espacio`, uno de ellos con el visor abierto. El visor se cerró con el botón de la ventana (`viewer_closed` con `reason` `window_close`, 625 frames dibujados) y la app siguió hasta `Q`.

- Con `Espacio`, `release_to_display_ms` incluye el tiempo entre el pico del gesto y la tecla (626–1404 ms en esta sesión). La latencia del criterio 5 se mide con los disparos automáticos (521–556 ms).
- **Incidencia repetida:** ese día el iPhone volvió a no conectar (4 sesiones sin ningún frame, 08:55–09:01). Se arregló reiniciando la Mac, igual que el 2026-12-04.

**Pendiente de comprobar** (Meyer, con el proyector conectado): que el visor salga en la pantalla de la laptop y que el panel en pantalla completa no se minimice al hacer clic en el visor.

**Pendiente de código** (Tareas 11 y 12): resaltar en amarillo la articulación de la retro tras cada lanzamiento.

## Rulings de la implementación

- `load_config` devuelve el TOML sin resolver rutas; `resolve_path(config_path, value)` resuelve las relativas contra la carpeta del config.
- Motivo: `config_hash` no depende de la máquina y los logs no llevan rutas absolutas.

## Integración

### 2026-12-05 — Lectura de dardos de `scoring/` (plan, Tarea 9)

`coach/` lee `scoring/logs/current_session.json` y sigue el `darts.jsonl` que indica (`coach/src/coach/impacts.py`). Contrato: `docs/2026-12-03-formato-eventos-dardos.md`. Todo probado con archivos sintéticos y con `coach/scripts/fake_darts.py`; **falta la prueba con la app real de `scoring/`** (Tarea 14).

Decisiones tomadas al implementar (la spec §14 no las fijaba):

- **Se empareja por `detected_t_mono_ms`, no por la hora en que llega la línea.** Si `scoring/` escribe la línea tarde (por ejemplo, tras confirmar con Enter), el dardo sigue correspondiendo al lanzamiento cuya ventana contiene su `detected_t_mono_ms`.
- **Lanzamiento sin dardo.** Al vencer su ventana (`match_max_ms`) se escribe `throw_impact` con `impact: null` y `reason: "window_expired"`. Si después llega una línea tardía que sí cae en su ventana, se escribe otra línea `throw_impact` para el mismo lanzamiento. **Regla de lectura: la última línea `throw_impact` de un `throw_id` es la que vale.**
- **Dardo sin lanzamiento.** Un dardo sin usar pasa a `impact_unmatched` cuando su antigüedad supera `match_max_ms`. Hasta entonces espera, porque el lanzamiento se registra después de la suelta (0,5 s el automático, hasta 1,5 s con `Espacio`).
- **Dibujo del impacto (C4).** Solo se dibuja si el lanzamiento es el último registrado, la posición es `detected` o `clicked`, no han pasado más de `match_max_ms` desde la suelta y a ese lanzamiento no se le dibujó ya un impacto. En cualquier otro caso se registra (`drawn: false`) y el panel no cambia.
- **Deshacer.** `dart_undone` de un dardo emparejado escribe `throw_impact` con `impact: null` y `reason: "undone"`, sin tocar el panel; el lanzamiento queda abierto a otro dardo.
- **Jugador distinto.** `player_mismatch` se registra y el emparejamiento se mantiene.
- **Estado del lector** en `perf_summary.impacts_reader`: `no_pointer`, `no_file` o `following` (`off` si la app corre sin lector).
- **Líneas rechazadas.** Como mucho 20 `impact_line_rejected` por sondeo; el resto se cuenta en una línea `impact_lines_rejected_omitted`.

Limitaciones conocidas:

- **`scoring/` hoy anota los dardos con el teclado** (`position_source: "segment_center"`, `STATUS.md` del día 1). Esos dardos llegan fuera de la ventana y no tienen posición exacta: casi todos acabarán en `impact_unmatched`, y los que emparejen no cuentan para elegir los mejores tiros ni se dibujan (spec §14).
- **Lanzamientos muy seguidos.** Con la regla de la spec (cada lanzamiento toma el primer dardo sin usar de su ventana), si el dardo de un lanzamiento falta y el siguiente lanzamiento llega a menos de ~2,2 s, el dardo del segundo se asigna al primero. Se mide con la sesión de 15 tiros de la Tarea 14 (criterio 8). Alternativa si falla: asignar cada dardo al lanzamiento más reciente cuya ventana lo contiene.

**Probar sin `scoring/`** (con su app apagada; `scoring/logs/` está en `.gitignore`): en una terminal la app de `coach/`, y en otra `cd coach && PYTHONPATH=src .venv/bin/python scripts/fake_darts.py ../scoring/logs`. Teclas: `t` T20 cerca del centro, `s` S20 lejos, `m` fuera, `u` deshacer el último, `n` sesión nueva, `q` salir.

## Aceptación

No hay registro de la aceptación de `coach/` (Tarea 15 del plan). La integración con la `scoring/` real se hizo en `app/` en vez de en `coach/`; sus pruebas y pendientes están en `app/README.md`.
