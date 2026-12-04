# Decisiones de coach/

Registro de decisiones, mediciones y ajustes de `coach/` durante la implementación del MVP.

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

(pendiente)

## Rulings de la implementación

- `load_config` devuelve el TOML sin resolver rutas; `resolve_path(config_path, value)` resuelve las relativas contra la carpeta del config.
- Motivo: `config_hash` no depende de la máquina y los logs no llevan rutas absolutas.

## Integración

(pendiente)

## Aceptación

(pendiente)
