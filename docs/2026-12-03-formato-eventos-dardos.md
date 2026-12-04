# Formato de eventos de dardos (`scoring/` → `coach/`)

Única unión entre las dos partes (regla S7 de `scoring/AGENTS.md`). `coach/` **no importa código de `scoring/`**: solo lee los archivos descritos aquí. Cambiar este formato requiere la aprobación de los dos y subir `schema_version`.

**Estado (2026-12-03):** el formato y las funciones que arman cada línea están implementados y probados (`scoring/src/dartscore/pipeline.py`, `eventlog.py`). La app que escribe los archivos durante la partida es la Tarea 6 del plan `docs/superpowers/plans/2026-12-03-scoring-dia1.md`; hasta que exista, los archivos no se crean.

## Cómo encontrar el archivo

1. Al arrancar, `scoring/` escribe un puntero fijo: **`scoring/logs/current_session.json`**
   ```json
   {"schema_version": 1, "session_id": "20261203-181500", "darts_path": "/ruta/absoluta/fdd_o26_Darts/scoring/logs/20261203-181500/darts.jsonl", "started_at": "2026-12-03T18:15:00-06:00"}
   ```
   Se reemplaza de forma atómica (temporal + renombrar): nunca se lee a medias. Si cambia `session_id`, empezó una sesión nueva.
2. `coach/` abre `darts_path` y lo sigue como un `tail -f`: lee las líneas nuevas cada pocos ms. Cada línea termina en `\n` y se escribe completa con `flush()`; una línea sin `\n` final todavía no está completa y se vuelve a leer después.
3. Latencia: la línea se escribe en el mismo ciclo del bucle en que se confirma el dardo (después de mostrarlo en pantalla), ~1 cuadro (≈33 ms).

`scoring/logs/` está en `.gitignore`: los archivos son locales y no se suben.

## Campos comunes (todas las líneas)

| Campo | Tipo | Significado |
|---|---|---|
| `schema_version` | int | Hoy `1`. |
| `session_id` | str | `YYYYMMDD-HHMMSS` del arranque de `scoring/`. |
| `ts` | str | ISO 8601 con zona, para leer. |
| `t_mono_ms` | int | Reloj monotónico (`time.monotonic_ns() // 1e6`). En la **misma Mac** es comparable entre procesos; entre dos computadoras no, ahí se usa `ts`. |
| `event` | str | Tipo de línea (abajo). |

## Eventos en `darts.jsonl`

### `dart_scored` — un dardo confirmado

```json
{"schema_version": 1, "session_id": "20261203-181500", "ts": "2026-12-03T18:16:02.412-06:00", "t_mono_ms": 812350, "event": "dart_scored", "throw_id": "20261203-181500-0001", "player": "jugador_1", "turn": 1, "dart_number": 1, "board_x_mm": 0.0, "board_y_mm": 103.0, "position_source": "segment_center", "sector": "T20", "segment": 20, "multiplier": 3, "points": 60, "remaining_after": 441, "bust": false, "checkout": false, "turn_over": false, "confidence": null, "origin": "manual", "detected_t_mono_ms": 812345}
```

| Campo | Tipo | Significado |
|---|---|---|
| `throw_id` | str | Id del lanzamiento. **Provisional:** `<session_id>-<nnnn>`, consecutivo por sesión. Pendiente acordar con `coach/` (abajo). |
| `player` | str | Alias (`jugador_1`, `jugador_2`, …). Nunca nombres reales. |
| `turn` | int | Ronda, empieza en 1; sube cuando termina el último jugador. |
| `dart_number` | int | 1–3 dentro del turno. |
| `board_x_mm`, `board_y_mm` | float o null | Dónde cayó, en mm desde el centro del bull; x a la derecha, y hacia arriba (el 20 está en +y). Dos decimales. `null` solo si fue fuera de la diana. |
| `position_source` | str | Qué tan exacta es la posición: `detected` (la cámara), `clicked` (clic del jugador sobre la imagen), `segment_center` (tecleado: centro del segmento, aproximado), `none` (fuera, sin posición). |
| `sector` | str | `T20`, `D16`, `S5`, `25`, `50` o `0`. |
| `segment` / `multiplier` | int | 0 (fuera), 1–20 o 25 (bull) / 0–3. |
| `points` | int | Puntos del dardo. |
| `remaining_after` | int | Lo que le queda al jugador tras el dardo (en bust, vuelve al inicio del turno). |
| `bust`, `checkout`, `turn_over` | bool | Se pasó / cerró la partida / terminó su turno. |
| `confidence` | float o null | 0–1 de la detección automática; `null` en manual. |
| `origin` | str | `auto` o `manual`. |
| `detected_t_mono_ms` | int | Momento (reloj monotónico) en que se detectó o tecleó el dardo; `t_mono_ms` es cuando se escribió. |

### `dart_undone` — se deshizo un dardo

El jugador corrigió (Backspace). `coach/` debe **descartar** el `dart_scored` con ese `throw_id`; si se vuelve a anotar, llega un `dart_scored` nuevo con otro `throw_id`.

```json
{"...comunes...": "", "event": "dart_undone", "throw_id": "20261203-181500-0001", "player": "jugador_1", "turn": 1, "dart_number": 1}
```

### Otros

| `event` | Campos extra |
|---|---|
| `game_started` | `players` (lista de alias), `start_score` |
| `turn_ended` | `player`, `turn`, `turn_points`, `remaining_after`, `bust` |
| `game_won` | `player`, `turn` |

`coach/` puede ignorar cualquier `event` que no conozca: se podrán agregar eventos nuevos sin romperlo.

## Pendiente de acordar entre los dos

1. **`throw_id`:** ¿lo genera `scoring/` (como hoy) y `coach/` empareja su lanzamiento por tiempo, o `coach/` detecta el lanzamiento primero y `scoring/` reutiliza su id? Con la misma Mac, emparejar por `t_mono_ms` es lo más simple.
2. **Reloj común:** si es la misma Mac, `t_mono_ms` sirve directamente. Si son dos, alinear con `ts` (NTP) o con un evento de sincronización.
3. **¿Misma computadora y proyector?** Si son dos Macs, `coach/` necesita acceso al archivo (carpeta compartida) o hay que replantear la unión, sin servidor (principio 3).
