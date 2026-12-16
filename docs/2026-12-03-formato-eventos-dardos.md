# Formato de eventos de dardos (`scoring/` → `coach/` y `app/`)

Única unión entre las partes (regla S7 de `scoring/AGENTS.md`). `coach/` y `app/` **no importan código de `scoring/`**: solo leen los archivos descritos aquí (`app/` lee además lo de la sección "Qué más lee `app/`"). Cambiar este formato requiere la aprobación de los dos y subir `schema_version`.

**Estado (2026-12-16):** implementado y en uso. La app de `scoring/` escribe estos archivos en cada partida (`pipeline.py`, `eventlog.py`, `controller.py`), y `app/` los lee en vivo. `schema_version` sigue en `1`: el formato no cambió desde el día 1, tampoco con dos cámaras.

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
| `throw_id` | str | Id del dardo: `<session_id>-<nnnn>`, consecutivo por sesión. Lo genera `scoring/`; `coach/` y `app/` emparejan cada dardo con su lanzamiento por `detected_t_mono_ms`. |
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

El jugador corrigió (Backspace, o un dardo anterior del turno que se reemplazó: entonces los siguientes se deshacen y se vuelven a anotar con `throw_id` nuevo, conservando `detected_t_mono_ms`). Quien lee debe **descartar** el `dart_scored` con ese `throw_id`; si se vuelve a anotar, llega un `dart_scored` nuevo con otro `throw_id`.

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

## Acordado

1. **`throw_id`:** lo genera `scoring/`; el lado del lanzamiento empareja por `detected_t_mono_ms` (ver `docs/2026-12-03-contrato-coach-scoring.md`).
2. **Reloj común:** todo corre en la misma Mac, así que `t_mono_ms` y `detected_t_mono_ms` se comparan directamente.
3. **Misma computadora y proyector:** sí. `app/` abre `scoring/` en otro proceso de la misma Mac y maneja el proyector.

## Qué más lee `app/`

Fuera de este formato, y sin garantía de que no cambie, `app/` lee de `scoring/`:

- En `scoring/logs/<session_id>/diagnostics.jsonl`: los eventos `takeout`, `collection_started` y `collection_ended` (para saber que sacaron los dardos) y si la última línea es `shutdown`.
- En `scoring/settings.local.toml`: `saved_at` de cada calibración.

Si `scoring/` cambia esos eventos o campos, avisa a `app/`: no se rompe nada, pero se pierden los avisos y la ronda se cierra con **Siguiente ronda**.
