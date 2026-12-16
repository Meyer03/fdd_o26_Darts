# App en vivo — plan de implementación

> Ejecución: nativa, en la misma sesión (elección de Meyer), con prueba que falla primero y una revisión independiente al final. Git y las instalaciones las hace Meyer; por ahora pidió **no** tocar GitHub.

**Objetivo:** modo en vivo en `app/`: después de cada dardo, el proyector muestra el brazo y dónde cayó. Las grabaciones siguen igual.
**Diseño:** `docs/superpowers/specs/2026-12-15-app-en-vivo-design.md`.

## Reglas globales

- Nada se modifica en `coach/` ni `scoring/`. De `coach/` se copian `capture.py` y el lector `DartFeed` de `impacts.py`, con nota de origen.
- Sin dependencias nuevas. Sin guardar imágenes: la vista previa vive en memoria y solo mientras se coloca la cámara.
- Solo el hilo principal toca la cámara, la pose y la ronda. El servidor le manda órdenes por la misma cola de los clips y publica una copia del estado.
- Umbrales en `app/config.toml`, secciones `[live]` y `[scoring]`.

## Piezas e interfaces

| Archivo | Qué produce |
|---|---|
| `capture.py`, `impacts.py` (copias) | `Capture.start/latest/alive/info/stop`; `DartFeed.poll() -> (dardos, deshechos, rechazos)` |
| `rounds.py` (puro, sin reloj) | `LiveRounds(mode, cfg)`: `add_throw(id, view, t_release_ms, now)`, `add_darts(impacts, now)`, `undo(ids, now)`, `tick(now) -> emparejados`, `drop_last(now)`, `set_hits(round_id, n)`, `snapshot(now, advise)` |
| `live.py` | `LiveFinder(cfg).add(frame) -> tiros nuevos`; `Live(...)`: `place(camera)`, `start(mode)`, `measure()`, `stop()`, `step()`, `view()` |
| `training.py` | `summarize(rondas)`, usada por los dos modos; una ronda sin marcar no cuenta |
| `service.py` | `command(nombre, **datos)`, `state()["live"]`; un clip no entra mientras hay vivo, ni al revés |
| `server.py` | `POST /api/live` con `{"do": "place" \| "start" \| "measure" \| "stop" \| "drop" \| "hits", ...}`; `GET /api/live/preview.jpg` |
| `web/phone.html`, `web/projector.html` | Elegir vivo o grabaciones, colocar la cámara, control de la ronda; brazo + diana + tres dardos |

## Reglas de la ronda (cada una con su prueba)

1. Un tiro se anuncia una vez, 500 ms después de su pico. Con las dos grabaciones reales: 3 de 3 y 12 de 12.
2. Dardo detectado de 100 a 2500 ms después de soltar → ese tiro; si hay dos posibles, el más reciente.
3. El dardo puede llegar antes que el tiro: espera 1500 ms. Si nadie lo reclama, llena el primer lugar vacío cuya ventana ya pasó; si no hay, ocupa un lugar nuevo ("No vi tu brazo").
4. Corrección en `scoring/` (deshacer y volver a anotar con la misma hora de detección) → vuelve a su lugar, aunque la ronda ya terminara.
5. Con 3 lugares ocupados, el siguiente tiro abre la ronda siguiente.
6. Aciertos: se cuentan con los sectores. Si a la ronda le falta algún dardo, la página pregunta los aciertos, también después.
7. Dardos anteriores al inicio del modo en vivo no cuentan (el archivo de `scoring/` puede venir de antes).
8. La rutina termina con la ronda 9 completa, 8 s después del último cambio, para alcanzar a ver el último tiro.

## Foco de revisión

1. `scoring/` se abre después, se cierra o se reinicia a media rutina.
2. La cámara del brazo se pierde y vuelve: la ronda sigue y no aparecen tiros falsos por el salto de tiempo.
3. Un gesto que no es tiro: se puede borrar sin perder la ronda.
4. Una excepción en un cuadro no cierra la app.
5. Cambiar entre vivo y grabaciones, o recargar cualquier página, en cualquier momento.

## Tareas

- [x] 1. `capture.py`, `impacts.py` y su prueba de formato con el documento de eventos.
- [x] 2. `LiveFinder` con las dos grabaciones.
- [x] 3. `rounds.py` y `summarize`.
- [x] 4. `Live`, `service.py` y `server.py`.
- [x] 5. Páginas, revisadas en el navegador.
- [ ] 6. Prueba con cámara real (falta: macOS pide permiso a Meyer) y dardos simulados; README; suite completa.
- [x] 7. Revisión independiente y una pasada de arreglos.
- [ ] 8. 🧍 Meyer: una ronda real y, con la versión de su compañero, una rutina completa.
