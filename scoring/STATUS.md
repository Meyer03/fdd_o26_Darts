# Estado de scoring/

Plan vigente: `docs/superpowers/plans/2026-12-03-scoring-dia1.md`
Formato de eventos para `coach/`: `docs/2026-12-03-formato-eventos-dardos.md`

## Día 1 — 2026-12-03 (cerrado)

**Funciona:**
- App usable: ventana con la cámara del iPhone (Continuity Camera, `--camera 1`) y marcador de 501 para 1–8 jugadores.
- Captura de dardos por teclado (`T20`, `D16`, `5`, `25`, `50`, `0`…), rechazo de texto inválido, deshacer con la tecla de borrar, partida nueva (`N`) y salida con Esc ×2.
- Reglas de 501: 3 dardos por turno, bust (pasarse, quedar en 1, llegar a 0 sin doble) y cierre con doble, incluido el bull de 50.
- Calibración por 4 clics (`K`) con homografía, guardada en `settings.local.toml` (local, ignorado por Git). Los anillos y sectores se dibujan alineados sobre la diana real.
- Al calibrar se miden el ángulo de la cámara y los píxeles de la diana, con aviso si pasa de 40°.
- Logs JSONL: `scoring/logs/<session_id>/diagnostics.jsonl` y `darts.jsonl`, más el puntero `scoring/logs/current_session.json` para `coach/`.

**No funciona / no verificado:**
- Las partidas se simularon por teclado: no se lanzaron dardos reales, porque la diana todavía no está colgada a la altura reglamentaria.
- En las partidas simuladas no ocurrió ningún bust. El bust solo está cubierto por las pruebas automáticas.
- La detección automática de dardos todavía no existe (día 2).

**Falta:**
- Partida con dardos reales cuando la diana esté colgada.
- Día 2: detección por cambio de imagen, ubicación de la punta por geometría, detección del retiro de dardos y cambio de turno, propuesta automática con confirmación por Enter y casos de prueba fijos.
- Recomendación de posición de cámara en la app (semáforo tras calibrar y ayuda con `H`), al final del día 2 o en el día 3.
- Acordar con `coach/`: `throw_id`, reloj común y si se comparte computadora y proyector.

**Evidencia:**
- Pruebas: `pytest scoring/tests` → 106 passed.
- Cámara: iPhone 13 Pro Max por Continuity Camera, 1920×1080 reales, Center Stage apagado.
- Calibración en el montaje provisional: diana de 530 px en su lado corto, ángulo de 25°. Pasa el criterio de ≥400 px, así que no hace falta zoom para el día 2. La estimación desde la posición D1 era de ~210 px.
- Partidas simuladas por teclado: 2 completas con ganador (sesiones `20261203-213200` y `20261203-214158`): 49 dardos anotados, 4 deshechos, 0 `frame_error` en `diagnostics.jsonl`. Hubo además 4 sesiones de prueba de arranque y cámara.
- Dardos corregidos a mano: no aplica todavía, porque todo es manual. La línea base empieza el día 2.
- Nota de Git: el commit `ec5b8ab` (registro JSONL y tubería) quedó con el mensaje del commit de reglas de 501 por error. No se reescribió porque ya estaba subido.
