# Reglas de `coach/` (seguimiento del cuerpo y retroalimentación)

Se suman a los principios comunes de `docs/2026-12-03-principios-arquitectura.md`. Solo aplican dentro de `coach/`.

Diseño: `docs/superpowers/specs/2026-12-03-ai-darts-coach-design.md` · Plan: `docs/superpowers/plans/2026-12-03-ai-darts-coach-mvp.md`

## C1. Logs de `coach/`

- `throws.jsonl`, un registro por lanzamiento: landmarks **crudos** de la ventana, ancho y alto del frame, timestamps de captura, `config_hash`, base usada, eventos y fases, confianzas, métricas, retro mostrada, `release_to_display_ms` y `trigger` (`auto` o `manual`).
- Modo grabación de desarrollo: `recording.jsonl` con los landmarks crudos de **todos** los frames, escritos en bloques de ~1 s desde un búfer. Nunca video.

## C2. Reproducibilidad

- Las métricas y la retro de un lanzamiento se calculan **solo con los frames de su ventana**; todo filtro (p. ej. One Euro) se reinicia al inicio de la ventana, también en vivo.
- `replay.py` sobre `throws.jsonl` debe dar métricas iguales (tolerancia 1e-9) y el mismo texto de retro.
- La reproducibilidad del detector se comprueba con `recording.jsonl`.

## C3. Degradación y métricas honestas

- Si una articulación necesaria está fuera de cuadro o por debajo del umbral de confianza, el sistema dice **"No pude evaluar este lanzamiento"** y registra el motivo. Nunca inventa una recomendación.
- No existe una técnica universalmente correcta. Cada observación es:
  1. **Desviación observable**: un hecho medido.
  2. **Inconsistencia**: variación respecto a los propios lanzamientos del jugador.
  3. **Error técnico**: solo con evidencia empírica; hoy ninguna métrica de una cámara 2D llega aquí.
- En el texto que ve el jugador no aparece la palabra "error" ni se presentan métricas como validadas científicamente.
- Una métrica solo genera mensaje si su desviación supera `noise_floor_multiplier × piso de ruido` (en `config.toml`), con el piso medido grabando el brazo quieto.

## C4. Retroalimentación que no estorba

- Se muestra **después** de soltar el dardo, nunca durante el gesto.
- Un solo mensaje de texto, grande y en posición fija, con como máximo 2 elementos secundarios estáticos.
- Nada aparece, se mueve ni parpadea junto a la diana entre el fin de una retro y el fin del siguiente lanzamiento.
- `Espacio` = disparo manual de respaldo ("acabo de lanzar").

## C5. Evaluación verificable

- **"Terminado" para un cambio en `coach/src`:** `pytest coach/tests` pasa y `replay.py` sobre los fixtures da 0 diferencias (o las diferencias se explican en el PR).
- Los cambios en detector, fases, métricas, base o retro se prueban con lanzamientos grabados antes de probarlos en vivo, y el PR incluye la evidencia (qué se esperaba mejorar, resultado antes/después). El código de pantalla y andamiaje no necesita esa evidencia.
