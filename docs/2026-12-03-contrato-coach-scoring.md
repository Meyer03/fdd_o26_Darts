# Contrato `coach/` ↔ `scoring/` — reemplazado

Fecha: 2026-12-03 · Estado: **reemplazado**

Este documento ya no está vigente. El contrato único entre las dos partes es:

**`docs/2026-12-03-formato-eventos-dardos.md`**, escrito por `scoring/` y adoptado por `coach/` el 2026-12-03.

## Qué se mantiene

- Ninguna parte importa código de la otra. `coach/` solo lee archivos.
- `coach/` empareja cada lanzamiento con su dardo por tiempo. Usa `detected_t_mono_ms` porque los dos procesos corren en la misma Mac, así que comparten el reloj monotónico.
- Si una de las dos partes no está corriendo, la otra sigue funcionando.

## Qué cambió frente a la versión anterior

| Antes | Ahora |
|---|---|
| `shared/impacts.jsonl` | `scoring/logs/current_session.json` → `darts_path` |
| `event: "impact"` | `event: "dart_scored"` y `dart_undone` |
| `t_wall_ms` | `detected_t_mono_ms` |
| `x_mm`, `y_mm` | `board_x_mm`, `board_y_mm` + `position_source` |
