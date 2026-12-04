# Contrato `coach/` ↔ `scoring/`

Fecha: 2026-12-03 · Estado: propuesta, la acuerdan Meyer y su compañero · Versión del esquema: 1

Este es el **único** punto de contacto entre las dos partes. Ninguna importa código de la otra; cada una puede desarrollarse, probarse y fallar sin romper a la otra.

## 1. Canal

- Archivo JSONL de solo-añadir: `shared/impacts.jsonl` en la raíz del repo (la ruta es configurable en cada parte). `shared/` está en `.gitignore`.
- **Escribe:** `scoring/`. Una línea por dardo detectado, con `flush()` tras cada línea. Nunca reescribe ni borra líneas.
- **Lee:** `coach/`. Sondea el archivo cada 100 ms y lee solo las líneas nuevas. Ignora las líneas incompletas o que no sean JSON válido y las anota en su `diagnostics.jsonl`.
- **Demo:** los dos procesos corren en la laptop del proyector. Comparten disco y reloj, así que no hace falta red ni sincronizar relojes.
- **Desarrollo:** cada quien trabaja en su laptop. `coach/` simula impactos con `coach/scripts/fake_impacts.py`; `scoring/` puede comprobar su salida con cualquier lector de JSONL.

## 2. Registro de impacto

```json
{"schema_version": 1, "event": "impact", "impact_id": "s-0007",
 "t_wall_ms": 1764800000123, "x_mm": -12.5, "y_mm": 40.0,
 "segment": "T20", "score": 60, "confidence": 0.93, "trigger": "auto"}
```

| Campo | Tipo | Significado |
|---|---|---|
| `schema_version` | int | `1`. Si cambia el formato, se sube el número y se avisa en el PR |
| `event` | str | `"impact"` (otros eventos de `scoring/` se ignoran en `coach/`) |
| `impact_id` | str | Único dentro de la sesión de `scoring/` |
| `t_wall_ms` | int | Hora de pared (epoch en ms, `time.time_ns()//1_000_000`) en la que `scoring/` **detectó** el dardo |
| `x_mm`, `y_mm` | float \| null | Posición en la diana en mm. Origen en el centro del bull, +x a la derecha y +y hacia arriba, vistos de frente. `null` si solo se conoce el puntaje |
| `segment` | str | `"BULL"`, `"25"`, `"T20"`, `"D20"`, `"S20"`, …, `"MISS"` |
| `score` | int | Puntos del dardo |
| `confidence` | float | 0–1 |
| `trigger` | str | `"auto"` o `"manual"` (puntaje corregido a mano) |

Sin `NaN` ni `inf`: se escriben como `null`.

## 3. Emparejamiento (lo hace `coach/`)

- A cada lanzamiento le corresponde el **primer impacto no usado** con `t_wall_ms` en `[t_wall_release_ms + 100, t_wall_release_ms + 2500]`. La ventana es configurable en `coach/config.toml`.
- Si no llega ninguno, el lanzamiento queda con `impact: null`.
- Los impactos que no caen en ninguna ventana se registran en `coach/` como `impact_unmatched`.
- `scoring/` no necesita saber nada de los lanzamientos.

## 4. Qué hace `coach/` con el impacto

- Calcula la distancia al objetivo de la sesión (`bull` = (0, 0); `T20` y `T19` = centro de su triple según las medidas del reglamento, radio medio 103 mm).
- Elige como referencia los lanzamientos que cayeron más cerca y dibuja el impacto en su mini-diana.
- Si `x_mm`/`y_mm` son `null`, usa el impacto solo para el registro, no para elegir la referencia.

## 5. Responsabilidades

| | `scoring/` | `coach/` |
|---|---|---|
| Detectar el dardo y calcular el puntaje | ✔ | |
| Escribir `impacts.jsonl` según §2 | ✔ | |
| Leer, validar y emparejar | | ✔ |
| Funcionar si la otra parte no está corriendo | ✔ | ✔ (sin mini-diana; referencia por marcas o tiro típico) |

## 6. Prueba de integración (día 3, mañana)

1. Arrancar `scoring/` y `coach/` en la laptop del proyector con la misma ruta de `impacts.jsonl`.
2. Lanzar 15 dardos.
3. Contar a mano: ≥ 90 % de los lanzamientos con impacto emparejado y 0 emparejados con el lanzamiento equivocado.
4. Revisar `throws.jsonl` (campo `impact`) y los `impact_unmatched` de `coach/logs/<sesión>/diagnostics.jsonl`.
