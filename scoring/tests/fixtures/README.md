# Casos fijos de la detección (`scoring/`)

Cada carpeta es un caso: `before.png` y `after.png` (recorte de la diana en color, PNG sin pérdida) y `case.json`:

```json
{"kind": "dart", "calibration_points_px": [[u, v], [u, v], [u, v], [u, v]], "expected_sector": "T20", "expected_tip_px": [u, v], "notes": "borde 20/1", "source_session": "20261206-..."}
```

- `kind`: `dart` (un dardo nuevo entre `before` y `after`), `no_dart` (cambió la luz o la proyección, sin dardo nuevo) o `takeout` (`before` = diana vacía, `after` = diana tras retirar los dardos).
- Los puntos de calibración y la punta van en píxeles **del recorte**, en el orden 20/5, 13/6, 17/3, 8/11.
- `expected_tip_px` puede ser `null`. Si el jugador corrigió con un clic sobre la punta, es ese clic.

## Cómo se crean

1. Jugar con `PYTHONPATH=src .venv/bin/python -m dartscore --camera 1 --capture`. Los recortes quedan en `logs/<sesión>/captures/` (ignorado por Git).
2. **Revisar cada recorte a ojo**: solo la diana, sin personas ni partes de personas (excepción de S5 a "sin imágenes").
3. Copiar los buenos aquí como `<sesión>-<nnnn>/`. Corregir `expected_sector` si hace falta, y nunca para que un caso pase (S5).
4. `PYTHONPATH=src .venv/bin/python -m dartscore.evaluate tests/fixtures --json tests/fixtures/baseline.json`

Sin límite de peso mientras se hacen pruebas (decisión de la persona, 2026-12-12; antes 25 MB y luego 50 MB). Los PNG se guardan recomprimidos sin pérdida.

`test_fixtures_regression.py` falla si un caso que pasaba en `baseline.json` deja de pasar.
