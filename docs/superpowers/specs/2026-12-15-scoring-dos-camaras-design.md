# Diseño — `scoring/` día 3: dos cámaras de la diana para más precisión

Fecha: 2026-12-15. Estado: aprobado en conversación con la persona (decisiones abajo). Plan: `docs/superpowers/plans/2026-12-15-scoring-dia3-dos-camaras.md`.

## 1. Por qué

Con una cámara, ~65 % de los dardos sale automático y correcto en partida (sesiones `20261212-192542` y `20261212-195041`). El cuello de botella está medido (`scoring/STATUS.md`): cuando la punta falla, queda **atrás**, hacia la aleta, de 7 a 92 mm. La diferencia de imagen no ve la punta de acero ni el barril, solo el cuerpo oscuro. Cinco hipótesis de una sola cámara (H3, H5–H8) no mejoraron: la heurística está en su techo con una imagen.

Una segunda cámara del otro lado da otra vista del mismo dardo. El programa decide dónde cayó **con las dos imágenes juntas**.

## 2. Meta y criterio de éxito

- **Meta:** ≥ 90 % de los dardos automáticos correctos en partida real. Se mide con `python -m dartscore.baseline`: % corregido a mano ≤ 10 %, en partidas de 501 que sumen ≥ 60 dardos, con proyector.
- Se cumple sin dardos falsos nuevos y sin perder el modo de una cámara.

## 3. Alcance

**Sí:**
- Abrir dos cámaras de la diana (cámara 1: iPhone por Continuity Camera; cámara 2: un teléfono con Iriun Webcam) y calibrar cada una con sus 4 clics.
- Ver las dos en la ventana, cambiar cuál está en grande y corregir con clic en cualquiera.
- Guardar pares de capturas (las dos vistas del mismo dardo) como casos fijos de pares.
- Medir sin tocar la app qué forma de combinar las dos vistas acierta más, y meter la ganadora a la app.
- Una herramienta para saber qué número tiene cada cámara (Iriun aparece con un índice que cambia).

**No (por ahora):**
- La interfaz para conectar también la cámara de `coach/`, y los features (rondas de entrenamiento, etc.). Van después, en su propio diseño, porque tocan la carpeta del compañero.
- Más de dos cámaras de la diana.
- Cambiar el formato de eventos de `docs/2026-12-03-formato-eventos-dardos.md` (D5). `board_x_mm` y `board_y_mm` ya sirven para el punto combinado. Los detalles de las dos cámaras van a `diagnostics.jsonl`.
- DeepDarts o cualquier modelo entrenado (decisión de la persona, 2026-12-14).
- Pendientes del día 2 (Tarea 16, las dos marcas de punta dudosas y los 6 detalles menores): siguen anotados en `STATUS.md` y en la bitácora, fuera de este diseño.

**Anti-meta:** que con dos cámaras salga peor que con una, o que la partida se detenga porque una cámara se cayó o se retrasó.

## 4. Reglas que se cambian (aviso de la persona: "son cambiables, solo avisa")

- **S2 de `scoring/AGENTS.md`:** "una sola cámara" pasa a "una o dos cámaras de la diana". Siguen igual: fijas durante la partida, ≤ ~40° respecto a la cara de la diana, fuera de la trayectoria y sin dardos pintados.
- **S5:** los casos fijos pueden ser **pares** (`scoring/tests/fixtures_pair/`), con la misma regla de privacidad: solo la diana, revisados a ojo. Los casos de una cámara (`scoring/tests/fixtures/`) no se tocan y su prueba de regresión sigue igual.
- **S6:** cada forma de combinar las vistas es una hipótesis. Se mide sobre los pares fijos **y** sobre todas las capturas de pares de las sesiones.

## 5. Montaje (lo hace la persona)

- Las dos cámaras de lado, a un ángulo parecido al actual (~32°), una de cada lado y **más arriba que el centro**: vistas desde la diana, entre las 10 y las 2 o entre las 11 y la 1. No tiene que ser exacto; cambia según el lugar.
- Por qué subidas: con las dos a la altura del centro (9 y 3), las dos vistas ven el dardo desde casi la misma dirección y no se pueden combinar bien.
- La app mide la **separación entre cámaras** al calibrar: el ángulo real, de 0° a 180°, entre los lados de la diana desde donde mira cada cámara. El lado de cada cámara sale de la perspectiva: la parte de la diana más cercana a la cámara se ve más grande (`camera_direction_deg`). A las 9 y a las 3 da ~180°; a las 10 y a las 2, ~120°. Si queda por debajo de `min_camera_separation_deg` (40°), las dos cámaras están del mismo lado y la app avisa.
- Aparte se registra el **ángulo entre las líneas del dardo** (`dart_lines_angle_deg`, de 0° a 90°): la dirección del diámetro más corto del óvalo de cada cámara. No avisa; sirve para elegir el método: con cámaras enfrentadas las líneas son casi paralelas (cerca de 0°), el cruce (`cross`) es impreciso y promediar las puntas (`mean`) puede ser mejor, porque cada cámara corre la punta hacia el lado contrario.
- *Corrección del 2026-12-15:* la primera versión medía la separación con el diámetro más corto, que no distingue izquierda de derecha; en la sesión `20261215-174606`, con cámaras enfrentadas (~153° reales), dio 6° y avisó por error.

## 6. Cómo decide con las dos imágenes

Por cada dardo hay hasta tres pistas, todas sobre la diana en mm (cada cámara las lleva a mm con su propia calibración):

1. **Punta de la cámara 1:** el "extremo angosto" de hoy (`tip.locate_tip`), llevado a mm.
2. **Punta de la cámara 2:** lo mismo con la otra cámara.
3. **Cruce:** cada cámara ve bien el eje del cuerpo del dardo. Ese eje, llevado a la diana con la homografía de su cámara, es una línea sobre la diana que pasa por la punta real, aunque la cámara no vea la punta (la punta está en el plano de la diana). El cruce de las dos líneas es la punta. Solo sirve si las líneas se cruzan con ángulo suficiente (`min_cross_deg`).

Formas de decidir (`[fusion] method`), todas implementadas y medidas:

| método | qué hace |
|---|---|
| `cam1` | solo la cámara 1, igual que hoy (control) |
| `best` | la punta de la cámara con mejor calidad (alargamiento) |
| `mean` | el punto medio de las dos puntas |
| `mean_agree` | el punto medio si las dos puntas están a ≤ `mean_max_spread_mm` (12 mm); si no, la cámara 1. Agregado tras la sesión `20261215-174606` |
| `cross` | el cruce si el ángulo alcanza; si no, `best` |
| `cross_checked` | el cruce si el ángulo alcanza y queda a ≤ `max_cross_shift_mm` de las dos puntas; si no, `best` |

- Si solo una cámara vio el dardo, se usa esa, en todos los métodos.
- **Verde o naranja:** si las dos cámaras vieron el dardo y sus puntas quedan a más de `agree_mm`, la confianza se baja bajo `confidence_low` y el dardo sale naranja para revisarlo. `agree_mm` se fija con los datos del paso 2.
- **Cuál gana no se adivina:** se elige con `evaluate_pair` sobre pares con la punta real marcada a mano en las dos vistas.

## 7. Cuándo se mira cada cámara

- La **cámara 1 manda el ritmo**, con el vigilante de hoy (`watcher.BoardWatcher`): espera a que esté quieta, detecta el dardo, el retiro y la proyección, y recuerda los dardos clavados. Así no se reescribe lo que ya funciona.
- La **cámara 2 acompaña:** guarda su propia referencia. Cuando la cámara 1 detecta un dardo, se espera a que la cámara 2 también esté quieta (Iriun va por Wi-Fi y puede llegar con retraso), como mucho `pair_wait_s`. Luego se analiza el par antes/después de la cámara 2 con la misma función `analyze_change`. Cada vez que la cámara 1 renueva su referencia, la cámara 2 también.
- **Si la cámara 2 no está, no está calibrada, se cae o no se aquieta a tiempo:** el dardo sale solo con la cámara 1 y se avisa en pantalla si la cámara se perdió. La partida nunca se detiene (S4).
- **Limitación aceptada:** si la cámara 1 no ve un dardo (tapado por otro) y la cámara 2 sí, se pierde y se anota a mano. Se mide en las sesiones; si pesa, se ataca después.

## 8. Lo que ve y hace la persona

```
┌───────────────────┬───────────────────┬──────────────┐
│  cámara 1         │  cámara 2         │  marcador     │
│  (solo la diana,  │  (solo la diana,  │               │
│   anillos y       │   anillos y       │  cam 1: ok…   │
│   dardos)         │   dardos)         │  cam 2: ok…   │
└───────────────────┴───────────────────┴──────────────┘
```

- **Las dos cámaras se ven al mismo tiempo, lado a lado** (pedido de la persona, 2026-12-15).
- Cada vista muestra **solo la diana** (recortada hasta el anillo centinela, 280 mm, con un margen), para que se vea casi del tamaño de hoy aunque cada vista tenga la mitad del ancho. Una cámara sin calibrar muestra su cuadro completo para poder dar los clics. Esta es una decisión del agente: con el cuadro completo, la diana quedaría a ~130 px y no se podría corregir con clic.
- Los dardos detectados se dibujan en las dos vistas, cada una con su calibración.
- `K` empieza a calibrar, **una cámara a la vez**: primero la cámara 1, que se ve sola, completa y con todo el ancho; al cuarto clic sigue sola la cámara 2. Las teclas `1` y `2` calibran solo esa cámara; `Esc` cancela lo que falta (lo guardado se queda). Hay una lupa ×6 junto al cursor y un dibujo de la diana que marca el cruce que sigue. *Cambio del 2026-12-15, pedido tras usarla:* antes las dos vistas se veían a la vez, muy pequeñas, y el primer clic elegía la cámara.
- Un clic en cualquiera de las dos vistas corrige el dardo, por la misma tubería de siempre.
- Con una sola cámara, la pantalla es la de hoy.
- El panel muestra, por cámara: resolución y estado, tamaño de la diana, ángulo, y la separación entre cámaras.
- Arranque: `PYTHONPATH=src .venv/bin/python -m dartscore --camera 1 --camera2 <n> --capture`. Sin `--camera2` (ni `[camera_2]` en `settings.local.toml`), la app es la de hoy.
- `python -m dartscore.cameras` abre los índices 0–5, dice cuáles responden y con qué resolución, y guarda una foto de cada uno en `logs/cameras/` para reconocer cuál es cuál.

## 9. Restricciones

- Python 3.12, OpenCV 4.14, numpy y pytest, sin dependencias nuevas. Iriun Webcam la instala la persona en la Mac y en el teléfono.
- Iriun usa la red local, no internet: respeta el principio de ejecución sin red.
- Todo lo que decide es función pura con pruebas (S3). La lógica no depende de la cámara ni de la ventana (principio de Docker al final).
- Hilos: un hilo de captura por cámara con su buzón de 1. Todo lo demás en el hilo principal (principio 6).
- Umbrales nuevos en `config.toml [fusion]`, que se pueden sobrescribir en `settings.local.toml [fusion]`. Calibración de la cámara 2 en `settings.local.toml [calibration_2]`, y su índice en `[camera_2] index`.
- Rendimiento: medir en la M1 con las dos cámaras: fps de cada una ≥ 15 y `detect_ms_p95`.
- La persona ejecuta todos los comandos de Git, sin atribución a Claude.

## 10. Enfoques considerados

- **A. Cruce de las dos líneas del dardo:** ataca la falla medida, porque no necesita ver la punta. Sensible a errores del ángulo del eje si las cámaras quedan casi del mismo lado.
- **B. Elegir la mejor de las dos puntas o promediarlas:** lo más simple, pero las dos puntas fallan igual (atrás, hacia la aleta). Promediar solo divide el error.
- **Descartado: punta en 3D emparejando puntos de las dos imágenes.** Necesita ver la punta en ambas, que es justo lo que falla.
- **Elegido por la persona:** "B, pero que se tome la decisión con las dos imágenes para la mayor precisión posible". Se implementan las pistas de A y B y gana la que mejor mida en los mismos lanzamientos (sección 6).

## 11. Riesgos a revisar en la primera prueba

- Resolución real de Iriun: se ve en `camera_opened`. Hace falta que la diana mida ≥ 400 px de lado corto, el criterio del día 1.
- Que Iriun no ponga ninguna marca sobre la imagen de la diana. Si la pusiera, el anillo centinela la tomaría como proyección.
- El retraso de Iriun frente al iPhone: se mide como `waited_ms` en `dart_pair`.
- Los índices de las cámaras cambian al reconectar: por eso existe `dartscore.cameras`.

## 12. Lo que queda al constructor

- Cómo se dibuja la vista pequeña y el panel, dentro de lo descrito en la sección 8.
- Los valores iniciales de `[fusion]` están en el plan. `agree_mm` y el método final salen de la medición, no del constructor.
