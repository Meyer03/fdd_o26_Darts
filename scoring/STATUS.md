# Estado de scoring/

Último plan: `docs/superpowers/plans/2026-12-15-scoring-dia3-dos-camaras.md` (diseño: `docs/superpowers/specs/2026-12-15-scoring-dos-camaras-design.md`; día 2: `docs/superpowers/plans/2026-12-06-scoring-dia2.md`; día 1: `docs/superpowers/plans/2026-12-03-scoring-dia1.md`)
Formato de eventos para `coach/` y `app/`: `docs/2026-12-03-formato-eventos-dardos.md`

**Entrega final:** `app/` abre esta app en otro proceso (sin importarla ni cambiarla) y lee sus dardos. Ver `app/README.md`.

## Día 3 — 2026-12-15: dos cámaras (cerrado; falta medir en la M1)

Pruebas: `pytest tests` → 289 (285 al cerrar el día; +4 de la revisión final). Casos fijos de una cámara sin cambios: dardos 15/28 (53.6 %), 0 falsos.

**Funciona:**
- Dos cámaras a la vez: cámara 1 (detecta y marca el ritmo) y cámara 2 (`--camera2 N` o `[camera_2] index`). `python -m dartscore.cameras` dice qué índice tiene cada cámara. Sin `--camera2`, todo queda como el día 2.
- Calibración por cámara (`[calibration]` y `[calibration_2]`). `K` calibra una cámara a la vez: primero la 1, sola, completa y en grande, y al 4.º clic sigue la 2. `1`/`2` eligen cuál; `Esc` cancela lo que falta. Tiene una lupa ×6 junto al cursor y una guía del cruce que sigue (pedido de la persona tras usar la versión con las dos vistas pequeñas).
- Separación real entre cámaras (0–180°, por perspectiva: el lado más cercano se ve más grande). Avisa si queda por debajo de 40° (mismo lado). La primera versión no distinguía izquierda de derecha: con cámaras enfrentadas daba 6° en vez de 153°.
- Durante la partida, las dos vistas van lado a lado y recortadas a la diana. El clic de corrección funciona en cualquiera de las dos.
- La cámara 2 acompaña a la 1: tras cada dardo espera a que se aquiete (≤ `pair_wait_s` = 0.6 s) y se analiza con la misma heurística. Diag `dart_pair`.
- **Decisión con las dos cámaras en vivo** (`[fusion] method = "mean_agree"`): si las dos puntas quedan a ≤ 12 mm se usa el punto medio; si no, la cámara 1. Si quedan a más de `agree_mm` = 25 mm, el dardo sale naranja para revisarlo. Si la cámara 2 se pierde o no vio el dardo, se usa la cámara 1 y aparece el aviso "Camara 2 perdida". `dart_detected` lleva `fusion_method`, `fusion_source`, `spread_mm`, `cross_deg` y `camera2_kind`.
- Herramientas: `--capture` guarda pares en `captures_pair/`; `python -m dartscore.label_tips <raíz> --pairs` marca la punta real en las dos vistas; `python -m dartscore.evaluate_pair <raíz>` compara todos los métodos.
- El formato de eventos para `coach/` no cambió.
- Revisión final (commit `c6be57e`, PR #17): un dardo que la cámara 2 todavía no resolvía ya no se anota en otra partida (`N`) ni en el turno siguiente (`R`), y al reconectar una cámara se revisa que su resolución coincida con su calibración (la 2 se desactiva; la 1 avisa). 4 pruebas nuevas.

**Medición de métodos** (sesión `20261215-174606`, 8 pares con la punta real marcada en las dos vistas):

| método | aciertos | error de la punta (mediana / p90) |
|---|---|---|
| cam1 (como el día 2) | 7/8 | 6.0 / 9.5 mm |
| **mean_agree** (elegido) | 7/8 | **4.4 / 8.6 mm** |
| mean | 6/8 | 6.8 / 12.3 mm |
| cross / cross_checked | 7/8 (= best: líneas a 1–19°, bajo el mínimo de 25°) | 6.0 / 9.5 mm |
| solo cámara 2 | 4/8 | 8.4 / 25.5 mm |

- Sobre los 23 pares de `20261215-183027` (sin puntas marcadas), `mean_agree` coincide con lo anotado en 22/23. El que cambia es un D18 en el borde exterior del doble que pasaría a 0; no se sabe cuál es el correcto.
- El cruce de líneas no sirve con cámaras enfrentadas (las líneas salen casi paralelas). Con cámaras a las 10 y a las 2 habría que medirlo de nuevo.

**Partidas (Intel, con `method = cam1`, antes de conectar la fusión):**
- `20261215-183027`: 30 dardos, 26 automáticos y 4 a mano (13.3 %, `dartscore.baseline`). De los 4: 2 dardos pegados a otro que no se detectaron (T1, T14) y 2 ceros de dardos fuera de la diana. Sin contar los que cayeron fuera, 2 de 28 a mano (7 %). La persona no corrigió ningún automático, pero no se marcaron las puntas: el ~92 % de automáticos correctos supone que los revisó en pantalla.
- `20261215-174606`: 9 dardos, 7 automáticos, 1 corregido (S18 → S1).
- Hay 2 ceros más en `183027` que vienen de no pulsar `R` entre los turnos 5 y 6: al recoger, el retiro automático llenó el turno con fallos.

**Rendimiento (Intel, `20261215-183027`):** cámara 1 ~8 fps, cámara 2 ~5.6 fps, bucle ~8 fps (p50 113 ms), `detect_ms_p95` 38 ms, análisis al aquietarse ~240 ms por dardo, espera de la cámara 2 `waited_ms` p50 397 ms (máx. 649). La cámara 2 vio el dardo en 18/23; `not_quiet` 3, `projection` 1, `too_big` 1.
- Iriun abre a 1280×720 y pasa a 1920×1080 a los pocos segundos. Si la calibración guardada es de 1080p, la cámara 2 se desactiva al arrancar y hay que pulsar `K` (aviso "La calibracion de la camara 2 es de otra resolucion"). La persona decidió dejarlo así.
- Separación usada: 152–168°, cámaras enfrentadas, una de cada lado y a la altura del centro.

**No funciona / falta:**
- No se ha medido en la M1 (8 GB).
- Las dos calibraciones no coinciden entre sí: el mismo punto marcado en las dos vistas queda a 3–11 mm, siempre en la misma dirección. Limita lo que puede ganar la fusión. La lupa debería ayudar; falta medirlo con puntas marcadas.
- Los dardos pegados a otro siguen sin detectarse (falla conocida desde el día 1).
- `mean_agree` y los 12 mm salieron de solo 8 dardos con verdad. Falta una sesión de unos 30 dardos con `label_tips --pairs` para confirmarlo.
- No hay casos fijos de pares en `tests/fixtures_pair/` (Tarea 7 del plan): los pares viven en `logs/`.

## Día 2 — 2026-12-06 (cerrado; los casos fijos salieron de varias sesiones reales, no de una sola de ≥ 40 dardos)

**Funciona (en pruebas y en una primera prueba corta con la cámara):**
- Detección automática conectada a la app (Tareas 1–8 del plan): recorte de la diana, vigilante de cuadros quietos, análisis del cambio, punta por "extremo angosto" y propuesta con confianza y alternativa del borde.
- El dardo detectado se anota al instante con `origin="auto"`. En pantalla lleva un círculo y su sector: verde si es seguro, naranja si hay que revisarlo y amarillo si está seleccionado.
- Correcciones por la misma tubería: Enter confirma; teclear un sector, hacer clic cerca del dardo o pulsar `A` (alternativa) lo reemplaza; `Tab` elige otro dardo del turno. Corregir el dardo 1 re-aplica los siguientes.
- Retiro automático: completa el turno con fallos si cayeron menos de 3 dardos.
- Recolección con `R` (idea de la persona tras ver dardos fantasma al ir a quitar los dardos): el primer `R` cierra el turno y pausa la detección; el segundo la reanuda tomando la diana actual como vacía. `N` y `K` también la terminan. Diagnostics `collection_started` y `collection_ended`. Sin probar con la cámara.
- Umbrales en `config.toml [detection]`, que se pueden sobrescribir en `settings.local.toml [detection]`. Los valores efectivos quedan en `startup`.
- Diagnostics nuevos: `detector_ready`, `dart_detected`, `detection_rejected`, `takeout_detected`, `watcher_reset`, `dart_confirmed`, `takeout`, y `perf_summary.detect_ms_p50/p95`.
- Herramientas de medición: `python -m dartscore.baseline` (% corregido a mano por partida), `python -m dartscore.evaluate tests/fixtures`, captura con `--capture` y prueba de regresión de casos fijos.
- El formato de eventos no cambió (D5).

- H4, anillo centinela (hipótesis: los dardos falsos con proyector vienen de la marca de agua de MadMapper Demo, que entra por el borde de la diana): si se aclara más del 0.5 % del anillo de 230–280 mm (`sentinel_max_frac`), el cambio se rechaza como `projection`. Solo cuenta lo que se aclaró: la aleta oscura de un dardo cerca del borde y el canto de la diana caen en el anillo por la perspectiva (lo atrapó la prueba de casos fijos con 0086 y 0087).
  - Casos fijos, antes → después: dardos 7/9 → 7/9 (77.8 %), falsos dardos 4/4 → 2/4 (100 % → 50 %), sin regresiones.
  - Capturas de las dos sesiones con proyector (`20261206-211337` y `20261206-212445`): los 6 "0" fantasma pasan a `projection` y los 7 dardos reales se conservan.
  - Costo: el análisis al aquietarse pasa de ~63 a ~78 ms en la Intel (una vez por dardo). Si un dardo cae mientras la marca de agua está en el anillo, se pierde (se corrige a mano).
- Prueba con fondo negro proyectado (sesión `20261206-212445`, 522 px, 34.6°): los dardos reales salieron bien; los falsos eran la marca de agua. Con una diana proyectada encima (sesión `20261206-211337`) fue peor: 4 de 7 a mano.

- Área mínima de un dardo: de 80 a 300 mm² (`min_dart_area_mm2`). Hipótesis: los dardos fantasma son manchas chicas (un dardo ya clavado que se mueve, la sombra de la mano); en todas las sesiones reales medían 82–262 mm² y los dardos reales detectados bien ≥ 321 mm².
  - Casos fijos, antes → después: dardos 7/9 → 7/9, falsos dardos 2/4 → 0/4.
  - Todas las capturas reales: 9 fantasmas desaparecen. El 20 tapado (0088, 246 mm²) pasa de anotarse mal (0) a no verse; en los dos casos se corrige a mano.
  - Pruebas cambiadas (justificar en el PR, S5): `test_persistent_big_change_rebaselines_without_dart` usa letras proyectadas del tamaño de un dardo (las de 90 mm² ya cuentan como ruido); `test_dark_flight_reaching_sentinel_ring_is_still_dart` usa un dardo con casi todo el cuerpo dentro del disco (antes medía 90 mm², irreal). La segunda se comprobó contra la versión vieja de H4: sigue fallando con ella.
- Prueba con la maqueta negra (sesión `20261212-190544`, cámara a 37.5–38.8°): de 19 dardos, 5 correctos, 6 con la punta mal ubicada (2 tomaron la aleta como punta), 4 fantasmas y 4 no vistos. La marca de agua se rechazó 6 veces, sin fantasmas. Peor que a 33° sin proyector: la cámara está más de lado.

- Prueba con la cámara a 31.9° y área mínima de 300 (sesión `20261212-192542`, 595 px): 18 dardos, 12 correctos, 0 fantasmas, 0 no vistos, 6 mal ubicados. En 4 de los 6 se tomó la aleta como punta (la aleta queda siempre a la derecha o arriba a la derecha: la cámara está a la izquierda); los otros 2 cayeron en el vecino. Es la evidencia para H3 (dirección del dardo).
- Casos fijos de esa sesión: los 4 de aleta y 2 controles, 0008 (S2) y 0011 (S4); son los que H3 rompía, y reemplazaron a 0017 y 0020. Quedaron fuera por peso 0003, 0006, 0007, 0013, 0017 y 0020 (en `logs/_excluded_fixtures/`). Línea base: 21 casos, dardos 9/15 (60 %), 48.7 MB.

- H3 descartada (dirección del dardo calculada de la calibración: el lado de la diana más cercano a la cámara se ve más grande, y la aleta queda corrida alejándose de él). Si el eje del dardo apunta hacia esa dirección (|cos| ≥ 0.3), la punta es el extremo del lado de la cámara.
  - Casos fijos: dardos 9/15 → 11/15 (arregló 0012 y 0015, dos de aleta tomada como punta).
  - Pero en todas las capturas de la sesión `20261212-192542` también rompió 0008 (S2 → S19) y 0011 (S4 → S18), dos dardos que estaban bien y no entraron a los casos fijos por peso: balance neto 0. En esos dos el dardo entró inclinado y su aleta no quedó del lado esperado.
  - Usarla solo para desempatar, cuando los extremos tienen ancho parecido (como decía el plan), tampoco sirve: los anchos relativos de los que arregla (1.11, 1.33) y de los que rompe (1.02, 1.19) se mezclan.
  - Se deshizo el código. Lección: los casos fijos deben incluir controles que salieron bien; con el límite de peso quedaron fuera justo los que H3 rompía.
  - De los 4 casos de aleta que no arregla ninguna regla de extremo: en 0005 solo cambió la aleta (el cuerpo, oscuro sobre sector oscuro, no aparece) y en 0009 el componente une dos cosas en V. Son problemas de segmentación.

- Prueba `20261212-195041` (31.9°, 625 px, proyector con fondo negro, código sin H3): 24 dardos, 13 automáticos correctos, 5 mal ubicados, 6 sin detección automática.
  - De los 6: los 3 de la tanda 7 se lanzaron con la recolección todavía en pausa (R a las 19:57:58, segunda R hasta las 19:58:58), uno fue fuera de la diana (0) y 2 (S18, D13) no dejaron ningún evento ni rechazo.
  - Los 5 mal ubicados: 3 en el sector vecino (en uno la alternativa era la correcta), 1 triple por simple y 1 con la punta lejos del dardo.
  - Proyección: 3 rechazos `projection` y 0 dardos falsos. fps ≈ 16, detect p95 ≤ 23 ms.
  - En ese momento no se agregaron casos fijos por el límite de 50 MB, que después se quitó.

- Casos fijos ampliados sin límite de peso (2026-12-12): volvieron 0003, 0006, 0007, 0013, 0017 y 0020 de `20261212-192542` y entraron los 5 errores de `20261212-195041` (0008 S7, 0013 S15, 0014 S6, 0020 S3, 0022 S5). Fueron 11 recortes revisados a ojo, sin personas.
  - Línea base regenerada: 32 casos, dardos 13/26 (50 %), triples y dobles 1/1, 0 falsos, 93.5 MB.
  - El 50 % no es la exactitud real del juego: los casos se eligieron a propósito con muchos errores. Sirve para comparar antes y después, no como tasa de acierto.

- H5 descartada (adelantar la punta 1.5 mm sobre el eje del dardo, porque la punta de acero es más delgada que el umbral). Se implementó con pruebas.
  - Casos fijos: dardos 13/26 → 16/26 (arregló 3 del sector vecino, sin romper ninguno).
  - En las demás capturas reales rompió 5 dardos que estaban bien, 2 confirmados con Enter (`20261212-192542-0004` S17 y `20261212-190544-0017` S2), y no arregló ninguno fuera de los casos fijos.
  - Los confirmados están clavados cerca del centro, donde los sectores son tan angostos que 1.5 mm cambia el sector. Un adelanto fijo en mm no sirve.
  - Se deshizo el código y se agregaron esos 2 como controles: 34 casos, dardos 15/28 (53.6 %).
  - Lección repetida (también con H3): medir siempre también sobre todas las capturas, no solo sobre los casos fijos.

- H6 descartada sin tocar código (solo prototipo): seguir el eje del dardo en el mapa de cambios con un umbral más bajo, hasta donde de verdad termina, en vez de un adelanto fijo.
  - Se probaron 32 combinaciones (umbral 0.04–0.10, alcance 4–8 mm, tolerancia de hueco 0–1 px, máximo o promedio a lo ancho).
  - Todas rompen los 2 controles confirmados cerca del centro. La mejor quedó en 34/66 contra 33/66 de v0 (casos fijos 16/28, otras capturas 18/38): es ruido, no mejora.
  - Conclusión: los errores de sector vecino que quedan no son un sesgo sistemático sobre el eje, sino unos pocos mm de error en una imagen de ~1.3 px/mm. Para medirlo hace falta marcar la punta real (`expected_tip_px`) en los casos fijos, o más resolución (zoom o cámara más cerca, opción (b) del plan).

- Puntas reales marcadas a mano (2026-12-13) en 27 de los 28 dardos de los casos fijos (`expected_tip_px`, herramienta `dartscore.label_tips`); el S20 tapado se saltó.
  - Error de la punta: mediana 15 mm. Solo 10/27 quedan a ≤ 5 mm, y esos están todos a ≤ 4.3 mm: cuando la punta se encuentra, se encuentra bien.
  - En casi todos los errores grandes la punta detectada queda **atrás** de la real, hacia la aleta, de 7 a 92 mm: la diferencia de imagen no ve la punta de acero ni el barril, solo la parte oscura. No es un sesgo fino ni un problema de píxeles.
  - 4 dardos dan el sector correcto con 29 a 86 mm de error, de suerte. La exactitud por sector sobreestima el localizador.
  - Los 5 del sector vecino: 4 con la punta 7 a 26 mm atrás y 1 con 4 mm adelante.
  - Dudas en las marcas: `20261212-192542-0008` (esperado S2, que se asumió sin corrección; el clic cae en S19) y `20261212-192542-0013` (esperado T12 confirmado con Enter; el clic cae en S12).
- H7 descartada (solo prototipo): unir al dardo lo delgado que la apertura 3×3 borra (umbral 0.06–0.12). El ruido se pega al dardo: casos fijos 15/28 → 9/28 o peor.

- H8 descartada (solo prototipo): seguir la punta por el cambio de bordes (gradiente de log-brillo, antes contra después) desde el extremo detectado, hacia adelante o por el extremo con más evidencia.
  - La señal existe: en el tramo perdido el borde nuevo mide 0.7–2.8, contra 0.6–0.9 del 1 % más alto del fondo.
  - Pero seguirla sobre el eje del componente no mejora: con 64 combinaciones la mejor queda en 33/66 contra 33/66 de v0 (casos fijos 13–14/28, otras capturas 18–19/38), con mediana del error 12–15 mm.
  - Balance de la heurística de diferencia de imagen: H3, H5, H6, H7 y H8 no superan a v0. Parece estar en su techo (~50–55 % por sector en casos difíciles, ~65 % en partida).

- DeepDarts no se evalúa (decisión de la persona, 2026-12-14): se sigue con la heurística de diferencia de imagen. Nada se descargó ni instaló.

**No funciona / no verificado:**
- Primera prueba real (sesión `20261206-145303`): al principio todo salía `occluded` porque la referencia era el primer cuadro negro del iPhone y nunca se renovaba. Se corrigió (`occluded_rebaseline_s` = 8 s, con aviso de pulsar K). Tras la última recalibración se detectaron 3 dardos y un retiro: 2 de 3 sectores correctos.
- La punta del dardo 0088 (un 20 tapado por otro dardo) cayó en la aleta, que la máscara de 200 mm recorta: dio fallo (0). Todas las aletas quedaban arriba de la punta, lo que apoya H3 (dirección previa del dardo).
- La evaluación del retiro compara contra la diana vacía del arranque y falla en el caso real (7.3 % del disco cambiado contra 0.3 % de umbral); en vivo el retiro sí se detectó, por el camino de "cada dardo volvió a su referencia". La evaluación y la app usan criterios distintos.
- Solo 4 casos fijos reales; los umbrales siguen siendo los iniciales.
- Hipótesis de precisión H1–H4 (Tareas 12–15): no ejecutadas, porque necesitan casos fijos reales para medir el antes y después (S6).
- Sin medir en la M1.

**Falta** (lista al cerrar el día 2; lo que siguió está en el día 3):
- 🧍 Repetir la prueba con la app reiniciada, Center Stage apagado y la cámara a la altura del centro de la diana, 20–30° de lado.
- 🧍 Tarea 11: sesión con `--capture` (≥ 40 dardos, ≥ 6 casos sin dardo con la proyección, ≥ 4 retiros), casos fijos y línea base v0.
- Tareas 12–15 (una hipótesis por commit) y Tarea 16 (cierre con partida de 2 jugadores).
- Avisar a `coach/` (D5): corregir un dardo anterior del turno re-emite los siguientes con `throw_id` nuevo, conservando `detected_t_mono_ms`.

**Evidencia:**
- Pruebas: `pytest scoring/tests` → 210 passed (la regresión corre sobre 34 casos fijos reales; el 2026-12-12 la persona quitó el límite de peso mientras se hacen pruebas, antes 25 y luego 50 MB).
- Línea base v0 (`tests/fixtures/baseline.json`, 4 casos de la sesión `20261206-145303`): sector correcto en 2 de 3 dardos (66.7 %), retiro 0 de 1. Sin error de punta: ningún dardo se corrigió con clic, así que no hay punta verdadera. Los recortes 0090–0092 no entraron porque la cámara estaba tapada o movida (posible dedo; S5).
- `detect_ms_p95` ≈ 10 ms en la Intel con la cámara real; 15–17 fps.
- Tercera prueba (sesión `20261206-204935`, código nuevo, diana de 501 px a 33°): 6 dardos reales, 5 con el sector correcto; el 10 salió S6 con S10 de alternativa (borde 6/10). 2 dardos fantasma (S9 de 130 mm² y S19 de 82 mm²) al ir a quitar los dardos. `detect_ms_p95` 31.6 ms, 12–16 fps.
- Línea base regenerada con 13 casos (`tests/fixtures/baseline.json`): dardos 7/9 (77.8 %), falsos dardos 2/2, retiros 0/2 (la evaluación del retiro usa la diana vacía y la app no). Se excluyeron 2 rechazos `removed` que dependen de la memoria del vigilante. PNG recomprimidos sin pérdida: 21 MB de 25.
- Revisión independiente de todo el código: 1 hallazgo crítico y 5 importantes, corregidos con su prueba. Entre ellos, retirar un dardo se anotaba como dardo fantasma y un bust al corregir pasaba dardos al siguiente jugador. Quedan 6 menores anotados (ver `.superpowers/sdd/2026-12-06-scoring-dia2/progress.md`).
- Para corregir tecleando hay que elegir antes el dardo con `Tab`. Sin Tab, el texto anota un dardo nuevo.
- Montaje medido (sesión `20261206-135723`, Intel): `board_minor_px` 320.4, `board_diameter_px` 335.7, 24°, ~21 fps.
- Costo de la detección en la Intel, con un recorte del tamaño real (580×532 px): 6.8 ms por cuadro y 46 ms una vez por dardo (la evaluación al aquietarse).
- Cambio frente al plan: la normalización `I / blur(I)` dejaba un halo alrededor de un dardo claro sobre un sector oscuro (lo atrapó una prueba de caso fijo sintético). Se cambió a log-cociente con la luz de fondo estimada en dos pasadas.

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
