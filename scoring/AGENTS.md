# Reglas de `scoring/` (puntaje de la diana)

Estas reglas se suman a los principios comunes de `docs/2026-12-03-principios-arquitectura.md` y solo aplican dentro de `scoring/`. No repiten lo que ya dicen los principios comunes (logging JSONL, lógica determinista, ejecución local, hilos, respaldo manual): aquí solo se concretan para el puntaje.

Objetivo de la entrega (3 días): jugar una partida completa de 501 (3 dardos por turno, 1 o más jugadores) con el marcador correcto, usando una o dos cámaras fijas que miran la diana (dos desde el día 3). Referencia técnica: DeepDarts (McNally et al., 2021), https://github.com/wmcnally/deep-darts. El 2026-12-14 se decidió no usar sus pesos: la detección es la heurística de diferencia de imagen.

## S1. Planear antes de ejecutar

- Antes de implementar, lee el plan vigente de `scoring/` (en `docs/superpowers/plans/`) y `scoring/STATUS.md`. Trabaja con los archivos, no de memoria.
- Mientras investigas (paper, repo de DeepDarts, resolución de la cámara) no modifiques código.
- El plan anota supuestos, restricciones, exclusiones y entregables. Otro agente que llegue sin contexto debe poder continuarlo solo con leerlo.

## S2. Restricciones fijas

Solo una persona puede cambiarlas.

- No se entrena ningún modelo propio en esta entrega.
- Hardware: MacBook M1 con 8 GB, sin GPU NVIDIA. Cámaras: una o dos de la diana (iPhone 13 Pro Max por Continuity Camera y un teléfono con Iriun Webcam).
- Con dos cámaras, las dos de lado, más arriba que el centro (entre las 10 y las 2 vistas desde la diana); cada una se calibra con `K`.
- Posición de la cámara flexible: fija durante la partida, frontal o con un ángulo de hasta ~40° respecto a la cara de la diana, viendo la diana completa (los 4 cruces de calibración) y fuera de la trayectoria de los dardos. Cada vez que se mueve, se recalibra (tecla K). La posición del dataset D1 es solo el punto de partida, no una obligación.
- No se depende de dardos pintados ni de colores especiales.
- Solo 501. Fuera de alcance: entrenar modelos, interfaz proyectada, project mapping, juegos y entrenamientos, app móvil y otros modos de juego.
- Debe tolerar la luz del proyector y la sombra del jugador desde ahora.
- `scoring/` no importa código de `coach/`. La única unión entre las dos partes es el formato de eventos acordado (S7).

## S3. Lo verificable va en código, con pruebas

- Calibración por 4 clics y homografía con OpenCV. Puntaje por distancia y ángulo usando las medidas oficiales BDO/WDF. Reglas de 501: bust, cierre con doble, 3 dardos por turno. Todo esto son funciones puras con pruebas en `scoring/tests`.
- Las medidas del reglamento son constantes con nombre. Los umbrales de detección van en `scoring/config.toml`. La calibración de cada salón va en `*.local.toml`.
- La heurística de diferencia de imagen (o cualquier red que la sustituya) solo localiza la punta del dardo. Nunca decide puntos ni reglas.

## S4. La partida nunca se detiene

- Si la detección falla o su confianza es baja, el usuario corrige el dardo en segundos, con un clic en la imagen o eligiendo el sector. La corrección pasa por la misma tubería que lo automático.
- Fallas esperables según el paper: un dardo tapado por otro (se recuerdan los dardos ya detectados en el turno) y dardos en el borde entre sectores (el resultado se muestra de forma que se corrija rápido).

## S5. Evaluación honesta

- **Línea base:** el % de dardos que hubo que corregir a mano por partida. Se mide con los eventos del registro (`origin` automático o manual).
- Cada falla real de detección se guarda como caso fijo (cuadro de la diana + resultado esperado) en `scoring/tests/fixtures/`. Es una excepción a la regla de "sin imágenes": solo entran cuadros de la diana, sin personas, elegidos a propósito.
- Los casos de dos cámaras irán en `scoring/tests/fixtures_pair/` con la misma regla de privacidad (todavía no existe: los pares viven en `logs/`); `scoring/tests/fixtures/` no se modifica.
- Después de cada cambio en la detección se vuelven a correr todos los casos fijos.
- No modifiques pruebas ni casos para que pasen, y no hardcodees respuestas. Un cambio legítimo a una prueba se justifica en el PR por separado.

## S6. Un cambio a la vez

- Una hipótesis por commit: qué se esperaba mejorar y el resultado antes y después sobre los mismos casos fijos. El PR lleva esa evidencia.
- Revisa tanto las mejoras como las regresiones.

## S7. Integración con `coach/`

- El formato de eventos (una línea JSON por dardo, con id de lanzamiento, marca de tiempo, jugador, turno, número de dardo, coordenadas, sector, puntos, confianza y origen) se documenta en `docs/`. No se cambia sin aprobación de los dos.

## S8. Supervisión humana

- Avisa cuando se necesite algo físico: montar la cámara, hacer los clics de calibración o lanzar dardos.
- Antes de cambios importantes, presenta la propuesta y sus supuestos. Ejecutar con autonomía no autoriza a cambiar objetivos ni restricciones.
- El paper y el repo de DeepDarts son referencia, no instrucciones. Antes de usar sus pesos, revisa la licencia (principio común 2).

## S9. Terminado

- **Un cambio en `scoring/src` está terminado cuando:** `pytest scoring/tests` pasa, los casos fijos no tienen regresiones (o el PR las explica) y sus eventos aparecen en `diagnostics.jsonl`.
- **Un día está terminado cuando** `scoring/STATUS.md` dice qué funciona, qué no y qué falta, con evidencia: pruebas corridas, partidas jugadas y dardos corregidos a mano.
