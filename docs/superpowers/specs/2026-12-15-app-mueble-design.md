# App: práctica guiada, repetición, mapa de calor y proyector con mueble

Aprobado por Meyer el 2026-12-15 en la conversación (plan de cinco cambios + pantalla de prueba `app/prototipo/`). Se suma a `2026-12-15-app-en-vivo-design.md`; donde se contradigan, manda este.

## Por qué

En la práctica de las 19:42 la app contó 12 "tiros" y solo 3 eran dardos: los gestos partieron las rondas y el consejo duró un segundo. La luz proyectada sobre la diana también estorbó a la cámara 2.

## Qué debe pasar

1. **Inicio fácil.** Doble clic abre la app y su página. **Preparar cámaras** lleva por brazo → diana → proyector → práctica. La calibración de la diana empieza sola si falta.
2. **Los dardos marcan la ronda.** Con el puntaje abierto, un tiro solo existe si hay dardo. La ronda termina con 3 dardos (o al pasarse o cerrar en 501), se cierra al sacarlos o con **Siguiente ronda**. Sin puntaje, todo sigue como antes.
3. **Retroalimentación.** Tras cada dardo, una frase si una regla activa falló. Al terminar la ronda, el consejo y la repetición en cámara lenta de los tiros, dos vueltas y se detiene. Siguen a la vista hasta unos segundos después de sacar los dardos.
4. **Dos ventanas.** En la de control se corrige, agrega o quita un dardo tocando la diana. La del proyector se abre aparte.
5. **Centro negro** durante toda la ronda: hueco de 60 × 65 cm (la detección vigila hasta 28 cm del centro). Posición y tamaño se ajustan desde el control y se guardan.
6. **Mapa de calor** sobre la diana real al terminar. Rutina, tiro libre y 501 tienen **Terminar**.
7. **Estilo** de mueble: `mueble.jpg` (generada con Higgsfield), gis y luz cálida, en las dos ventanas.

## Decisiones

- **501:** un jugador, cierre con doble, mismas reglas que `scoring/`. Lo calcula la app con sus dardos ya corregidos; lo corregido en la app no se escribe en `scoring/`.
- **Video:** los últimos segundos en JPEG, solo en memoria; se borran al salir. Cambia la regla anterior ("la vista previa solo mientras se acomoda"), no la de no guardar video.
- **`scoring/` no se toca.** Se le mandan teclas por la entrada de `scoring_window.py`: `K` calibrar, `N` partida nueva, `R` dos veces para cerrar el turno con la diana vacía.
- **Se lee algo más de `scoring/`:** el evento `takeout` de `diagnostics.jsonl`. Si cambia, queda el botón **Siguiente ronda**.

## No entra

Varios jugadores, guardar o comparar sesiones, sincronizar correcciones hacia `scoring/`.

## Partes

| Parte | Archivo |
|---|---|
| Sector de un punto, 501 | `dartboard.py` |
| Rondas por dardos, corregir, terminar, mapa | `dart_rounds.py` |
| Aviso de que sacaron los dardos | `takeouts.py` |
| Video en memoria y recorte | `replay.py` |
| Teclas y calibración automática | `board.py`, `scoring_window.py` |
| Órdenes, notas por tiro | `live.py`, `service.py`, `server.py` |
| Posición del proyector, cerrar, abrir | `service.py`, `server.py`, `__main__.py` |
| Páginas | `web/projector.html`, `web/phone.html` |
