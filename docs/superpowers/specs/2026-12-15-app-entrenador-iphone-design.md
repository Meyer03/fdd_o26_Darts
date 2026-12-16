# App de entrenamiento para iPhone (`app/`) — diseño corto

Fecha: 2026-12-15 · Estado: **aprobado por Meyer (2026-12-15)**; ampliado por `2026-12-15-app-en-vivo-design.md` y `2026-12-15-app-mueble-design.md` · Plazo: que funcione hoy

Las decisiones marcadas con **(propuesta)** no las pidió Meyer; las propone el agente y se pueden cambiar.

## Qué es y para qué

Una app al estilo de Dart Motion, pero mínima: Meyer graba sus tiros con el iPhone, ve el análisis de su brazo, sigue una rutina de entrenamiento y sus tiros se muestran en el proyector.

## Qué hace

1. **Grabar y analizar.** En el iPhone se toca "Grabar", se graba con la cámara normal y se envía. Por cada tiro se muestra:
   - el brazo dibujado sobre el video;
   - ángulo mínimo del codo, extensión final, cuánto se movió el codo y duración;
   - un solo consejo por ronda, o "Nada que destacar en esta ronda".
2. **Rutina.** 27 tiros en 9 rondas de 3: tres a T20, tres al bull y tres a dobles (D20, D16, D8). La app dice qué toca. Tras cada ronda se marca cuántos acertó (0 a 3). Al final hay un resumen: aciertos por objetivo y cuánto varió cada medida. **(propuesta)** También hay "Tiro libre", sin rutina.
3. **Proyector.** Una página a pantalla completa en la Mac, con fondo negro. Muestra el último tiro en blanco, los anteriores de la ronda en gris, dos números y el consejo. Cambia sola cuando termina un análisis y nunca se anima.

## Cómo se usa

```
iPhone de lado, en horizontal, se ve de la cabeza a la cadera
  Grabar → lanzar 3 dardos → detener → "Usar video"
  → la Mac analiza → resultado en el iPhone y en la pared
  → marcar aciertos → recoger dardos → siguiente ronda
```

**Un clip por ronda de 3 dardos, no uno por tiro (propuesta).** Con un clip por tiro, la rutina obligaría a ir al teléfono 27 veces; así son 9, y coinciden con ir por los dardos.

Comprobación previa con `coach/logs/20261204-104827/recording.jsonl` (68 s, un jugador): buscar los tiros con el clip ya completo encontró los 12 reales, sin falsos. Los filtros fueron muñeca ≥ 8 antebrazos/s, codo doblado ≤ 90° y duración ≤ 500 ms. **No prueba que funcione en general:** los filtros se eligieron mirando esa misma grabación.

## Enfoques

| Enfoque | A favor | En contra |
|---|---|---|
| **1. El iPhone graba, la Mac analiza** (elegido por Meyer) | Reutiliza el modelo y las fórmulas de `coach/`; el proyector ya va conectado a la Mac | Necesita la Mac encendida y en la misma red |
| 2. El iPhone hace todo en el navegador | Se entrena sin la Mac | Reescribir y validar las fórmulas; publicar la página; aun así falta conectar el proyector |

App nativa descartada: no hay Xcode en la Mac y quedan 17 GB libres.

## Cómo se construye

- **Un proceso Python 3.12** en la Mac, con el servidor web de la librería estándar. Dependencias: las mismas versiones de `mediapipe`, `numpy`, `opencv-contrib-python` y `pytest` que `coach/`, en `app/.venv`. Nada nuevo.
- **Páginas** en HTML, CSS y JavaScript sin librerías: `/` para el iPhone y `/proyector` para la pared. El iPhone entra por `http://<nombre-de-la-mac>.local:8000` y se puede agregar a la pantalla de inicio.
- **Grabación** con el selector de cámara de Safari (`<input type="file" accept="video/*" capture>`). No necesita HTTPS ni certificados. Un segundo botón, "Elegir video", permite usar un clip ya guardado en Fotos. Límite: 60 s por clip.
- **Análisis:** video → pose por frame → buscar tiros → fases → medidas → reglas. Los tiempos salen del video, no del reloj. Los umbrales van en `app/config.toml`.
- **Código de `coach/`:** se copian `types`, `kinematics`, `phases`, `metrics`, `rules` y `pose`, con una nota de origen. El modelo y `rules.toml` no se copian: se leen de `coach/`.
- **Consejo:** solo reglas activas de `rules.toml` que se activan en al menos 2 tiros de la ronda **(propuesta)**. El umbral es 2 × el piso de ruido. Sin piso medido no hay consejo, y la app lo dice. Se mide en "Ajustes": un clip de 30 s con el brazo quieto.
- **Brazo derecho** por defecto; se cambia en `config.toml`.

## Cuando algo falla

- Si no se ve una articulación: "No pude evaluar este tiro", con el motivo. Nunca se inventan medidas.
- Si encuentra menos de 3 tiros, muestra los que haya: "Encontré 2 de 3". La ronda cuenta igual.
- Si se corta el envío, el iPhone permite reintentar con el mismo clip.
- Si el Wi-Fi del salón no deja que se vean, se usa el punto de acceso del iPhone.
- Si la página se recarga, la rutina sigue donde iba. Si se reinicia el programa en la Mac, empieza de nuevo.

## Privacidad y logs

- El video no se guarda. La Mac usa una copia temporal y la borra al terminar el análisis. Si se quiere conservar un clip, hay que grabarlo antes con la app Cámara y usar "Elegir video".
- La dirección incluye una clave local, para que otra persona en la misma red no pueda entrar. La clave vive en `app/settings.local.toml`, ignorado por Git.
- `app/logs/<session_id>/diagnostics.jsonl` (arranque, clips recibidos, errores con traza, tiempos) y `throws.jsonl` (landmarks crudos, medidas, reglas evaluadas y consejo de cada tiro). Jugador: `jugador_1`.

## Excepciones a los principios comunes (van en el PR)

- **§5, sin conexiones abiertas:** la app abre un puerto en la red local. Sigue sin necesitar ni usar internet.
- **Carpeta nueva:** `AGENTS.md` y el ritual de Git solo contemplan `coach/`, `scoring/` y `docs/`. Hay que acordarlo con el compañero.

## Fuera de hoy

Dónde cayó el dardo, conexión con `scoring/`, partidas, nota sobre 100, comparación entre sesiones, cuentas, varios jugadores, cámara lenta y análisis en vivo.

## Terminado cuando

1. Las pruebas de `app/tests` pasan, incluida una que busca varios tiros en una secuencia sintética.
2. Un clip real de 3 dardos, grabado con el iPhone, muestra el resultado en el teléfono y en `/proyector`.
3. Una rutina completa de 9 rondas llega al resumen sin reiniciar nada.
4. `throws.jsonl` y `diagnostics.jsonl` tienen los eventos de esa rutina.

Los puntos 2 y 3 los hace Meyer, con el iPhone y la diana.

## A criterio de quien construye

Nombres internos, colores, tamaños, textos secundarios y forma de guardar el estado de la rutina en memoria.
