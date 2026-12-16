# `app/` — entrenador de dardos

Dos formas de practicar:

- **En vivo:** una cámara sigue tu brazo y otras una o dos ven la diana. Juegas **501**, una **rutina** de 27 dardos o **tiro libre**, y el proyector muestra tus dardos, tu brazo, la repetición y al final un mapa de calor sobre la diana.
- **Con grabaciones:** grabas la ronda con el iPhone, la Mac la analiza al final y el resultado aparece en el teléfono y en el proyector.

Diseños en `docs/superpowers/specs/`: `2026-12-15-app-entrenador-iphone-design.md`, `2026-12-15-app-en-vivo-design.md` y `2026-12-15-app-mueble-design.md` (el más nuevo; si se contradicen, manda ese).

## Instalar (una vez)

Desde la raíz del repo, con Python 3.12:

```bash
python3.12 -m venv app/.venv
```
```bash
app/.venv/bin/pip install -r app/requirements.txt
```

## Usar

Doble clic en **`Abrir Dardos.command`**. Se abre una ventana de Terminal, donde no hay que escribir nada, y luego la página en el navegador. Para cerrar, toca **Cerrar la app** o cierra esa ventana. La primera vez, macOS pide permiso para usar la cámara: acéptalo.

Desde una terminal es lo mismo:

```bash
cd app && PYTHONPATH=src .venv/bin/python -m dartapp --abrir
```

La terminal imprime las direcciones de control, del proyector y del teléfono. No cambian entre sesiones.

### En vivo

Toca **Preparar cámaras** y sigue los pasos:

1. **Tu brazo.** De lado y en horizontal, de la cabeza a la cadera, **sin lámparas ni ventanas brillantes detrás**. La primera vez, mide tu brazo quieto (30 s): sin eso no hay consejos. Repítelo si mueves esa cámara. Para usar el iPhone: la misma cuenta de Apple, Wi-Fi y Bluetooth encendidos, bloqueado y quieto. Si no aparece, reinicia la Mac.
2. **La diana.** Elige una o dos cámaras y toca **Abrir y calibrar**. Se abre la ventana de `scoring/`; si falta calibrar, pide sola los 4 clics de cada cámara. Se repite solo si mueves una cámara.
3. **Proyector.** Abre su ventana, arrástrala a esa pantalla y dale doble clic. Mueve la imagen con las flechas hasta que el círculo blanco quede en la orilla de la diana. Se guarda solo.
4. **Jugar.** 501, rutina o tiro libre.

Cómo va una ronda, con las cámaras de la diana abiertas:

- **La marcan los dardos, no los movimientos.** Al tercero se completa, y en 501 también al pasarte o cerrar.
- Después de cada dardo aparece dónde cayó, tu brazo y, si algo falló, una frase. Con la ronda completa salen el consejo y la repetición en cámara lenta.
- **Saca los dardos** y empieza la siguiente. Hasta entonces no se cuenta nada más, porque la mano que los saca puede parecer otro dardo. Si la app no notó que los sacaste, toca **Siguiente ronda**, siempre **después** de sacarlos: ese botón dice que la diana está vacía.
- **Para corregir**, toca el dardo en la ventana de control y luego la diana donde cayó de verdad. También puedes agregar uno que no se vio o quitar uno que no era. Si lo corriges en la ventana de `scoring/`, la app se entera; al revés no: lo corregido en la app no se escribe en `scoring/`.
- **Si terminó por error** o el último dardo estaba mal, en el resumen toca **Volver a la última ronda**.
- Si vuelves a empezar y la app no vio que sacaste los dardos, pregunta antes si la diana está vacía.
- **El hueco del centro queda en negro** mientras juegas: la luz sobre la diana y hasta 28 cm de su centro confunde a las cámaras. Se ilumina al terminar, con el mapa de calor.

Sin cámara de la diana también funciona: la ronda la marcan los movimientos del brazo, en la rutina pones tus aciertos a mano y no hay 501.

### Con grabaciones

1. En el iPhone, en la misma red Wi-Fi, abre en Safari la dirección que termina en `.local`. Para tenerla como app: Compartir → Agregar a inicio.
2. En la Mac, abre la del proyector a pantalla completa.
3. Coloca el iPhone igual que en vivo: de lado, en horizontal, sin luz detrás.
4. La primera vez, en **Ajustes**, graba 30 s con el brazo quieto.
5. Elige **Con grabaciones** y luego **Empezar rutina** o **Tiro libre**, toca **Grabar** y lanza los 3 dardos en el mismo video. Deja un segundo antes del primero y después del último.

Si cierras la app a media práctica, la práctica empieza de nuevo.

**Si el iPhone no conecta:** prueba la segunda dirección (con números). Si la red del salón no deja que los equipos se vean, activa Compartir internet en el iPhone, conecta la Mac a esa red y vuelve a abrir la app.

## Con Docker

Sirve para el modo **Con grabaciones** sin instalar Python ni librerías, solo [Docker Desktop](https://docs.docker.com/desktop/).

| Con Docker | ¿Funciona? |
|---|---|
| Páginas de control y del proyector, subir un video y analizarlo, pruebas | Sí |
| **En vivo** (501, rutina y tiro libre con cámaras, ventana de `scoring/`) | **No.** Docker corre Linux y no ve las cámaras de la Mac. La app lo avisa; usa `Abrir Dardos.command` |

Con Docker Desktop abierto:

```bash
cd app && docker compose up --build
```

La primera vez descarga las librerías y tarda varios minutos. Después, la terminal imprime las direcciones: ábrelas a mano en el navegador. En la del teléfono, cambia `<IP de esta computadora>` por la de tu Mac (`ipconfig getifaddr en0`). Para cerrar, **Cerrar la app** o Ctrl+C.

- **Cierra antes la app normal:** las dos usan el puerto 8000.
- **Es más lento:** un clip de 8.3 s tarda unos 34 s en analizarse, contra 6.5 s sin Docker (Mac M1).
- **Las medidas cambian con videos HDR del iPhone**, porque el OpenCV de Linux los lee más claros; con el clip de prueba, el consejo fue el mismo. Para comparar rondas, analízalas todas en el mismo lado, y mide ahí también tu brazo quieto.
- **Los datos** (registros, brazo quieto, proyector y clave) quedan en un volumen de Docker, separados de los de la app normal, y no se pierden al cerrar. La imagen no lleva datos tuyos. Las horas de los registros están en UTC. Para copiar los registros a `logs/docker`:

```bash
cd app && mkdir -p logs/docker && docker compose cp app:/datos/logs/. logs/docker
```

Analizar un video que esté en `app/clips/`:

```bash
cd app && docker compose run --rm -v "$PWD/clips:/clips:ro" app python -m dartapp.analyze /clips/ronda.MOV
```

Las pruebas:

```bash
cd app && docker compose run --rm app python -m pytest -p no:cacheprovider
```

## Analizar un video desde la terminal

```bash
cd app && PYTHONPATH=src .venv/bin/python -m dartapp.analyze clips/ronda.mov
```

Con `--floor` mide el brazo quieto y muestra los valores, sin guardarlos.

## Qué guarda

- `logs/<sesión>/throws.jsonl`: puntos del cuerpo, medidas y consejo de cada tiro. En vivo también el dardo, con su tiro, y lo que corregiste. `diagnostics.jsonl`: arranque, clips, cámara, velocidad y fallos.
- `baselines/noise_floor.json`: la medición del brazo quieto. `baselines/board_cameras.json`: qué cámaras usaste y con cuál se calibró cada lado de la diana. `baselines/projector.json`: dónde va la imagen del proyector. `settings.local.toml`: la clave de la dirección; para cambiarla, borra esa línea.
- **Ni el video ni la imagen de la cámara se guardan.** En vivo, la vista previa y la repetición de los últimos 8 tiros solo existen en la memoria, y se borran al salir del juego. Con grabaciones, la Mac borra su copia al terminar el análisis. Para conservar uno, grábalo con la app Cámara y usa **Elegir video**.

Nada de esto se sube a Git.

## Qué no hace

No detecta los dardos por sí misma ni calibra la diana: en vivo abre `scoring/` y lee sus dardos, y con grabaciones los marcas tú. Tampoco da una nota, guarda o compara sesiones ni maneja varios jugadores: 501 es de una persona. Las medidas describen lo que se vio en el video; no son una corrección técnica validada.

## Pruebas

```bash
cd app && .venv/bin/python -m pytest
```

## Límites conocidos y resultados

- **Los filtros que encuentran los tiros (`[search]` en `config.toml`) se eligieron con una sola grabación, de un jugador:** 12 de 12 tiros, sin falsos, en `coach/logs/20261204-104827`. No prueba que funcione con otras personas o encuadres.
- Con más de 3 tiros en un clip se queda con los 3 más rápidos.
- Pruebas con el iPhone:

| Prueba | Resultado |
|---|---|
| Clip de la app Cámara, lámpara apagada (2026-12-15) | 1920×1080 a 30 fps, 8.3 s: 3 de 3 tiros, los tres evaluados, 5.8 s de análisis |
| Mismo lugar, lámpara encendida detrás del brazo (2026-12-15) | 1920×1080 a 30 fps, 10.4 s: 1 de 3 tiros, sin evaluar ("no veo tu muñeca"), 7.1 s de análisis |
| Clip del botón **Grabar**: resolución, fps, tiros encontrados | pendiente |
| El mismo video reproducido como cámara en vivo, pose real (2026-12-15) | 29.6 fps, 3 de 3 tiros en 4 de 4 pasadas, vistos 0.5–0.6 s después de soltar |
| En vivo con la cámara de verdad: fps, tiros encontrados, demora | pendiente |
| En vivo con `scoring/` abierto: dardos unidos a su tiro | pendiente (probado con dardos simulados) |
| Proyector en la pared con el centro negro, dos cámaras y dardos de verdad | pendiente |
| Docker en Mac M1 (arm64), el mismo clip de la app Cámara (2026-12-15) | 3 de 3 tiros, los tres evaluados y el mismo consejo que sin Docker; 33.9 s de análisis. Hasta 0.15 de diferencia en `elbow_drift` y `elbow_drop` |
| Docker en una computadora con procesador Intel o AMD (amd64) | pendiente; las librerías sí tienen paquete |
| Docker con el iPhone conectado por Wi-Fi | pendiente |
| Rutina completa: tiros encontrados de 27, fallos en `diagnostics.jsonl` | pendiente |

## Decisiones de integración

Entraron con el PR #18. Las excepciones, la carpeta nueva y lo que la app lee de `scoring/` quedan anotadas en los documentos comunes; si el compañero no está de acuerdo, se cambian ahí.

- **Excepciones a los principios 3 y 5:** la app abre `scoring/` en un segundo proceso y el puerto 8000 en la red local. No usa internet. Anotadas en `docs/2026-12-03-principios-arquitectura.md`.
- **Carpeta nueva:** `app/` (de Meyer) aparece en `AGENTS.md`, en el `README.md` de la raíz y en el ritual de Git.
- **La app abre `scoring/` en otro proceso**, sin importarlo ni cambiarlo, con el Python de `app/.venv` (OpenCV 5.0.0; `scoring/` pide 4.14: sus 289 pruebas pasan con los dos). Para que cada cámara sea la elegida aunque cambie su número, `scoring_window.py` sustituye `cv2.VideoCapture` en ese proceso. También sustituye `cv2.waitKey`, para que la app pueda "pulsar" `K` (calibrar), `N` (partida nueva) y `R` dos veces (cerrar el turno con la diana vacía), con `Esc` antes para salir de una calibración a medias.
- **Además del formato de eventos, la app lee tres cosas de `scoring/`:** `saved_at` de cada calibración en `settings.local.toml`; en `diagnostics.jsonl`, los eventos `takeout`, `collection_started` y `collection_ended`, y si lo último es `shutdown`. Si cambian, se pierden los avisos y la ronda se cierra con **Siguiente ronda**. Anotado en `docs/2026-12-03-formato-eventos-dardos.md`, sección "Qué más lee `app/`".
- **La cuenta de 501 y el sector de un punto están repetidos en `dartboard.py`**, para poder corregir en la app. Coinciden con `scoring/` en 200 000 puntos y 5 000 turnos al azar (2026-12-15).
- **`web/mueble.jpg` y `web/madera.jpg`** salen de una imagen generada con Higgsfield (Nano Banana Pro).
- **Código copiado de `coach/`:** `types`, `kinematics`, `phases`, `metrics`, `rules`, `pose`, `config`, `logs`, `capture` y el lector de `impacts`, porque ninguna carpeta importa código de otra. El modelo de pose y `rules.toml` se leen de `coach/`.
