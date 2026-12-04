# Principios de código y arquitectura — AI Darts Coach

Obligatorios para personas y agentes de IA en cada cambio. Si un cambio necesita romper uno, se indica en una línea de la descripción del PR.

**Alcance:** los principios 0–6 aplican a todo el repo (`coach/` y `scoring/`). Los principios 7–9 son específicos de `coach/` (seguimiento del cuerpo y retroalimentación).

---

## 0. Los humanos ejecutan los comandos

- **Todos los commits, pushes, merges, PRs y comandos de Git los ejecuta una persona.** Un agente de IA nunca corre `git add`, `git commit`, `git push`, `git merge` ni abre o mergea PRs.
- El agente puede proponer los comandos exactos (en bloques listos para copiar) y el mensaje del commit, siguiendo `docs/2026-12-03-ritual-git.md`.
- Lo mismo para cualquier comando que instale, borre o cambie configuración del sistema: el agente lo propone y la persona lo ejecuta.

## 1. Logging estructurado desde el primer commit (el más importante)

El logging estructurado y persistente es un requisito de arquitectura, **no una funcionalidad posterior**.

**Formato:** JSONL con la librería estándar. Cada línea lleva `schema_version`, `session_id`, `ts` (ISO 8601 con zona, para leer) y `t_mono_ms` (reloj monotónico, para medir).

**Dos flujos separados, nunca mezclados:**

| Archivo | Para qué | Qué contiene |
|---|---|---|
| `logs/<session_id>/diagnostics.jsonl` | Diagnosticar fallos y rendimiento | Al arrancar: versiones (Python, MediaPipe, modelo), configuración completa y su hash, cámara, resolución y fps reales. Eventos: cambio de estado, error con traza, recurso perdido o recuperado. Cada 5 s: fps medio, latencia p50/p95, % de frames con baja confianza |
| `logs/<session_id>/throws.jsonl` | Reproducir evaluaciones | Un registro por lanzamiento: landmarks **crudos** de la ventana, ancho y alto del frame, timestamps de captura, `config_hash`, base usada, eventos y fases, confianzas, métricas, retro mostrada, latencias, `trigger` (`auto` o `manual`) |

**Excepción controlada:** un modo grabación de desarrollo guarda landmarks crudos de **todos** los frames en `recording.jsonl`, escritos en bloques de ~1 s desde un búfer. Nunca video.

**"Terminado" en logging:** un componente está terminado cuando sus eventos (arranque, cambio de estado, error con traza, recurso perdido/recuperado) aparecen en `diagnostics.jsonl`.

**Rendimiento:**
- Nunca una escritura por frame. Los frames van a un búfer en memoria.
- Orden tras un lanzamiento: **primero se dibuja la retro, después se escribe el log** (en un hilo escritor con cola o después del flip de pantalla).
- Cada línea se cierra con `flush()` para no perder la sesión si el programa se cae.

**Reproducibilidad:**
- Las métricas y la retro de un lanzamiento se calculan **solo con los frames de su ventana**; todo filtro (p. ej. One Euro) se reinicia al inicio de la ventana, también en vivo.
- `replay.py` sobre `throws.jsonl` debe dar métricas iguales (tolerancia 1e-9) y el mismo texto de retro.
- La reproducibilidad del detector de lanzamientos se comprueba con `recording.jsonl`.

**Evidencia para futuros agentes:** los logs deben bastar para diagnosticar sin el contexto de conversaciones anteriores. Campos con nombre explícito y unidades en el nombre (`latency_ms`, `elbow_angle_deg`).

**Privacidad:** sin video ni imágenes por defecto. Jugadores con alias (`jugador_1`). Logs locales y en `.gitignore`; solo se suben fixtures anonimizados elegidos a propósito.

## 2. Reutilizar antes de escribir

- Primero librerías mantenidas y con licencia permisiva (MediaPipe, OpenCV, NumPy, pygame-ce).
- **No se copia código de repos sin licencia**; se reimplementa la idea y se cita la fuente en un comentario.
- Una pieza escrita desde cero que no esté en la tabla de componentes del diseño se justifica en el PR.

## 3. Simplicidad y de punta a punta primero

- Un solo proceso Python por laptop. Sin microservicios, bases de datos, colas externas ni sistemas multiagente.
- **Primero un esqueleto que corra completo** (cámara → pose → disparo, aunque sea manual → mensaje fijo → log). Después se mejora cada etapa. No se pule una etapa mientras la tubería completa no corre.
- Python 3.12 en un entorno virtual **por carpeta** (`coach/`, `scoring/`), cada una con su `requirements.txt` con versiones exactas (`==`). Ninguna parte importa código de la otra.
- Sin estado global mutable: la configuración se carga en un objeto que se pasa explícitamente.

## 4. Lógica determinista y configuración

- Ángulos, velocidades, desplazamientos, fases y consistencia se calculan con código determinista. **Nunca un LLM** en el bucle ni por frame.
- Las métricas son **funciones puras** (arrays → diccionario), sin cámara ni pantalla.
- Todo umbral ajustable con datos vive en `config.toml`, que es **de solo lectura en ejecución**. Las constantes matemáticas o de la API (p. ej. 1,4826 del MAD, índices de landmarks) son constantes con nombre en el código.
- Lo que depende de cada salón (posición del panel, cámara elegida) va en `calibration.local.toml`, en `.gitignore`.

## 5. Ejecución local, sin internet

- Sin acceso a internet en ejecución: la laptop no está conectada a una red con salida (el Wi-Fi y el Bluetooth pueden estar encendidos, porque Continuity Camera los necesita).
- MediaPipe se usa con la Tasks API y `model_asset_path` local; el modelo `.task` vive en el repo. **Prohibido el API antiguo `mp.solutions`.**
- Verificación: `lsof -i -P -p <pid>` sin sockets abiertos durante una sesión de 2 min. Se repite cuando cambian dependencias y el día de la demo.

## 6. Tiempo, hilos y supervivencia

- **Relojes:** toda medida de tiempo usa `time.monotonic_ns()`, tomado en el hilo de captura al recibir el frame (`t_capture_ms`). Ese mismo valor, en ms enteros y estrictamente creciente, es el timestamp que se pasa a MediaPipe.
- **Hilos:** el hilo de captura solo lee la cámara y deja el frame más reciente en un buzón de un elemento. MediaPipe, pygame y toda la lógica viven en el hilo principal (macOS exige la interfaz en el principal). No se comparte otro estado entre hilos.
- **Supervivencia:** una excepción en un frame se registra y el bucle continúa. Si la cámara se cae (p. ej. se bloquea el iPhone), se reintenta la conexión y se avisa.
- **Respaldo manual:** toda decisión automática que pueda bloquear la demo tiene un disparador por teclado (p. ej. `Espacio` = "acabo de lanzar") que pasa por la misma tubería y queda marcado `trigger: manual` en el log.
- **Dónde se muestran los fallos:** los de cámara o pose, en el panel con un mensaje fijo. Los internos (log, disco), en la terminal y en `diagnostics.jsonl`, nunca en la pared.

## 7. Degradación y métricas honestas (`coach/`)

- Si una articulación necesaria está fuera de cuadro o por debajo del umbral de confianza, el sistema dice **"No pude evaluar este lanzamiento"** y registra el motivo. Nunca inventa una recomendación.
- No existe una técnica universalmente correcta. Cada observación es:
  1. **Desviación observable**: un hecho medido.
  2. **Inconsistencia**: variación respecto a los propios lanzamientos del jugador.
  3. **Error técnico**: solo con evidencia empírica; hoy ninguna métrica de una cámara 2D llega aquí.
- En el texto que ve el jugador no aparece la palabra "error" ni se presentan métricas como validadas científicamente.
- Una métrica solo genera mensaje si su desviación supera `noise_floor_multiplier × piso de ruido` (en `config.toml`), con el piso medido grabando el brazo quieto.

## 8. Retroalimentación que no estorba (`coach/`)

- Se muestra **después** de soltar el dardo, nunca durante el gesto.
- Un solo mensaje de texto, grande y en posición fija, con como máximo 2 elementos secundarios estáticos.
- Nada aparece, se mueve ni parpadea junto a la diana entre el fin de una retro y el fin del siguiente lanzamiento.

## 9. Evaluación verificable (`coach/`)

- **"Terminado" para un cambio en `coach/src`:** `pytest coach/tests` pasa y `replay.py` sobre los fixtures da 0 diferencias (o las diferencias se explican en el PR).
- Los cambios en detector, fases, métricas, base o retro se prueban con lanzamientos grabados antes de probarlos en vivo, y el PR incluye la evidencia (qué se esperaba mejorar, resultado antes/después). El código de pantalla y andamiaje no necesita esa evidencia.

## 10. Decisiones por escrito

Las decisiones y planes van en `docs/` en Markdown; el código no repite lo que ya dicen.

## 11. Instalación segura

- Nada de equipo ni cables en el pasillo entre la línea de tiro y la diana, ni en el suelo bajo la diana.
- Cámara a un lado, fuera de la trayectoria; proyector en alto, fuera de la línea de vuelo.
- La pared junto a la diana no lleva electrónica ni vidrio.
