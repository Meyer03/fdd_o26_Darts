# Principios de código y arquitectura — comunes a todo el repo

Obligatorios para personas y agentes de IA en `app/`, `coach/` y `scoring/`. Si un cambio necesita romper uno, se indica en una línea de la descripción del PR.

Cada parte puede añadir reglas propias en su carpeta: `coach/AGENTS.md` (seguimiento del cuerpo y retroalimentación) y `scoring/AGENTS.md` (puntaje de la diana). Esas reglas solo aplican dentro de su carpeta.

---

## 0. Los humanos ejecutan los comandos

- **Todos los commits, pushes, merges, PRs y comandos de Git los ejecuta una persona.** Un agente de IA nunca corre `git add`, `git commit`, `git push`, `git merge` ni `git switch`, ni abre o mergea PRs.
- El agente propone los comandos exactos (en bloques listos para copiar) y el mensaje del commit, siguiendo `docs/2026-12-03-ritual-git.md`.
- Lo mismo para instalar dependencias, descargar archivos, borrar o cambiar configuración del sistema: el agente lo propone y la persona lo ejecuta.

## 1. Logging estructurado desde el primer commit (el más importante)

El logging estructurado y persistente es un requisito de arquitectura, **no una funcionalidad posterior**.

- **Formato:** JSONL con la librería estándar. Cada línea lleva `schema_version`, `session_id`, `ts` (ISO 8601 con zona, para leer), `t_mono_ms` (reloj monotónico, para medir) y `event`.
- **Dos flujos separados, nunca mezclados:**
  - `logs/<session_id>/diagnostics.jsonl`: diagnosticar fallos y rendimiento. Al arrancar: versiones, configuración completa y su hash, dispositivos. Eventos: cambio de estado, error con traza, recurso perdido o recuperado. Resúmenes periódicos de rendimiento (fps, latencias).
  - Un archivo de **registros de dominio** con un registro por evento evaluado (en `coach/`, `throws.jsonl`; en `scoring/`, el que defina su dueño). Debe permitir **reproducir la evaluación sin repetir la acción física**.
- **"Terminado" en logging:** un componente está terminado cuando sus eventos (arranque, cambio de estado, error con traza, recurso perdido o recuperado) aparecen en `diagnostics.jsonl`.
- **Rendimiento:** nunca una escritura por frame; se usa un búfer en memoria. Primero se muestra el resultado al usuario y después se escribe el log. Cada línea se cierra con `flush()`.
- **Evidencia para futuros agentes:** los logs deben bastar para diagnosticar sin el contexto de conversaciones anteriores. Campos con nombre explícito y unidades en el nombre (`latency_ms`, `angle_deg`).
- **Privacidad:** sin video ni imágenes por defecto. Personas con alias (`jugador_1`). Logs locales y en `.gitignore`; solo se suben fixtures anonimizados elegidos a propósito.

## 2. Reutilizar antes de escribir

- Primero librerías mantenidas y con licencia permisiva.
- **No se copia código de repos sin licencia**; se reimplementa la idea y se cita la fuente en un comentario.
- Una pieza escrita desde cero que no esté justificada en el diseño se justifica en el PR.

## 3. Simplicidad y de punta a punta primero

- Un solo proceso Python por laptop. Sin microservicios, bases de datos, colas externas ni sistemas multiagente.
  - **Excepción de `app/`:** abre la ventana de `scoring/` en un segundo proceso (`scoring_window.py`), sin importar su código. Se comunican solo por archivos (formato de eventos y `diagnostics.jsonl`) y por las teclas que la app le manda.
- **Primero un esqueleto que corra completo** de la entrada al resultado y al log. Después se mejora cada etapa. No se pule una etapa mientras la tubería completa no corre.
- Python 3.12 en un entorno virtual **por carpeta** (`app/`, `coach/`, `scoring/`), cada una con su `requirements.txt` con versiones exactas (`==`). **Ninguna parte importa código de otra**: `app/` copia de `coach/` lo que necesita, con nota de origen, y solo lee de ahí el modelo de pose y `rules.toml`.
- Sin estado global mutable: la configuración se carga en un objeto que se pasa explícitamente.

## 4. Lógica determinista y configuración

- Ángulos, distancias, puntajes y métricas se calculan con código determinista. **Nunca un LLM** en el bucle de tiempo real ni por frame.
- La lógica de evaluación son **funciones puras** (datos → resultado), sin cámara ni pantalla, para poder probarla y reproducirla desde los logs.
- Todo umbral ajustable con datos vive en un `config.toml` versionado y **de solo lectura en ejecución**. Las constantes matemáticas o de una API son constantes con nombre en el código.
- Lo que depende de cada salón (calibraciones, cámara elegida) va en un `*.local.toml`, ignorado por Git.

## 5. Ejecución local, sin internet

- Sin acceso a internet en ejecución: la laptop no está conectada a una red con salida (Wi-Fi y Bluetooth pueden estar encendidos si una cámara como Continuity Camera los necesita).
- **Excepción de `app/`:** abre un servidor HTTP en el puerto 8000 de la red local, para el teléfono y la ventana del proyector. No sale a internet. En `app/` la verificación es que `lsof` muestre solo ese puerto.
- Los modelos viven en el repo y se cargan desde archivo local. Con MediaPipe: Tasks API y `model_asset_path`; **prohibido el API antiguo `mp.solutions`**.
- Verificación: `lsof -a -i -P -p <pid>` sin sockets abiertos durante una sesión de 2 min (sin `-a`, `lsof` lista la red de todos los procesos). Se repite cuando cambian dependencias y el día de la demo.

## 6. Tiempo, hilos y supervivencia

- **Relojes:** toda medida de tiempo usa `time.monotonic_ns()`, tomado al recibir el frame en el hilo de captura. Si se usa MediaPipe en modo VIDEO, ese valor (ms enteros, estrictamente creciente) es su timestamp.
- **Hilos:** el hilo de captura solo lee la cámara y deja el frame más reciente en un buzón de un elemento. Modelos, interfaz gráfica y lógica viven en el hilo principal (macOS exige la interfaz en el principal). No se comparte otro estado entre hilos.
- **Supervivencia:** una excepción en un frame se registra y el bucle continúa. Si la cámara se cae, se reintenta la conexión y se avisa.
- **Respaldo manual:** toda decisión automática que pueda bloquear la demo tiene un disparador o corrección por teclado que pasa por la misma tubería y queda marcado como manual en el log.
- **Dónde se muestran los fallos:** los que afectan al usuario (cámara, detección), en pantalla con un mensaje fijo. Los internos (log, disco), en la terminal y en `diagnostics.jsonl`, nunca en la pared proyectada.

## 7. Decisiones por escrito

Las decisiones y planes van en `docs/` en Markdown; el código no repite lo que ya dicen.

## 8. Instalación segura

- Nada de equipo ni cables en el pasillo entre la línea de tiro y la diana, ni en el suelo bajo la diana.
- Cámaras fuera de la trayectoria de los dardos; proyector en alto, fuera de la línea de vuelo.
- La pared junto a la diana no lleva electrónica ni vidrio.
