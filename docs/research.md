# AI Darts Coach — Investigación (fase de diseño)

Fecha: 2026-12-03 · Estado: investigación cerrada. Documento histórico: refleja lo que se sabía antes de escribir código. El diseño se aprobó el 2026-12-03 y la entrega final es `app/` (ver `README.md` de la raíz). El 2026-12-14 se decidió no usar DeepDarts.

Método: siete investigaciones independientes de solo lectura (subagentes), sin ejecutar código ajeno ni instalar nada. Cada afirmación relevante en los informes originales iba etiquetada como verificada en código, solo README, fuente primaria, terceros o inferencia. Aquí se conserva esa distinción cuando importa: **[Hecho]** = verificado en código o fuente primaria; **[Inferencia]** = cálculo o juicio propio.

Equipo de referencia: MacBook Apple M1, 8 GB RAM, macOS 27.2, Python 3.14.8 del sistema, una pantalla conectada al momento de la investigación.

---

## 1. Conclusiones que condicionan el diseño

1. **Ningún repositorio sirve como base.** Los cinco repos sugeridos carecen de licencia (todos los derechos reservados). Ninguno combina cámara en vivo + fases de lanzamiento + consistencia + proyector. Lo aprovechable son ideas pequeñas y estándar (~350–400 líneas en total) que cuesta lo mismo reimplementar que adaptar. **[Hecho]**
2. **La reutilización real es de librerías**, no de repos: MediaPipe Pose Landmarker (Apache-2.0), OpenCV, NumPy, pygame-ce/pyglet, `json` estándar. **[Hecho]**
3. **No existe una técnica de dardos universalmente correcta.** Los expertos llegan a la precisión por estrategias distintas (Nasu 2014; Tran 2019; n=8 expertos cada uno). **[Hecho]**
4. **Lo que distingue a los expertos no se mide con una cámara 2D** (timing de suelta en ms, ventana de éxito, velocidad de muñeca, pronosupinación). Lo medible (estabilidad de codo/hombro/tronco, ángulo de codo en vista lateral, duraciones, consistencia) no está validado como predictor de precisión. **[Hecho]**
5. **El modo defendible es la consistencia personal**; un "modo de referencia técnica" contra un ideal no tiene respaldo. Los dos productos comerciales también usan el historial propio, mezclado con rangos "ideales" sin fuente. **[Hecho]**
6. **El diferenciador real del proyecto es dónde aparece el feedback.** En Dart Motion y mydart el teléfono queda a ~90° de la línea de mirada; la retroalimentación se consulta al recoger los dardos. **[Inferencia]**
7. **El feedback debe ser terminal (después de soltar), breve, fijo y no en cada lanzamiento.** Nada debe aparecer ni moverse junto a la diana durante el apuntado. Literatura de aprendizaje motor disputada pero consistente en esa dirección. **[Hecho + Inferencia de diseño]**
8. **La detección automática de lanzamientos es la pieza crítica y la de mayor riesgo.** Sin ella no hay manos libres; mydart necesitó varias versiones para afinarla. **[Hecho]**
9. **Luz: conflicto cámara vs. proyector.** La pose necesita luz y exposición corta; el proyector necesita penumbra en la pared. Solución: luz focalizada y sin parpadeo sobre el jugador, apantallada respecto a la pared. **[Inferencia con fuentes técnicas]**
10. **No hay mediciones publicadas de FPS de pose en un M1 de 8 GB.** Hay que medirlo en el equipo antes de comprometer alcance. **[Hecho]**

---

## 2. Auditoría de repositorios sugeridos

| Repo | Qué es realmente | Cámara en vivo | Licencia | Último commit | Veredicto |
|---|---|---|---|---|---|
| rishi000888/darts-throw-analysis | App Flask que puntúa el brazo en clips subidos (MediaPipe Pose, por lotes) | No | Ninguna | 2026-11-03 (22 commits, 1 autor) | Solo ideas |
| Feki-Tech/ai-gym-coach | Coach de gimnasio en vivo: pose → One Euro → ángulos → FSM → DTW → cues → log JSON | Sí | Ninguna | 2026-08-30 (49 commits, 1 autor) | Mejor referencia de arquitectura; solo ideas |
| Dan21C/projection-trail | Demo de un día: un punto sigue el índice (pygame + Hand Landmarker) | Sí (mano) | Ninguna | 2026-08-11 (2 commits) | Solo patrones de ventana/homografía |
| joshdoc/never_miss_dartboard | Proyecto de clase: sigue el dardo con 2 Raspberry Pi y mueve una diana proyectada | Sí (Pi) | Ninguna | 2025-04-23 (abandonado) | No aplica |
| divyakarnani/sports-video-analysis | App web por lotes a 2 FPS; feedback generado por OpenAI de pago | No | Ninguna (+ videos de terceros) | 2026-05-01 | No sirve |

### 2.1 darts-throw-analysis
- **Implementado [Hecho]:** PoseLandmarker en modo VIDEO, un brazo; ángulo de codo 2D; "estabilidad" = desviación estándar del residuo tras quitar la tendencia lineal; deriva del codo; velocidad pico de muñeca como "release"; consistencia = `100 − 2σ` de puntuaciones; vista lateral + frontal sin sincronía.
- **Anunciado y no implementado [Hecho]:** fases del lanzamiento (solo en un PRD), conteo automático (eliminado; el usuario debe indicar N), app móvil, tiempo real.
- **Limitaciones [Hecho]:** puntuación de muñeca dividida por la velocidad media del clip → no comparable entre clips; números mágicos (ventana −0.8/+0.3 s, separación 1.2 s); sin tests; modelo `.task` no incluido; instalación local rota por un import de Google Cloud.
- **Ideas reutilizables:** `_angle_at`, mediana de ventana 3, serie de velocidad de muñeca normalizada por la diagonal, "temblor tras quitar tendencia" (`pose_analysis.py`).

### 2.2 ai-gym-coach
- **Implementado [Hecho]:** captura en vivo con `cv2.VideoCapture`; `OneEuroFilter`/`SkeletonSmoother`; `joint_angle`; FSM `RepCounter` con tiempos por fase; `resample` + `dtw_distance` + `similarity` 0–100; `FeedbackEngine` con prioridad y cooldown; `WorkoutLog` JSON; 28 selftests sintéticos. Todo en un módulo que solo importa stdlib + numpy al cargarse.
- **Defectos que importan [Hecho]:** ángulos con coordenadas normalizadas sin corregir relación de aspecto; filtro (`min_cutoff=1.0, beta=0.02`) ajustado a movimientos lentos [Inferencia: atenuaría la aceleración]; FSM descarta ciclos < 0.8 s; umbrales sin validación con datos reales; CI no cubre macOS; `run()` monolítico de ~700 líneas.
- **Anunciado vs. real [Hecho]:** `data/eval_windows.jsonl` anunciado como "committed" y no existe; "real-time on CPU" sin medición.

### 2.3 projection-trail
- **Implementado [Hecho]:** `pygame.display.set_mode((0,0), FULLSCREEN, display=i)`; homografía de 4 puntos con persistencia JSON; hilo de captura con `Lock` y EMA.
- **Riesgos en macOS [Hecho/lectura]:** `cv2.imshow` desde hilo secundario (en macOS la GUI de OpenCV exige hilo principal); conflicto `opencv-python` vs `opencv-contrib-python`; desarrollado en Windows.
- **No encaja:** su calibración asume que la cámara ve la superficie proyectada; en este MVP la cámara mira al jugador.

### 2.4 never_miss_dartboard
- 2 Raspberry Pi + UKF para la trayectoria del dardo; en HEAD el servidor solo imprime y el proyector dibuja una posición fija; falta una imagen y `demo/demoapp.py` tiene un error de sintaxis. **[Hecho]** Nada de pose.

### 2.5 sports-video-analysis
- Muestrea 2 FPS (un lanzamiento ≈ 1–2 frames); puntuaciones y feedback generados por un LLM de pago con subida de imágenes; 4 de 14 técnicas anunciadas tienen referencia. **[Hecho]**

---

## 3. Productos de inspiración

| Aspecto | Dart Motion | mydart |
|---|---|---|
| Enfoque | Coach de pose + marcador, bot, ejercicios | Solo técnica |
| Métricas | Nota /100 en 4 categorías; "8 métricas" sin lista completa | 6 definidas (elevación de brazo, pullback, ángulo de suelta, follow-through, estabilidad, muñeca) + consistencia, ritmo, posición del dardo en la visita |
| Detección automática de lanzamientos | No descrita | Sí, sensibilidad ajustable |
| Cámara | Sin especificar | Lateral, altura del hombro, 3–4 pasos, siempre igual |
| Referencia | Reglas + línea base de 14 sesiones | Rangos fijos + historial propio |
| Profesionales | No | No (el blog lo desaconseja) |
| Evidencia científica | Ninguna; descargo en Términos | Ninguna; reconoce límites del 2D |
| Datos | Métricas en la nube (Firebase), pose con Google ML Kit | Todo local, guarda coordenadas, no video |
| Precio | ~$5–10/mes (fuentes contradictorias) | 50 lanzamientos gratis; €3,99/mes |

Ambos: 33 puntos BlazePose, geometría + umbrales, sin entrenamiento propio aparente **[Hecho/Inferencia]**. Casi sin reseñas: no se pueden identificar quejas recurrentes **[Hecho]**. Contradicción en mydart: el blog dice que no existe un ángulo universal; la app muestra "Ideal ~90°" **[Hecho]**.

**Replicar fácilmente [Inferencia]:** esqueleto, ángulo de codo, retroceso (mínimo del ángulo), extensión final, estabilidad de codo/hombro/tronco, estela de muñeca, ritmo entre lanzamientos, consistencia por dispersión, comparación 1.º/2.º/3.er dardo, línea base propia, un consejo prioritario, historial local.
**Costoso:** detección robusta de lanzamientos, instante/ángulo de suelta, muñeca, velocidad en km/h, notas compuestas calibradas, repetición en cámara lenta, comparación de sesiones.
**No vale la pena en MVP:** marcador, bot, mapa de calor de impactos, velocidad del dardo, logros, cuentas/nube, comparación con profesionales, agarre y dedos.

Contexto: hilo de r/Darts escéptico ("la técnica es individual"); un usuario pide comparar el trazo de los dardos buenos con los malos según dónde cayeron **[Terceros]**.

---

## 4. Evidencia biomecánica

### 4.1 Qué se sabe
- **Estrategias múltiples [Hecho]:** expertos con error de timing ~1 ms *o* con ventana de éxito alargada (hasta 12,4 ms) (Nasu 2014, n=8+8; Tran 2019, n=8).
- **Qué limita la precisión está en disputa [Hecho]:** Smeets 2002 (n=4) dice trayectoria/velocidad de la mano, no timing; Burke & Yeadon 2009 (n=2) dice timing con compensación.
- **Diferencias experto–novato [Hecho]:** trayectoria de mano más estable (21 vs 65 mm); menor movimiento de hombro, codo y centro de gravedad en competitivos (Endo & Miyanishi, 4 vs 5, acta de congreso — único respaldo directo del "cuerpo quieto"); mayor velocidad de flexión de muñeca en avanzados (Huang 2024).
- **"Codo fijo" no se cumple literalmente [Hecho + Inferencia]:** ~6–7° de elevación de hombro incluso en avanzados ≈ 3–4 cm de desplazamiento de codo.
- **Variabilidad no es buena ni mala per se [Hecho]:** la mejora viene de covariar parámetros (Müller & Sternad 2004); reducir la variabilidad de una articulación no garantiza mejor resultado.

### 4.2 Retroalimentación aumentada [Hecho, literatura disputada]
- Concurrente tiende a crear dependencia en tareas simples (Sigrist 2013).
- Frecuencia reducida: metaanálisis sin efecto significativo, estudios con poca potencia (McKay 2022).
- Foco externo vs. interno: metaanálisis a favor del externo (Chua 2021) y otro que lo atribuye a sesgo de publicación (McKay 2024); en dardos hay estudios a favor y una no-réplica.
- Trayectoria del dardo anterior en AR no mejoró la puntería (Ueyama & Harada 2023).
- **Tensión de diseño:** el análisis de pose produce feedback de foco interno ("tu codo…").

### 4.3 Tres categorías de observación

| Categoría | Ejemplo | Respaldo |
|---|---|---|
| Desviación observable | "El codo se desplazó 3 cm (±2)" | Medición factible con error conocido; sin vínculo causal con precisión |
| Inconsistencia personal | "Más variación que en tus últimos 20 lanzamientos" | Bajo-moderado; matizado por la covariación |
| Error técnico con evidencia | — | **Ninguna métrica alcanzable con una cámara 2D llega aquí** |

### 4.4 Fases (definición operativa en 2D) [Inferencia sobre Huang 2024 / Rezzoug 2018]
1. Apuntado: velocidad de muñeca bajo umbral ≥ N ms.
2. Retroceso: flexión de codo hasta su mínimo (velocidad angular = 0).
3. Aceleración: del mínimo al pico de velocidad de muñeca.
4. "Suelta aproximada": frame del pico de velocidad de muñeca (±1 frame o más). En los estudios la suelta se mide con contacto eléctrico, nunca con pose.
5. Acompañamiento: hasta la extensión máxima de codo.

---

## 5. Captura con una cámara

### 5.1 Velocidades y frames [Hecho + Inferencia]
- Mano 5,8–6,7 m/s; codo ~480–500 °/s en tiro de precisión; muñeca 1260–1510 °/s; aceleración estimada 100–250 ms; extensión de codo medida 0,192 s en un profesional.

| fps | Frames en la aceleración | Frames en los últimos 50 ms |
|---|---|---|
| 30 | 3–7 | 1,5 |
| 60 | 6–15 | 3 |
| 120 | 12–30 | 6 |

### 5.2 Mínimos razonables [Inferencia]
- Detectar el lanzamiento: 30 fps.
- Estabilidad de codo/tronco: 30–60 fps, exposición ≤ 1/120–1/250 s. El límite es el ruido del estimador (10–40 mm), no los fps.
- Instante de suelta: ≥ 120 fps y ≤ 1/500 s, y aun así solo aproximado. **No incluir como métrica de calidad.**

### 5.3 Posición de cámara
- Lateral, del lado del brazo lanzador, eje óptico perpendicular al plano del lanzamiento, a la altura del codo/hombro (~1,3–1,5 m), a 2,5–4 m, en trípode fijo y en la misma posición cada sesión **[Hecho: Puig-Diví 2019; mydart]**.
- MediaPipe con una cámara: RMSE 9–11° en el plano; fuera de plano ICC ≤ 0,34 **[Hecho: Shrestha 2026]**. Sirve para cambio relativo intrapersona **[Hecho: Wagh 2024]**.
- No medible desde la vista lateral: pronosupinación, abducción de hombro, desviación lateral del codo.

### 5.4 Cámaras con el MacBook
- Integrada: presumiblemente 30 fps y mala con poca luz → solo detección.
- Webcam USB tipo Logitech Brio: 1080p60 / 720p90; con poca luz baja los fps automáticamente **[Hecho]**. macOS no expone el control de exposición UVC de forma nativa **[Hecho]**.
- iPhone como webcam (Continuity Camera): hasta 1080p a 30/60 fps, sin exposición manual documentada **[Hecho]**. La cámara lenta de 120/240 fps no se transmite en vivo.

### 5.5 Iluminación [Fuentes técnicas + Inferencia]
- 500 lx permiten ~1/500 s con f/1.8 e ISO 800; 50 lx solo ~1/50 s.
- Luz sin parpadeo (LED con driver DC o luz de día) para exposiciones cortas; con red de 60 Hz solo 1/60 y 1/120 s evitan bandas.
- WDF: luminaria sobre la diana ≥ 1600 lm, apantallada de los ojos del jugador.

---

## 6. Salida proyectada

| Opción | Esfuerzo | Riesgo | Cuándo |
|---|---|---|---|
| 1. Segundo monitor + ventana fullscreen + colocación manual (+ corrección de 4 esquinas del propio proyector) | Horas | Bajo | **MVP** si el proyector queda casi de frente |
| 2. Homografía de 4 puntos marcada a mano | ~1 día | Bajo-medio | Si el proyector queda oblicuo por seguridad |
| 3. Calibración automática cámara-proyector | Días–semanas | Alto | No: la cámara no ve la pared |
| 4. Herramientas de mapping (MadMapper, MapMap, TouchDesigner) | Horas–días | Medio | No: otro proceso, licencias, marcas de agua |
| 5. Front-end web con mapping | 1–2 días | Medio | No: dos runtimes |
| 6. Monitor/TV junto a la diana | Horas | Bajo | Plan B si el proyector no rinde |

**Hallazgos [Hecho + Inferencia]:**
- Latencia de proyectores de consumo 24–50 ms (más si hay interpolación). Irrelevante con feedback terminal.
- Contraste: ~4:1 con 300 lux en la pared (ilegible), ~19:1 con 50 lux (cálculo propio con 2000 lm sobre 2×1,125 m). AVIXA pide ≥ 15:1 para decisiones básicas. Altura mínima de carácter estimada a 2,37 m ≈ 12 mm; diseñar mucho más grande.
- macOS: el proyector debe estar como pantalla **extendida**, no duplicada. pygame-ce tiene issues abiertos (ventana que deja de actualizar al moverla de pantalla; HiDPI borroso). La ventana fullscreen de OpenCV en M1 tiene un issue abierto de pantalla blanca.
- DLP de un chip + cámara con rolling shutter = bandas de color, solo si el haz cae dentro del encuadre de la cámara.
- Ubicación: un proyector de tiro estándar quedaría donde está el jugador; uno de tiro corto, en la trayectoria de los dardos. Lo seguro es techo o alto a un lado, fuera del pasillo, lo que implica proyección oblicua.
- Antecedente: SEGA AR Darts proyecta gráficos de juego; no hay entrenadores con proyector publicados.

---

## 7. Tecnologías: evaluación

| Capacidad | Recomendación de menor esfuerzo | Alternativas descartadas y por qué |
|---|---|---|
| Pose | **MediaPipe Pose Landmarker** (Tasks API), modelo `full`, delegado **CPU**, modo VIDEO | Apple Vision (puente PyObjC, sin puntos de mano); rtmlib (CoreML roto en macOS ≥ 26.4, sin cifras en M1); YOLO-pose (AGPL + PyTorch); MoveNet (17 puntos, sin mano); OpenPose/AlphaPose/Sapiens (licencias no comerciales) |
| Mano | **No en el MVP**: a cuerpo entero la mano es pequeña y borrosa en la suelta; los puntos 15–22 de Pose bastan | Hand Landmarker pierde ≥ 50 % de manos con desenfoque (preprint) |
| Eventos y fases | **Máquina de estados propia en NumPy** sobre ángulo de codo y velocidad de muñeca; `scipy.signal` opcional | No existe librería de segmentación de lanzamientos; detectores aprendidos requieren entrenar |
| Comparación | **Estadísticos por fase + z-score frente a línea base propia** (patrón de arXiv 2604.01130: referencia = mejores lanzamientos recientes del jugador) | DTW solo si se comparan curvas completas con tempo distinto; `dtaidistance` (Apache) si llega el caso; evitar `dtw-python` (GPL) |
| Proyección | **pygame-ce** (no `pygame`, que no tiene wheel para 3.14) o pyglet; ventana de OpenCV como opción mínima | Navegador/Qt: más integración |
| Logs | **JSONL** con stdlib; arrays a `.npz` si el tamaño molesta | SQLite/Parquet/HDF5: innecesarios en MVP |

### 7.1 Riesgos de compatibilidad
- **Python:** usar un entorno **3.12** (versión con la que Google valida MediaPipe en macOS arm64), no el 3.14 del sistema. La regresión de MediaPipe 1.0.1 apareció en 3.14.
- **MediaPipe:** `mp.solutions` eliminado (muchos tutoriales fallan); tres regresiones en macOS en 2026 (dos de GPU, una de CPU ya corregida); issue abierta de memoria con GPU en M1. 1.3.0 salió hoy: fijar y probar una versión concreta. Modelos `.task` se descargan aparte.
- **Telemetría de MediaPipe:** envía métricas de uso a Google sin opt-out por API; los términos exigen consentimiento informado. No envía imágenes. **Decisión pendiente.**
- **OpenCV 5.x** es versión mayor; MediaPipe arrastra `opencv-contrib-python`: no instalar además `opencv-python`.
- **Memoria (8 GB):** evitar PyTorch, TensorFlow completo y la pila de Sports2D.

---

## 8. DeepDarts (McNally et al., 2021) — aporte limitado

- Puntúa dónde cayó el dardo con YOLOv4-tiny entrenado (16k imágenes, GPUs). **No toca pose ni técnica.**
- **Aprovechable [Hecho]:** homografía de 4 puntos por DLT (§4.2); puntos de calibración en el borde del doble anillo (5/20, 13/6, 17/3, 8/11); geometría de la diana con proporciones BDO; recomendación de calibrar a mano (§6.1).
- **Cifras [Hecho]:** 94,7 % de imágenes con puntaje total correcto (vista frontal); 84,0 % con ángulos variados (mejor de 5 corridas, inflado); >30 FPS en hardware no especificado.
- **Futuro opcional:** relacionar dónde cae el dardo con la técnica. Alternativa barata: el jugador marca el sector a mano.

---

## 9. Seguridad física [Fuentes + Inferencia]
- Diana a 1,73 m; línea de tiro a 2,37 m (WDF).
- Nada de equipo ni cables en el pasillo línea–diana ni en el suelo bajo la diana (zona de rebote).
- Cámara lateral fuera del pasillo, sin trípode donde el jugador retrocede.
- Proyector en techo o repisa alta, fuera de la línea de vuelo; no mirar a la lente al volver de recoger dardos.
- La pared junto a la diana recibirá dardos desviados: sin electrónica ni vidrio.
- No dejar el suelo a oscuras.

---

## 10. Lagunas conocidas
- FPS y RAM reales de MediaPipe en el M1 de 8 GB.
- Validación de pose con una cámara específica para dardos (no existe).
- Duraciones publicadas de cada fase.
- Funcionamiento real de pygame-ce fullscreen en un proyector con este Mac (solo había una pantalla conectada).
- Datos de rebotes de dardos.
- Varios artículos leídos solo en resumen (Rezzoug 2018, Sigrist 2013, McKay 2022/2024, Glazier 2019).

## 11. Referencias principales
- Nasu, Matsuo & Kadota 2014 — https://doi.org/10.1371/journal.pone.0088536
- Tran, Yano & Kondo 2019 — https://doi.org/10.1371/journal.pone.0223837
- Smeets, Frens & Brenner 2002 — https://doi.org/10.1007/s00221-002-1072-2
- Huang et al. 2024 — https://doi.org/10.55860/x54dcc14
- Müller & Sternad 2004 — https://doi.org/10.1037/0096-1523.30.1.212
- Puig-Diví et al. 2019 — https://doi.org/10.1371/journal.pone.0216448
- Shrestha et al. 2026 — https://doi.org/10.3390/s26196248
- Wagh et al. 2024 — https://doi.org/10.2196/56682
- Sigrist et al. 2013 — https://doi.org/10.3758/s13423-012-0333-8
- Chua et al. 2021 — https://doi.org/10.1037/bul0000335
- McKay et al. 2024 — https://doi.org/10.1037/bul0000451
- Ueyama & Harada 2023 — https://doi.org/10.1109/ACCESS.2023.3289711
- Chen et al. 2026 (preprint, referencia personal por z-score) — https://arxiv.org/abs/2604.01130
- McNally et al. 2021 (DeepDarts) — https://arxiv.org/abs/2105.09880
- MediaPipe Pose Landmarker — https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker
- MediaPipe telemetría — https://github.com/google-ai-edge/mediapipe/issues/6291
- WDF Playing Rules — https://site.dartswdf.com/wp-content/uploads/2020/05/2018-02-28_WDF_Playing_and_Tournament_Rules_rev20.pdf
- Dart Motion — https://dartmotion.com/ · mydart — https://mydart.app/en

---

## 12. Referencia técnica externa: viabilidad (2026-12-03)

Investigación para el sistema híbrido (referencia externa y referencia personal). Hay tres tipos de fuente y no se mezclan:
- **[E] recomendación de entrenador**
- **[C] evidencia científica revisada por pares**
- **[V] medición en video**

### 12.1 Recomendaciones de entrenadores [E] que se pueden medir con la cámara lateral

| Recomendación | Fuentes | ¿Número? | Medible con | Estado |
|---|---|---|---|---|
| El codo no baja antes de la suelta. Bajarlo anula el apuntado y da tiros bajos | DPC [B], Bolo [D], Smith [A] | No | Componente vertical del codo entre fin del apuntado y suelta (`elbow_drop`, nueva) | **Regla R1** |
| Cabeza y cuerpo quietos durante el lanzamiento | Speedyhire [C], Bolo [D] | No | `trunk_drift` | **Regla R2** |
| El brazo superior casi no se mueve al acelerar | Speedyhire [C] | No | Ya cubierto por `elbow_drift` | Sin regla aparte |
| Extender el brazo por completo al final | Speedyhire [C] | No | `follow_through_angle_deg` | **Disputada:** Smith [A] dice que importa la consistencia, no la extensión. No es regla |
| El backswing es personal | Speedyhire [C] | No | `elbow_min_angle_deg` | Solo referencia personal |
| Que el codo suba **después** de soltar es normal | DPC [B], Speedyhire [C], Bolo [D] | No | — | R1 se mide solo hasta la suelta aproximada |
| Postura cómoda y repetible; no copiar a otro jugador | Mardle [E], Smith [A] | No | Variabilidad entre tiros | Apoya la referencia personal |

**No medible con nuestro montaje:** agarre, dedos, golpe de muñeca, ojo dominante, vuelo del dardo, tensión muscular y ángulo de los pies.

**Ningún entrenador da un umbral numérico** para el ángulo del codo, la deriva o el acompañamiento. Los únicos números (pie a 45°, 70–80 % del peso) no se pueden medir con la cámara lateral.

### 12.2 Evidencia científica [C]

- **Ninguna métrica medible tiene respaldo para una dirección universal:**
  - Tran et al. 2019 no encontró correlaciones del codo con el resultado en expertos.
  - Con foco externo, Lohse et al. 2010 encontró mejor precisión con **más** variabilidad del hombro.
  - Nasu et al. 2014 y Tran et al. 2019 encontraron dos estrategias distintas entre expertos.
  - Los estudios de variabilidad compensatoria (UCM: Drew 2020, Yang & Scholz 2005) indican que lo que se estabiliza es la mano y el resultado, no cada articulación.
- **No existe ningún umbral numérico basado en evidencia** para nuestras métricas.
- **Diseño de la retro:**
  - Darla solo cuando el tiro sale de la banda funciona (Coca-Ugrinowitsch 2014).
  - Reforzar los tiros buenos ayuda (Chiviacowsky & Wulf 2007).
  - El foco externo distal funciona en personas con experiencia (Zang 2025), aunque no siempre en dardos (Feng 2026, revisión de 19 estudios).
  - Corregir mucho de un tiro al siguiente es típico de novatos (van Beers 2013).

### 12.3 Analizar videos de profesionales con nuestro pipeline [V]: no viable

- Las transmisiones usan tomas frontales u oblicuas. El escorzo deforma los ángulos 2D, así que no son comparables con nuestra cámara a 90°.
- Los clips de YouTube están recomprimidos, con cortes y zoom, y sin distancia conocida.
- Los términos de YouTube prohíben descargar contenido sin permiso, y las imágenes de PDC y Sky tienen copyright. Además, el agente no descarga archivos.
- Aunque hubiera una vista lateral, el estilo de cada profesional es distinto. Mardle y Smith lo dicen.
- **Alternativa viable:** grabar con nuestro propio montaje y con consentimiento a alguien de buen nivel. Sus valores serían una medición [V] de una persona, no una norma. Queda fuera del MVP.

### 12.4 Conclusión para el diseño

- Las reglas externas son **reglas de estabilidad dentro del propio lanzamiento**: R1 (codo no baja antes de soltar) y R2 (cuerpo quieto).
- El umbral de cada regla **no es técnico sino de medición**: la regla se activa cuando el movimiento supera lo que la cámara distingue del ruido (`noise_floor_multiplier × piso de ruido`, medido en el salón). Así no se inventa ningún umbral.
- Cada regla guarda sus fuentes, su tipo y la advertencia de que no tiene evidencia científica directa.

### 12.5 Fuentes de la sección 12

**Entrenadores [E]**
- [A] Smith, "Darts technique: the big 3", Shot Darts — https://www.shotdarts.com/blog/darts-technique-the-big-3
- [B] Darts Performance Centre, Video Analysis Zone — https://globaldarts.de/globalDartsEN/sport/DartsPerformance/DPVA1.html
- [C] Speedyhire Darts, "How to Throw Darts" — https://speedyhiredarts.com/how-to-throw-darts/
- [D] Burger (Bolo), "Throwing Errors" — https://pages.cs.wisc.edu/~bolo/darts/throw_errors.html
- [E] DartsNews, coaching con Wayne Mardle — https://dartsnews.com/pdc/video-coaching-with-wayne-mardle-its-all-about-relaxation-and-comfort
- No se pudo verificar el video "Rod Harrington – Arm, Elbow and Release" (no se encontró ni su transcripción).

**Ciencia [C]**
- Lohse et al. 2010 — https://doi.org/10.1016/j.humov.2010.05.001
- Rezzoug et al. 2018 — https://doi.org/10.1016/j.humov.2017.09.004
- Drew et al. 2020 — https://doi.org/10.3389/fspor.2020.00059
- Yang & Scholz 2005 — https://doi.org/10.1007/s00221-004-2149-x
- van Beers et al. 2013 — https://doi.org/10.1371/journal.pone.0064332
- Coca-Ugrinowitsch et al. 2014 — https://doi.org/10.2466/25.23.PMS.118k17w9
- Chiviacowsky & Wulf 2007 — https://doi.org/10.1080/02701367.2007.10599402
- Zang et al. 2025 — https://doi.org/10.7717/peerj.20012
- Feng et al. 2026 — https://doi.org/10.3389/fpsyg.2026.1923857

**Video y derechos**
- Cámaras de transmisión: SVG Europe — https://www.svgeurope.org/blog/headlines/emg-on-board-to-help-sky-sports-offer-atmospheric-coverage-of-the-pdc-world-darts-championship/
- Términos de YouTube — https://www.youtube.com/t/terms
