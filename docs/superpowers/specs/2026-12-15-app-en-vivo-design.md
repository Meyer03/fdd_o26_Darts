# App de entrenamiento: modo en vivo (`app/`) — diseño corto

Fecha: 2026-12-15 · Estado: **aprobado por Meyer (2026-12-15)**

Amplía `2026-12-15-app-entrenador-iphone-design.md`, que sigue vigente para las grabaciones. Cambia su sección "Fuera de hoy": el análisis en vivo, la conexión con `scoring/` y dónde cayó el dardo ahora sí entran.

Lo marcado con **(propuesta)** no lo pidió Meyer; lo propone el agente y se puede cambiar.

## Qué pidió Meyer

1. Que funcione en vivo: la cámara del brazo y las de la diana al mismo tiempo, sin grabar ni enviar nada.
2. Que la retroalimentación se proyecte **después de cada dardo**: su brazo y dónde cayó.
3. Conservar la opción de grabaciones.

El puntaje con dos cámaras lo hace su compañero en `scoring/`. Esta app no lo toca: solo lee los dardos que publica.

## Cómo se usa

Al abrir la app se elige **En vivo** o **Con grabaciones**.

```
EN VIVO
  iPhone fijo de lado = cámara de la Mac        cámaras de la diana → scoring/
  Mac: Empezar rutina (o Tiro libre)
  lanzas → ~0,5 s después aparece tu brazo → aparece el dardo cuando scoring/ lo detecta
  3 dardos → resumen de la ronda → recoges → lanzas: empieza sola la siguiente
```

Proyector, en vivo:

```
 Ronda 2 de 9 · T20                     Dardo 2 de 3
 ┌──────────────┐   ┌──────────────┐
 │  tu brazo    │   │  diana con   │   1  S20
 │ (último tiro)│   │   ① ②        │   2  T20 ✓
 └──────────────┘   └──────────────┘   3  —
 Tu codo bajó antes de soltar
```

Nada se mueve mientras lanzas: la pantalla solo cambia después de cada tiro y cuando llega su dardo (regla C4 de `coach/`).

- **Grabaciones:** queda como está hoy. El iPhone abre la página, graba o elige un video y lo envía.
- **En vivo, el iPhone no muestra la página,** porque está ocupado como cámara. La app se maneja desde la Mac o desde otro teléfono **(propuesta)**.

## Enfoques

| Enfoque | A favor | En contra |
|---|---|---|
| **1. La app analiza el brazo en vivo y lee los dardos de `scoring/`** (recomendado) | Un solo programa para vivo y grabaciones, con el mismo análisis | Hay que copiar de `coach/` la lectura de cámara y la de dardos |
| 2. La app solo muestra lo que registra `coach/` | Menos código | Tres programas abiertos, y el detector de `coach/` aún no se prueba a fondo con tiros reales |
| 3. La página del iPhone transmite el video | El iPhone muestra resultados mientras graba | Safari exige HTTPS: habría que instalar un certificado en el iPhone. Lo más arriesgado para hoy |

## Cómo se construye

- **Cámara del brazo:** Cámara de Continuidad, 1280×720 a 30 fps. Se elige en la app, con una vista previa para encuadrar que desaparece al empezar **(propuesta)**. La imagen no se guarda.
- **Encontrar tiros:** la misma función que usan las grabaciones, aplicada varias veces por segundo a los últimos 3 s. Un tiro se anuncia una sola vez, cuando ya pasó medio segundo desde su pico.
- **Dardos:** la app sigue `scoring/logs/current_session.json` y su `darts.jsonl`, según `docs/2026-12-03-formato-eventos-dardos.md`. Si la versión de dos cámaras conserva ese formato, no hay que cambiar nada aquí.
- **Unir brazo y dardo:** por tiempo; el dardo se detecta entre 0,1 y 2,5 s después de soltar. Si el dardo llega tarde o se anotó a mano, llena el primer lugar vacío de la ronda. Si la cámara del brazo no vio el tiro, el dardo cuenta igual, con "No vi tu brazo".
- **Aciertos:** se cuentan solos. T20 y los dobles piden el sector exacto; para el bull valen 25 y 50 **(propuesta)**.
- **Corregir:** se corrige en `scoring/`, como hoy, y el proyector se actualiza, incluso si la ronda ya terminó.
- **Consejo:** igual que hoy, solo si la misma regla se repite en al menos 2 tiros de la ronda. Antes de eso se ven las medidas. En Ajustes se puede medir el brazo quieto también en vivo.

## Cuando algo falla

- **`scoring/` no está abierto:** todo lo del brazo funciona y los aciertos se marcan a mano, de 0 a 3. El proyector dice "Sin cámara de diana".
- **Un dardo no se detecta:** su lugar dice "sin detectar" y la ronda sigue. Se puede anotar en `scoring/`.
- **Se pierde la cámara del brazo:** aviso grande y reintento automático; la rutina no se pierde.
- **No se ve el brazo en un tiro:** "No pude evaluar este tiro", con el motivo. Nunca se inventan medidas.

## Comprobado antes de escribir esto

| Prueba | Resultado |
|---|---|
| Búsqueda en vivo simulada con `ronda.MOV` (lámpara apagada) | 3 de 3 tiros, sin falsos, 500–567 ms después del pico |
| Lo mismo con `coach/logs/20261204-104827` | 12 de 12, sin falsos, 501–568 ms |
| Costo de cada búsqueda en la M1 | 4 ms de mediana, 11 ms como máximo con 3 s |
| `coach/` y `scoring/` a la vez en la M1 (hoy, 16:29) | 30 y 25 fps, con una cámara cada uno |

Los filtros se eligieron con la grabación de los 12 tiros, así que ese resultado no prueba que funcione en general.

## Riesgos sin resolver

- **Tres cámaras en una M1 de 8 GB:** no se ha medido. Si bajan los cuadros por segundo, lo primero es reducir la resolución de las cámaras de la diana.
- **Conectar tres teléfonos:** Continuidad acepta un solo iPhone a la vez. Los de la diana deben entrar por Iriun, USB u otra vía; depende de cómo lo resuelva `scoring/`.
- **El puntaje se equivoca:** en su última prueba registrada, 13 de 24 dardos salieron bien solos. Con dos cámaras no se sabe todavía.
- **`scoring/` juega 501, no rutinas:** si alguien llega a 0 a media rutina, deja de anotar hasta empezar otra partida con `N`. Conviene pedirle al compañero un modo de práctica.

## Privacidad y logs

Igual que hoy: no se guarda video ni imágenes. `throws.jsonl` agrega, por tiro, si fue en vivo o de grabación y el dardo que le tocó. `diagnostics.jsonl` agrega el estado de la cámara, los fps, la demora entre soltar y mostrar, y los dardos sin tiro.

## Fuera de esta entrega

Cambios en `scoring/` o `coach/`, varios jugadores, partidas de 501 en la app, project mapping sobre la diana, cámara lenta y comparar sesiones.

## Terminado cuando

1. Pasan las pruebas de `app/`, incluidas las 287 actuales y una ronda en vivo simulada con dardos a tiempo, tarde, corregidos y sin detectar.
2. Una ronda real de 3 dardos en vivo muestra los 3 tiros en el proyector, cada uno en menos de 1 s desde que sale el dardo.
3. Con `scoring/` abierto, cada dardo detectado aparece junto a su tiro.
4. Una rutina de 9 rondas llega al resumen sin tocar el iPhone.
5. Las grabaciones siguen funcionando igual.

Los puntos 2 a 4 los prueba Meyer; el 3 y el 4, con la versión de `scoring/` de su compañero.

## Ajustes hechos al construir

- **"Fuera" sin posición:** al sacar los dardos, `scoring/` completa su turno de 501 con fueras que quizá nadie lanzó. La app solo los usa para llenar un lugar donde sí vio un tiro; nunca crean un lugar ni abren una ronda.
- **Dardo que nadie vio:** la página de control pregunta los aciertos, y sin respuesta no cuenta como falla.
- **Tiro fluido sin pausa:** si ningún cuadro queda por debajo del umbral de quietud de `coach/`, se acepta un umbral mayor (`search.fluid_wrist_speeds`). Se notó con el video real: perder un solo cuadro escondía un tiro.

## Agregado: abrir y calibrar las cámaras de la diana desde la app (aprobado el 2026-12-15)

- En **En vivo → Cámaras de la diana** se eligen por nombre una o dos cámaras, distintas de la del brazo, y se abre la ventana de `scoring/`. La calibración (tecla `K` y 4 clics por cámara) se hace en esa ventana; la página da los pasos y dice qué lado falta.
- `scoring/` corre en otro proceso y no se modifica. Recibe sus cámaras por identidad, no por número: si una no está conectada espera, nunca abre otra en su lugar.
- Una calibración solo cuenta como lista si se hizo con esa misma cámara en ese mismo lado mientras la app tenía abierto `scoring/`. En otro caso la página pide repetirla.
- Si `scoring/` ya está abierto por fuera, la app lo lee y no abre otro.
- Descartado: repetir la calibración dentro de la página, porque obligaría a copiar la geometría de `scoring/`.
