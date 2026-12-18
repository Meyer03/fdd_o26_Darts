# fdd_o26_Darts — AI Darts Coach

Entrenador de dardos con cámara y proyector: sigue el movimiento del jugador, lee dónde cayó cada dardo y proyecta retroalimentación junto a la diana.

**La entrega final es `app/`.** Para instalarla y usarla, lee `app/README.md`.

- `app/` — la aplicación: modo en vivo (brazo + diana + proyector; 501, rutina de 27 dardos o tiro libre) y modo con grabaciones del iPhone. Abre `scoring/` en otro proceso y lee sus dardos.
- `coach/` — seguimiento del cuerpo y retroalimentación. Es el origen del código de pose, métricas y reglas que usa `app/` (copiado, no importado); el modelo de pose y `rules.toml` se leen de aquí.
- `scoring/` — puntaje del dardo en la diana con una o dos cámaras. Estado y mediciones en `scoring/STATUS.md`.
- `docs/` — investigación, diseño, principios y flujo de Git.

Antes de contribuir, lee `AGENTS.md`.

## Licencia

El código y la documentación tienen licencia [MIT](LICENSE): cualquiera puede usarlos, modificarlos y redistribuirlos, también con fines comerciales, si conserva el aviso de copyright y el texto de la licencia. Se entregan sin garantía.

Hay partes con condiciones distintas:

- `coach/models/*.task`: modelos MediaPipe Pose Landmarker, de Google, con licencia Apache 2.0 (texto en [`coach/models/LICENSE`](coach/models/LICENSE)). No son obra nuestra.
- `mueble.jpg` y `madera.jpg` (en `app/`): salen de una imagen generada con IA (Higgsfield). No garantizamos derechos exclusivos sobre ellas.
- Las dependencias de cada `requirements.txt` se instalan aparte y conservan sus propias licencias.
