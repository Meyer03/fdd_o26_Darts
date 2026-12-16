# Instrucciones para agentes — fdd_o26_Darts

**Regla principal: los humanos ejecutan todos los commits y comandos de Git.** Nunca corras `git add`, `git commit`, `git push`, `git merge`, `git switch` ni abras o mergees PRs. Propón los comandos exactos en bloques listos para copiar y deja que la persona los ejecute. Lo mismo para instalar, descargar, borrar o cambiar configuración del sistema.

Antes de cualquier cambio, lee y sigue siempre:

1. `docs/2026-12-03-ritual-git.md`: flujo de Git y GitHub (bloques A → B → C, nunca trabajar en `main`, `git add` por ruta).
2. `docs/2026-12-03-principios-arquitectura.md`: principios comunes a todo el repo. El logging JSONL estructurado es obligatorio desde la primera fase.
3. Las reglas de la carpeta donde trabajas: `coach/AGENTS.md` o `scoring/AGENTS.md`. No apliques las reglas de una carpeta en la otra. `app/` no tiene `AGENTS.md`: sigue los principios comunes (con las excepciones anotadas ahí) y lo que dice `app/README.md`.

Carpetas: `app/` (la entrega final: aplicación en vivo y con grabaciones, Meyer), `coach/` (cuerpo y retroalimentación, Meyer), `scoring/` (puntaje de la diana, compañero), `docs/` (compartido). `docs/research.md` tiene la investigación.
