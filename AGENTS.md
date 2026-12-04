# Instrucciones para agentes — fdd_o26_Darts

**Regla principal: los humanos ejecutan todos los commits y comandos de Git.** Nunca corras `git add`, `git commit`, `git push`, `git merge`, `git switch` ni abras o mergees PRs. Propón los comandos exactos en bloques listos para copiar y deja que la persona los ejecute. Lo mismo para instalar, borrar o cambiar configuración del sistema.

Antes de cualquier cambio, lee y sigue siempre:

1. `docs/2026-12-03-ritual-git.md` — flujo de Git y GitHub (bloques A → B → C, nunca trabajar en `main`, `git add` por ruta).
2. `docs/2026-12-03-principios-arquitectura.md` — principios de código y arquitectura. El logging JSONL estructurado es obligatorio desde la primera fase.

Contexto del proyecto:
- `docs/research.md` — investigación.
- `docs/superpowers/specs/` — diseño aprobado.

Carpetas: `coach/` (cuerpo y retroalimentación), `scoring/` (puntaje de la diana), `docs/` (compartido).
