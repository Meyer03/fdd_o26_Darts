# Ritual de Git y GitHub para este repositorio

Adaptado de "El ritual" del curso Fuentes de Datos (Otoño 2026):
https://rayalucaria.org/fdd_o26/git-y-github/github/el-ritual/index.html

Este repo (`Meyer03/fdd_o26_Darts`) es un repo de equipo, no un fork del curso. Por eso no hay remoto `upstream`: `main` en GitHub (`origin`) es la fuente de verdad. Fuera de eso, el ritual es el mismo: **tres bloques, siempre en orden A → B → C, siempre desde la raíz del repo.**

> Si el profesor pide entregar este proyecto dentro del fork del curso (`estudiantes/$GHUSER/...`), se usa el ritual original sin adaptar.

---

## Reglas fijas

1. **Nunca se trabaja en `main`.** `main` es la copia común del equipo; todo cambio entra por pull request.
2. **Cada quien escribe solo en su carpeta** (el "espejo" del curso):
   - `app/` — la aplicación de la entrega final (Meyer). Lee `coach/` y abre `scoring/`, pero no los modifica.
   - `coach/` — seguimiento del cuerpo y retroalimentación (Meyer).
   - `scoring/` — detección del dardo y puntaje (compañero).
   - `docs/` — compartido; cambios aquí se avisan al otro antes de abrir el PR.
   - Archivos de la raíz (`AGENTS.md`, `CLAUDE.md`, `README.md`, `.gitignore`): solo por acuerdo de los dos.
3. **`git add` por ruta, nunca `git add .`**
4. **Una branch por tarea**, que nace de `main` recién actualizado.
5. **Quien no escribió el PR lo revisa y lo mergea** (en el curso mergea el profesor; aquí hace ese papel el compañero). Después del merge, botón "Delete branch". No hay más limpieza.
6. **Todos los comandos de Git los ejecuta una persona.** Commits, pushes, merges, cambios de branch y PRs los hace un humano. Un agente de IA solo propone los comandos exactos y el mensaje del commit; nunca los ejecuta.

### Convenciones de nombres
- Branch: `<tipo>-<tema-corto>`, p. ej. `app-modo-en-vivo`, `coach-deteccion-lanzamiento`, `scoring-calibracion-diana`, `docs-diseno`.
- Commit: `<area>: <qué cambió>` en presente, p. ej. `coach: detector de lanzamiento por pico de muñeca`. **Una hipótesis por commit** (ver principios).
- PR: título igual al commit principal; descripción con *qué*, *por qué* y *evidencia* (logs, métricas antes/después).

---

## Paso 0 — una vez por persona

```bash
cd ~/code
git clone https://github.com/Meyer03/fdd_o26_Darts.git
cd fdd_o26_Darts
git remote -v
```

Debe mostrar 2 líneas con `origin`. (El compañero necesita acceso de colaborador en GitHub.)

> Arranque único del repo: `main` está vacío. El primer PR necesita que `main` tenga al menos un commit; se crea uno inicial (README + `.gitignore`) acordado entre los dos.

---

## Cada tarea

Inicio:

```bash
cd ~/code/fdd_o26_Darts
```

### Bloque A — PONTE AL DÍA

```bash
git switch main
git fetch origin
git merge origin/main
```

`fetch` baja sin tocar tus archivos; `merge` es cuando cambian.

### Bloque B — ABRE TU ESPACIO

```bash
git switch -c coach-nombre-de-la-tarea
```

Trabaja solo dentro de tu carpeta (`app/`, `coach/` o `scoring/`).

### Bloque C — ENTREGA

```bash
git status
git add coach/ruta/que/cambiaste
git status
git commit -m "coach: qué cambió"
git push -u origin coach-nombre-de-la-tarea
```

El segundo `git status` debe mostrar eso, y nada más. Después, en el navegador: **Compare & pull request** y revisa las cuatro casillas:

| Casilla | Debe decir |
|---|---|
| base repository | `Meyer03/fdd_o26_Darts` |
| base | `main` |
| head repository | `Meyer03/fdd_o26_Darts` |
| compare | tu branch (nunca `main`) |

Pushes posteriores en la misma branch: `git push`.

---

## Problemas frecuentes

**Olvidé el bloque A y mi branch nació atrasada.**

```bash
git log --oneline coach-mi-tarea..origin/main
```

Si no sale vacío, arréglalo:

```bash
git switch main
git fetch origin && git merge origin/main
git switch coach-mi-tarea
git merge main
git push
```

**`git branch -d` se niega.** Casi siempre falta un `push`. No escales a `-D` sin revisar.

**Conflicto al hacer merge.** Para y avisa al otro; si el conflicto toca la carpeta del otro, lo resuelve su dueño.
