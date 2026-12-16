#!/bin/zsh
# Doble clic: abre la app y su página. Esta ventana se puede minimizar; al cerrarla se cierra la app.
cd "${0:A:h}" || exit 1
if [[ ! -x .venv/bin/python ]]; then
  echo "Falta preparar la app en esta Mac. Los pasos están en README.md, en la sección Instalar."
  exit 1
fi
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src exec caffeinate -i .venv/bin/python -m dartapp --abrir
