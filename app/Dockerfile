# El modo "Con grabaciones", en Linux. En vivo necesita las cámaras de la Mac y no corre aquí (ver README.md).
# Se construye con la raíz del repo como contexto: el modelo de pose y las reglas se leen de coach/.
FROM python:3.12.16-slim-trixie

# Lo que OpenCV y MediaPipe cargan al importarse y la imagen "slim" no trae.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libegl1 libgl1 libgles2 libglib2.0-0t64 libportaudio2 \
    && rm -rf /var/lib/apt/lists/*

# Las librerías van antes que el código: cambiar el código no las vuelve a descargar.
COPY app/requirements.txt /repo/app/requirements.txt
RUN pip install --no-cache-dir -r /repo/app/requirements.txt

COPY coach/rules.toml /repo/coach/
COPY coach/models/pose_landmarker_full.task /repo/coach/models/
COPY app/ /repo/app/

# Logs, mediciones y clave van a /datos, que compose.yaml guarda en un volumen. Nunca a la imagen.
RUN useradd --create-home dardos && mkdir /datos && chown dardos /datos
USER dardos
WORKDIR /repo/app
ENV DARTAPP_DATA=/datos MPLCONFIGDIR=/tmp/matplotlib PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["python", "-m", "dartapp"]
