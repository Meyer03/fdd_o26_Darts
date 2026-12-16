"""Servidor web local: las dos páginas, el estado, la recepción de clips y las órdenes del modo en vivo.

Todas las rutas van bajo `/<clave>/`. Sin la clave, cualquier dirección responde 404.
"""

import hashlib
import hmac
import json
import re
import sys
import tempfile
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from dartapp.service import Busy, Service
from dartapp.types import Refused

WEB_DIR = Path(__file__).parent / "web"
PAGES = {"/": "phone.html", "/proyector": "projector.html"}
IMAGES = {"/mueble.jpg": "mueble.jpg", "/madera.jpg": "madera.jpg"}
REPLAY = re.compile(r"/api/live/replay/([A-Za-z0-9-]{1,64})")
CHUNK = 1024 * 1024
MAX_JSON = 10_000
DRAIN_FACTOR = 3  # cuánto se lee y se tira de un clip demasiado grande para poder contestarle
CLIP_ID = re.compile(r"[A-Za-z0-9-]{1,64}")


class _Handler(BaseHTTPRequestHandler):
    timeout = 60  # s sin recibir nada: un envío abandonado no ocupa el hilo para siempre
    service: Service
    key: bytes
    max_bytes: int
    upload_dir: Path
    version: str  # cambia con las páginas: una que quedó abierta de antes se recarga sola

    def log_message(self, format, *args):
        """Sin registro de accesos: la dirección lleva la clave."""

    # --- respuestas ---

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, data: dict) -> None:
        body = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        self._send(status, body, "application/json; charset=utf-8")

    def _problem(self, status: int, message: str, reason: str = "") -> None:
        if status != 404:
            self.service.log(
                "request_rejected",
                route=self._route(),
                status=status,
                reason=reason or message,
                content_length=self.headers.get("Content-Length"),
            )
        self._json(status, {"message": message})

    def _route(self) -> str | None:
        """La ruta sin la clave, o `None` si la clave no es correcta."""
        _, _, rest = urlsplit(self.path).path.partition("/")
        key, slash, route = rest.partition("/")
        if not hmac.compare_digest(key.encode("utf-8", "replace"), self.key):
            return None
        return slash + route

    # --- rutas ---

    def do_GET(self):
        route = self._route()
        if route == "/api/state":
            self._json(200, {**self.service.state(), "version": self.version})
        elif route == "/api/live/preview.jpg" and (image := self.service.preview()):
            self._send(200, image, "image/jpeg")
        elif (match := REPLAY.fullmatch(route or "")) and (clip := self.service.replay(match[1])):
            self._json(200, clip)
        elif route in IMAGES:
            self._send(200, (WEB_DIR / IMAGES[route]).read_bytes(), "image/jpeg")
        elif route in PAGES:
            self._send(200, (WEB_DIR / PAGES[route]).read_bytes(), "text/html; charset=utf-8")
        else:
            self._problem(404, "No existe")

    def do_POST(self):
        route = self._route()
        try:
            if route == "/api/clip":
                self._receive_clip()
            elif route == "/api/start":
                self.service.start(self._read_json()["mode"])
                self._json(200, {})
            elif route == "/api/hits":
                data = self._read_json()
                self.service.set_hits(data["round_id"], data["hits"])
                self._json(200, {})
            elif route == "/api/projector":
                self.service.set_projector(self._read_json())
                self._json(200, {})
            elif route == "/api/quit":
                self._json(200, {})
                self.service.quitting = True
            elif route == "/api/live":
                data = self._read_json()
                self.service.command(data.pop("do"), **data)
                self._json(200, {})
            else:
                self._problem(404, "No existe")
        except Busy as exc:
            self._problem(409, str(exc))
        except Refused as exc:
            self._problem(409, str(exc))
        except (ValueError, KeyError, TypeError) as exc:
            self._problem(400, "No entendí la solicitud", repr(exc))
        except (ConnectionError, TimeoutError):
            raise  # ya no hay a quién contestarle: lo registra `_Server.handle_error`
        except Exception:
            self.service.log("request_failed", route=route, traceback=traceback.format_exc())
            self._json(500, {"message": "La Mac no pudo completar la solicitud."})

    def _length(self) -> int | None:
        value = self.headers.get("Content-Length", "")
        return int(value) if value.isdecimal() else None

    def _read_json(self) -> dict:
        length = self._length() or 0
        if not 0 < length <= MAX_JSON:
            raise ValueError("cuerpo vacío o demasiado grande")
        return json.loads(self.rfile.read(length))

    def _receive_clip(self) -> None:
        query = parse_qs(urlsplit(self.path).query)
        clip_id, kind = query.get("id", [""])[0], query.get("kind", [""])[0]
        length = self._length()
        if length is None:
            return self._problem(411, "Falta el tamaño del clip")
        if length > self.max_bytes:
            self._drain(min(length, self.max_bytes * DRAIN_FACTOR))
            return self._problem(413, "El clip es demasiado grande")
        if not CLIP_ID.fullmatch(clip_id) or length == 0:
            self._drain(length)
            raise ValueError("id o tamaño no válidos")
        path = None
        received = 0
        try:
            with tempfile.NamedTemporaryFile(dir=self.upload_dir, delete=False) as f:
                path = Path(f.name)
                while received < length:
                    data = self._read_chunk(length - received)
                    if not data:
                        break
                    received += len(data)
                    f.write(data)
        except OSError:  # al leer no se lanza (ver `_read_chunk`): es el disco
            self.service.log("request_failed", route="/api/clip", clip_id=clip_id, traceback=traceback.format_exc())
            if path:
                path.unlink(missing_ok=True)
            self._drain(length - received)
            return self._json(507, {"message": "La Mac no pudo guardar el video. Revisa que tenga espacio."})
        if received < length:
            path.unlink(missing_ok=True)
            self.close_connection = True
            self.service.log(
                "clip_interrupted", clip_id=clip_id, kind=kind, bytes_received=received, bytes_expected=length
            )
            return
        try:
            self.service.submit(clip_id, kind, path)
        except (Busy, ValueError):
            path.unlink(missing_ok=True)
            raise
        self._json(202, {})

    def _read_chunk(self, missing: int) -> bytes:
        """Hasta 1 MB del cuerpo; vacío si la conexión se cortó o pasó `timeout` sin datos."""
        try:
            return self.rfile.read(min(CHUNK, missing))
        except OSError:
            return b""

    def _drain(self, length: int) -> None:
        while length > 0 and (data := self._read_chunk(length)):
            length -= len(data)


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        """Una conexión que se cae a media respuesta se registra, en vez de ensuciar la terminal."""
        self.RequestHandlerClass.service.log("connection_failed", reason=repr(sys.exc_info()[1]))


def make_server(service: Service, key: str, cfg: dict, upload_dir: Path, host: str = "") -> ThreadingHTTPServer:
    """El servidor ya escuchando (falta `serve_forever`). `host` vacío = toda la red local."""
    handler = type(
        "Handler",
        (_Handler,),
        {
            "service": service,
            "key": key.encode(),
            "max_bytes": cfg["server"]["max_upload_mb"] * 1024 * 1024,
            "upload_dir": Path(upload_dir),
            "version": hashlib.sha256(b"".join((WEB_DIR / p).read_bytes() for p in PAGES.values())).hexdigest()[:12],
        },
    )
    return _Server((host, cfg["server"]["port"]), handler)
