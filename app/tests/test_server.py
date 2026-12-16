"""Rutas HTTP, clave, envíos cortados y arranque."""

import http.client
import json
import socket
import threading
import time

import pytest

from dartapp.__main__ import load_or_create_key
from dartapp.server import make_server
from test_service import Rig

KEY = "clave-de-prueba"


class Client:
    def __init__(self, rig, server):
        self.rig, self.port = rig, server.server_address[1]

    def request(self, method, path, body=None, key=KEY, headers={}):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request(method, f"/{key}{path}", body, headers)
            r = conn.getresponse()
            return r.status, r.read(), r
        finally:
            conn.close()

    def post(self, path, data):
        status, body, _ = self.request("POST", path, json.dumps(data))
        return status, json.loads(body)

    def state(self):
        return json.loads(self.request("GET", "/api/state")[1])

    def uploads(self):
        return list(self.rig.tmp.glob("subidas/*"))


@pytest.fixture
def web(tmp_path):
    rig = Rig(tmp_path)
    uploads = tmp_path / "subidas"
    uploads.mkdir()
    cfg = {"server": {"port": 0, "max_upload_mb": 1}}
    server = make_server(rig.service, KEY, cfg, uploads, host="127.0.0.1")
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    yield Client(rig, server)
    server.shutdown()
    server.server_close()
    rig.session.close()


def test_state(web):
    status, body, r = web.request("GET", "/api/state")
    assert status == 200 and r.getheader("Content-Type") == "application/json; charset=utf-8"
    assert r.getheader("Cache-Control") == "no-store"
    assert json.loads(body)["training"]["mode"] is None


def test_state_tells_the_page_version(web):
    version = web.state()["version"]
    assert version and version == web.state()["version"]


def test_upload_and_analyze(web):
    assert web.post("/api/start", {"mode": "routine"})[0] == 200
    body = bytes(range(256)) * 2000  # medio MB
    assert web.request("POST", "/api/clip?id=abc-1&kind=round", body)[0] == 202
    (path,) = web.uploads()
    assert path.read_bytes() == body
    assert web.rig.service.run_once(0)
    s = web.state()
    assert s["job"]["status"] == "done" and s["round"]["round_id"] == "abc-1"
    assert web.uploads() == []
    assert web.post("/api/hits", {"round_id": "abc-1", "hits": 3})[0] == 200
    assert web.state()["training"]["round_number"] == 2


def test_wrong_key_is_404(web):
    for key in ("otra", "", KEY + "x", "%C3%B1"):
        for method, path in (("GET", "/api/state"), ("GET", "/"), ("POST", "/api/start")):
            assert web.request(method, path, "{}" if method == "POST" else None, key=key)[0] == 404


@pytest.mark.parametrize("path", ["/nada", "/api", "/../config.toml", "/phone.html", "/api/state/x"])
def test_unknown_paths_are_404(web, path):
    assert web.request("GET", path)[0] == 404
    assert web.request("POST", path, "{}")[0] == 404


def test_upload_without_mode_is_400_and_leaves_nothing(web):
    assert web.request("POST", "/api/clip?id=a&kind=round", b"x")[0] == 400
    assert web.uploads() == []


@pytest.mark.parametrize("query", ["", "?id=a", "?id=../a&kind=round", "?id=&kind=round", "?id=a&kind=otra"])
def test_upload_with_bad_query_is_400(web, query):
    web.post("/api/start", {"mode": "free"})
    assert web.request("POST", f"/api/clip{query}", b"x")[0] == 400
    assert web.uploads() == []


def test_busy_is_409(web):
    web.post("/api/start", {"mode": "free"})
    web.request("POST", "/api/clip?id=a&kind=round", b"x")
    assert web.request("POST", "/api/clip?id=b&kind=round", b"x")[0] == 409
    assert web.post("/api/start", {"mode": "free"})[0] == 409
    assert len(web.uploads()) == 1


def test_upload_needs_length(web):
    web.post("/api/start", {"mode": "free"})
    conn = http.client.HTTPConnection("127.0.0.1", web.port, timeout=5)
    conn.putrequest("POST", f"/{KEY}/api/clip?id=a&kind=round")
    conn.endheaders()
    assert conn.getresponse().status == 411
    conn.close()


def test_empty_upload_is_400(web):
    web.post("/api/start", {"mode": "free"})
    assert web.request("POST", "/api/clip?id=a&kind=round", b"")[0] == 400


def test_too_big_is_413(web):
    web.post("/api/start", {"mode": "free"})
    assert web.request("POST", "/api/clip?id=a&kind=round", b"x" * (1024 * 1024 + 1))[0] == 413
    assert web.uploads() == []


def test_truncated_upload(web):
    web.post("/api/start", {"mode": "free"})
    s = socket.create_connection(("127.0.0.1", web.port), timeout=5)
    s.sendall(f"POST /{KEY}/api/clip?id=a&kind=round HTTP/1.1\r\nHost: x\r\nContent-Length: 1000\r\n\r\n".encode() + b"x" * 400)
    deadline = time.monotonic() + 5
    while not web.uploads() and time.monotonic() < deadline:
        time.sleep(0.01)
    s.close()
    while web.uploads() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert web.uploads() == [] and web.state()["job"] is None
    assert web.request("POST", "/api/clip?id=a&kind=round", b"x" * 1000)[0] == 202


@pytest.mark.parametrize("body", ["", "no es json", "[]", "{}", '{"mode": "otra"}', '{"mode": 3}'])
def test_bad_start_is_400(web, body):
    assert web.request("POST", "/api/start", body)[0] == 400


@pytest.mark.parametrize("body", ["{}", '{"round_id": "a", "hits": 9}', '{"round_id": "otra", "hits": 1}'])
def test_bad_hits_is_400(web, body):
    web.post("/api/start", {"mode": "routine"})
    web.request("POST", "/api/clip?id=a&kind=round", b"x")
    web.rig.service.run_once(0)
    assert web.request("POST", "/api/hits", body)[0] == 400


def test_key_is_created_once_and_kept(tmp_path):
    path = tmp_path / "settings.local.toml"
    key = load_or_create_key(path)
    assert len(key) >= 8 and load_or_create_key(path) == key


def test_key_respects_other_settings(tmp_path):
    path = tmp_path / "settings.local.toml"
    path.write_text("[otra]\nx = 1\n")
    key = load_or_create_key(path)
    assert load_or_create_key(path) == key and "[otra]\nx = 1\n" in path.read_text()


@pytest.mark.parametrize("route, title", [("/", "Dardos"), ("/proyector", "Proyector")])
def test_pages_are_self_contained(web, route, title):
    status, body, r = web.request("GET", route)
    page = body.decode("utf-8")
    assert status == 200 and r.getheader("Content-Type") == "text/html; charset=utf-8"
    assert f"<title>{title}</title>" in page
    page = page.replace("http://www.w3.org/2000/svg", "")  # el nombre de SVG: no se conecta a nada
    assert "http://" not in page and "https://" not in page


@pytest.mark.parametrize("name", ["mueble.jpg", "madera.jpg"])
def test_pictures_of_the_pages(web, name):
    status, body, r = web.request("GET", f"/{name}")
    assert status == 200 and body.startswith(b"\xff\xd8") and r.getheader("Content-Type") == "image/jpeg"
    assert web.request("GET", f"/{name}", key="otra")[0] == 404


def events(web, name):
    return [x for x in web.rig.lines("diagnostics") if x["event"] == name]


def test_cut_upload_is_logged(web):
    web.post("/api/start", {"mode": "free"})
    s = socket.create_connection(("127.0.0.1", web.port), timeout=5)
    s.sendall(f"POST /{KEY}/api/clip?id=a&kind=round HTTP/1.1\r\nHost: x\r\nContent-Length: 1000\r\n\r\n".encode() + b"x" * 400)
    s.close()
    deadline = time.monotonic() + 5
    while not events(web, "clip_interrupted") and time.monotonic() < deadline:
        time.sleep(0.01)
    (line,) = events(web, "clip_interrupted")
    assert (line["clip_id"], line["bytes_received"], line["bytes_expected"]) == ("a", 400, 1000)


def test_rejections_are_logged(web):
    web.request("POST", "/api/clip?id=a&kind=round", b"x")  # sin modo: 400
    web.post("/api/start", {"mode": "free"})
    web.request("POST", "/api/clip?id=b&kind=round", b"x" * (1024 * 1024 + 1))  # 413
    web.request("POST", "/api/clip?id=c&kind=round", b"x")
    web.request("POST", "/api/clip?id=d&kind=round", b"x")  # 409
    web.request("POST", "/api/hits", "{}")  # 400
    got = [(x["route"], x["status"]) for x in events(web, "request_rejected")]
    assert got == [("/api/clip", 400), ("/api/clip", 413), ("/api/clip", 409), ("/api/hits", 400)]
    assert KEY not in json.dumps(events(web, "request_rejected"))


def test_full_disk_is_not_a_cut_connection(web, monkeypatch):
    from dartapp import server

    def full(*args, **kwargs):
        raise OSError(28, "No space left on device")

    web.post("/api/start", {"mode": "free"})
    monkeypatch.setattr(server.tempfile, "NamedTemporaryFile", full)
    status, body, _ = web.request("POST", "/api/clip?id=a&kind=round", b"x" * 1000)
    assert status == 507 and json.loads(body)["message"] == "La Mac no pudo guardar el video. Revisa que tenga espacio."
    (line,) = events(web, "request_failed")
    assert "No space left" in line["traceback"]


def test_unexpected_failure_is_logged_and_answered(web, monkeypatch):
    monkeypatch.setattr(web.rig.service, "start", lambda mode: 1 / 0)
    assert web.request("POST", "/api/start", '{"mode": "free"}')[0] == 500
    assert "ZeroDivisionError" in events(web, "request_failed")[0]["traceback"]
