"""Arranque y cierre del programa completo, en un proceso aparte."""

import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import time

import pytest

from dartapp import __main__ as main_module
from dartapp.__main__ import _already_open
from test_throws import APP

# El programa real, con la lectura del video sustituida por una que no termina.
SCRIPT = """
import sys, time
from pathlib import Path
from dartapp import __main__ as m
m.PoseEstimator = lambda model: type("P", (), {"close": lambda self: None})()
m.read_clip = lambda *a: time.sleep(60)
raise SystemExit(m.run(Path(sys.argv[1]), Path(sys.argv[2]), host="127.0.0.1"))
"""


class Program:
    def __init__(self, tmp_path):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.data, self.temp = tmp_path / "datos", tmp_path / "temporal"
        self.data.mkdir()
        self.temp.mkdir()
        (self.data / "settings.local.toml").write_text('key = "clave"\n')
        text = (APP / "config.toml").read_text(encoding="utf-8")
        text = text.replace('"../coach/', f'"{APP.parent}/coach/').replace("port = 8000", f"port = {self.port}")
        self.config = tmp_path / "config.toml"
        self.config.write_text(text, encoding="utf-8")

    def start(self):
        env = {**os.environ, "PYTHONPATH": str(APP / "src"), "TMPDIR": str(self.temp)}
        command = [sys.executable, "-c", SCRIPT, str(self.config), str(self.data)]
        return subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def request(self, method, path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request(method, f"/clave{path}", body)
            r = conn.getresponse()
            return r.status, r.read()
        finally:
            conn.close()

    def wait_until(self, check):
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            try:
                if check():
                    return
            except OSError:
                pass
            time.sleep(0.05)
        raise AssertionError("no llegó a tiempo")

    def events(self):
        return [json.loads(x)["event"] for p in self.data.glob("logs/*/diagnostics.jsonl") for x in p.read_text().splitlines()]


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
def test_closing_mid_analysis_leaves_no_video(tmp_path, sig):
    program = Program(tmp_path)
    p = program.start()
    try:
        program.wait_until(lambda: program.request("POST", "/api/start", '{"mode": "free"}')[0] == 200)
        assert program.request("POST", "/api/clip?id=a&kind=round", b"video")[0] == 202
        program.wait_until(lambda: json.loads(program.request("GET", "/api/state")[1])["job"]["status"] == "analyzing")
        assert [f for f in program.temp.rglob("*") if f.is_file()]
        p.stdout.close()  # al cerrar la ventana de Terminal ya no hay dónde imprimir
        p.send_signal(sig)
        assert p.wait(10) == 0
    finally:
        p.kill()
    assert list(program.temp.iterdir()) == []
    assert program.events()[-1] == "session_end"


def test_closing_from_the_page(tmp_path):
    program = Program(tmp_path)
    p = program.start()
    try:
        program.wait_until(lambda: program.request("POST", "/api/quit", "{}")[0] == 200)
        assert p.wait(10) == 0
    finally:
        p.kill()
    assert program.events()[-1] == "session_end"


def test_start_removes_videos_left_by_a_crash(tmp_path):
    program = Program(tmp_path)
    old = program.temp / "dartapp-clips-viejo"
    old.mkdir()
    (old / "clip").write_bytes(b"video")
    other = program.temp / "otra-cosa"
    other.mkdir()
    p = program.start()
    try:
        program.wait_until(lambda: program.request("GET", "/api/state")[0] == 200)
        program.wait_until(lambda: not old.exists())
        assert other.exists()
    finally:
        p.kill()
        p.wait()


def test_second_copy_does_not_touch_the_first(tmp_path):
    program = Program(tmp_path)
    first = program.start()
    try:
        program.wait_until(lambda: program.request("GET", "/api/state")[0] == 200)
        folders = set(program.temp.iterdir())
        second = program.start()
        assert second.wait(15) == 2 and "¿Ya está abierta la app?" in second.stdout.read()
        assert set(program.temp.iterdir()) == folders
        assert _already_open(f"http://127.0.0.1:{program.port}/clave/")  # doble clic dos veces: solo se muestra la página
        assert not _already_open(f"http://127.0.0.1:{program.port}/otra/")
        assert "startup_failed" in program.events()
    finally:
        first.kill()
        first.wait()


@pytest.mark.parametrize("chosen", [True, False])
def test_data_folder_can_be_chosen(tmp_path, chosen):
    """En Docker los datos van a un volumen; sin la variable, a `app/` como siempre."""
    env = {k: v for k, v in os.environ.items() if k != "DARTAPP_DATA"} | {"PYTHONPATH": str(APP / "src")}
    if chosen:
        env["DARTAPP_DATA"] = str(tmp_path)
    code = "from dartapp.analyze import DATA_DIR, FLOOR_PATH; print(DATA_DIR); print(FLOOR_PATH)"
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout
    folder = tmp_path if chosen else APP
    assert out.splitlines() == [str(folder), str(folder / "baselines" / "noise_floor.json")]


def test_phone_address_when_the_name_is_unknown(monkeypatch, capsys):
    monkeypatch.setattr(main_module, "_output", lambda *command: "")  # en Docker no existen scutil ni ipconfig
    main_module._print_addresses(8000, "clave")
    assert "http://<IP de esta computadora>:8000/clave/" in capsys.readouterr().out
