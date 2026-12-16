"""Arranque: `cd app && PYTHONPATH=src .venv/bin/python -m dartapp`."""

import json
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import urllib.request
from collections.abc import Sequence
from pathlib import Path

from dartapp import devices
from dartapp.analyze import CONFIG_PATH, DATA_DIR
from dartapp.board import Board
from dartapp.capture import Capture
from dartapp.config import load_config, resolve_path
from dartapp.live import Live
from dartapp.logs import Session
from dartapp.pose import PoseEstimator
from dartapp.rules import load_rules
from dartapp.server import make_server
from dartapp.service import Service
from dartapp.video import read_clip

TEMP_PREFIX = "dartapp-clips-"
OPEN = "--abrir"  # abre la página en el navegador cuando la app ya está lista
CLOSING_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


def load_or_create_key(path: Path) -> str:
    """La clave de la dirección; se crea la primera vez y no cambia, para que sirva el ícono del iPhone."""
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    key = load_config(path).get("key") if text else None
    if not key:
        key = secrets.token_urlsafe(6)
        path.write_text(f'key = "{key}"\n{text}', encoding="utf-8")
    return key


def _output(*command: str) -> str:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _print_addresses(port: int, key: str) -> None:
    name, ip = _output("scutil", "--get", "LocalHostName"), _output("ipconfig", "getifaddr", "en0")
    print(f"\nEn esta Mac:\n  http://localhost:{port}/{key}/")
    print(f"En el proyector:\n  http://localhost:{port}/{key}/proyector")
    print("En un teléfono (misma red Wi-Fi):")
    if name:
        print(f"  http://{name}.local:{port}/{key}/")
    if ip:
        print(f"  http://{ip}:{port}/{key}/   (si la otra no abre)")
    if not (name or ip):
        print(f"  http://<IP de esta computadora>:{port}/{key}/")
    print("\nCtrl+C para cerrar.", flush=True)


def _already_open(url: str) -> bool:
    """Si en esa dirección contesta esta misma app, y no otro programa."""
    try:
        with urllib.request.urlopen(f"{url}api/state", timeout=2) as r:
            return "training" in json.load(r)
    except (OSError, ValueError):
        return False


def _remove_leftovers(current: Path) -> None:
    """Borra los videos temporales que dejó un cierre forzado. Solo cuando ya se sabe que no hay otra copia abierta."""
    for folder in current.parent.glob(f"{TEMP_PREFIX}*"):
        if folder != current:
            shutil.rmtree(folder, ignore_errors=True)


def _close_on_signals() -> None:
    """Terminar el proceso o cerrar la ventana de Terminal cierra igual que Ctrl+C, y una sola vez."""

    def stop(signum, frame):
        for s in CLOSING_SIGNALS:
            signal.signal(s, signal.SIG_IGN)
        raise KeyboardInterrupt

    for s in CLOSING_SIGNALS:
        signal.signal(s, stop)


def make_capture(camera_id: str, width: int, height: int, **options) -> Capture:
    """`Capture` por identificador: cada vez que reabre, busca qué número tiene esa cámara en ese momento."""
    return Capture(camera_id, width, height, capture_factory=lambda i: devices.open_camera(i, width, height), **options)


def run(config_path: Path, data_dir: Path, host: str = "", options: Sequence[str] = ()) -> int:
    """Corre la app hasta que se cierre. `data_dir` guarda la clave, los logs y lo que se ajustó."""
    cfg = load_config(config_path)
    port = cfg["server"]["port"]
    model = resolve_path(config_path, cfg["coach"]["model"])
    rules_path = resolve_path(config_path, cfg["coach"]["rules"])
    for path in (model, rules_path):
        if not path.is_file():
            print(f"Falta {path}. Actualiza el repo: app/ lee ese archivo de coach/.", file=sys.stderr)
            return 2

    def read(path, on_progress):
        pose = PoseEstimator(model)  # uno por clip: el seguimiento no debe arrastrar el clip anterior
        try:
            return read_clip(path, pose, cfg, on_progress)
        finally:
            pose.close()

    key = load_or_create_key(data_dir / "settings.local.toml")
    url = f"http://localhost:{port}/{key}/"
    session = Session(data_dir / "logs", config_path, rules_path)
    try:
        _close_on_signals()
        with tempfile.TemporaryDirectory(prefix=TEMP_PREFIX) as uploads:
            rules = load_rules(rules_path)
            pointer = resolve_path(config_path, cfg["scoring"]["pointer"])
            live = Live(
                cfg,
                rules,
                session,
                pointer,
                make_capture=make_capture,
                make_pose=lambda: PoseEstimator(model),
                cameras=devices.refresh,
                allowed=devices.allowed,
                board=Board(
                    resolve_path(config_path, cfg["scoring"]["folder"]),
                    data_dir / "baselines" / "board_cameras.json",
                    lambda event, **fields: session.emit("diagnostics", event, **fields),
                ),
            )
            service = Service(cfg, rules, session, data_dir / "baselines" / "noise_floor.json", read, live)
            try:
                server = make_server(service, key, cfg, Path(uploads), host)
            except OSError as exc:
                if OPEN in options and _already_open(url):
                    print("La app ya estaba abierta. Puedes cerrar esta ventana.")
                    subprocess.run(["open", url], check=False)
                    return 0
                session.emit("diagnostics", "startup_failed", port=port, reason=repr(exc))
                print(f"No pude abrir el puerto {port}: {exc.strerror}. ¿Ya está abierta la app?", file=sys.stderr)
                return 2
            _remove_leftovers(Path(uploads))
            threading.Thread(target=server.serve_forever, name="web", daemon=True).start()
            try:
                _print_addresses(port, key)
                if OPEN in options:
                    subprocess.run(["open", url], check=False)
                while not service.quitting:
                    service.run_once(0.5)
                session.emit("diagnostics", "session_end")
            finally:
                service.close()
                server.shutdown()
                server.server_close()
    except KeyboardInterrupt:
        session.emit("diagnostics", "session_end")
    finally:
        session.close()
    return 0


def main() -> int:
    return run(CONFIG_PATH, DATA_DIR, options=sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
