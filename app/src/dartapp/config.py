# Copiado de coach/src/coach/config.py (2026-12-15). Los cambios de fórmula se hacen primero allá.
"""Carga, hash y snapshot de la configuración (solo lectura en ejecución)."""

import hashlib
import json
import shutil
import tomllib
from pathlib import Path


def load_config(path: Path) -> dict:
    """Devuelve el TOML tal cual, sin resolver rutas (el hash no depende de la máquina)."""
    with open(path, "rb") as f:
        return tomllib.load(f)


def config_hash(cfg: dict) -> str:
    """sha256 de la serialización JSON con claves ordenadas; primeros 12 hex."""
    payload = json.dumps(cfg, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


def snapshot_config(src: Path, session_dir: Path, name: str) -> Path:
    """Copia byte a byte `src` a `session_dir/name` y devuelve el destino."""
    session_dir.mkdir(parents=True, exist_ok=True)
    dest = session_dir / name
    shutil.copyfile(src, dest)
    return dest


def resolve_path(config_path: Path, value: str) -> Path:
    """Resuelve una ruta relativa contra la carpeta del config; las absolutas pasan igual."""
    p = Path(value)
    if p.is_absolute():
        return p
    return Path(config_path).parent.joinpath(p).resolve()
