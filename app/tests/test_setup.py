"""La base del proyecto: archivos de coach/ que se leen y separación de código."""

import re
from pathlib import Path

from dartapp.config import load_config, resolve_path

APP = Path(__file__).resolve().parents[1]
CONFIG = APP / "config.toml"


def test_coach_files_resolve():
    coach = load_config(CONFIG)["coach"]
    assert resolve_path(CONFIG, coach["model"]).is_file()
    assert resolve_path(CONFIG, coach["rules"]).is_file()


def test_no_import_from_other_folders():
    for path in (APP / "src").rglob("*.py"):
        assert not re.search(r"^\s*(from|import) (coach|scoring)\b", path.read_text(encoding="utf-8"), re.M), path
