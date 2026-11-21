"""Bestimmt den Projektordner (Daten, Checkpoints, Exporte) der Desktop-App."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

SETTINGS_DIR = Path(os.environ.get("APPDATA") or Path.home()) / "TLV-AI"
SETTINGS_FILE = SETTINGS_DIR / "desktop.json"


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def _load_settings() -> dict:
    try:
        return json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def load_pref(key: str, default: str | None = None) -> str | None:
    """Liest eine App-Einstellung (z. B. Farbschema) aus %APPDATA%\\TLV-AI\\desktop.json."""
    value = _load_settings().get(key, default)
    return value if isinstance(value, str) else default


def save_pref(key: str, value: str) -> None:
    data = _load_settings()
    data[key] = value
    try:
        SETTINGS_DIR.mkdir(parents=True, exist_ok=True)
        SETTINGS_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass


def save_root(root: Path) -> None:
    save_pref("project_root", str(root))


def default_new_root() -> Path:
    return Path.home() / "Documents" / "TLV-AI"


def _looks_like_project(path: Path) -> bool:
    return (path / "data").is_dir() or (path / "checkpoints").is_dir()


def find_root() -> Path | None:
    """Liefert den Projektordner oder ``None`` (dann muss der Nutzer einen wählen).

    Reihenfolge: ``TLV_AI_ROOT`` → Ordner der exe bzw. aktuelles Verzeichnis, falls dort Projektdaten
    liegen → zuletzt gewählter Ordner.
    """
    env_root = os.environ.get("TLV_AI_ROOT")
    if env_root:
        return Path(env_root).resolve()

    if is_frozen():
        # exe-Ordner selbst oder bis zu zwei Ebenen darüber (z. B. <Projekt>\dist\TLV-AI\TLV-AI.exe)
        exe_dir = Path(sys.executable).resolve().parent
        candidates = [exe_dir, exe_dir.parent, exe_dir.parent.parent]
    else:
        candidates = [Path.cwd()]
    for cand in candidates:
        if _looks_like_project(cand):
            return cand.resolve()

    saved = _load_settings().get("project_root")
    if saved and Path(saved).is_dir():
        return Path(saved).resolve()
    return None


def activate_root(root: Path) -> None:
    """Setzt den Projektordner prozessweit (Config-Defaults & relative Pfade)."""
    root.mkdir(parents=True, exist_ok=True)
    os.environ["TLV_AI_ROOT"] = str(root)
    os.chdir(root)
