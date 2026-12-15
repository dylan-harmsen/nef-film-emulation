"""Where things live, both when running from source and from the packaged .exe."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def frozen() -> bool:
    """True inside the PyInstaller bundle."""
    return bool(getattr(sys, "frozen", False))


def ui_dist() -> Path:
    if frozen():
        return Path(sys._MEIPASS) / "ui" / "dist"  # type: ignore[attr-defined]
    return Path(__file__).resolve().parents[2] / "ui" / "dist"


def data_dir() -> Path:
    """Per-user app data: logs and the app window's browser storage."""
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share")
    d = Path(base) / "filmsim"
    d.mkdir(parents=True, exist_ok=True)
    return d
