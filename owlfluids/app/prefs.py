"""Per-user app preferences: window layout, last folder and recent systems (Qt settings, not the repo)."""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import QSettings

RECENT_MAX = 8


def settings() -> QSettings:
    """The user's settings; OWLFLUIDS_SETTINGS (a file path) points them elsewhere, as the tests do."""
    path = os.environ.get("OWLFLUIDS_SETTINGS")
    if path:
        return QSettings(path, QSettings.IniFormat)
    return QSettings(QSettings.IniFormat, QSettings.UserScope, "OwlFluids", "OwlFluids")


def recent() -> list[str]:
    """Recently opened or saved systems, newest first, that still exist."""
    files = settings().value("recent", []) or []
    if isinstance(files, str):  # a one-item list comes back as a plain string
        files = [files]
    return [f for f in files if Path(f).is_file()]


def add_recent(path: str | Path) -> None:
    path = str(Path(path).resolve())
    s = settings()
    files = [path] + [f for f in recent() if f != path]
    s.setValue("recent", files[:RECENT_MAX])
    s.setValue("last_dir", str(Path(path).parent))


def last_dir() -> str:
    return str(settings().value("last_dir", "") or "")


def synnax_connection() -> dict:
    """The Synnax host and login last used on this machine (kept here, never in a system file)."""
    s = settings()
    out = {}
    for key in ("host", "port", "username", "password", "secure", "desktop"):
        v = s.value(f"synnax/{key}")
        if v is None or v == "":
            continue
        if key == "port":
            try:
                v = int(v)
            except (TypeError, ValueError):
                continue
        elif key in ("secure", "desktop"):
            v = v if isinstance(v, bool) else str(v).lower() in ("true", "1", "yes")
        out[key] = v
    return out


def set_synnax_connection(conn: dict) -> None:
    s = settings()
    for key, v in conn.items():
        s.setValue(f"synnax/{key}", v)


def sound() -> tuple[bool, float]:
    """Whether run sounds are on (off until turned on) and their volume, 0-1."""
    s = settings()
    on = s.value("sound/on", False)
    on = on if isinstance(on, bool) else str(on).lower() in ("true", "1", "yes")
    try:
        vol = min(max(float(s.value("sound/volume", 0.5)), 0.0), 1.0)
    except (TypeError, ValueError):
        vol = 0.5
    return on, vol


def set_sound(on: bool | None = None, volume: float | None = None) -> None:
    s = settings()
    if on is not None:
        s.setValue("sound/on", bool(on))
    if volume is not None:
        s.setValue("sound/volume", float(volume))
