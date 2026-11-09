"""Screen capture for `/look` (S16): one Wayland screenshot via grim.

`capture()` takes a png the same pipeline `/img` already accepts — the
vision encoder of the active provider handles the rest. grim is the
Hyprland/wlroots way; outside Wayland without grim it degrades with an
actionable message, same spirit as the hyprctl readers.
"""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path


class LookError(Exception):
    """Screen capture could not run or failed."""


def _run(cmd, **kw):
    """Subprocess seam: tests monkeypatch this."""
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def capture(dest: str | None = None) -> Path:
    """One full-screen capture into `dest` (or a temp png); returns Path.

    No check of the compositor: grim either works or LookError says why.
    """
    if dest:
        path = Path(dest)
    else:
        path = Path(tempfile.mktemp(prefix="ana-look-", suffix=".png"))
    try:
        proc = _run(["grim", str(path)])
    except OSError as exc:  # binary absent (FileNotFoundError), no exec bit...
        raise LookError(
            f"screenshot capture failed: {exc.__class__.__name__} — "
            "install grim (wayland compositor screenshot tool)") from None
    if proc.returncode != 0:
        detail = (proc.stderr or "").strip().splitlines()
        raise LookError(
            "screenshot capture failed: grim "
            f"{'— ' + detail[-1] if detail else 'returned non-zero'}")
    if not path.exists():
        raise LookError(
            f"screenshot capture failed: grim did not write {path}")
    return path
