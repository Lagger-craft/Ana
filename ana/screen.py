"""Umbriel/Wayland screen context: identify → policy gate → capture.

Stage 1 (spec odd/tasks/umbriel-screen-context.md): screen context is
explicitly user-initiated (``/screen`` in the REPL and the TUI,
``--screen`` in one-shot mode); a capture happens ONLY when the focused
window and its app id are identified with certainty (unknown, unparseable
or absent → no capture and no image bytes); the ``[screen].sensitive_apps``
check runs BEFORE grim; the capture is analyzed by the local Ollama
vision model only (spec T1-T4).

Pure policy plus thin subprocess seams — tests inject ``run=`` or stub
the CLIs, never a real compositor, grim or Ollama.
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from urllib.parse import urlsplit

#: Provider that MUST analyze screen captures (spec T3, local-only).
LOCAL_PROVIDER = "ollama"

#: Only loopback endpoints count as local (spec T4, provider hygiene).
LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

GRAB_FAILED_MSG = (
    "screen: la captura falló (grim no devolvió un PNG) — "
    "no se adjuntó nada")


def is_local_url(base_url: str) -> bool:
    """True only for loopback provider endpoints (never a cloud URL)."""
    host = (urlsplit(base_url).hostname or "").lower()
    return host in LOCAL_HOSTS


@dataclass(frozen=True)
class WindowInfo:
    app_id: str
    title: str = ""


@dataclass(frozen=True)
class CaptureDecision:
    allowed: bool
    sensitive: bool
    message: str


def _certain(app_id: str, title: str) -> WindowInfo | None:
    # app ids are single tokens (kitty, org.kde.konsole): an empty value,
    # a placeholder or embedded whitespace means identity is NOT certain.
    if not app_id or app_id in ("<none>", "none", "null"):
        return None
    if any(ch.isspace() for ch in app_id):
        return None
    return WindowInfo(app_id=app_id, title=title)


def parse_focused_window(text: str) -> WindowInfo | None:
    """Parse ``umbriel focused-window`` output; None unless certain.

    Live format (verified on this machine):
    ``*kitty\\t<title>\\t[tile WxH+X+Y]`` — the leading ``*`` marks the
    focused row, same as ``umbriel windows``. JSON is accepted too.
    Anything else fails closed: no capture.
    """
    out = (text or "").strip()
    if not out:
        return None
    first = out.splitlines()[0].strip()
    low = first.lower()
    if low.startswith("error") or "no focused window" in low:
        return None
    if first.startswith("{"):
        try:
            data = json.loads(first)
        except json.JSONDecodeError:
            return None
        if not isinstance(data, dict):
            return None
        return _certain(str(data.get("app_id") or ""),
                        str(data.get("title") or ""))
    if first.startswith("*"):
        first = first[1:]
    fields = first.split("\t")
    return _certain(fields[0].strip(),
                    fields[1].strip() if len(fields) > 1 else "")


def _session_env() -> dict:
    """Subprocess env with the XDG/Wayland spec defaults filled in.

    Keybind-launched shells (kglobalaccel, scripts) often strip both
    variables, and umbriel resolves its socket as
    ``umbriel-$WAYLAND_DISPLAY.sock`` under ``$XDG_RUNTIME_DIR``.
    """
    env = dict(os.environ)
    env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    env.setdefault("WAYLAND_DISPLAY", "wayland-0")
    return env


def identify_focused_window(run=None) -> WindowInfo | None:
    """The focused window with certainty, or None. Never raises."""
    run = run or subprocess.run
    try:
        proc = run(["umbriel", "focused-window"], capture_output=True,
                   text=True, timeout=10, check=False, env=_session_env())
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    return parse_focused_window(proc.stdout or "")


def decide_capture(window: WindowInfo | None,
                   sensitive_apps: Iterable[str]) -> CaptureDecision:
    """T1 capture gate + T2 pre-capture policy (checked BEFORE grim)."""
    if window is None:
        return CaptureDecision(
            False, False,
            "no capturé nada: no pude identificar con certeza la ventana "
            "en foco (app id desconocido, salida ilegible o Umbriel sin "
            "respuesta)")
    if window.app_id in set(sensitive_apps):
        return CaptureDecision(
            True, True,
            f"app sensible detectada ({window.app_id}): la captura se "
            "procesa SOLO local con el modelo de visión de Ollama — "
            "nunca se envía a otro proveedor")
    return CaptureDecision(True, False, "")


def grab_screen(run=None) -> bytes | None:
    """PNG bytes of the current screen; None when grim fails.

    Called ONLY after :func:`decide_capture` allowed the capture, so a
    refused window never produces image bytes.
    """
    run = run or subprocess.run
    try:
        # `-` is grim's stdout operand: without it grim exits 0 and
        # writes NOTHING (verified live against the running compositor).
        proc = run(["grim", "-"], capture_output=True, timeout=30,
                   check=False, env=_session_env())
    except (OSError, subprocess.TimeoutExpired):
        return None
    data = proc.stdout or b""
    if proc.returncode != 0 or not data.startswith(b"\x89PNG"):
        return None
    return data


def image_part(data: bytes) -> dict:
    """``{media_type, data(base64)}`` message image part for a capture."""
    return {"media_type": "image/png",
            "data": base64.b64encode(data).decode("ascii")}


def capture_for_context(sensitive_apps: Iterable[str],
                        announce: Callable[[str], None]) -> dict | None:
    """T1+T2 gate shared by the REPL, the TUI and one-shot mode.

    identify → policy → grim, in that order. Returns the message image
    part, or None — in which case NO image bytes were produced (unknown
    window or grim failure) and ``announce`` already got the reason. A
    confidently identified sensitive app is announced as local-only
    BEFORE grim runs (spec T2).
    """
    window = identify_focused_window()
    decision = decide_capture(window, sensitive_apps)
    if not decision.allowed:
        announce(decision.message)
        return None
    if decision.sensitive:
        announce(decision.message)
    data = grab_screen()
    if data is None:
        announce(GRAB_FAILED_MSG)
        return None
    announce(f"(captura de pantalla en cola: {window.app_id} — "
             "análisis solo local con Ollama)")
    return image_part(data)
