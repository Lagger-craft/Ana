"""Umbriel/Wayland screen context: identify → policy gate → capture.

Stage 1 (spec odd/tasks/umbriel-screen-context.md): screen context is
explicitly user-initiated (``/screen`` in the REPL and the TUI,
``--screen`` in one-shot mode); a capture happens ONLY when the focused
window and its app id are identified with certainty (unknown, unparseable
or absent → no capture and no image bytes); the ``[screen].sensitive_apps``
check runs BEFORE grim; the capture is analyzed by the local Ollama
vision model only (spec T1-T4). S6/T6 adds the ``[screen].cloud_apps``
channel: a confidently identified, NON-sensitive app matching a cloud
rule (the user's examples are games — Minecraft, Steam, Epic/Fortnite)
may ride the cheap cloud vision provider, while ``sensitive_apps`` ALWAYS
stay local (sensitive wins over cloud on any overlap); T7 lets the
documented Xwayland app-id shape classify through the certainty gate
instead of failing it, still fail-closed on an empty/unknown token.

This leaf module also hosts the shared vision-image resize seam
(ffprobe/ffmpeg helpers): the capture path downscales grim's
full-desktop PNG to ``$ANA_IMAGE_MAX_PX`` before base64, and the
``/img`` pipeline (``ana.cli._encode_image``) reuses the same seam —
leaf module, so the dependency stays acyclic (cli → screen).

Pure policy plus thin subprocess seams — tests inject ``run=`` or stub
the CLIs, never a real compositor, grim or Ollama.
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import tempfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from .config import ScreenConfig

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
    #: Turn channel (T6/S6): "cloud" only for a non-sensitive capture
    #: matching a cloud_apps rule; everything else (incl. sensitive
    #: apps, unknown windows) is "local" — sensitive ALWAYS wins.
    channel: str = "local"


#: The documented Xwayland app-id marker (live example from Umbriel):
#: ``app_id="[Xwayland] Minecraft* 1.21.1"`` — the first token after
#: it is the identity class token; the rest is title noise (T7/S6).
XWAYLAND_TAG = "[Xwayland]"


def _certain(app_id: str, title: str) -> WindowInfo | None:
    # app ids are single tokens (kitty, org.kde.konsole): an empty value,
    # a placeholder or embedded whitespace means identity is NOT certain.
    # The one documented exception (T7) is the Xwayland shape: identity
    # is the FIRST token after the marker (certain if non-empty),
    # everything after it becomes title noise; a marker without a token
    # still fails closed.
    if app_id.startswith(XWAYLAND_TAG):
        parts = app_id[len(XWAYLAND_TAG):].split()
        if not parts:
            return None
        app_id = parts[0]
        rest = " ".join(parts[1:])
        if rest:
            title = f"{title} {rest}".strip()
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


def _cloud_match(app_id: str, rules: Iterable[str]) -> bool:
    """T6: case-insensitive substring match of a cloud_apps rule
    against the identity class token (users type: "minecraft",
    "steam", "fortnite", "epic"). An empty rule never matches."""
    app = app_id.lower()
    return any(rule and rule.lower() in app for rule in rules)


def decide_capture(window: WindowInfo | None,
                   sensitive_apps: Iterable[str],
                   cloud_apps: Iterable[str] = ()) -> CaptureDecision:
    """T1 capture gate + T2 pre-capture policy (checked BEFORE grim)
    plus the T6/S6 channel: "cloud" only when the app matches a
    cloud_apps rule AND is NOT sensitive — sensitive ALWAYS local."""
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
            "nunca se envía a otro proveedor",
            "local")
    if _cloud_match(window.app_id, cloud_apps):
        return CaptureDecision(True, False, "", "cloud")
    return CaptureDecision(True, False, "", "local")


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


# ---------------------------------------------------------------------
# Shared vision-image resize seam (used by the capture path below and
# by ana.cli._encode_image for the /img pipeline).


def _probe_run(cmd, **kw):
    """Subprocess seam for ffprobe/ffmpeg (tests monkeypatch this)."""
    proc = subprocess.run(cmd, capture_output=True, text=True, **kw)
    return proc


def _image_max_px() -> int:
    """Resize threshold: $ANA_IMAGE_MAX_PX or 1024; 0 disables."""
    raw = os.environ.get("ANA_IMAGE_MAX_PX", "").strip()
    try:
        return int(raw) if raw else 1024
    except ValueError:
        return 1024


def _probe_image_size(path: Path):
    """(width, height) from ffprobe; None when ffprobe can't tell."""
    try:
        proc = _probe_run(["ffprobe", "-v", "error", "-show_streams",
                           "-of", "json", str(path)])
    except OSError:
        return None
    try:
        stream = json.loads(proc.stdout)["streams"][0]
        return int(stream["width"]), int(stream["height"])
    except (json.JSONDecodeError, KeyError, IndexError, TypeError):
        return None


def _shrink_image(path: Path, max_px: int) -> bytes | None:
    """Resized bytes (same format) when ffmpeg can build them."""
    try:
        with tempfile.NamedTemporaryFile(suffix=path.suffix or ".png",
                                         delete=False) as out:
            out_path = out.name
        proc = _probe_run([
            "ffmpeg", "-y", "-v", "error", "-i", str(path),
            "-vf", (f"scale='min({max_px},iw)':'min({max_px},ih)':"
                    "force_original_aspect_ratio=decrease"),
            out_path,
        ])
        if Path(out_path).exists():
            data = Path(out_path).read_bytes()
            Path(out_path).unlink(missing_ok=True)
            if proc.returncode == 0 and data:
                return data
        Path(out_path).unlink(missing_ok=True)
    except OSError:
        pass
    return None


def downscale_capture(data: bytes) -> bytes:
    """Capture bytes shrunk to $ANA_IMAGE_MAX_PX, else the raw bytes.

    grim's full-desktop PNG is ~3.7 MB: unshrunk it failed the live
    ``--screen`` turn with Ollama ``HTTP 400: request (4208 tokens)
    exceeds the available context size (4096 tokens)`` and, when it
    did fit, blew the ``vision_max_tokens`` budget (``finish_reason:
    length``, empty answer) — the same reason the /img pipeline
    downscales (README: a 4K screenshot burns quadruple prompt tokens).

    Fail-soft by design: ``ANA_IMAGE_MAX_PX=0`` disables the resize and
    ANY probe/ffmpeg failure returns the raw capture — a permitted
    capture is never refused or lost because downscaling failed. The
    result stays a PNG (ffmpeg writes to a ``.png`` output)."""
    limit = _image_max_px()
    if limit <= 0 or not data:
        return data
    tmp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as fh:
            fh.write(data)
            tmp = Path(fh.name)
        size = _probe_image_size(tmp)
        if size and (size[0] > limit or size[1] > limit):
            smaller = _shrink_image(tmp, limit)
            if smaller and smaller.startswith(b"\x89PNG"):
                return smaller
        return data
    except OSError:
        return data
    finally:
        if tmp is not None:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass


def capture_for_context(screen: ScreenConfig,
                        announce: Callable[[str], None]) -> tuple[str, dict] | None:
    """T1+T2+T6 gate shared by the REPL, the TUI and one-shot mode.

    identify → policy → grim, in that order. Takes the FULL
    ``ScreenConfig`` (sensitive_apps + cloud_apps + cloud route).
    Returns ``(channel, part)`` — channel "cloud" only for a
    cloud-routed, non-sensitive capture — or None, in which case NO
    image bytes were produced (unknown window or grim failure) and
    ``announce`` already got the reason. A confidently identified
    sensitive app is announced as local-only BEFORE grim runs (spec
    T2); a cloud capture announces the cloud model after the grab;
    every other permitted capture keeps the local "en cola" line.
    After a permitted grab the bytes are downscaled to $ANA_IMAGE_MAX_PX
    before base64 (fail-soft, see :func:`downscale_capture`).
    """
    window = identify_focused_window()
    decision = decide_capture(window, screen.sensitive_apps,
                              screen.cloud_apps)
    if not decision.allowed:
        announce(decision.message)
        return None
    if decision.sensitive:
        announce(decision.message)
    data = grab_screen()
    if data is None:
        announce(GRAB_FAILED_MSG)
        return None
    data = downscale_capture(data)
    channel = decision.channel
    if channel == "cloud":
        announce(f"(captura de juego: análisis cloud con "
                 f"{screen.cloud_vision_model})")
    else:
        announce(f"(captura de pantalla en cola: {window.app_id} — "
                 "análisis solo local con Ollama)")
    return channel, image_part(data)
