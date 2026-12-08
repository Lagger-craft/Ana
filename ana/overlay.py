"""Waifu overlay window (S14): GTK4 + gtk4-layer-shell, JVía JSON stdin.

Runs `ana waifu`: a non-decorated always-on-top layer-surface anchored
top-right of the Hyprland screen. It reads JSON lines from stdin (tests
pipe; the CLI producers write to a FIFO — see waifu.fifo_path) and
applies them through ana.waifu.parse_event / WaifuState.coerce:

    {"type": "state", "state": "talk"}   avatar mouth state
    {"type": "say",   "text": "..."}     subtitle line
    {"type": "mood",  "mood": "happy"}  mood label/pose (S2)
    {"type": "monitor", "monitor": "DP-1"}  re-anchor (S8; "" = startup)
    {"type": "quit"}                     exit

Missing avatar PNGs degrade to a numbered placeholder (so the window is
testable without art); the real PNGs go to ~/.local/share/ana/waifu/.
"""

from __future__ import annotations

import os
import pathlib
import sys

from .waifu import (avatar_size, blink_params, choose_monitor,
                    DEFAULT_AVOID_MONITOR, fade_steps, parse_event,
                    parse_mood, parse_monitor, resolve_asset,
                    resolve_mood_asset, WaifuState, waifu_dir)

def _placeholder(name: str) -> bytes:
    """A plain rounded rect with the state name, so tests without art
    still show something stable."""
    color = {"idle": "#6c71c4", "talk": "#b58900"}.get(name, "#586e75")
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="220" height="220">
<rect x="10" y="10" width="200" height="200" rx="24" fill="{color}" stroke="#073642" stroke-width="4"/>
<text x="110" y="125" font-size="30" fill="#fdf6e3" text-anchor="middle"
 font-family="sans-serif">{name}</text></svg>'''
    return svg.encode("utf-8")  # raw SVG bytes: the file must BE the svg


def read_events_forever(apply=None, stream=None):
    """Blocking event loop: one JSON line per event, EOF quits.

    `apply(state, subtitle, mood)` receives the parsed values (pure seam:
    tests drive it without GTK). `mood` is None until a valid mood event
    arrives and stays at the last known mood afterwards; mood events do
    not change state or subtitle. Returns WaifuState.IDLE on quit/EOF.
    """
    stream = stream if stream is not None else sys.stdin
    state = WaifuState.IDLE
    subtitle = ""
    mood = None
    for line in stream:
        line = line.strip()
        if not line:
            continue
        if line == '{"type": "quit"}':
            return WaifuState.IDLE
        if parse_monitor(line) is not None:
            # S8 re-anchoring belongs to the GTK loop, not to apply()
            continue
        new_mood = parse_mood(line)
        if new_mood is not None:
            mood = new_mood
        new_state, new_subtitle = parse_event(line)
        if new_state is not None:
            state = WaifuState.coerce(new_state)
        if new_subtitle is not None:
            subtitle = new_subtitle
        if apply is not None:
            apply(state.value, subtitle, mood)
    return WaifuState.IDLE


ANA_WAIFU_DEBUG = os.environ.get("ANA_WAIFU_DEBUG") or \
    os.environ.get("ANA_TUI_DEBUG", "")


def _dbg(fmt: str, *args) -> None:
    """Opt-in trace to $ANA_WAIFU_DEBUG (file path)."""
    if not ANA_WAIFU_DEBUG:
        return
    try:
        import time
        with open(ANA_WAIFU_DEBUG, "a") as fh:
            fh.write(f"{time.strftime('%H:%M:%S')} "
                     + (fmt % args if args else fmt) + "\n")
    except OSError:
        pass


def _choose_gdk_monitor(shell):
    """Gdk.Monitor for the waifu, or None (no monitor choice possible)."""
    try:
        from gi.repository import Gdk

        display = Gdk.Display.get_default()
        monitor_list = display.get_monitors()
        names = []
        for i in range(monitor_list.get_n_items()):
            monitor = monitor_list.get_item(i)
            names.append(monitor.get_connector())
        preferred = os.environ.get("ANA_WAIFU_MONITOR", "").strip() or None
        avoid = (os.environ.get("ANA_WAIFU_AVOID", "").strip()
                 or DEFAULT_AVOID_MONITOR)
        picked = choose_monitor(names, preferred, avoid)
        for i in range(monitor_list.get_n_items()):
            monitor = monitor_list.get_item(i)
            if monitor.get_connector() == picked:
                _dbg("waifu monitor: %s (avoid=%s)", picked, avoid)
                return monitor
    except Exception as exc:  # wayland/compositor quirks stay cosmetic
        _dbg("monitor pick failed: %s", exc)
    return None


def _reexec_system_python() -> "NoReturn":
    """os.execve the system /usr/bin/python3 for this overlay process."""
    import pathlib

    pkg_parent = str(pathlib.Path(__file__).resolve().parent.parent)
    env = os.environ.copy()
    extra = env.get("PYTHONPATH", "")
    if pkg_parent not in extra.split(os.pathsep):
        env["PYTHONPATH"] = (pkg_parent + os.pathsep
                             + extra).rstrip(os.pathsep)
    os.execve("/usr/bin/python3", ["python3", "-m", "ana.overlay",
                                   *sys.argv[1:]], env)


def layer_shell_lib(root: str = "/usr/lib") -> str | None:
    """Path of libgtk4-layer-shell for the LD_PRELOAD re-exec, or None.

    Arch ships the development symlink `libgtk4-layer-shell.so`;
    runtime-only installs (Void/labwc) often ship only the soname
    `.so.0`. Try both, then give up — the caller then reports the
    missing protocol instead of silently skipping the re-exec.
    """
    for name in ("libgtk4-layer-shell.so", "libgtk4-layer-shell.so.0"):
        candidate = os.path.join(root, name)
        if os.path.exists(candidate):
            return candidate
    return None


def run_overlay() -> int:
    """Entry: Gtk4 layer-shell surface driven by JSON on stdin."""
    try:
        import gi
        gi.require_version("Gtk", "4.0")
        gi.require_version("Gtk4LayerShell", "1.0")
        from gi.repository import Gdk, Gtk4LayerShell, Gtk, GLib
        if not Gtk4LayerShell.is_supported():
            # libgtk4-layer-shell must load BEFORE libwayland-client;
            # the known fix is LD_PRELOAD — set it and re-exec once.
            lib = layer_shell_lib()
            if lib and not os.environ.get("_ANA_LAYER_PRELOAD"):
                os.environ["_ANA_LAYER_PRELOAD"] = "1"
                os.environ["LD_PRELOAD"] = os.environ.get("LD_PRELOAD", "") + \
                    f"{os.pathsep}{lib}"
                _reexec_system_python()
            print("error: the compositor does not support the layer-shell "
                  "protocol (requires a Wayland session)",
                  file=sys.stderr); return 1
    except ImportError:
        # the project venv isolates system site-packages; PyGTK lives in
        # /usr — re-exec with the system interpreter (overlay needs no
        # venv-only deps: stdlib + the ana package path).
        _reexec_system_python()
    except ValueError as exc:
        print(f"error: GTK4/gtk4-layer-shell version mismatch ({exc}) — "
              "install gtk-layer-shell (pacman -S gtk-layer-shell)",
              file=sys.stderr)
        return 1

    window = Gtk.Window()
    window.set_decorated(False)
    # GTK4 windows paint an opaque theme background by default; the waifu
    # must be a floating figure, not a white card
    provider = Gtk.CssProvider()
    provider.load_from_string(
        "window { background: transparent; } "
        "window > box { background: transparent; } "
        "mood-happy{color:#b8bb26} "
        "mood-curious{color:#83a598} "
        "mood-alert{color:#fb4934} "
        "mood-sleepy{color:#928374}")
    Gtk.StyleContext.add_provider_for_display(
        Gdk.Display.get_default(), provider,
        Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)
    # layer-shell init must happen before the window maps
    Gtk4LayerShell.init_for_window(window)

    # monitor choice: never on the user's gaming output (DP-1 by
    # default; $ANA_WAIFU_MONITOR pins, $ANA_WAIFU_AVOID changes the rule)
    picked = _choose_gdk_monitor(Gtk4LayerShell)
    if picked is not None:
        Gtk4LayerShell.set_monitor(window, picked)
    current_monitor = [picked]   # None = compositor default (startup)
    _dbg("init done; is_layer=%s supported=%s",
         Gtk4LayerShell.is_layer_window(window),
         Gtk4LayerShell.is_supported())
    Gtk4LayerShell.set_namespace(window, "ana-waifu")
    Gtk4LayerShell.set_layer(window, Gtk4LayerShell.Layer.OVERLAY)
    # must anchor at least one edge or the surface never maps; the waifu
    # lives top-right: TOP | RIGHT with a 12px margin
    for edge, anchored, margin in ((Gtk4LayerShell.Edge.TOP, True, 12),
                                   (Gtk4LayerShell.Edge.RIGHT, True, 12)):
        Gtk4LayerShell.set_anchor(window, edge, anchored)
        Gtk4LayerShell.set_margin(window, edge, margin)

    box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
    avatar = Gtk.Image()
    avatar.set_pixel_size(avatar_size())
    subtitle = Gtk.Label(label="Ana 👋")
    subtitle.set_wrap(True)
    subtitle.set_max_width_chars(46)
    box.append(avatar)
    box.append(subtitle)
    window.set_child(box)

    # fade-in: layer surfaces appear abruptly; a gentle ramp reads nicer
    window.set_opacity(0.0)
    ramp = fade_steps(steps=8)
    for i, opacity in enumerate(ramp):
        _loop_no = i * 40

        def _set(v=opacity):
            window.set_opacity(v)
            return False

        GLib.timeout_add(_loop_no, _set)

    placeholders: dict[str, str] = {}

    def placeholder_file(name: str) -> str:
        """SVG placeholder rendered to a temp file, cached per state."""
        import tempfile

        if name not in placeholders:
            data = _placeholder(name)
            with tempfile.NamedTemporaryFile(
                    prefix=f"ana-waifu-{name}-", suffix=".svg",
                    delete=False) as fh:
                fh.write(data)
                placeholders[name] = fh.name
        return placeholders[name]

    # current frame state: apply() records it, the blink timer only
    # blinks while idle and always restores THIS state (never a stale
    # idle while Ana is talking)
    state_holder = [WaifuState.IDLE.value]
    mood_holder = [None]   # last known mood; None = not set yet
    mood_class_holder = [None]   # css class currently on the label

    def current_asset(state_name: str):
        """Mood pose only for idle; talk/blink keep the state avatar."""
        if state_name == WaifuState.IDLE.value and mood_holder[0] is not None:
            mood_png = resolve_mood_asset(mood_holder[0])
            if mood_png is not None:
                return mood_png
        return resolve_asset(state_name)

    def apply(state_name: str, text: str | None,
              mood: str | None = None) -> None:
        if mood is not None:
            mood_holder[0] = mood
            wanted = None if mood == "neutral" else f"mood-{mood}"
            if mood_class_holder[0] != wanted:
                if mood_class_holder[0] is not None:
                    subtitle.remove_css_class(mood_class_holder[0])
                if wanted is not None:
                    subtitle.add_css_class(wanted)
                mood_class_holder[0] = wanted
        if text is not None:
            subtitle.set_text(text)
        if not state_name:
            if mood is None:
                # subtitle-only event (say): never touch the avatar — the
                # old code fell into placeholder_file("") and flashed a
                # gray box over the current frame on every reply
                _dbg("say: subtitle only, avatar untouched")
                return
            # mood-only event from the FIFO: refresh the current frame
            state_name = state_holder[0]
        state_holder[0] = state_name
        png = current_asset(state_name)
        _dbg("apply state=%s mood=%s -> %s", state_name, mood_holder[0], png)
        avatar.set_from_file(str(png) if png is not None
                             else placeholder_file(state_name))

    _dbg("window size after full setup: %s x %s",
         window.get_width(), window.get_height())
    try:
        from .waifu import fifo_path

        fifo = fifo_path()
        fifo.parent.mkdir(parents=True, exist_ok=True)
        if not fifo.exists():
            os.mkfifo(fifo)
            _dbg("fifo created: %s", fifo)
    except OSError as exc:  # fifos are optional niceties
        _dbg("fifo create failed: %s", exc)
    # the STDIN reader runs in a daemon thread: blocking reads MUST NOT
    # sit on the GTK main loop or the window paints nothing (a:0 ghost
    # surface — the exact reason the first overlay was invisible)
    import threading
    from gi.repository import GLib

    def map_apply(state_name: str, text, mood: str | None = None):
        """Thread-safe apply: the widgets update on the GTK main loop."""
        GLib.idle_add(apply, state_name, text, mood)

    def apply_monitor(connector: str) -> bool:
        """S8: re-anchor the layer surface while the window is mapped.

        Runs on the GTK loop via GLib.idle_add. An unknown connector is a
        no-op; "" restores the monitor chosen at startup (None lets the
        compositor decide — set_monitor's monitor arg is nullable).
        """
        if not isinstance(connector, str):
            return False
        if connector:
            display = Gdk.Display.get_default()
            if display is None:
                return False
            monitors = display.get_monitors()
            target = None
            for i in range(monitors.get_n_items()):
                monitor = monitors.get_item(i)
                if monitor.get_connector() == connector:
                    target = monitor
                    break
            if target is None:
                _dbg("monitor %s not found; keeping current", connector)
                return False
        else:
            target = picked

        def connector_of(monitor):
            return monitor.get_connector() if monitor is not None else None

        if connector_of(target) == connector_of(current_monitor[0]):
            return False                  # already there: no remap
        try:
            Gtk4LayerShell.set_monitor(window, target)
        except Exception as exc:          # compositor quirks stay cosmetic
            _dbg("set_monitor failed: %s", exc)
            return False
        current_monitor[0] = target
        _dbg("monitor -> %s", connector or "initial")
        return False                      # idle_add: run once

    def stop_window():
        window.destroy()
        _loop.quit()   # destroy alone leaves the invisible loop running
        return False

    def stdin_reader():
        """stdin path: same pure loop as the tests, marshalled to GTK."""
        def lines():
            for line in sys.stdin:
                if parse_event(line.strip())[0] == "quit":
                    GLib.idle_add(stop_window)
                    return
                yield line

        read_events_forever(apply=map_apply, stream=lines())

    def fifo_reader():
        """FIFO loop (blocks only off the loop).

        The read fd stays OPEN for the overlay's whole life. The old
        code closed it on every writer EOF and slept 0.5s before
        reopening — a fast producer (piped /exit arriving milliseconds
        after the turn's last event) then hit ENXIO and the event was
        dropped, so the closing `quit` never arrived. Holding the fd
        makes every writer connect instantly; ENXIO can only happen
        when NO reader holds the FIFO at all.
        """
        import time

        from .waifu import fifo_path

        path = fifo_path()
        while True:
            try:
                fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
            except OSError:
                _dbg("fifo missing; retrying", str(path))
                time.sleep(1.0)
                continue
            buf = b""
            while True:
                try:
                    chunk = os.read(fd, 4096)
                except BlockingIOError:
                    time.sleep(0.05)
                    continue
                except OSError:
                    break  # fd broken: fall through to reopen below
                if not chunk:
                    # no writer attached right now — keep waiting on the
                    # SAME fd so the next writer connects immediately
                    time.sleep(0.05)
                    continue
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    text = line.decode("utf-8", "replace").strip()
                    if text:
                        connector = parse_monitor(text)
                        if connector is not None:
                            GLib.idle_add(apply_monitor, connector)
                            continue
                        state_name, subtitle = parse_event(text)
                        mood_name = parse_mood(text)
                        if state_name == "quit":
                            GLib.idle_add(stop_window)
                            return
                        if state_name is not None:
                            map_apply(state_name, subtitle, mood_name)
                        elif subtitle is not None:
                            map_apply("", subtitle, mood_name)
                        elif mood_name is not None:
                            map_apply("", None, mood_name)
            os.close(fd)
            time.sleep(0.5)   # reopen for the next producing session

    # blink: pure overlay-side life; blink.png optional (fallback: idle)
    interval_ms, blink_ms = blink_params()
    import random as _random

    def _blink_and_schedule():
        if state_holder[0] != WaifuState.IDLE.value:
            # mid-talk/mid-state: blinking would clobber the current
            # frame (this is why talk.png never stuck) — just reschedule
            _dbg("blink skipped: state=%s", state_holder[0])
            return True
        blink = resolve_asset("blink")
        fallback = current_asset(state_holder[0])
        shown = str(blink) if blink is not None else (
            str(fallback) if fallback is not None
            else placeholder_file("idle"))
        avatar.set_from_file(shown)

        def _back():
            state_now = str(current_asset(state_holder[0]) or "")
            if state_now:
                avatar.set_from_file(state_now)
            else:
                avatar.set_from_file(placeholder_file(state_holder[0]))
            return False

        GLib.timeout_add(blink_ms, _back)
        return bool(_random.random() > 0.05)

    def _tick():
        if _blink_and_schedule():
            interval_ms2 = interval_ms
        else:
            interval_ms2 = 200
        GLib.timeout_add(interval_ms2, _tick)
        return False

    GLib.timeout_add(interval_ms, _tick)

    _loop = GLib.MainLoop()
    threading.Thread(target=fifo_reader, daemon=True).start()
    threading.Thread(target=stdin_reader, daemon=True).start()
    _dbg("fifo and stdin readers started; presenting")
    window.present()
    _loop.run()
    return 0


def main(argv=None) -> int:
    return run_overlay()


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
