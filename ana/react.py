"""Desktop reactions for Ana (S5): reactor, event sources, watch loop.

`ana watch` runs the sources — D-Bus notifications, battery sysfs and a
mood ticker — and turns their events into waifu reactions: a `mood`
event plus a `say` line through the overlay FIFO, or a `notify-send`
fallback (app name "Ana") when no overlay listens. `ana react` fires a
single reaction on demand.

Privacy (S4): event text only reaches the model when ``[react].llm`` is
true; with the default ``llm = false`` nothing leaves the machine.

The dbus-monitor record parser is fed line by line so the source stays
testable without a session bus: `gdbus monitor` only prints signals and
never sees the `Notify` method call, so `dbus-monitor` is the seam.
"""

from __future__ import annotations

import os
import queue
import re
import signal
import subprocess
import threading
import time
from dataclasses import dataclass

from . import mood
from .config import Config
from .waifu import fifo_path, sanitize_for_speech, waifu_send

__all__ = ["Reaction", "Reactor", "NotifyParser", "NotificationSource",
           "BatterySource", "MoodTicker", "describe_event",
           "build_llm_reply", "fifo_listening", "notify_fallback",
           "read_capacity", "read_ac_online", "run_watch",
           "SYSFS_POWER", "SELF_APP"]

SYSFS_POWER = "/sys/class/power_supply"
SELF_APP = "ana"           # our own fallback notices: never re-react
BATTERY_LOW_PCT = 15

_ARG_STRING = re.compile(r'^   string "(.*)"$')
_ARG_INT32 = re.compile(r"^   int32 ")
_HEADER = re.compile(r"^(?:method call|signal|method return)\b")

REACT_SYSTEM = (
    "Sos Ana, la asistente personal. Reaccioná al evento en una o dos "
    "oraciones de habla natural en español, sin markdown, sin emojis y "
    "sin listas.")


@dataclass(frozen=True)
class Reaction:
    """Outcome of one reaction attempt (CLI prints from this)."""
    status: str                 # sent|notify|noop|quiet|debounced|...
    line: str | None = None
    mood: str | None = None


# ---------------------------------------------------------- delivery

def fifo_listening() -> bool:
    """True while an overlay holds the FIFO open for reading."""
    try:
        fd = os.open(fifo_path(), os.O_WRONLY | os.O_NONBLOCK)
    except OSError:
        return False
    os.close(fd)
    return True


def notify_fallback(line: str) -> None:
    """Desktop notice when no overlay listens; never raises."""
    try:
        subprocess.run(
            ["notify-send", "-a", SELF_APP, "Ana", line],
            check=False, timeout=5,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        pass


def read_capacity(root: str | None = None) -> int | None:
    """First battery capacity found under the sysfs power root, or None."""
    base = root or SYSFS_POWER
    try:
        entries = sorted(os.listdir(base))
    except OSError:
        return None
    for name in entries:
        try:
            with open(os.path.join(base, name, "capacity")) as fh:
                return int(fh.read().strip())
        except (OSError, ValueError):
            continue
    return None


def read_ac_online(root: str | None = None) -> bool | None:
    """Mains online state (True/False), or None when no mains exists."""
    base = root or SYSFS_POWER
    try:
        entries = sorted(os.listdir(base))
    except OSError:
        return None
    for name in entries:
        try:
            with open(os.path.join(base, name, "online")) as fh:
                return fh.read().strip() == "1"
        except OSError:
            continue
    return None


# ------------------------------------------------------- event sources

class NotifyParser:
    """Extracts (app_name, summary) from dbus-monitor Notify records.

    Header lines start a record; 3-space-indented ``string "..."`` args
    belong to it (deeper indentation, e.g. dict entries, is ignored).
    A record is emitted as soon as its LAST argument arrives — the
    trailing ``int32`` of Notify's signature — so the final notification
    before a quiet period reacts immediately instead of waiting for the
    next header that may never come (live-smoke finding, L6). The
    next-header and flush() paths remain as safety nets.
    """

    def __init__(self) -> None:
        self._strings: list[str] = []
        self._active = False

    def _emit(self) -> "tuple[str, str] | None":
        strings, self._strings, self._active = self._strings, [], False
        if len(strings) >= 3:
            return strings[0], strings[2]   # app, icon, summary, body
        return None

    def feed(self, line: str) -> "tuple[str, str] | None":
        if _HEADER.match(line):
            done = self._emit()
            self._active = "member=Notify" in line
            return done
        if self._active:
            if _ARG_INT32.match(line):
                return self._emit()         # Notify's last argument
            match = _ARG_STRING.match(line)
            if match:
                self._strings.append(match.group(1))
        return None

    def flush(self) -> "tuple[str, str] | None":
        return self._emit() if self._active else None


class NotificationSource:
    """Watches org.freedesktop.Notifications.Notify via dbus-monitor."""

    CMD = ["dbus-monitor", "--session",
           "type='method_call',interface='org.freedesktop.Notifications',"
           "member='Notify'"]

    def __init__(self, popen=None, cmd: list[str] | None = None) -> None:
        self._popen = popen or subprocess.Popen
        self.cmd = list(cmd or self.CMD)

    def run(self, push, stop: threading.Event) -> None:
        try:
            proc = self._popen(self.cmd, stdout=subprocess.PIPE,
                               stderr=subprocess.DEVNULL,
                               text=True, bufsize=1)
        except OSError:
            return                      # no session bus: no notifications
        parser = NotifyParser()
        try:
            for line in proc.stdout:
                if stop.is_set():
                    break
                record = parser.feed(line)
                if record is not None:
                    push(self._event(*record))
            record = parser.flush()
            if record is not None:
                push(self._event(*record))
        finally:
            terminate = getattr(proc, "terminate", None)
            if terminate is not None:
                try:
                    terminate()
                except OSError:
                    pass

    @staticmethod
    def _event(app: str, summary: str) -> dict:
        return {"kind": "notification", "app": app, "summary": summary}


class BatterySource:
    """Polls the sysfs power root; edge-triggered battery events."""

    def __init__(self, root: str | None = None, interval: float = 30.0,
                 stop: threading.Event | None = None) -> None:
        self.root = root
        self.interval = interval
        self._online: bool | None = None
        self._low = False

    def poll(self) -> list[dict]:
        online = read_ac_online(self.root)
        capacity = read_capacity(self.root)
        events: list[dict] = []
        if self._online is None:
            self._online = online        # first sample: no plug-in event
        elif online is True and self._online is not True:
            events.append({"kind": "battery_ac"})
            self._low = False
        self._online = online
        low_now = (online is not True and capacity is not None
                   and capacity <= BATTERY_LOW_PCT)
        if low_now and not self._low:
            events.append({"kind": "battery_low", "pct": capacity})
        self._low = low_now
        return events

    def run(self, push, stop: threading.Event) -> None:
        while not stop.is_set():
            for event in self.poll():
                push(event)
            stop.wait(self.interval)


class MoodTicker:
    """Session-long mood state: one `mood` event every ``minutes``."""

    def __init__(self, minutes: int = 15, *, wait=None) -> None:
        self.interval = minutes * 60
        self._wait = wait or (lambda stop, seconds: stop.wait(seconds))

    def run(self, push, stop: threading.Event) -> None:
        while not stop.is_set():
            push({"kind": "mood"})
            if stop.is_set():
                break
            self._wait(stop, self.interval)


# ------------------------------------------------------------- reactor

def describe_event(kind: str, *, detail: str | None = None,
                   pct: int | None = None) -> str:
    """One plain-Spanish sentence describing the event for the model."""
    if kind == "notification":
        return f"El usuario recibió una notificación: {detail or ''}".strip()
    if kind == "battery_low":
        return f"La batería del equipo está en {pct}%."
    if kind == "battery_ac":
        return "El equipo se conectó a la corriente."
    if kind == "command_done":
        return (f"Terminó una tarea: {detail}" if detail
                else "Terminó una tarea.")
    return detail or "Nuevo evento de escritorio."


def build_llm_reply(cfg: Config):
    """One-shot reaction line from the configured provider (opt-in)."""

    def llm_reply(prompt: str) -> str | None:
        from .client import ProviderClient

        provider = cfg.provider()
        client = ProviderClient.from_provider(cfg, provider)
        parts: list[str] = []
        for event in client.stream_turn(
                [{"role": "user", "content": prompt}],
                provider.default_model, system=REACT_SYSTEM, tools=None):
            if event["type"] == "text":
                parts.append(event["content"])
            elif event["type"] == "finish":
                break
        text = sanitize_for_speech("".join(parts))
        return text or None

    return llm_reply


class Reactor:
    """Turns one event into a waifu reaction (or a desktop notice).

    Seams: ``send`` (FIFO producer), ``notify`` (fallback), ``listening``
    (overlay alive), ``clock`` (debounce), ``hour`` (quiet hours),
    ``llm_reply`` (opt-in model line), ``capacity`` (battery fallback).
    """

    def __init__(self, cfg: Config, *, send=None, notify=None,
                 listening=None, clock=None, hour=None, llm_reply=None,
                 capacity=None) -> None:
        self.cfg = cfg
        self._send = send or waifu_send
        self._notify = notify or notify_fallback
        self._listening = listening or fifo_listening
        self._clock = clock or time.monotonic
        self._hour = hour
        self._llm = llm_reply
        self._capacity = capacity or read_capacity
        self._last: float | None = None

    def _now_hour(self) -> int:
        hour = self._hour
        if callable(hour):
            return int(hour())
        if hour is not None:
            return int(hour)
        return time.localtime().tm_hour

    def react(self, kind: str, *, pct: int | None = None,
              line: str | None = None, detail: str | None = None,
              force: bool = False) -> Reaction:
        """Deliver one reaction; returns what happened (see Reaction).

        Quiet hours suppress everything (mood included). The debounce
        covers line reactions only; ``force`` (the CLI) skips it, never
        the quiet window. `mood` events carry no line and never debounce.
        """
        react_cfg = self.cfg.react
        if not react_cfg.enabled:
            return Reaction("disabled")
        hour = self._now_hour()
        if mood.quiet_now(hour, react_cfg.quiet):
            return Reaction("quiet")
        if kind == "mood":
            chosen = mood.pick_mood(hour)
            self._send({"type": "mood", "mood": chosen})
            return Reaction("sent", None, chosen)
        if (not force and self._last is not None
                and self._clock() - self._last
                < react_cfg.min_interval_seconds):
            return Reaction("debounced")

        chosen, template = mood.pick_reaction(kind, hour)
        if line is None:
            if kind == "battery_low":
                level = pct if pct is not None else self._capacity()
                if level is None:
                    return Reaction("no_capacity")
                line = mood.battery_low_line(level)
            else:
                line = template
            if react_cfg.llm and self._llm is not None:
                try:
                    line = self._llm(describe_event(
                        kind, detail=detail, pct=pct)) or line
                except Exception:
                    pass                # resilience: local line stays

        if not self._listening():
            if react_cfg.fallback_notify:
                self._notify(line)
                return Reaction("notify", line, chosen)
            return Reaction("noop", line, chosen)
        self._send({"type": "mood", "mood": chosen})
        self._send({"type": "say", "text": line})
        self._last = self._clock()
        return Reaction("sent", line, chosen)


# ----------------------------------------------------------- watch loop

def _event_detail(event: dict) -> str | None:
    if event.get("kind") == "notification":
        app = event.get("app") or ""
        summary = event.get("summary") or ""
        return f"{app}: {summary}".strip(": ").strip() or None
    return None


def default_sources() -> list:
    return [NotificationSource(), BatterySource(), MoodTicker()]


def _install_signals(stop: threading.Event) -> dict:
    old: dict = {}

    def handler(signum, frame):  # noqa: ARG001
        stop.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            old[sig] = signal.signal(sig, handler)
        except (ValueError, OSError):
            pass                    # not the main thread (tests)
    return old


def _restore_signals(old: dict) -> None:
    for sig, handler in old.items():
        try:
            signal.signal(sig, handler)
        except (ValueError, OSError):
            pass


def run_watch(cfg: Config, *, reactor: Reactor | None = None,
              sources: list | None = None) -> int:
    """Block running the reaction loop until SIGINT/SIGTERM.

    Sources run in daemon threads and push event dicts into one queue;
    a crashing source only ends itself. Returns 0 after a clean stop.
    """
    stop = threading.Event()
    if reactor is None:
        llm_reply = build_llm_reply(cfg) if cfg.react.llm else None
        reactor = Reactor(cfg, llm_reply=llm_reply)
    sources = default_sources() if sources is None else sources
    events: "queue.Queue[dict]" = queue.Queue()

    threads = []
    for source in sources:
        def _run(source=source):
            try:
                source.run(events.put, stop)
            except Exception:
                pass                # one dead source must not kill watch

        thread = threading.Thread(target=_run, daemon=True)
        threads.append(thread)

    old_handlers = _install_signals(stop)
    for thread in threads:
        thread.start()
    try:
        while not stop.is_set() or not events.empty():
            try:
                event = events.get(timeout=0.2)
            except queue.Empty:
                continue
            kind = event.get("kind", "generic")
            if kind == "notification" and \
                    str(event.get("app", "")).lower() == SELF_APP:
                continue            # anti-loop: our own fallback notice
            reactor.react(kind, pct=event.get("pct"),
                          detail=_event_detail(event))
    finally:
        stop.set()
        _restore_signals(old_handlers)
    return 0
