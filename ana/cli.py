"""ana CLI — interactive chat REPL and one-shot mode.

Commands inside the REPL:

- ``/exit`` (or ``/quit``): leave the chat
- ``/new``: start a new conversation (clears history)
- ``/model [name]``: show or switch the model
- ``/provider [name]``: show or switch the provider
- ``/voice [on|off|status]``: toggle the opt-in voice loop (Phase 2)
"""

from __future__ import annotations

import argparse
import base64
import mimetypes
import os
import subprocess  # tests patch the shared ffmpeg seam via cli.subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

from . import __version__
from . import memory
from .agent import AgentError, ToolRegistry, run_agent
from .client import ProviderClient, ProviderError
from .config import Config, ConfigError, Provider, ScreenConfig, load_config, write_template, default_config_path
from .mood import KINDS as REACT_KINDS
# screen is the leaf module: it hosts the shared ffprobe/ffmpeg resize
# seam (used by _encode_image and by the screen capture path). The
# dependency must stay cli → screen, never the reverse.
from .screen import (LOCAL_PROVIDER, _image_max_px, _probe_image_size,
                     _shrink_image)
from .tools import build_default_tools
from .voice import VoiceError
from .voice.stt import (default_max_seconds, mic_label, min_peak_db,
                        peak_db, stdin_press)

StreamFn = Callable[..., Iterator[str]]

COMMAND_HELP = (
    "commands: /exit, /new, /model [name], /provider [name], "
    "/tools [on|off|list], /voice [on|off|status], /screen")


def build_stream(cfg: Config, provider: Provider,
                 allow_cloud_images: bool = False) -> StreamFn:
    """Return a stream function bound to the given provider.

    ``allow_cloud_images`` is True ONLY for cloud-channel screen turns
    (T8): that screened capture may pass the non-loopback image
    refusal; every other turn keeps it (default False).
    """
    client = ProviderClient.from_provider(
        cfg, provider, allow_cloud_images=allow_cloud_images)

    def stream(messages, model, system=None):
        return client.stream_chat(messages, model, system=system)

    return stream


def _cloud_kw(allow_cloud_images: bool) -> dict:
    """T8: only a cloud-channel screen turn passes the image allowance
    on to the stream builder/adaptor; every other call keeps the default
    blanket refusal untouched."""
    return {"allow_cloud_images": True} if allow_cloud_images else {}


def screen_route(screen: ScreenConfig, screen_parts: list[dict],
                 has_attachments: bool,
                 history: list[dict] | None = None
                 ) -> tuple[str, str | None, bool]:
    """T6/T8: ``(provider, model, allow_cloud_images)`` for a capture turn.

    One request carries the whole message, so the channel aggregates
    across the queue: cloud ONLY when every queued capture rides the
    "cloud" channel and no plain /img attachment travels along — a
    single sensitive/local capture keeps the whole turn on loopback
    Ollama, and user attachments keep the blanket image refusal (they
    never ride the allowance). Entries without a channel default to
    "local" (fail safe).

    L19 privacy fallback: ``history`` is the session history BEFORE
    this turn's message is appended. If ANY earlier message still
    carries images — a prior /screen capture or /img attachment,
    sensitive or not — the WHOLE turn falls back to the local route:
    the cloud allowance may only ever cover this turn's own capture
    images, and history is never stripped or rewritten. This also
    closes the advisory asymmetry without touching matching semantics
    (sensitive app-id matching stays exact): prior captures can no
    longer leave through a cloud substring match such as the Xwayland
    overlap.
    """
    channels = {part.get("channel", "local") for part in screen_parts}
    history_has_images = any("images" in m for m in (history or []))
    if (channels == {"cloud"} and not has_attachments
            and not history_has_images):
        return screen.cloud_provider, screen.cloud_vision_model, True
    return LOCAL_PROVIDER, None, False


def parse_command(line: str) -> tuple[str, str]:
    """Split '/cmd arg' into ('cmd', 'arg'). Non-commands raise ValueError."""
    if not line.startswith("/"):
        raise ValueError(f"not a command: {line!r}")
    parts = line[1:].split(None, 1)
    if not parts:
        raise ValueError("empty command")
    return parts[0], (parts[1] if len(parts) > 1 else "")


def run_repl(
    cfg_path,
    lines=None,
    stream: StreamFn | None = None,
    emit: Callable[[str], None] | None = None,
    models: dict[str, str] | None = None,
    model_override: str | None = None,
    provider_override: str | None = None,
    tools: bool = True,
    registry: ToolRegistry | None = None,
    client_fx: object | None = None,
    max_rounds: int = 4,
    voice: bool = False,
    voice_secs: float | None = None,
    voice_fx: object | None = None,
    stt: str | None = None,
    tts: str | None = None,
    images: list[str] | None = None,
    close_overlay: bool = True,
) -> list[dict[str, str]]:
    """Run the interactive chat loop.

    ``lines`` lets tests script input; ``stream`` lets tests supply a
    canned backend. Returns the conversation history (user + assistant
    messages) accumulated during the session.

    ``voice`` starts the session in voice mode (S9): push-to-talk — the
    round prints ``(🎙 Enter para empezar, Enter para terminar (max Ns))``,
    the first Enter starts recording and the second Enter stops it (or
    ``voice_secs`` / ``ANA_VOICE_MAX_SECONDS`` / 12 s, whichever comes
    first); the transcript is transcribed locally and runs through the
    normal turn, and the final reply is spoken. ``voice_fx`` is the
    injectable seam with ``record`` / ``transcribe`` / ``speak`` methods
    (tests use fakes; the default is the live :class:`_DefaultVoice`
    backend). Voice errors degrade to ``(voice unavailable: ...)``
    without leaving the REPL.

    ``close_overlay`` guards only the final Option-B ``quit`` event:
    True (default) closes the overlay when the chat ends; headless
    ``ana talk`` rounds pass False so the overlay stays up across
    hotkey rounds.
    """
    cfg = load_config(cfg_path)
    emit = emit or (lambda text: print(text, flush=True))
    prompt = "you> " if lines is None else ""

    scripted = iter(lines) if lines is not None else None
    provider = provider_override or cfg.default_provider
    model: str | None = model_override
    history: list[dict[str, str]] = []
    injected = stream is not None
    stream_fn = stream
    tools_on = tools
    active_registry: ToolRegistry | None = registry
    voice_on = voice
    vfx = (voice_fx if voice_fx is not None
           else _DefaultVoice(stt, tts))
    pending_images: list[str] = list(images or [])
    pending_screen: list[dict] = []  # /screen captures (T1: explicit only)

    def press(timeout: float | None = None) -> bool:
        """Push-to-talk click seam: block until Enter (or up to timeout).

        Scripted ``lines`` presses arrive instantly; exhausting them
        counts as "no press" when a timeout applies (auto-stop).
        """
        if scripted is not None:
            try:
                next(scripted)
                return True
            except StopIteration:
                if timeout is not None:
                    return False
                raise VoiceError(
                    "input exhausted before recording started") from None
        return stdin_press(timeout)

    def current_stream() -> StreamFn:
        nonlocal stream_fn
        if stream_fn is None:
            stream_fn = _switchable(cfg, provider)
        return stream_fn

    while True:
        try:
            if scripted is None:
                line = input(prompt).strip()
            else:
                line = next(scripted).strip()
        except StopIteration:
            break
        except EOFError:
            break
        except KeyboardInterrupt:
            emit("\n(bye)")
            break

        if not line:
            if not voice_on:
                continue
            # push-to-talk voice round (S9): Enter starts, Enter stops
            try:
                max_secs = (voice_secs if voice_secs is not None
                            else default_max_seconds())
                emit(f"(🎙 mic: {mic_label()} · Enter para empezar, "
                     f"Enter para terminar (max {max_secs:g}s))")
                wav = vfx.record(max_secs, press)
                try:
                    level = peak_db(wav)
                except VoiceError:
                    level = None  # unreadable wav: transcribe will report it
                if level is not None and level < min_peak_db():
                    emit(f"(🎙 grabación casi silenciosa ({level:.1f} dB) "
                         "— hablá cerca o revisá el mute del mic)")
                heard = (vfx.transcribe(wav) or "").strip()
            except VoiceError as exc:
                emit(f"(voice unavailable: {exc})")
                continue
            except KeyboardInterrupt:
                emit("\n(record stopped)")
                continue
            if not heard:
                emit("(no escuché nada)")
                continue
            emit(f"you> {heard}")
            line = heard

        if line.startswith("/"):
            try:
                cmd, arg = parse_command(line)
            except ValueError as exc:
                emit(f"error: {exc}")
                continue
            if cmd in ("exit", "quit"):
                break
            elif cmd == "new":
                history.clear()
                continue
            elif cmd in ("img", "image", "imagen"):
                if not arg:
                    if pending_images:
                        emit("imgs pendientes: " + " ".join(pending_images))
                    else:
                        emit("no hay imágenes pendientes "
                             "(usage: /img <ruta>)")
                else:
                    try:
                        _encode_image(arg)  # validate before queueing
                    except (ValueError, OSError) as exc:
                        emit(f"error: {exc}")
                    else:
                        pending_images.append(arg)
                        emit(f"(img añadida: {arg})")
                continue
            elif cmd == "screen":
                from . import screen as screen_mod

                # T1 gate + T2 policy + T6 channel inside: uncertain
                # window → no capture; the sensitive-app note precedes
                # grim. The channel travels with the queued part.
                outcome = screen_mod.capture_for_context(cfg.screen, emit)
                if outcome is not None:
                    channel, part = outcome
                    pending_screen.append({"part": part,
                                           "channel": channel})
                continue
            elif cmd == "model":
                if arg:
                    model = arg
                else:
                    active = model or _default_model(cfg, provider, models)
                    emit(f"model: {active}")
                continue
            elif cmd == "provider":
                if arg:
                    try:
                        cfg.provider(arg)
                        provider = arg
                        model = None  # adopt the provider's default_model
                        if not injected:
                            stream_fn = None  # rebuild the client next turn
                    except ConfigError as exc:
                        emit(f"error: {exc}")
                else:
                    emit(f"provider: {provider} "
                         f"(model: {model or _default_model(cfg, provider, models)})")
                continue
            elif cmd == "tools":
                if arg == "off":
                    tools_on = False
                    active_registry = None
                    emit("tools off")
                elif arg == "on":
                    tools_on = True
                    active_registry = registry or _default_registry(
                        cfg.screen)
                    emit(f"tools on ({', '.join(active_registry.names())})")
                elif arg == "list":
                    names = (active_registry or _default_registry(
                        cfg.screen)).names()
                    emit("tools: " + (", ".join(names) or "(none)"))
                else:
                    current = "on" if tools_on else "off"
                    emit(f"tools: {current} (usage: /tools [on|off|list])")
                continue
            elif cmd == "voice":
                if arg == "on":
                    voice_on = True
                    emit("voice on")
                elif arg == "off":
                    voice_on = False
                    emit("voice off")
                elif arg == "status":
                    emit(f"voice: {'on' if voice_on else 'off'}")
                else:
                    current = "on" if voice_on else "off"
                    emit(f"voice: {current} "
                         f"(usage: /voice [on|off|status])")
                continue
            else:
                emit(f"unknown command: /{cmd} ({COMMAND_HELP})")
                continue

        # regular chat turn: pending images ride this message once
        attachments = list(pending_images)
        pending_images.clear()
        screen_parts = list(pending_screen)
        pending_screen.clear()
        turn_stream = current_stream
        if screen_parts and not injected:
            # T3/T6: captures ride a stream bound to the routed
            # provider — local → Ollama, cloud-only queue →
            # cfg.screen.cloud_provider with the T8 image allowance
            # (the injected test stream keeps observing the turn).
            # L19: the current history decides too — any prior-turn
            # image keeps the whole turn on the local route.
            route_provider, _route_model, allow_cloud = screen_route(
                cfg.screen, screen_parts, bool(attachments),
                history=history)
            turn_stream = lambda: build_stream(  # noqa: E731
                cfg, cfg.provider(route_provider),
                **_cloud_kw(allow_cloud))
        # S15b: the REPL drives the overlay like the TUI does — the
        # avatar stays in `talk` for the WHOLE turn (streaming, tools
        # and, with voice, the speak), the subtitle gets every NEW
        # reply (never a rolled-back stale one), and `idle` brackets
        # every turn even on failure so the waifu never sticks.
        # waifu_send is a silent no-op when no overlay listens.
        from .waifu import waifu_send

        waifu_send({"type": "state", "state": "talk"})
        try:
            turn_state = _do_turn(cfg, provider, models, model, history,
                                  line, emit, turn_stream, tools_on,
                                  active_registry, client_fx, max_rounds,
                                  images=attachments,
                                  screen_images=screen_parts)
            if turn_state == "tools-unavailable":
                tools_on = False  # stay off for the rest of the session
            if (turn_state in ("ok", "tools-unavailable")
                    and history and history[-1]["role"] == "assistant"):
                reply = history[-1]["content"]
                waifu_send({"type": "say", "text": reply})
                if voice_on:
                    try:
                        vfx.speak(reply)
                    except VoiceError as exc:
                        emit(f"(voice unavailable: {exc})")
        finally:
            waifu_send({"type": "state", "state": "idle"})
        emit("")

    # Option B (user choice): the chat owns the overlay — closing the
    # chat closes it; ana-quick reopens a fresh one on the next session.
    # Headless `ana talk` rounds pass close_overlay=False: they have no
    # chat window to close, and the hotkey wrapper keeps (or reopens)
    # the overlay across rounds.
    from .waifu import waifu_send
    if close_overlay:
        waifu_send({"type": "quit"})
    memory.shutdown()  # best-effort: end Ana's Engram session at exit
    return history


class _DefaultVoice:
    """Live voice backend: push-to-talk arecord → STT → TTS.

    STT backend resolution follows S11: $ANA_STT or the --stt flag;
    default voxtype (details in ana.voice.stt.build_stt). TTS backend
    resolution follows build_tts: $ANA_TTS or the --tts flag; default
    kokoro, piper stays available via ANA_TTS=piper / --tts piper.
    Imports the voice modules lazily so plain text sessions never touch
    them. The recorded WAV is deleted as soon as transcription finishes
    (or if recording fails), so mic audio does not linger on disk.
    """

    def __init__(self, stt_backend: str | None = None,
                 tts_backend: str | None = None) -> None:
        self._stt_backend = stt_backend
        self._tts_backend = tts_backend

    def record(self, max_seconds: float, press):
        import os
        import tempfile
        from pathlib import Path

        from .voice.media import pause_media, resume_media
        from .voice.stt import record_to_wav

        fd, name = tempfile.mkstemp(prefix="ana-rec-", suffix=".wav")
        os.close(fd)
        os.unlink(name)  # arecord creates the file; avoid a stale empty one
        path = Path(name)
        # voxtype-parity: playing media (browser videos, games) dominates
        # the mic feed; pause MPRIS players for the capture and resume
        # them after, even on error. ANA_VOICE_PAUSE_MEDIA=0 opts out.
        paused = (os.environ.get("ANA_VOICE_PAUSE_MEDIA", "1") != "0"
                  and pause_media())
        try:
            return record_to_wav(path, max_seconds=max_seconds, press=press)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        finally:
            if paused:
                resume_media(paused)

    def transcribe(self, wav):
        from pathlib import Path

        from .voice.stt import build_stt

        try:
            return build_stt(self._stt_backend).transcribe(wav)
        finally:
            Path(wav).unlink(missing_ok=True)

    def speak(self, text: str) -> None:
        from .voice.tts import build_tts

        build_tts(self._tts_backend).speak(text)


# Rides with the injected Engram context: a durable-fact correction must
# be persisted (same title → in-place update, no duplicate record) in the
# SAME turn, before Ana replies.
MEMORY_CORRECTION_RULE = (
    "Before answering, when the user states, corrects or retracts a "
    "durable personal fact, call memory_save with the SAME title as the "
    "existing memory so it updates in place — do it in that turn, not "
    "later.")


def _system_prompt(cfg: Config) -> str | None:
    """Config prompt with Ana's memory context prepended (session start).

    ``session_context()`` is fetched at most once per process and is
    ``""`` when memory is disabled or Engram is down, so the prompt
    stays byte-identical to ``cfg.system_prompt`` in those cases. When a
    context IS injected, the block also carries
    ``MEMORY_CORRECTION_RULE`` so Ana persists user corrections in the
    same turn instead of answering from stale memory.
    """
    base = cfg.system_prompt or None
    ctx = memory.session_context()
    if not ctx:
        return base
    block = f"{ctx.strip()}\n\n{MEMORY_CORRECTION_RULE}"
    if base:
        return f"{block}\n\n{base}"
    return block


def _do_turn(cfg, provider, models, model, history, line, emit,
             current_stream, tools_on, active_registry, client_fx, max_rounds,
             images=None, screen_images=None):
    """Execute one chat turn with tools (or a plain stream fallback).

    ``client_fx`` (test/adapter object) is the turn-level client for both
    paths when given. On a provider rejection of the tools payload
    (HTTP 4xx), the turn retries once without tools; the caller disables
    tools for the rest of the session. Any failure rolls the whole
    user turn out of history. ``images`` (pending attachments) ride on
    this user message once and then leave history untouched.

    ``screen_images`` are pre-encoded /screen capture entries
    ``{"part", "channel"}`` (T3/T6): local-channel captures pin the
    turn to the local Ollama route — provider ``ollama`` and its
    ``vision_model`` — bypassing the session provider and any per-turn
    model override, so a sensitive capture can never leave locally.
    A queue where EVERY entry is cloud-channel (and no plain /img
    attachment rides along) routes to ``screen.cloud_provider`` with
    ``screen.cloud_vision_model`` and passes the explicit T8 image
    allowance; anything mixed stays local (sensitive priority). L19:
    history carrying images from earlier turns (sensitive or not)
    also keeps the whole turn local — the allowance never covers
    prior captures, and history is never rewritten.
    """
    has_images = bool(images)
    has_screen = bool(screen_images)
    allow_cloud = False
    if has_screen:
        provider, model, allow_cloud = screen_route(
            cfg.screen, screen_images, has_images, history=history)
    base_len = len(history)
    user_msg = _user_message(line, images)
    if has_screen:
        user_msg = {"role": "user", "content": line,
                    "images": list(user_msg.get("images", []))
                    + [entry["part"] for entry in screen_images]}
    history.append(user_msg)
    active_model = _model_for_turn(
        cfg.provider(provider), model,
        has_images=has_images or has_screen,
        fallback=(None if model is not None
                  else _default_model(cfg, provider, models)) or "")
    system = _system_prompt(cfg)
    used_tools = tools_on and active_registry is not None and len(active_registry)
    try:
        if used_tools:
            client = (client_fx if client_fx is not None
                      else _turn_client(cfg, provider,
                                        allow_cloud_images=allow_cloud))
            run_agent(
                client, history, active_model, active_registry,
                emit=emit, system=system, max_rounds=max_rounds,
                on_tool=lambda name, args: emit(f"⚙ {name}({args})"),
                vision_model=cfg.provider(provider).vision_model,
                vision_route=_vision_route(cfg, history),
            )
        else:
            _plain_stream(history, active_model, system, emit,
                          current_stream, client_fx,
                          allow_cloud_images=allow_cloud)
    except (ProviderError, ConfigError, AgentError) as exc:
        msg = str(exc)
        if used_tools and "HTTP 4" in msg:
            # the rejection applies to the tools payload; go plain once
            # (the retry keeps the user turn, attachments included)
            del history[base_len:]
            history.append(user_msg)
            try:
                _plain_stream(history, active_model, system, emit,
                              current_stream, client_fx)
                emit("(tools disabled for this model, continuing plain)")
                return "tools-unavailable"
            except (ProviderError, ConfigError, AgentError) as retry_exc:
                emit(f"error: {retry_exc}")
                del history[base_len:]
                emit("")
                return "error"
        emit(f"error: {msg}")
        del history[base_len:]  # roll back this whole turn
        emit("")  # keep typing UX sane after a streamed failure
        return "error"
    return "ok"


def _plain_stream(history, active_model, system, emit, current_stream,
                  client_fx, allow_cloud_images=False):
    """Stream a reply without tools; append assistant to history."""
    reply = []
    if client_fx is not None:
        events = client_fx.stream_turn(history, active_model, system=system,
                                       tools=None,
                                       **_cloud_kw(allow_cloud_images))
        for ev in events:
            if ev["type"] == "text":
                emit(ev["content"])
                reply.append(ev["content"])
            elif ev["type"] == "finish":
                break
    else:
        for text in current_stream()(history, active_model, system=system):
            emit(text)
            reply.append(text)
    history.append({"role": "assistant", "content": "".join(reply)})


def _turn_client(cfg: Config, provider_name: str,
                 allow_cloud_images: bool = False) -> ProviderClient:
    p = cfg.provider(provider_name)
    return ProviderClient.from_provider(
        cfg, p, allow_cloud_images=allow_cloud_images)


def _vision_route(cfg: Config, history: list[dict]):
    """Route a captured image per its channel (T6 semantics, tool path).

    Returns ``route(channel) -> (client, model, allow_cloud_images)``
    bound to this session's config and the live history: local
    captures pin to Ollama + its vision_model, cloud-channel captures
    (only possible for [screen].cloud_apps matches) pin to
    screen.cloud_provider/screen.cloud_vision_model with the T8
    allowance. The history is the SAME list run_agent mutates, so the
    L19 fallback sees this turn's messages as they stand.
    """
    def route(channel: str):
        route_provider, route_model, allow = screen_route(
            cfg.screen, [{"part": None, "channel": channel}], False,
            history=history)
        provider = cfg.provider(route_provider)
        client = ProviderClient.from_provider(
            cfg, provider, allow_cloud_images=allow)
        model = route_model or provider.vision_model \
            or provider.default_model
        return client, model, allow

    return route


def _default_registry(screen=None) -> ToolRegistry:
    return build_default_tools(screen)


def _encode_image(file_path: str | Path) -> dict:
    """File path -> {media_type, data(base64)} for a message image.

    Images larger than $ANA_IMAGE_MAX_PX (default 1024) on either side
    are rescheduled with ffmpeg first: the vision encoder's grid scales
    with pixels, so a 4K screenshot burns quadruple the prompt tokens
    of the same shot at 1024. Lower res passes through untouched.
    Raises ValueError with an actionable message when the path is not
    an image or does not exist.
    """
    path = Path(file_path)
    if not path.exists():
        raise ValueError(f"la imagen no existe: {path}")
    mime, _ = mimetypes.guess_type(str(path))
    if not mime or not mime.startswith("image/"):
        suffix = path.suffix or "(sin extensión)"
        raise ValueError(
            f"{path.name} ({suffix}) no es una imagen soportada "
            "(png, jpg, webp, gif...)")
    data = path.read_bytes()
    limit = _image_max_px()
    if limit > 0:
        size = _probe_image_size(path)
        if size and (size[0] > limit or size[1] > limit):
            data = _shrink_image(path, limit) or data
    return {"media_type": mime, "data": base64.b64encode(data).decode(
        "ascii")}


def _user_message(text: str, image_paths) -> dict:
    """The user turn dict; images attach only when paths are pending."""
    if image_paths:
        return {"role": "user", "content": text,
                "images": [_encode_image(p) for p in image_paths]}
    return {"role": "user", "content": text}


def _model_for_turn(provider: Provider, explicit: str | None,
                    has_images: bool, fallback: str = "") -> str:
    """Model id for one turn: explicit > vision_model (images) > fallback.

    ``fallback`` preserves the /model and config-level override order the
    plain-text path already had (it defaults to provider.default_model).
    """
    if explicit:
        return explicit
    if has_images and provider.vision_model:
        return provider.vision_model
    return fallback or provider.default_model


def _default_model(cfg: Config, provider_name: str, models: dict[str, str] | None) -> str:
    if models and provider_name in models:
        return models[provider_name]
    return cfg.provider(provider_name).default_model


def _switchable(cfg: Config, provider_name: str) -> StreamFn:
    """Stream fn that resolves the provider at call time, so /provider-now
    switches take effect without rebuilding the caller's closure."""

    def switchable(messages, model, system=None):
        fn = build_stream(cfg, cfg.provider(provider_name))
        return fn(messages, model, system=system)

    return switchable


def _print_reaction(out, cfg) -> int:
    """Print one `ana react` outcome (S6) and its exit code."""
    if out.status == "disabled":
        print("(react deshabilitado en la config)")
        return 0
    if out.status == "quiet":
        start, end = cfg.react.quiet
        print(f"(silencio: quiet_hours {start:02d}:00-{end:02d}:00)")
        return 0
    if out.status == "no_capacity":
        print("error: no hay batería legible en "
              "/sys/class/power_supply", file=sys.stderr)
        return 1
    if out.status == "notify":
        print(f"(aviso de escritorio: {out.line})")
        return 0
    if out.status == "noop":
        print(f"(sin overlay ni aviso: {out.line})")
        return 0
    # sent: the waifu got mood + line
    print(f"(waifu: mood={out.mood})")
    print(out.line)
    return 0


def _run_react(args, cfg_path) -> int:
    """`ana react [texto...] [--event KIND] [--llm]` — one reaction."""
    from dataclasses import replace

    from .react import Reactor, build_llm_reply

    if not args.event and not args.react_args:
        print("error: react necesita un texto o --event "
              f"({', '.join(REACT_KINDS)})", file=sys.stderr)
        return 1
    cfg = load_config(cfg_path)
    if args.llm or args.no_fallback:
        # the flags widen this ONE call; the config stays untouched
        cfg = replace(
            cfg, react=replace(
                cfg.react,
                llm=cfg.react.llm or args.llm,
                fallback_notify=(cfg.react.fallback_notify
                                 and not args.no_fallback)))
    llm_reply = build_llm_reply(cfg) if cfg.react.llm else None
    reactor = Reactor(cfg, llm_reply=llm_reply)
    if args.event:
        kind, line = args.event, None
    else:
        kind, line = "generic", " ".join(args.react_args)
    return _print_reaction(reactor.react(kind, line=line, force=True), cfg)


def _run_watch(args, cfg_path) -> int:
    """`ana watch` — the desktop reaction daemon (S5/S6)."""
    from .react import run_watch

    cfg = load_config(cfg_path)
    if not cfg.react.enabled:
        print("(react deshabilitado en la config)")
        return 0
    print("ana watch: reacciones activas (Ctrl+C para parar)")
    return run_watch(cfg)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ana",
        description="Ana - waifu virtual assistant (Phase 0: chat CLI)",
    )
    parser.add_argument("--version", action="version",
                        version=f"ana {__version__}")
    parser.add_argument("--tui", action="store_true",
                        help="full-screen Textual interface (same as "
                             "`ana tui`)")
    parser.add_argument("command", nargs="?",
                        choices=("init", "chat", "tui", "waifu", "talk",
                                 "react", "watch"),
                        help="init: write starter config; chat: REPL "
                             "(default); tui: full-screen interface; "
                             "waifu: PNG avatar overlay window; talk: "
                             "headless voice hotkey — record → turn → "
                             "spoken reply, no window (global "
                             "push-to-talk for Hyprland); react: one-shot "
                             "waifu reaction to an event; watch: desktop "
                             "reaction daemon (notifications + battery)")
    parser.add_argument("react_args", nargs="*", metavar="TEXTO",
                        help="`ana react`: words joined as the reaction "
                             "line")
    parser.add_argument("--event", dest="event", choices=REACT_KINDS,
                        metavar="KIND",
                        help="react: react to a known event kind instead "
                             "of free text")
    parser.add_argument("--llm", action="store_true",
                        help="react: generate the reaction line with the "
                             "model (opt-in, nothing leaves the machine "
                             "without it)")
    parser.add_argument("--no-fallback", action="store_true",
                        help="react: never fall back to notify-send when "
                             "no overlay listens")
    parser.add_argument("--config", help="path to config.toml")
    parser.add_argument("--provider", help="provider name from the config")
    parser.add_argument("--model", help="model id override")
    parser.add_argument("--message", "-m",
                        help="one-shot prompt; print and exit")
    parser.add_argument("--no-tools", action="store_true",
                        help="disable tool calling for this session")
    parser.add_argument("--voice", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="voice mode (default ON): push-to-talk (Enter "
                             "starts/stops recording; local STT, replies "
                             "are spoken via the local TTS — Kokoro by "
                             "default); --no-voice starts text-only")
    parser.add_argument("--stt", choices=("voxtype", "whisper"),
                        help="STT backend for --voice; default voxtype "
                             "(same engine as local dictation), "
                             "ANA_STT also works")
    parser.add_argument("--tts", choices=("kokoro", "piper"),
                        help="TTS backend for spoken replies; default "
                             "kokoro (local, Spanish voices), "
                             "ANA_TTS also works")
    parser.add_argument("--image", "-i", action="append", metavar="RUTA",
                        help="image to attach to -m (png/jpg/webp/gif); "
                             "the provider's vision_model is used for it")
    parser.add_argument("--screen", action="store_true",
                        help="capture the focused window (Umbriel + grim) "
                             "and attach it to -m; analyzed by the local "
                             "Ollama vision model, except apps listed in "
                             "[screen].cloud_apps (games) which use the "
                             "cheap cloud vision model")

    args = parser.parse_args(argv)

    if args.react_args and args.command != "react":
        # `react` owns the trailing words; every other command keeps
        # rejecting stray arguments the way argparse always did
        parser.error(f"unrecognized arguments: {' '.join(args.react_args)}")

    if args.command == "init":
        path = default_config_path()
        if path.exists():
            print(f"config already exists: {path}")
            return 0
        write_template(path)
        print(f"wrote starter config: {path}")
        return 0

    if args.screen and not args.message:
        print("error: --screen requires -m (it attaches the capture to "
              "a one-shot message; in the REPL/TUI type /screen)",
              file=sys.stderr)
        return 1

    cfg_path = args.config
    if cfg_path is None:
        cfg_path = default_config_path()

    stream_fn_provider = args.provider
    try:
        if args.command == "react":
            return _run_react(args, cfg_path)

        if args.command == "watch":
            return _run_watch(args, cfg_path)

        if args.message:
            cfg = load_config(cfg_path)
            screen_outcome = None
            allow_cloud = False
            if args.screen:
                from . import screen as screen_mod

                # T1 gate + T2 policy + T6 channel: refused → nothing
                # captured, nothing sent (reason already on stderr).
                screen_outcome = screen_mod.capture_for_context(
                    cfg.screen,
                    lambda text: print(text, file=sys.stderr))
                if screen_outcome is None:
                    return 1
            if screen_outcome is not None:
                # T3/T6: forced route — local Ollama or the screened
                # cloud vision provider; --provider/--model bypassed.
                # T8: only the cloud route carries the image allowance.
                channel, screen_part = screen_outcome
                attached = args.image or []
                provider_name, model, allow_cloud = screen_route(
                    cfg.screen,
                    [{"part": screen_part, "channel": channel}],
                    bool(attached))
                p = cfg.provider(provider_name)
                model = model or p.vision_model or p.default_model
                user_msg = {"role": "user", "content": args.message,
                            "images": [_encode_image(a) for a in attached]
                            + [screen_part]}
            else:
                provider_name = args.provider
                p = cfg.provider(args.provider)
                attached = args.image or []
                user_msg = _user_message(args.message, attached)
                model = args.model or (
                    p.vision_model if attached and p.vision_model
                    else p.default_model)
            try:
                if args.no_tools:
                    stream = build_stream(cfg, p, **_cloud_kw(allow_cloud))
                    for text in stream([user_msg],
                                       model, system=_system_prompt(cfg)):
                        print(text, end="", flush=True)
                    print()
                else:
                    run_agent(
                        _turn_client(cfg, provider_name,
                                     allow_cloud_images=allow_cloud),
                        [user_msg],
                        model, _default_registry(cfg.screen),
                        emit=lambda t: print(t, end="", flush=True),
                        system=_system_prompt(cfg),
                        vision_model=p.vision_model,
                        vision_route=_vision_route(cfg, [user_msg]),
                    )
                    print()
            except (ProviderError, ConfigError, AgentError) as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 1
            return 0

        if args.command == "waifu":
            from .overlay import main as overlay_main, run_overlay

            return run_overlay()

        if args.command == "talk":
            # headless voice hotkey (S15c): no TTY, no window — state
            # under $XDG_RUNTIME_DIR/ana/, toggle per key press
            from .talk import run_talk

            talk_kw = {"stt": args.stt}
            if args.tts is not None:
                # only an explicit --tts rides along: run_talk keeps a
                # minimal (path, stt) call contract for its wrappers
                talk_kw["tts"] = args.tts
            return run_talk(cfg_path, **talk_kw)

        if args.tui or args.command == "tui":
            from .tui import run_tui

            run_tui(
                cfg_path,
                model_override=args.model,
                provider_override=args.provider,
                tools=not args.no_tools,
                voice=args.voice,
                stt=args.stt,
                tts=args.tts,
                images=args.image or [],
            )
            return 0

        history = run_repl(
            cfg_path,
            model_override=args.model,
            provider_override=args.provider,
            tools=not args.no_tools,
            voice=args.voice,
            stt=args.stt,
            tts=args.tts,
            images=args.image or [],
        )
        return 0
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
