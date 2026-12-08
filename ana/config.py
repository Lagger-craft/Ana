"""Configuration for Ana: TOML file with provider definitions.

Config location defaults to ~/.config/ana/config.toml. Create it with
``ana init``. API keys live in environment variables (``api_key_env``),
never in the config file.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

# config → mood is a one-way, pure dependency (mood imports nothing
# from ana): quiet_hours validation shares the runtime parser.
from .mood import parse_quiet

VALID_API_STYLES = ("chat", "anthropic")

CONFIG_TEMPLATE = '''\
# Ana configuration. Create with: ana init
# API keys are read from environment variables, never stored here.

# Name of the provider to use when --provider is not given.
default_provider = "opencode-go"

# Optional persona prompt sent with every request.
system_prompt = "You are Ana, a friendly virtual assistant. Answer in the user's language."

[providers.openai]
base_url = "https://api.openai.com/v1"
api_style = "chat"
api_key_env = "OPENAI_API_KEY"
default_model = "gpt-4o-mini"

# Anthropic uses its own Messages API (api_style = "anthropic").
[providers.anthropic]
base_url = "https://api.anthropic.com/v1"
api_style = "anthropic"
api_key_env = "ANTHROPIC_API_KEY"
default_model = "claude-sonnet-4-5"

# OpenCode Go (console subscription, $10/mo). Create a Personal API key
# in the OpenCode Console (Account > Personal API keys) and export it:
#   export OPENCODE_API_KEY="oc_sk_..."
# The gateway serves models by API family. Open models (kimi, glm,
# minimax, deepseek, qwen3.8+) live on this Chat Completions endpoint:
[providers.opencode-go]
base_url = "https://opencode.ai/inference/openai/v1"
api_style = "chat"
api_key_env = "OPENCODE_API_KEY"
default_model = "kimi-k3"

# Claude models on the same OpenCode Go key use the Messages API path.
# (GPT* models need the Responses API, not supported yet.)
[providers.opencode-go-claude]
base_url = "https://opencode.ai/inference/anthropic/v1"
api_style = "anthropic"
api_key_env = "OPENCODE_API_KEY"
default_model = "claude-sonnet-5-5"

# Xiaomi MiMo - adjust base_url/model to match your Xiaomi API docs.
[providers.mimo]
base_url = "https://api.mimo.xiaomi.com/v1"
api_style = "chat"
api_key_env = "MIMO_API_KEY"
default_model = "mimo-vl-7b"

# Local Ollama (no key needed). Requires `ollama serve`.
[providers.ollama]
base_url = "http://127.0.0.1:11434/v1"
api_style = "chat"
api_key_env = ""
default_model = "qwen3.5:4b"
# Model used when you attach images (vision). Leave it empty to always
# use default_model for everything.
vision_model = "qwen3-vl:4b"
# Keeps this model loaded between requests (default unload is 5m).
keep_alive = "1h"
# Output token budget for image turns (max_tokens). Measured on RX 7600:
# 256 ≈ 8s but can answer EMPTY (thinking eats the budget); 1024 ≈ 9s
# with complete thinking; unset ≈ 18s. Remove the line to disable.
vision_max_tokens = 1024

# Screen context (Umbriel/Wayland): app ids checked BEFORE every /screen
# capture; a confidently identified sensitive app is captured only for
# LOCAL Ollama analysis, never sent elsewhere. Empty on purpose — add
# the app ids you consider sensitive yourself.
[screen]
sensitive_apps = []
# Cloud vision for games (spec S6, T6): case-insensitive substrings
# matched against the window's app-id token — the user's examples:
# "minecraft", "steam", "fortnite", "epic". A capture whose app matches
# one of these rules may be analyzed by the cheap cloud vision model
# below. sensitive_apps WINS over cloud_apps on any overlap (such a
# capture stays local). Empty list = nothing is cloud-eligible.
cloud_apps = []
# Provider + model used for cloud-eligible captures. cloud_provider must
# exist under [providers]; the model comes from the live OpenCode
# catalog (verified in spec log L17): hy4-flash-free — image/jpeg+png+
# webp+gif, 1,048,576 ctx, free tier.
cloud_provider = "opencode-go"
cloud_vision_model = "hy4-flash-free"

# Desktop reactions (`ana watch` / `ana react`, S4): the waifu reacts to
# notifications and battery. Nothing leaves the machine with llm = false.
# Uncomment the table and the keys you want to change from the defaults.
# [react]
# enabled = true             # false: `ana watch` exits without watching
# quiet_hours = ""           # "22:00-08:00" silences reactions (wraps midnight)
# min_interval_seconds = 20  # debounce between reactions
# llm = false                # opt-in: events become model turns (privacy)
# fallback_notify = true     # notify-send when no overlay is listening
'''


class ConfigError(Exception):
    """Raised when configuration is missing or invalid."""


@dataclass(frozen=True)
class ReactConfig:
    """[react] — desktop reactions for `ana watch` (spec S4).

    ``quiet`` is the tuple parsed from ``quiet_hours`` by
    ``mood.parse_quiet`` (``(0, 0)`` = no quiet window). ``llm`` is
    opt-in: with it off, event text never leaves the machine.
    """
    enabled: bool = True
    quiet: tuple[int, int] = (0, 0)
    min_interval_seconds: int = 20
    llm: bool = False
    fallback_notify: bool = True


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str
    api_style: str = "chat"
    api_key_env: str | None = None
    default_model: str = ""
    vision_model: str | None = None  # used automatically when images are attached
    keep_alive: str | None = None    # stay-loaded window for local servers
    vision_max_tokens: int | None = None  # output budget for image turns

    def __post_init__(self) -> None:
        if self.api_style not in VALID_API_STYLES:
            raise ConfigError(
                f"provider '{self.name}': unknown api_style '{self.api_style}' "
                f"(expected one of {', '.join(VALID_API_STYLES)})")
        if not self.base_url:
            raise ConfigError(f"provider '{self.name}': base_url is required")


@dataclass(frozen=True)
class ScreenConfig:
    """[screen] — screen-context policy (spec T1/T2 + T6/S6): app ids
    checked before every capture; empty by default (the user's lists).

    ``sensitive_apps`` captures are local-only (T2/T3). ``cloud_apps``
    (T6) lets a confidently identified NON-sensitive match ride the
    cheap cloud vision route (``cloud_provider`` +
    ``cloud_vision_model``); sensitive wins over cloud on any overlap.
    ``hy4-flash-free`` is the vision model from the live OpenCode
    catalog (verified in spec log L17).
    """
    sensitive_apps: tuple[str, ...] = ()
    cloud_apps: tuple[str, ...] = ()
    cloud_provider: str = "opencode-go"
    cloud_vision_model: str = "hy4-flash-free"


@dataclass(frozen=True)
class Config:
    default_provider: str
    providers: dict[str, Provider] = field(default_factory=dict)
    system_prompt: str = ""
    screen: ScreenConfig = field(default_factory=ScreenConfig)
    react: ReactConfig = field(default_factory=ReactConfig)

    def provider(self, name: str | None = None) -> Provider:
        key = name or self.default_provider
        try:
            return self.providers[key]
        except KeyError:
            known = ", ".join(sorted(self.providers)) or "(none)"
            raise ConfigError(
                f"provider '{key}' is not defined in the config "
                f"(known: {known})") from None

    def resolve_key(self, provider: Provider) -> str | None:
        """Return the provider API key from the environment, or None."""
        if not provider.api_key_env:
            return None
        value = os.environ.get(provider.api_key_env)
        if not value:
            raise ConfigError(
                f"provider '{provider.name}': environment variable "
                f"{provider.api_key_env} is not set. "
                f"Export it, then try again.")
        return value


def default_config_path() -> Path:
    xdg = os.environ.get("XDG_CONFIG_HOME") or "~/.config"
    return Path(xdg).expanduser() / "ana" / "config.toml"


def write_template(path: Path) -> None:
    """Write the starter config template, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(CONFIG_TEMPLATE)


def load_config(path: str | Path) -> Config:
    """Parse config.toml into a Config, validating structure."""
    path = Path(path)
    if not path.exists():
        raise ConfigError(
            f"config file not found: {path}\n"
            f"Run `ana init` to create a starter config, then edit it.")
    try:
        data = tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"invalid TOML in {path}: {exc}") from exc

    known_top = {"default_provider", "providers", "system_prompt",
                 "screen", "react"}
    unknown = sorted(set(data) - known_top)
    if unknown:
        raise ConfigError(
            f"{path}: unknown top-level keys: {', '.join(unknown)}")

    default_provider = data.get("default_provider")
    if not default_provider or not isinstance(default_provider, str):
        raise ConfigError(f"{path}: default_provider must be a string")

    providers_block = data.get("providers", {})
    providers: dict[str, Provider] = {}
    for name, raw in providers_block.items():
        known_prov = {"base_url", "api_style", "api_key_env",
                      "default_model", "vision_model", "keep_alive",
                      "vision_max_tokens"}
        if not isinstance(raw, dict):
            raise ConfigError(f"{path}: provider '{name}' must be a table")
        bad = sorted(set(raw) - known_prov)
        if bad:
            raise ConfigError(
                f"{path}: unknown keys in [providers.{name}]: {', '.join(bad)}")
        max_tokens = raw.get("vision_max_tokens")
        providers[name] = Provider(
            name=name,
            base_url=str(raw.get("base_url", "")),
            api_style=str(raw.get("api_style", "chat")),
            api_key_env=raw.get("api_key_env") or None,
            default_model=str(raw.get("default_model", "")),
            vision_model=raw.get("vision_model") or None,
            keep_alive=raw.get("keep_alive") or None,
            vision_max_tokens=int(max_tokens) if max_tokens else None,
        )

    screen_block = data.get("screen", {})
    if not isinstance(screen_block, dict):
        raise ConfigError(f"{path}: [screen] must be a table")
    bad_screen = sorted(
        set(screen_block)
        - {"sensitive_apps", "cloud_apps", "cloud_provider",
           "cloud_vision_model"})
    if bad_screen:
        raise ConfigError(
            f"{path}: unknown keys in [screen]: {', '.join(bad_screen)}")
    raw_apps = screen_block.get("sensitive_apps", [])
    if (not isinstance(raw_apps, list)
            or any(not isinstance(a, str) for a in raw_apps)):
        raise ConfigError(
            f"{path}: [screen].sensitive_apps must be a list of strings")
    raw_cloud = screen_block.get("cloud_apps", [])
    if (not isinstance(raw_cloud, list)
            or any(not isinstance(a, str) for a in raw_cloud)):
        raise ConfigError(
            f"{path}: [screen].cloud_apps must be a list of strings")
    screen_defaults = ScreenConfig()
    cloud_provider = screen_block.get("cloud_provider",
                                      screen_defaults.cloud_provider)
    cloud_model = screen_block.get("cloud_vision_model",
                                   screen_defaults.cloud_vision_model)
    for key, value in (("cloud_provider", cloud_provider),
                       ("cloud_vision_model", cloud_model)):
        if not isinstance(value, str):
            raise ConfigError(f"{path}: [screen].{key} must be a string")

    react_block = data.get("react", {})
    if not isinstance(react_block, dict):
        raise ConfigError(f"{path}: [react] must be a table")
    known_react = {"enabled", "quiet_hours", "min_interval_seconds",
                   "llm", "fallback_notify"}
    bad_react = sorted(set(react_block) - known_react)
    if bad_react:
        raise ConfigError(
            f"{path}: unknown keys in [react]: {', '.join(bad_react)}")

    def _react_bool(key: str, default: bool) -> bool:
        value = react_block.get(key, default)
        if not isinstance(value, bool):
            raise ConfigError(
                f"{path}: [react].{key} must be a boolean, got "
                f"{value!r}")
        return value

    raw_interval = react_block.get("min_interval_seconds", 20)
    if (not isinstance(raw_interval, int)
            or isinstance(raw_interval, bool)
            or raw_interval < 0):
        raise ConfigError(
            f"{path}: [react].min_interval_seconds must be a "
            f"non-negative integer, got {raw_interval!r}")
    quiet_spec = react_block.get("quiet_hours", "")
    if not isinstance(quiet_spec, str):
        raise ConfigError(
            f"{path}: [react].quiet_hours must be a string, got "
            f"{quiet_spec!r}")
    try:
        quiet = parse_quiet(quiet_spec)
    except ValueError as exc:
        raise ConfigError(
            f"{path}: [react].quiet_hours: {exc}") from exc

    cfg = Config(
        default_provider=default_provider,
        providers=providers,
        system_prompt=str(data.get("system_prompt", "")),
        screen=ScreenConfig(
            sensitive_apps=tuple(raw_apps),
            cloud_apps=tuple(raw_cloud),
            cloud_provider=cloud_provider,
            cloud_vision_model=cloud_model),
        react=ReactConfig(
            enabled=_react_bool("enabled", True),
            quiet=quiet,
            min_interval_seconds=raw_interval,
            llm=_react_bool("llm", False),
            fallback_notify=_react_bool("fallback_notify", True)),
    )
    cfg.provider()  # validates default_provider exists
    if "cloud_provider" in screen_block or raw_cloud:
        # T6: a CONFIGURED cloud route must name an existing provider.
        # The bare default alone stays unvalidated so minimal configs
        # without opencode-go keep loading — an unusable route then
        # fails actionably at turn time via cfg.provider().
        cfg.provider(cloud_provider)
    return cfg
