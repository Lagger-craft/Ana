"""Tests for ana.config — TOML provider config, env-var key indirection, template creation."""

import os

import pytest

from ana.config import (
    CONFIG_TEMPLATE,
    Config,
    ConfigError,
    Provider,
    load_config,
    write_template,
)


class TestTemplate:
    def test_write_template_creates_toml_with_known_providers(self, tmp_path):
        target = tmp_path / "config.toml"
        write_template(target)
        text = target.read_text()
        assert text == CONFIG_TEMPLATE
        for name in (
            "openai",
            "anthropic",
            "opencode-go",
            "opencode-go-claude",
            "mimo",
            "ollama",
        ):
            assert f"[providers.{name}]" in text, f"missing provider {name}"

    def test_write_template_creates_parent_dirs(self, tmp_path):
        target = tmp_path / "nested" / "deep" / "config.toml"
        write_template(target)
        assert target.exists()

    def test_opencode_go_points_at_inference_gateway(self, tmp_path):
        target = tmp_path / "config.toml"
        write_template(target)
        text = target.read_text()
        assert 'base_url = "https://opencode.ai/inference/openai/v1"' in text
        assert 'base_url = "https://opencode.ai/inference/anthropic/v1"' in text
        assert 'api_key_env = "OPENCODE_API_KEY"' in text


class TestLoad:
    def test_load_missing_file_raises_with_hint(self, tmp_path):
        with pytest.raises(ConfigError, match="ana init"):
            load_config(tmp_path / "missing.toml")

    def test_load_parses_providers_and_default(self, tmp_path):
        cfg_path = tmp_path / "config.toml"
        write_template(cfg_path)
        cfg = load_config(cfg_path)
        assert "opencode-go" in cfg.providers
        assert cfg.providers["openai"].base_url == "https://api.openai.com/v1"
        assert cfg.default_provider in cfg.providers

    def test_load_rejects_default_provider_unknown(self, tmp_path):
        cfg_path = tmp_path / "config.toml"
        cfg_path.write_text(CONFIG_TEMPLATE.replace(
            'default_provider = "opencode-go"', 'default_provider = "nope"'))
        with pytest.raises(ConfigError, match="provider 'nope' is not defined"):
            load_config(cfg_path)

    def test_unknown_provider_keys_rejected(self, tmp_path):
        cfg_path = tmp_path / "config.toml"
        write_template(cfg_path)
        text = cfg_path.read_text()
        cfg_path.write_text(text + "\nnot_a_key = 1\n")
        with pytest.raises(ConfigError, match="not_a_key"):
            load_config(cfg_path)


class TestApiKey:
    def test_resolve_key_from_env(self, tmp_path, monkeypatch):
        monkeypatch.setenv("TEST_API_KEY", "sk-secret")
        cfg = Config(
            default_provider="p",
            providers={"p": Provider(
                name="p", base_url="https://example.invalid/v1",
                api_key_env="TEST_API_KEY", default_model="m1")},
        )
        assert cfg.resolve_key(cfg.providers["p"]) == "sk-secret"

    def test_resolve_key_missing_env_raises_actionable(self, tmp_path, monkeypatch):
        monkeypatch.delenv("TEST_API_KEY", raising=False)
        cfg = Config(
            default_provider="p",
            providers={"p": Provider(
                name="p", base_url="https://example.invalid/v1",
                api_key_env="TEST_API_KEY", default_model="m1")},
        )
        with pytest.raises(ConfigError, match="TEST_API_KEY"):
            cfg.resolve_key(cfg.providers["p"])

    def test_resolve_key_from_file(self, tmp_path, monkeypatch):
        monkeypatch.delenv("TEST_API_KEY", raising=False)
        keyfile = tmp_path / "opencode.key"
        keyfile.write_text("sk-file-secret\n")
        keyfile.chmod(0o600)
        cfg = Config(
            default_provider="p",
            providers={"p": Provider(
                name="p", base_url="https://example.invalid/v1",
                api_key_file=str(keyfile), default_model="m1")},
        )
        assert cfg.resolve_key(cfg.providers["p"]) == "sk-file-secret"

    def test_resolve_key_file_missing_raises_actionable(self, tmp_path, monkeypatch):
        monkeypatch.delenv("TEST_API_KEY", raising=False)
        cfg = Config(
            default_provider="p",
            providers={"p": Provider(
                name="p", base_url="https://example.invalid/v1",
                api_key_file=str(tmp_path / "nope.key"), default_model="m1")},
        )
        with pytest.raises(ConfigError, match="nope.key"):
            cfg.resolve_key(cfg.providers["p"])

    def test_resolve_key_file_tilde_expands(self, tmp_path, monkeypatch, home):
        monkeypatch.delenv("TEST_API_KEY", raising=False)
        keyfile = home / "keys" / "opencode.key"
        keyfile.parent.mkdir()
        keyfile.write_text("sk-tilde-secret\n")
        cfg = Config(
            default_provider="p",
            providers={"p": Provider(
                name="p", base_url="https://example.invalid/v1",
                api_key_file="~/keys/opencode.key", default_model="m1")},
        )
        assert cfg.resolve_key(cfg.providers["p"]) == "sk-tilde-secret"

    def test_resolve_key_file_wins_over_env(self, tmp_path, monkeypatch):
        monkeypatch.setenv("TEST_API_KEY", "sk-from-env")
        keyfile = tmp_path / "opencode.key"
        keyfile.write_text("sk-from-file\n")
        cfg = Config(
            default_provider="p",
            providers={"p": Provider(
                name="p", base_url="https://example.invalid/v1",
                api_key_env="TEST_API_KEY", api_key_file=str(keyfile),
                default_model="m1")},
        )
        assert cfg.resolve_key(cfg.providers["p"]) == "sk-from-file"

    def test_load_parses_api_key_file(self, tmp_path):
        p = tmp_path / "config.toml"
        p.write_text(
            'default_provider = "p"\n'
            '[providers.p]\n'
            'base_url = "https://example.invalid/v1"\n'
            'api_key_file = "~/keys/opencode.key"\n'
        )
        cfg = load_config(p)
        assert cfg.providers["p"].api_key_file == "~/keys/opencode.key"

    def test_resolve_key_not_required_ok(self, tmp_path):
        cfg = Config(
            default_provider="p",
            providers={"p": Provider(
                name="p", base_url="http://127.0.0.1:11434/v1",
                api_key_env=None, default_model="m1")},
        )
        assert cfg.resolve_key(cfg.providers["p"]) is None


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


def _write_config(tmp_path, text):
    p = tmp_path / "config.toml"
    p.write_text(text)
    import re
    return p


class TestVisionSpeedConfig:
    def test_provider_parses_keep_alive_and_vision_max_tokens(self, tmp_path):
        from ana.config import load_config

        cfg = load_config(_write_config(tmp_path, """
default_provider = "x"
[providers.x]
base_url = "http://x/v1"
default_model = "m1"
keep_alive = "1h"
vision_max_tokens = 1024
"""))
        p = cfg.provider("x")
        assert p.keep_alive == "1h"
        assert p.vision_max_tokens == 1024

    def test_missing_speed_fields_are_none(self, tmp_path):
        from ana.config import load_config

        cfg = load_config(_write_config(tmp_path, """
default_provider = "x"
[providers.x]
base_url = "http://x/v1"
default_model = "m1"
"""))
        p = cfg.provider("x")
        assert p.keep_alive is None
        assert p.vision_max_tokens is None

    def test_template_ships_speed_defaults_for_ollama(self):
        import tomllib
        from ana.config import CONFIG_TEMPLATE

        data = tomllib.loads(CONFIG_TEMPLATE)
        ollama = data["providers"]["ollama"]
        assert ollama.get("keep_alive") == "1h"
        assert ollama.get("vision_max_tokens") == 1024
