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


class TestScreenConfig:
    """[screen] section: accepted with a list of app ids, empty by
    default (spec S1/S3 — the list is the user's to populate)."""

    def test_screen_section_accepted_with_sensitive_apps(self, tmp_path):
        cfg = load_config(_write_config(tmp_path, """
default_provider = "x"
[providers.x]
base_url = "http://x/v1"
default_model = "m1"
[screen]
sensitive_apps = ["org.secret.app", "kitty"]
"""))
        assert cfg.screen.sensitive_apps == ("org.secret.app", "kitty")

    def test_screen_defaults_to_empty(self, tmp_path):
        cfg = load_config(_write_config(tmp_path, """
default_provider = "x"
[providers.x]
base_url = "http://x/v1"
default_model = "m1"
"""))
        assert cfg.screen.sensitive_apps == ()

    def test_template_ships_empty_sensitive_apps(self):
        import tomllib
        from ana.config import CONFIG_TEMPLATE

        data = tomllib.loads(CONFIG_TEMPLATE)
        assert data["screen"]["sensitive_apps"] == []

    @pytest.mark.parametrize("block, needle", [
        ("[screen]\nsensitive_apps = \"kitty\"", "sensitive_apps"),
        ("[screen]\nsensitive_apps = [1, \"kitty\"]", "sensitive_apps"),
        ("[screen]\nsensitive_apps = []\nnot_a_key = 1", "not_a_key"),
    ])
    def test_rejects_bad_screen_values(self, tmp_path, block, needle):
        cfg_path = tmp_path / "config.toml"
        cfg_path.write_text(
            "default_provider = \"x\"\n[providers.x]\n"
            "base_url = \"http://x/v1\"\ndefault_model = \"m1\"\n"
            + block)
        with pytest.raises(ConfigError, match=needle):
            load_config(cfg_path)

    # --- T6/S6: cloud vision keys -------------------------------

    def test_cloud_defaults(self, tmp_path):
        cfg = load_config(_write_config(tmp_path, """
default_provider = "x"
[providers.x]
base_url = "http://x/v1"
default_model = "m1"
"""))
        assert cfg.screen.cloud_apps == ()
        assert cfg.screen.cloud_provider == "opencode-go"
        assert cfg.screen.cloud_vision_model == "hy4-flash-free"

    def test_cloud_apps_parsed_and_explicit_values_accepted(self, tmp_path):
        cfg = load_config(_write_config(tmp_path, """
default_provider = "x"
[providers.x]
base_url = "http://x/v1"
default_model = "m1"
[screen]
cloud_apps = ["minecraft", "steam", "fortnite"]
cloud_provider = "x"
cloud_vision_model = "some-free-vision"
"""))
        assert cfg.screen.cloud_apps == ("minecraft", "steam", "fortnite")
        assert cfg.screen.cloud_provider == "x"
        assert cfg.screen.cloud_vision_model == "some-free-vision"

    @pytest.mark.parametrize("block", [
        '[screen]\ncloud_apps = "minecraft"',
        "[screen]\ncloud_apps = [1, \"minecraft\"]",
    ])
    def test_rejects_bad_cloud_apps_like_sensitive(self, tmp_path, block):
        cfg_path = tmp_path / "config.toml"
        cfg_path.write_text(
            "default_provider = \"x\"\n[providers.x]\n"
            "base_url = \"http://x/v1\"\ndefault_model = \"m1\"\n"
            + block)
        with pytest.raises(ConfigError, match="cloud_apps"):
            load_config(cfg_path)

    def test_unknown_cloud_provider_rejected(self, tmp_path):
        """T6: cloud_provider must name an existing provider."""
        cfg_path = tmp_path / "config.toml"
        cfg_path.write_text(
            "default_provider = \"x\"\n[providers.x]\n"
            "base_url = \"http://x/v1\"\ndefault_model = \"m1\"\n"
            "[screen]\ncloud_provider = \"nope\"")
        with pytest.raises(ConfigError,
                           match="provider 'nope' is not defined"):
            load_config(cfg_path)

    def test_cloud_route_needs_an_existing_provider(self, tmp_path):
        """cloud_apps configured → the effective cloud_provider (the
        default opencode-go unless named) must exist, ConfigError."""
        cfg_path = tmp_path / "config.toml"
        cfg_path.write_text(
            "default_provider = \"x\"\n[providers.x]\n"
            "base_url = \"http://x/v1\"\ndefault_model = \"m1\"\n"
            "[screen]\ncloud_apps = [\"minecraft\"]")
        with pytest.raises(ConfigError, match="opencode-go"):
            load_config(cfg_path)

    def test_non_string_cloud_vision_model_rejected(self, tmp_path):
        cfg_path = tmp_path / "config.toml"
        cfg_path.write_text(
            "default_provider = \"x\"\n[providers.x]\n"
            "base_url = \"http://x/v1\"\ndefault_model = \"m1\"\n"
            "[screen]\ncloud_vision_model = 42")
        with pytest.raises(ConfigError, match="cloud_vision_model must be "
                                               "a string"):
            load_config(cfg_path)

    def test_template_ships_cloud_keys_with_catalog_model(self):
        """T6: the template documents the three keys; the model comes
        from the live OpenCode catalog verified in spec log L17."""
        import tomllib
        from ana.config import CONFIG_TEMPLATE

        screen = tomllib.loads(CONFIG_TEMPLATE)["screen"]
        assert screen["sensitive_apps"] == []
        assert screen["cloud_apps"] == []
        assert screen["cloud_provider"] == "opencode-go"
        assert screen["cloud_vision_model"] == "hy4-flash-free"

    def test_opencode_key_stays_env_only_in_template(self):
        """T4: no secret material in the repo — key comes from the env."""
        import re
        import tomllib
        from ana.config import CONFIG_TEMPLATE

        oc = tomllib.loads(CONFIG_TEMPLATE)["providers"]["opencode-go"]
        assert oc["api_key_env"] == "OPENCODE_API_KEY"
        assert "api_key" not in oc
        # only the `oc_sk_...` placeholder in a comment, never a real key
        assert re.search(r"oc_sk_[A-Za-z0-9]", CONFIG_TEMPLATE) is None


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

    def test_resolve_key_not_required_ok(self, tmp_path):
        cfg = Config(
            default_provider="p",
            providers={"p": Provider(
                name="p", base_url="http://127.0.0.1:11434/v1",
                api_key_env=None, default_model="m1")},
        )
        assert cfg.resolve_key(cfg.providers["p"]) is None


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


class TestReactConfig:
    """[react] section (S4): desktop reactions for `ana watch`."""

    def test_react_defaults_when_absent(self, tmp_path):
        cfg = load_config(_write_config(tmp_path, """
default_provider = "x"
[providers.x]
base_url = "http://x/v1"
default_model = "m1"
"""))
        assert cfg.react.enabled is True
        assert cfg.react.quiet == (0, 0)
        assert cfg.react.min_interval_seconds == 20
        assert cfg.react.llm is False
        assert cfg.react.fallback_notify is True

    def test_react_block_parsed(self, tmp_path):
        cfg = load_config(_write_config(tmp_path, """
default_provider = "x"
[providers.x]
base_url = "http://x/v1"
default_model = "m1"
[react]
enabled = false
quiet_hours = "22:00-08:00"
min_interval_seconds = 5
llm = true
fallback_notify = false
"""))
        assert cfg.react.enabled is False
        assert cfg.react.quiet == (22, 8)   # wraps midnight
        assert cfg.react.min_interval_seconds == 5
        assert cfg.react.llm is True
        assert cfg.react.fallback_notify is False

    def test_unknown_react_key_rejected(self, tmp_path):
        cfg_path = _write_config(tmp_path, """
default_provider = "x"
[providers.x]
base_url = "http://x/v1"
default_model = "m1"
[react]
not_a_key = 1
""")
        with pytest.raises(ConfigError, match="not_a_key"):
            load_config(cfg_path)

    @pytest.mark.parametrize("block, needle", [
        ('[react]\nenabled = "yes"', r"enabled must be a boolean"),
        ("[react]\nllm = 1", r"llm must be a boolean"),
        ('[react]\nmin_interval_seconds = "20"',
         r"min_interval_seconds must be"),
        ("[react]\nmin_interval_seconds = -1",
         r"min_interval_seconds must be"),
        ('[react]\nfallback_notify = "true"',
         r"fallback_notify must be a boolean"),
        ('[react]\nquiet_hours = 42', r"quiet_hours must be a string"),
    ])
    def test_rejects_bad_react_values(self, tmp_path, block, needle):
        cfg_path = tmp_path / "config.toml"
        cfg_path.write_text(
            "default_provider = \"x\"\n[providers.x]\n"
            "base_url = \"http://x/v1\"\ndefault_model = \"m1\"\n"
            + block)
        with pytest.raises(ConfigError, match=needle):
            load_config(cfg_path)

    def test_bad_quiet_format_rejected(self, tmp_path):
        cfg_path = _write_config(tmp_path, """
default_provider = "x"
[providers.x]
base_url = "http://x/v1"
default_model = "m1"
[react]
quiet_hours = "25:00-08:00"
""")
        with pytest.raises(ConfigError, match="quiet_hours"):
            load_config(cfg_path)

    def test_template_ships_commented_react_defaults(self):
        """S4: the ana init template documents [react] commented out;
        loading it keeps the defaults."""
        from ana.config import CONFIG_TEMPLATE

        assert "# [react]" in CONFIG_TEMPLATE
        for line in ("# enabled = true",
                     '# quiet_hours = ""',
                     "# min_interval_seconds = 20",
                     "# llm = false",
                     "# fallback_notify = true"):
            assert line in CONFIG_TEMPLATE, f"missing {line!r}"

    def test_template_loads_with_react_defaults(self, tmp_path):
        target = tmp_path / "config.toml"
        write_template(target)
        cfg = load_config(target)
        assert cfg.react.enabled is True
        assert cfg.react.quiet == (0, 0)
