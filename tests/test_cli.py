"""Tests for ana.cli — REPL commands, one-shot mode, init and error paths."""

import json
import types
from pathlib import Path
import types
import pytest

from ana.cli import main, parse_command, run_repl
from ana.client import ProviderError
from ana.config import CONFIG_TEMPLATE, ConfigError, write_template


class TestParseCommand:
    def test_command_with_arg(self):
        assert parse_command("/model gpt-4o-mini") == ("model", "gpt-4o-mini")

    def test_command_without_arg(self):
        assert parse_command("/new") == ("new", "")

    def test_non_command_raises(self):
        with pytest.raises(ValueError):
            parse_command("hello ana")


@pytest.fixture
def cfg(tmp_path) -> object:
    path = tmp_path / "config.toml"
    write_template(path)
    return path


class TestRepl:
    def test_turn_appends_user_and_assistant_to_history(self, cfg):
        history = run_repl(
            cfg_path=cfg, lines=["hola"],
            stream=lambda msgs, model, system=None: iter(["hola!"]),
        )
        assert [(m["role"], m["content"]) for m in history] == [
            ("user", "hola"), ("assistant", "hola!")]

    def test_exit_ends_loop_without_api_call(self, cfg):
        history = run_repl(cfg_path=cfg, lines=["/exit"], stream=None)
        assert history == []

    def test_new_clears_history(self, cfg):
        history = run_repl(
            cfg_path=cfg,
            lines=["turn1", "/new", "turn2"],
            stream=lambda msgs, model, system=None: iter(["r"]),
        )
        # after /new only the second turn remains
        assert [m["content"] for m in history] == ["turn2", "r"]

    def test_failed_turn_is_rolled_back_and_loop_survives(self, cfg):
        replies = iter([ProviderError("boom"), iter(["ok"])])

        def stream(msgs, model, system=None):
            item = next(replies)
            if isinstance(item, Exception):
                raise item
            return item

        history = run_repl(cfg_path=cfg, lines=["q1", "q2"], stream=stream)
        # q1 rolled back on failure; only the successful turn stays
        assert [(m["role"], m["content"]) for m in history] == [
            ("user", "q2"), ("assistant", "ok")]

    def test_unknown_command_reported_not_sent(self, cfg, capsys):
        history = run_repl(cfg_path=cfg, lines=["/wat"], stream=None)
        assert history == []
        assert "unknown command" in capsys.readouterr().out

    def test_model_without_arg_shows_current(self, cfg, capsys):
        run_repl(cfg_path=cfg, lines=["/model"], stream=None)
        assert "kimi-k3" in capsys.readouterr().out

    def test_model_with_arg_switches_model(self, cfg):
        seen = []

        def stream(msgs, model, system=None):
            seen.append(model)
            return iter(["ok"])

        run_repl(cfg_path=cfg, lines=["/model my-model", "hi"], stream=stream)
        assert seen == ["my-model"]

    def test_provider_with_arg_switches_provider(self, cfg):
        seen = []

        def stream(msgs, model, system=None):
            seen.append(model)
            return iter(["ok"])

        history = run_repl(
            cfg_path=cfg, lines=["/provider openai", "hi"],
            stream=stream, models={"openai": "gpt-4o-mini"})
        assert seen == ["gpt-4o-mini"]
        assert history != []

    def test_history_grows_across_turns(self, cfg):
        def stream(msgs, model, system=None):
            return iter(["r"])

        history = run_repl(cfg_path=cfg, lines=["a", "b"], stream=stream)
        assert [m["content"] for m in history] == ["a", "r", "b", "r"]


class TestCloseOverlay:
    """Option B (default): closing the chat closes the overlay.

    Headless `ana talk` rounds pass close_overlay=False — they have no
    chat window, and the hotkey wrapper keeps the overlay up across
    rounds. The DEFAULT quit event stays pinned by
    tests/test_waifu.py::TestReplWaifuEvents.
    """

    def test_close_overlay_false_keeps_the_overlay_open(self, cfg,
                                                         monkeypatch):
        sent = []
        # run_repl imports waifu_send from ana.waifu at call time, so
        # that module is the patchable seam.
        monkeypatch.setattr("ana.waifu.waifu_send", sent.append)

        run_repl(cfg_path=cfg, lines=["/exit"], stream=None,
                 close_overlay=False)

        assert {"type": "quit"} not in sent


class TestMain:
    def test_one_shot_prints_stream_and_exits_zero(
            self, cfg, monkeypatch, capsys):
        monkeypatch.setattr(
            "ana.cli.build_stream",
            lambda cfg, provider=None: lambda msgs, model, system=None:
                iter(["hi", " there"]))
        rc = main(["--config", str(cfg), "--message", "hi", "--no-tools"])
        assert rc == 0
        assert "hi there" in capsys.readouterr().out

    def test_missing_config_exits_one_with_init_hint(self, tmp_path, capsys):
        rc = main(["--config", str(tmp_path / "missing.toml"),
                   "--message", "hi"])
        err = capsys.readouterr().err
        assert rc == 1
        assert "ana init" in err

    def test_missing_api_key_env_exits_one_actionably(self, tmp_path,
                                                      monkeypatch, capsys):
        cfg_path = tmp_path / "config.toml"
        cfg_path.write_text(
            CONFIG_TEMPLATE.replace('default_provider = "opencode-go"',
                                    'default_provider = "openai"'))
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        rc = main(["--config", str(cfg_path), "--message", "hi"])
        assert rc == 1
        assert "OPENAI_API_KEY" in capsys.readouterr().err

    def test_provider_error_exits_one_with_message(self, cfg, capsys,
                                                   monkeypatch):
        def boom(msgs, model, system=None):
            raise ProviderError("500 'oops' body")
            yield  # pragma: no cover

        import ana.cli as cli_module
        # monkeypatch, not a bare assignment: a leaked global stub would
        # poison later tests needing the real build_stream (the T6
        # /img-refusal pin runs after this test in the suite).
        monkeypatch.setattr(cli_module, "build_stream",
                            lambda cfg, provider=None: boom)
        rc = main(["--config", str(cfg), "--message", "hi", "--no-tools"])
        assert rc == 1
        assert "oops" in capsys.readouterr().err

    def test_init_writes_template_to_default_location(
            self, tmp_path, monkeypatch, capsys):
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
        rc = main(["init"])
        out = tmp_path / "ana" / "config.toml"
        assert rc == 0
        assert out.read_text() == CONFIG_TEMPLATE


# ------------------------------------------------------ imágenes (T21)


class _RecordingFx:
    """Turn-level client that records every request like the real one."""

    api_style = "chat"

    def __init__(self):
        self.calls = []

    def stream_turn(self, messages, model, system=None, tools=None):
        self.calls.append({"messages": [dict(m) for m in messages],
                           "model": model})
        if self.calls[-1]["messages"][-1].get("images"):
            fake_events = [(("✓ imagen vista"),)]
        return iter([{"type": "text", "content": "ok"},
                     {"type": "finish", "finish_reason": "stop"}])


def _png(tmp_path):
    p = tmp_path / "pic.png"
    p.write_bytes(b"\x89PNG\r\n\x1a\nrest")
    return p


class TestImageAttachment:
    def test_user_message_encodes_base64_with_mime(self, tmp_path):
        import base64
        from ana.cli import _user_message

        msg = _user_message("mira esto", [_png(tmp_path)])
        assert msg["content"] == "mira esto"
        img = msg["images"][0]
        assert img["media_type"] == "image/png"
        assert img["data"] == base64.b64encode(b"\x89PNG\r\n\x1a\nrest").decode()


    def test_rejects_non_image_file_with_actionable_error(self, tmp_path):
        from ana.cli import _user_message

        bad = tmp_path / "doc.txt"
        bad.write_text("texto")
        with pytest.raises(ValueError) as excinfo:
            _user_message("x", [bad])
        assert "no es una imagen" in str(excinfo.value)
        assert "doc.txt" in str(excinfo.value)

    def test_rejects_missing_file(self, tmp_path):
        from ana.cli import _user_message

        with pytest.raises(ValueError, match="no existe"):
            _user_message("x", [tmp_path / "fantasma.png"])

    def test_no_images_strips_the_key(self):
        from ana.cli import _user_message

        assert _user_message("hola", []) == {"role": "user", "content": "hola"}

    def test_img_queues_and_the_next_message_carries_them(self, cfg, tmp_path):
        img = _png(tmp_path)
        fx = _RecordingFx()

        def user_of(call):
            ms = [m for m in call["messages"] if m.get("role") == "user"]
            return ms[-1]

        run_repl(cfg_path=cfg, lines=[f"/img {img}", "mira",
                                      "otra cosa", "/exit"],
                 voice_fx=None, registry=None, client_fx=fx,
                 tools=True)
        first = user_of(fx.calls[0])
        assert first["images"][0]["media_type"] == "image/png"
        assert first["content"] == "mira"
        # second turn: queue was cleared by the first send
        assert "images" not in user_of(fx.calls[1])

    def test_img_without_arg_shows_pending(self, cfg, tmp_path, capsys):
        img = _png(tmp_path)
        run_repl(cfg_path=cfg, lines=[f"/img {img}", "/img", "hola", "/exit"],
                 stream=lambda msgs, model, system=None: iter(["ok"]))
        out = capsys.readouterr().out
        assert "pic.png" in out

    def test_img_missing_path_reports_and_sends_nothing(self, cfg, capsys):
        out_lines = []
        history = run_repl(cfg_path=cfg, lines=["/img /no/existe.png", "/exit"],
                           stream=lambda *a, **k: iter(["!"]),
                           emit=out_lines.append)
        assert history == []
        joined = "\n".join(out_lines)
        assert "no existe" in joined.lower()



class TestVoiceDefaultOn:
    """Voice is ON by default; --no-voice is the opt-out (user request)."""

    @staticmethod
    def _fake_repl(monkeypatch):
        import ana.cli as cli
        seen = {}

        def fake(cfg_path, **kw):
            seen.update(kw)
            return []

        monkeypatch.setattr(cli, "run_repl", fake)
        return seen

    def test_repl_starts_with_voice_on_by_default(self, cfg, monkeypatch):
        seen = self._fake_repl(monkeypatch)
        assert main(["--config", str(cfg)]) == 0
        assert seen["voice"] is True

    def test_no_voice_flag_starts_text_only(self, cfg, monkeypatch):
        seen = self._fake_repl(monkeypatch)
        assert main(["--config", str(cfg), "--no-voice"]) == 0
        assert seen["voice"] is False

    def test_tui_starts_with_voice_on_by_default(self, cfg, monkeypatch):
        import ana.tui as tui_mod
        seen = {}

        class FakeApp:
            def __init__(self, *args, **kw):
                seen.update(kw)

            def run(self):
                return None

        monkeypatch.setattr(tui_mod, "AnaApp", FakeApp)
        tui_mod.run_tui(str(cfg))
        assert seen["voice"] is True

    def test_tui_forwards_stt_and_tts_backends(self, cfg, monkeypatch):
        """--stt/--tts reach the TUI like they reach the REPL and talk."""
        import ana.tui as tui_mod
        seen = {}

        class FakeApp:
            def __init__(self, *args, **kw):
                seen.update(kw)

            def run(self):
                return None

        monkeypatch.setattr(tui_mod, "AnaApp", FakeApp)
        assert main(["--config", str(cfg), "--tui",
                     "--stt", "whisper", "--tts", "piper"]) == 0
        assert seen["stt"] == "whisper"
        assert seen["tts"] == "piper"


class TestVisionModel:
    def test_pick_model_returns_vision_model_when_images_present(self):
        from ana.cli import _model_for_turn
        from ana.config import Provider

        p = Provider(name="ollama", base_url="http://x/v1",
                     default_model="qwen3:8b", vision_model="qwen3-vl:4b")
        assert _model_for_turn(p, None, has_images=True) == "qwen3-vl:4b"
        assert _model_for_turn(p, None, has_images=False) == "qwen3:8b"
        # explicit user model always wins
        assert _model_for_turn(p, "m2", has_images=True) == "m2"

    def test_pick_model_without_vision_model_takes_default(self):
        from ana.cli import _model_for_turn
        from ana.config import Provider

        p = Provider(name="x", base_url="http://x/v1", default_model="m1")
        assert _model_for_turn(p, None, has_images=True) == "m1"

    def test_repl_images_auto_pick_vision_model(self, cfg, tmp_path):
        # the template ships an ollama vision_model (qwen3-vl:4b)
        img = _png(tmp_path)
        fx = _RecordingFx()
        run_repl(cfg_path=cfg, lines=[f"/img {img}", "mira", "/exit"],
                 provider_override="ollama", client_fx=fx, tools=True)
        assert fx.calls[0]["model"] == "qwen3-vl:4b"  # attached → vision


class TestImageDownscale:
    """OCR tokens come from the vision encoder's grid: big images are the
    slow path. _encode_image shrinks oversized shots to ANA_IMAGE_MAX_PX
    (default 1024) via ffmpeg before base64; smaller ones pass through."""

    def test_oversized_image_values_is_resized(self, monkeypatch, tmp_path):
        import ana.cli as cli

        big = tmp_path / "big.png"
        big.write_bytes(b"\x89PNG" + b"x" * 40)

        probes = {
            "ffprobe": types.SimpleNamespace(
                returncode=0, stdout=json.dumps(
                    {"streams": [{"width": 4096, "height": 3072}]},
                ), stderr=""),
            "ffmpeg": None,  # handled by the cmd seam callback below
        }

        calls = []

        def fake_run(cmd, **kw):
            calls.append(cmd)
            if cmd[0] == "ffprobe":
                return probes["ffprobe"]
            Path(cmd[-1]).write_bytes(b"\x89PNGsmall")
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")

        monkeypatch.setattr(cli.subprocess, "run", fake_run)
        result = cli._encode_image(big)
        ffmpeg_cmd = [c for c in calls if c[0] == "ffmpeg"][0]
        joined = " ".join(ffmpeg_cmd)
        assert "scale" in joined and "1024" in joined
        # result carries the SHRUNK bytes, mime stays png
        import base64 as b64mod
        assert result["media_type"] == "image/png"
        assert b64mod.b64decode(result["data"]) == b"\x89PNGsmall"

    def test_small_image_keeps_original_bytes(self, monkeypatch, tmp_path):
        import ana.cli as cli

        calls = []

        def fake_run(cmd, **kw):
            calls.append(cmd)
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")

        monkeypatch.setattr(cli.subprocess, "run", fake_run)
        small = _png(tmp_path)
        result = cli._encode_image(small)
        assert [c[0] for c in calls] == ["ffprobe"]  # no resize executed
        import base64 as b64mod
        assert b64mod.b64decode(result["data"]) == small.read_bytes()

    def test_ana_image_max_px_env_overrides(self, monkeypatch, tmp_path):
        import ana.cli as cli

        monkeypatch.setenv("ANA_IMAGE_MAX_PX", "640")

        def fake_run(cmd, **kw):
            return types.SimpleNamespace(returncode=0, stdout=json.dumps(
                {"streams": [{"width": 2048, "height": 2049}]}), stderr="")

        seen = []

        def fake_run(cmd, **kw):
            seen.append(cmd)
            if cmd[0] == "ffprobe":
                return types.SimpleNamespace(returncode=0, stdout=json.dumps(
                    {"streams": [{"width": 2048, "height": 2049}]}), stderr="")
            Path(cmd[-1]).write_bytes(b"\xff\xd8small")
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")

        monkeypatch.setattr(cli.subprocess, "run", fake_run)
        big = tmp_path / "big.jpg"
        big.write_bytes(b"\xff\xd8\xffII*")
        cli._encode_image(big)
        cmd = [c for c in seen if c[0] == "ffmpeg"][0]
        joined = " ".join(cmd)
        assert "scale" in joined and "640" in joined



# --------------------------------------------- memory-correction rule (prompt)


class TestSystemPromptMemoryRule:
    """The injected memory section must tell Ana to persist corrections
    (same title -> in-place update) in the SAME turn, before replying."""

    RULE = ("Before answering, when the user states, corrects or retracts "
            "a durable personal fact, call memory_save with the SAME title "
            "as the existing memory so it updates in place — do it in "
            "that turn, not later.")

    def test_prompt_includes_the_memory_correction_rule(self, cfg,
                                                        monkeypatch):
        from ana.cli import _system_prompt
        from ana.config import load_config
        import ana.memory as memory
        monkeypatch.setattr(memory, "session_context", lambda: "CTX-FAKE")
        prompt = _system_prompt(load_config(cfg))
        assert self.RULE in prompt


# ------------------------------------- screen context (umbriel, T1-T3)


def _screen_cfg(tmp_path, apps, cloud=()):
    """Template config with its shipped [screen] list set to `apps`
    (and cloud_apps to `cloud` when given, spec T6)."""
    path = tmp_path / "screen-config.toml"
    write_template(path)
    text = path.read_text().replace(
        "sensitive_apps = []", "sensitive_apps = " + json.dumps(apps))
    if cloud:
        text = text.replace(
            "cloud_apps = []", "cloud_apps = " + json.dumps(list(cloud)))
    path.write_text(text)
    return path


PNG = b"\x89PNG\r\n\x1a\nfake"


class TestScreenReplCommand:
    """T1: /screen is explicit; an uncertain window means NO capture and
    no image bytes ever reach the message queue or the provider."""

    def test_uncertain_window_refuses_and_never_captures(self, cfg,
                                                         monkeypatch):
        monkeypatch.setattr("ana.screen.identify_focused_window",
                            lambda run=None: None)
        monkeypatch.setattr("ana.screen.grab_screen",
                            lambda run=None: pytest.fail("grim must not run"))
        turns, out_lines = [], []

        def stream(msgs, model, system=None):
            turns.append([dict(m) for m in msgs])
            return iter(["ok"])

        run_repl(cfg_path=cfg, lines=["/screen", "hola", "/exit"],
                 stream=stream, emit=out_lines.append)
        assert "identificar con certeza" in "\n".join(out_lines)
        assert len(turns) == 1                      # only the typed turn
        assert all("images" not in m for m in turns[0])

    def test_capture_is_never_triggered_by_a_plain_turn(self, cfg,
                                                        monkeypatch):
        monkeypatch.setattr(
            "ana.screen.identify_focused_window",
            lambda run=None: pytest.fail("capture must be user-initiated"))
        history = run_repl(cfg_path=cfg, lines=["hola", "/exit"],
                           stream=lambda *a, **k: iter(["ok"]))
        assert [m["role"] for m in history] == ["user", "assistant"]

    def test_sensitive_app_announced_before_grim_runs(self, tmp_path,
                                                      monkeypatch):
        """T2: the [screen].sensitive_apps check runs BEFORE grim, and a
        confidently identified sensitive app is announced local-only."""
        from ana.screen import WindowInfo

        cfg = _screen_cfg(tmp_path, ["secret.app"])
        monkeypatch.setattr("ana.screen.identify_focused_window",
                            lambda run=None: WindowInfo("secret.app", "Banco"))
        out_lines = []

        def fake_grab(run=None):
            out_lines.append("grim-ran")
            return PNG

        monkeypatch.setattr("ana.screen.grab_screen", fake_grab)
        run_repl(cfg_path=cfg, lines=["/screen", "/exit"],
                 stream=lambda *a, **k: iter(["ok"]),
                 emit=out_lines.append)
        joined = "\n".join(out_lines)
        assert "secret.app" in joined and "SOLO local" in joined
        assert out_lines.index("grim-ran") > next(
            i for i, line in enumerate(out_lines) if "SOLO local" in line)

    def test_screen_turn_forced_to_local_ollama_vision(self, tmp_path,
                                                       monkeypatch):
        """T3: provider pinned to ollama + its vision_model, bypassing
        the session provider and any per-turn --model override."""
        from ana.screen import WindowInfo

        cfg = _screen_cfg(tmp_path, [])
        monkeypatch.setattr("ana.screen.identify_focused_window",
                            lambda run=None: WindowInfo("kitty", "T"))
        monkeypatch.setattr("ana.screen.grab_screen",
                            lambda run=None: PNG)
        built = []

        def fake_build_stream(cfg_arg, provider):
            built.append(provider.name)

            def stream(msgs, model, system=None):
                built.append(model)
                return iter(["ok"])

            return stream

        monkeypatch.setattr("ana.cli.build_stream", fake_build_stream)
        history = run_repl(
            cfg_path=cfg, lines=["/screen", "mira", "/exit"],
            provider_override="opencode-go", model_override="kimi-k3")
        assert built == ["ollama", "qwen3-vl:4b"]
        user = [m for m in history if m["role"] == "user"][-1]
        assert user["images"][0]["media_type"] == "image/png"
        import base64
        assert base64.b64decode(user["images"][0]["data"]).startswith(b"\x89PNG")

    def test_cloud_channel_screen_turn_routes_to_cloud_vision(
            self, tmp_path, monkeypatch):
        """T6: a cloud_apps match rides cfg.screen.cloud_provider with
        cloud_vision_model (session --provider/--model bypassed), the
        stream carries the T8 image allowance, and the queue is
        announced with the cloud model."""
        from ana.screen import WindowInfo

        cfg = _screen_cfg(tmp_path, [], cloud=["minecraft"])
        monkeypatch.setattr("ana.screen.identify_focused_window",
                            lambda run=None: WindowInfo("Minecraft*",
                                                        "Minecraft* 1.21.1"))
        monkeypatch.setattr("ana.screen.grab_screen", lambda run=None: PNG)
        built = []

        def fake_build_stream(cfg_arg, provider, allow_cloud_images=False):
            built.append((provider.name, allow_cloud_images))

            def stream(msgs, model, system=None):
                built.append(model)
                return iter(["ok"])

            return stream

        monkeypatch.setattr("ana.cli.build_stream", fake_build_stream)
        out_lines = []
        history = run_repl(
            cfg_path=cfg, lines=["/screen", "mira", "/exit"],
            provider_override="ollama", model_override="qwen3-vl:4b",
            emit=out_lines.append)
        assert built[0] == ("opencode-go", True)   # provider + allowance
        assert built[1] == "hy4-flash-free"        # overrides bypassed
        joined = "\n".join(out_lines)
        assert "captura de juego" in joined
        assert "hy4-flash-free" in joined
        user = [m for m in history if m["role"] == "user"][-1]
        assert user["images"][0]["media_type"] == "image/png"

    def test_sensitive_cloud_overlap_stays_on_the_local_route(
            self, tmp_path, monkeypatch):
        """T6: sensitive wins over cloud — even a cloud-listed
        sensitive app is announced SOLO local, pinned to Ollama and
        WITHOUT the image allowance."""
        from ana.screen import WindowInfo

        cfg = _screen_cfg(tmp_path, ["secret.app"], cloud=["secret"])
        monkeypatch.setattr("ana.screen.identify_focused_window",
                            lambda run=None: WindowInfo("secret.app", "Banco"))
        monkeypatch.setattr("ana.screen.grab_screen", lambda run=None: PNG)
        built = []

        def fake_build_stream(cfg_arg, provider, allow_cloud_images=False):
            built.append((provider.name, allow_cloud_images))

            def stream(msgs, model, system=None):
                built.append(model)
                return iter(["ok"])

            return stream

        monkeypatch.setattr("ana.cli.build_stream", fake_build_stream)
        out_lines = []
        run_repl(cfg_path=cfg, lines=["/screen", "mira", "/exit"],
                 provider_override="opencode-go", model_override="kimi-k3",
                 emit=out_lines.append)
        assert built[0] == ("ollama", False)
        assert built[1] == "qwen3-vl:4b"
        assert "SOLO local" in "\n".join(out_lines)

    def test_img_attachment_to_opencode_go_still_refused(self, cfg,
                                                         tmp_path,
                                                         monkeypatch):
        """T8: the cloud allowance is for cloud-CHANNEL screen turns
        only — a plain /img attachment to a non-loopback provider keeps
        the blanket refusal, before any network I/O."""
        img = _png(tmp_path)
        monkeypatch.setenv("OPENCODE_API_KEY", "sk-test")
        out_lines = []
        history = run_repl(
            cfg_path=cfg, lines=[f"/img {img}", "mira", "/exit"],
            provider_override="opencode-go", tools=False,
            emit=out_lines.append)
        assert history == []          # the refused turn never lands
        assert any("refusing to send images" in line
                   for line in out_lines)


class TestOneShotScreen:
    def test_screen_flag_requires_message(self, cfg, capsys):
        rc = main(["--config", str(cfg), "--screen"])
        assert rc == 1
        assert "-m" in capsys.readouterr().err

    def test_uncertain_window_refuses_without_capturing_or_sending(
            self, cfg, monkeypatch, capsys):
        monkeypatch.setattr("ana.screen.identify_focused_window",
                            lambda run=None: None)
        monkeypatch.setattr("ana.screen.grab_screen",
                            lambda run=None: pytest.fail("no capture"))
        monkeypatch.setattr("ana.cli.build_stream",
                            lambda *a, **k: pytest.fail("nothing may be sent"))
        rc = main(["--config", str(cfg), "--screen", "-m", "hola"])
        assert rc == 1
        assert "identificar con certeza" in capsys.readouterr().err

    def test_capture_forces_local_ollama_route(self, tmp_path, monkeypatch,
                                               capsys):
        from ana.screen import WindowInfo

        cfg = _screen_cfg(tmp_path, ["secret.app"])
        monkeypatch.setattr("ana.screen.identify_focused_window",
                            lambda run=None: WindowInfo("secret.app", "Banco"))
        monkeypatch.setattr("ana.screen.grab_screen", lambda run=None: PNG)
        built = []

        def fake_build_stream(cfg_arg, provider):
            built.append(provider.name)

            def stream(msgs, model, system=None):
                built.append((model, msgs))
                return iter(["ok"])

            return stream

        monkeypatch.setattr("ana.cli.build_stream", fake_build_stream)
        rc = main(["--config", str(cfg), "--screen", "-m", "¿qué hay?",
                   "--provider", "opencode-go", "--model", "kimi-k3",
                   "--no-tools"])
        assert rc == 0
        assert built[0] == "ollama"
        model, msgs = built[1]
        assert model == "qwen3-vl:4b"        # overrides bypassed
        assert msgs[0]["images"][0]["media_type"] == "image/png"
        assert "SOLO local" in capsys.readouterr().err

    def test_cloud_screen_capture_rides_the_cloud_vision_route(
            self, tmp_path, monkeypatch, capsys):
        """T6 one-shot: a cloud-listed capture routes --screen to
        cfg.screen.cloud_provider + cloud_vision_model with the T8
        allowance; --provider/--model are bypassed like locally."""
        from ana.screen import WindowInfo

        cfg = _screen_cfg(tmp_path, [], cloud=["minecraft"])
        monkeypatch.setattr("ana.screen.identify_focused_window",
                            lambda run=None: WindowInfo("Minecraft*", "t"))
        monkeypatch.setattr("ana.screen.grab_screen", lambda run=None: PNG)
        built = []

        def fake_build_stream(cfg_arg, provider, allow_cloud_images=False):
            built.append((provider.name, allow_cloud_images))

            def stream(msgs, model, system=None):
                built.append((model, msgs))
                return iter(["ok"])

            return stream

        monkeypatch.setattr("ana.cli.build_stream", fake_build_stream)
        rc = main(["--config", str(cfg), "--screen", "-m", "¿qué hay?",
                   "--provider", "ollama", "--model", "qwen3-vl:4b",
                   "--no-tools"])
        assert rc == 0
        assert built[0] == ("opencode-go", True)
        model, msgs = built[1]
        assert model == "hy4-flash-free"      # overrides bypassed
        assert msgs[0]["images"][0]["media_type"] == "image/png"
        err = capsys.readouterr().err
        assert "captura de juego" in err and "hy4-flash-free" in err

    def test_sensitive_overlap_one_shot_stays_local(self, tmp_path,
                                                    monkeypatch, capsys):
        """T6: sensitive∩cloud → local Ollama route, no allowance."""
        from ana.screen import WindowInfo

        cfg = _screen_cfg(tmp_path, ["secret.app"], cloud=["secret"])
        monkeypatch.setattr("ana.screen.identify_focused_window",
                            lambda run=None: WindowInfo("secret.app", "Banco"))
        monkeypatch.setattr("ana.screen.grab_screen", lambda run=None: PNG)
        built = []

        def fake_build_stream(cfg_arg, provider, allow_cloud_images=False):
            built.append((provider.name, allow_cloud_images))

            def stream(msgs, model, system=None):
                built.append((model, msgs))
                return iter(["ok"])

            return stream

        monkeypatch.setattr("ana.cli.build_stream", fake_build_stream)
        rc = main(["--config", str(cfg), "--screen", "-m", "¿qué hay?",
                   "--no-tools"])
        assert rc == 0
        assert built[0] == ("ollama", False)
        assert built[1][0] == "qwen3-vl:4b"
        assert "SOLO local" in capsys.readouterr().err


class TestTuiScreenCommand:
    def test_tui_screen_refusal_notes_and_never_captures(self, cfg,
                                                         monkeypatch):
        from ana.config import load_config
        from ana.tui import AnaApp

        monkeypatch.setattr("ana.screen.identify_focused_window",
                            lambda run=None: None)
        monkeypatch.setattr("ana.screen.grab_screen",
                            lambda run=None: pytest.fail("no capture"))
        app = AnaApp(str(cfg))
        app.cfg = load_config(cfg)
        app._command("/screen")
        assert "identificar con certeza" in app.transcript

    def test_tui_screen_queues_capture_part(self, cfg, monkeypatch):
        from ana.config import load_config
        from ana.screen import WindowInfo
        from ana.tui import AnaApp

        monkeypatch.setattr("ana.screen.identify_focused_window",
                            lambda run=None: WindowInfo("kitty", "T"))
        monkeypatch.setattr("ana.screen.grab_screen", lambda run=None: PNG)
        app = AnaApp(str(cfg))
        app.cfg = load_config(cfg)
        app._command("/screen")
        assert app.pending_screen[0]["part"]["media_type"] == "image/png"
        assert app.pending_screen[0]["channel"] == "local"
        assert "kitty" in app.transcript

    @pytest.mark.asyncio
    async def test_tui_screen_turn_forced_to_local_ollama_vision(
            self, cfg, monkeypatch):
        """T3 in the TUI: a queued capture forces the local route —
        build_stream(cfg.provider("ollama")) + the vision model — even
        with provider/model overrides active (mirrors the one-shot
        test's stubbing style)."""
        from ana.screen import WindowInfo
        from ana.tui import AnaApp

        monkeypatch.setattr("ana.screen.identify_focused_window",
                            lambda run=None: WindowInfo("kitty", "T"))
        monkeypatch.setattr("ana.screen.grab_screen", lambda run=None: PNG)
        built = []

        def fake_build_stream(cfg_arg, provider):
            built.append(provider.name)

            def stream(msgs, model, system=None):
                built.append(model)
                return iter(["ok"])

            return stream

        monkeypatch.setattr("ana.cli.build_stream", fake_build_stream)
        app = AnaApp(cfg, provider_override="opencode-go",
                     model_override="kimi-k3", tools=False)
        async with app.run_test() as pilot:
            await pilot.press(*"/screen", "enter")
            await pilot.press(*"mira", "enter")
            for _ in range(60):          # the turn runs in a worker thread
                await pilot.pause()
                if len(built) >= 2:
                    break
        assert built == ["ollama", "qwen3-vl:4b"]
        assert [m["role"] for m in app.history] == ["user", "assistant"]
        assert app.history[-1]["content"] == "ok"

    @pytest.mark.asyncio
    async def test_tui_screen_cloud_turn_routes_to_cloud_vision(
            self, tmp_path, monkeypatch):
        """T6 in the TUI: a cloud-listed capture rides
        cloud_provider/cloud_vision_model with the T8 image allowance
        (mirrors the local test's stubbing style)."""
        from ana.screen import WindowInfo
        from ana.tui import AnaApp

        cfg = _screen_cfg(tmp_path, [], cloud=["minecraft"])
        monkeypatch.setattr("ana.screen.identify_focused_window",
                            lambda run=None: WindowInfo("Minecraft*", "t"))
        monkeypatch.setattr("ana.screen.grab_screen", lambda run=None: PNG)
        built = []

        def fake_build_stream(cfg_arg, provider, allow_cloud_images=False):
            built.append((provider.name, allow_cloud_images))

            def stream(msgs, model, system=None):
                built.append(model)
                return iter(["ok"])

            return stream

        monkeypatch.setattr("ana.cli.build_stream", fake_build_stream)
        app = AnaApp(cfg, provider_override="ollama",
                     model_override="qwen3-vl:4b", tools=False)
        async with app.run_test() as pilot:
            await pilot.press(*"/screen", "enter")
            await pilot.press(*"mira", "enter")
            for _ in range(60):          # the turn runs in a worker thread
                await pilot.pause()
                if len(built) >= 2:
                    break
        assert built[0] == ("opencode-go", True)   # provider + allowance
        assert built[1] == "hy4-flash-free"
        assert [m["role"] for m in app.history] == ["user", "assistant"]
        assert app.history[-1]["content"] == "ok"


class TestScreenRoute:
    """T6/T8 turn-level routing (ana.cli.screen_route): one request
    carries the whole message, so the channel aggregates across the
    queued parts, and user /img attachments keep the blanket refusal."""

    @staticmethod
    def _screen(cloud=("minecraft",)):
        from ana.config import ScreenConfig

        return ScreenConfig(cloud_apps=tuple(cloud))

    @staticmethod
    def _entry(channel):
        return {"part": {"media_type": "image/png", "data": "x"},
                "channel": channel}

    def test_cloud_only_queue_without_attachments_is_cloud(self):
        from ana.cli import screen_route

        provider, model, allow = screen_route(
            self._screen(), [self._entry("cloud")], has_attachments=False)
        assert (provider, model, allow) == (
            "opencode-go", "hy4-flash-free", True)

    def test_any_local_capture_forces_the_local_route(self):
        from ana.cli import screen_route

        queued = [self._entry("cloud"), self._entry("local")]
        assert screen_route(self._screen(), queued, False) == (
            "ollama", None, False)

    def test_cloud_queue_missing_channel_key_defaults_local(self):
        from ana.cli import screen_route

        entry = {"part": {"media_type": "image/png", "data": "x"}}
        assert screen_route(self._screen(), [entry], False) == (
            "ollama", None, False)

    def test_img_attachment_along_a_cloud_capture_keeps_local(self):
        """User attachments never ride the cloud allowance: the turn
        falls back to loopback Ollama, where attachments are allowed."""
        from ana.cli import screen_route

        queued = [self._entry("cloud")]
        assert screen_route(self._screen(), queued,
                            has_attachments=True) == ("ollama", None, False)

    def test_history_images_force_the_local_route(self):
        """L19 privacy fallback: ANY image carried from earlier history
        (sensitive or not) keeps the WHOLE turn local — the cloud
        allowance only ever covers this turn's own captures, and
        history is never stripped or rewritten to make room for it."""
        from ana.cli import screen_route

        queued = [self._entry("cloud")]
        history = [{"role": "user", "content": "antes",
                    "images": [{"media_type": "image/png", "data": "x"}]}]
        assert screen_route(self._screen(), queued, False,
                            history=history) == ("ollama", None, False)
        # text-only history keeps the clean-history cloud behavior
        assert screen_route(
            self._screen(), queued, False,
            history=[{"role": "user", "content": "hola"}]) == (
            "opencode-go", "hy4-flash-free", True)


# --------------------- prior captures never re-sent to the cloud (L19)


def _record_requests(monkeypatch):
    """Capture ``(url, payload JSON)`` of every request a real
    ProviderClient would send — the network seam is replaced, so no
    request ever leaves the test (privacy probe for L19)."""
    seen = []

    def fake_open(self, url, payload):
        seen.append((url, json.dumps(payload)))
        return iter([{"type": "text", "content": "ok"},
                     {"type": "finish", "finish_reason": "stop"}])

    monkeypatch.setattr("ana.client.ProviderClient._open_stream_turn",
                        fake_open)
    return seen


PNG_SENSITIVE = b"\x89PNG\r\n\x1a\nprior-sensitive-capture"
PNG_GAME = b"\x89PNG\r\n\x1a\ncurrent-cloud-game-capture"


class TestPriorCaptureNeverResentToCloud:
    """L19 privacy blocker (independent verification of 3554d48): an
    EARLIER local/sensitive /screen capture must never be re-sent to
    the cloud provider by a later cloud-channel turn.

    Scenario: turn1 sensitive capture → local URL (its PNG analyzed
    locally); turn2 cloud-channel capture (cloud_apps match). With
    turn1's image still in history the whole turn must fall back to
    the local route (privacy-first), and NO request to a non-local URL
    may ever carry turn1's PNG base64. History is never stripped or
    rewritten."""

    @staticmethod
    def _two_turn_cfg(tmp_path):
        return _screen_cfg(tmp_path, ["secret.app"], cloud=["minecraft"])

    @staticmethod
    def _stub_captures(monkeypatch):
        """turn1 = sensitive window, turn2 = cloud-listed game window;
        each /screen grabs its own distinct PNG."""
        from ana.screen import WindowInfo

        windows = iter([WindowInfo("secret.app", "Banco"),
                        WindowInfo("Minecraft*", "t")])
        monkeypatch.setattr("ana.screen.identify_focused_window",
                            lambda run=None: next(windows))
        captures = iter([PNG_SENSITIVE, PNG_GAME])
        monkeypatch.setattr("ana.screen.grab_screen",
                            lambda run=None: next(captures))

    @staticmethod
    def _assert_never_leaked(requests, transcript, cloud_announce):
        import base64

        from ana.screen import is_local_url

        sensitive = base64.b64encode(PNG_SENSITIVE).decode("ascii")
        game = base64.b64encode(PNG_GAME).decode("ascii")
        assert len(requests) == 2, (
            f"expected one request per turn, got {len(requests)}: "
            f"{[u for u, _ in requests]}")
        # turn2's capture IS cloud-channel (queued for the cloud route)
        assert cloud_announce in transcript
        url1, body1 = requests[0]
        assert is_local_url(url1), f"turn1 sensitive capture: {url1}"
        assert sensitive in body1  # control: turn1 analyzed locally
        leaks = [u for u, body in requests
                 if not is_local_url(u) and sensitive in body]
        assert not leaks, ("leak=True: prior sensitive capture re-sent "
                           f"to a non-local provider: {', '.join(leaks)}")
        # privacy-first fallback: prior-turn images keep turn2 local
        url2, body2 = requests[1]
        assert is_local_url(url2), (
            f"turn2 must fall back to the local route, went to {url2}")
        assert game in body2  # control: turn2's own capture rode along

    def test_prior_sensitive_capture_never_resent_to_cloud(
            self, tmp_path, monkeypatch):
        """REPL plain path (tools off): turn2's cloud-channel turn must
        not carry turn1's sensitive PNG to a non-local URL."""
        cfg = self._two_turn_cfg(tmp_path)
        monkeypatch.setenv("OPENCODE_API_KEY", "sk-test")
        self._stub_captures(monkeypatch)
        requests = _record_requests(monkeypatch)
        out_lines = []
        run_repl(cfg_path=cfg,
                 lines=["/screen", "hola", "/screen", "mira", "/exit"],
                 tools=False, emit=out_lines.append)
        self._assert_never_leaked(requests, "\n".join(out_lines),
                                  "captura de juego")

    @pytest.mark.asyncio
    async def test_tui_prior_capture_never_resent_to_cloud(
            self, tmp_path, monkeypatch):
        """TUI twin (AnaApp.run_test) mirroring
        test_tui_screen_cloud_turn_routes_to_cloud_vision — the
        verifier reproduced the leak through this path too."""
        from ana.tui import AnaApp

        cfg = self._two_turn_cfg(tmp_path)
        monkeypatch.setenv("OPENCODE_API_KEY", "sk-test")
        self._stub_captures(monkeypatch)
        requests = _record_requests(monkeypatch)
        app = AnaApp(cfg, provider_override="ollama",
                     model_override="qwen3-vl:4b", tools=False)
        async with app.run_test() as pilot:
            await pilot.press(*"/screen", "enter")
            await pilot.press(*"hola", "enter")
            for _ in range(60):      # the turn runs in a worker thread
                await pilot.pause()
                if requests and not app.busy:
                    break
            await pilot.press(*"/screen", "enter")
            await pilot.press(*"mira", "enter")
            for _ in range(60):
                await pilot.pause()
                if len(requests) >= 2 and not app.busy:
                    break
        self._assert_never_leaked(requests, app.transcript,
                                  "captura de juego")

    def test_prior_capture_never_resent_to_cloud_with_tools(
            self, tmp_path, monkeypatch):
        """run_agent path (tools=True): the cloud allowance rides the
        construction-time client flag, which must still never cover
        images carried from earlier history."""
        from ana.agent import Tool, ToolRegistry

        cfg = self._two_turn_cfg(tmp_path)
        monkeypatch.setenv("OPENCODE_API_KEY", "sk-test")
        self._stub_captures(monkeypatch)
        requests = _record_requests(monkeypatch)
        registry = ToolRegistry()
        registry.register(Tool(
            name="noop", description="noop",
            parameters={"type": "object", "properties": {}},
            fn=lambda args: ""))
        out_lines = []
        run_repl(cfg_path=cfg,
                 lines=["/screen", "hola", "/screen", "mira", "/exit"],
                 tools=True, registry=registry,
                 emit=out_lines.append)
        self._assert_never_leaked(requests, "\n".join(out_lines),
                                  "captura de juego")


# ------------------------------------------------- reacciones (S6)
class TestReactWatchCli:
    @pytest.fixture
    def delivery(self, monkeypatch):
        """Record what `ana react` would send; no FIFO, no notify-send."""
        sent, notified = [], []
        monkeypatch.setattr("ana.react.waifu_send", sent.append)
        monkeypatch.setattr("ana.react.notify_fallback", notified.append)
        monkeypatch.setattr("ana.react.fifo_listening", lambda: True)
        return sent, notified

    def test_react_free_text_sends_say_and_prints(self, cfg, delivery,
                                                  capsys):
        sent, _ = delivery
        rc = main(["--config", str(cfg), "react", "hola", "mundo"])
        assert rc == 0
        types = [e["type"] for e in sent]
        assert types == ["mood", "say"]
        assert sent[1]["text"] == "hola mundo"
        out = capsys.readouterr().out
        assert "(waifu: mood=" in out
        assert "hola mundo" in out

    def test_react_event_kind_uses_catalog_line(self, cfg, delivery,
                                                capsys):
        sent, _ = delivery
        rc = main(["--config", str(cfg), "react", "--event",
                   "notification"])
        assert rc == 0
        say = [e for e in sent if e["type"] == "say"]
        assert say and say[0]["text"].strip()
        assert "(waifu: mood=" in capsys.readouterr().out

    def test_react_without_text_or_event_is_a_usage_error(
            self, cfg, capsys):
        rc = main(["--config", str(cfg), "react"])
        assert rc == 1
        assert "react" in capsys.readouterr().err

    def test_react_disabled_config_prints_and_sends_nothing(
            self, tmp_path, delivery, capsys):
        sent, _ = delivery
        cfg_path = tmp_path / "config.toml"
        write_template(cfg_path)
        cfg_path.write_text(cfg_path.read_text()
                            + "\n[react]\nenabled = false\n")
        rc = main(["--config", str(cfg_path), "react", "hola"])
        assert rc == 0
        assert sent == []
        assert "deshabilitado" in capsys.readouterr().out

    def test_react_event_battery_low_needs_capacity(
            self, cfg, delivery, monkeypatch, capsys):
        _, _ = delivery
        monkeypatch.setattr("ana.react.read_capacity", lambda root=None: None)
        rc = main(["--config", str(cfg), "react", "--event",
                   "battery_low"])
        assert rc == 1
        assert "batería" in capsys.readouterr().err

    def test_react_event_battery_low_formats_pct(
            self, cfg, delivery, monkeypatch, capsys):
        sent, _ = delivery
        monkeypatch.setattr("ana.react.read_capacity", lambda root=None: 8)
        rc = main(["--config", str(cfg), "react", "--event",
                   "battery_low"])
        assert rc == 0
        say = [e for e in sent if e["type"] == "say"]
        assert "8%" in say[0]["text"]

    def test_react_unknown_event_rejected_by_argparse(self, cfg):
        with pytest.raises(SystemExit) as exc:
            main(["--config", str(cfg), "react", "--event", "meteora"])
        assert exc.value.code == 2

    def test_watch_disabled_prints_and_exits_zero(self, tmp_path, capsys):
        cfg_path = tmp_path / "config.toml"
        write_template(cfg_path)
        cfg_path.write_text(cfg_path.read_text()
                            + "\n[react]\nenabled = false\n")
        rc = main(["--config", str(cfg_path), "watch"])
        assert rc == 0
        assert "deshabilitado" in capsys.readouterr().out

    def test_watch_delegates_to_run_watch(self, cfg, monkeypatch,
                                          capsys):
        calls = []
        monkeypatch.setattr("ana.react.run_watch",
                            lambda c: calls.append(c) or 0)
        rc = main(["--config", str(cfg), "watch"])
        assert rc == 0
        assert len(calls) == 1 and calls[0].react.enabled is True
        assert "reacciones activas" in capsys.readouterr().out

    def test_help_lists_react_and_watch(self, capsys):
        with pytest.raises(SystemExit) as exc:
            main(["--help"])
        assert exc.value.code == 0
        out = capsys.readouterr().out
        assert "react" in out and "watch" in out

    def test_stray_arguments_still_error(self, cfg, capsys):
        """`ana chat extra` keeps failing: only `react` takes words."""
        with pytest.raises(SystemExit) as exc:
            main(["--config", str(cfg), "chat", "extra"])
        assert exc.value.code == 2
