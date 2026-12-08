"""Phase 5 waifu overlay (S14): pure logic testable; the GTK shell is thin."""

import json

import pytest

from ana.client import ProviderError
from ana.cli import run_repl
from ana.config import write_template
from ana.waifu import (parse_event, parse_monitor, parse_mood, resolve_asset,
                       resolve_mood_asset, WaifuState)


class TestEventParsing:
    def test_line_to_state_event(self):
        state, subtitle = parse_event('{"type": "state", "state": "talk"}')
        assert state == "talk"
        assert subtitle is None

    def test_say_event_carries_text(self):
        state, subtitle = parse_event(
            json.dumps({"type": "say", "text": "¡Hola!"}))
        assert state is None
        assert subtitle == "¡Hola!"

    def test_garbage_line_degrades_without_crash(self):
        state, subtitle = parse_event("not json at all")
        assert state is None and subtitle is None

    def test_unknown_type_ignored(self):
        state, subtitle = parse_event('{"type": "frobnicate"}')
        assert state is None and subtitle is None

    def test_quit_event_is_recognized(self):
        # The overlay's fifo loop branches on state == "quit"; parse_event
        # must surface it (it used to fall through to (None, None), so the
        # window never closed and the process lingered).
        state, subtitle = parse_event('{"type": "quit"}')
        assert state == "quit"
        assert subtitle is None


class TestMoodParsing:
    @pytest.mark.parametrize("mood", [
        "neutral", "happy", "curious", "alert", "sleepy",
    ])
    def test_known_mood_event_returns_name(self, mood):
        assert parse_mood(json.dumps({"type": "mood", "mood": mood})) == mood

    @pytest.mark.parametrize("line", [
        '{"type": "mood", "mood": "grumpy"}',
        '{"type": "mood", "mood": "HAPPY"}',
        '{"type": "mood", "mood": 7}',
        '{"type": "mood"}',
        '{"type": "state", "state": "talk", "mood": "happy"}',
        '{"type": "say", "text": "hola", "mood": "happy"}',
        '{"type": "quit"}',
        "not json at all",
        "[1, 2, 3]",
        "",
    ])
    def test_non_mood_lines_return_none(self, line):
        assert parse_mood(line) is None

    def test_parse_event_keeps_its_state_say_quit_contract(self):
        # the new mood field/event must not change parse_event's 2-tuple
        assert parse_event('{"type": "state", "state": "talk"}') == ("talk", None)
        assert parse_event('{"type": "say", "text": "hola"}') == (None, "hola")
        assert parse_event('{"type": "quit"}') == ("quit", None)
        assert parse_event('{"type": "mood", "mood": "happy"}') == (None, None)


class TestMonitorParsing:
    """S8: {"type": "monitor"} moves the waifu; "" restores startup."""

    def test_connector_is_returned(self):
        assert parse_monitor(
            json.dumps({"type": "monitor", "monitor": "DP-1"})) == "DP-1"
        assert parse_monitor(
            '{"type": "monitor", "monitor": "HDMI-A-1"}') == "HDMI-A-1"

    def test_empty_connector_means_restore(self):
        assert parse_monitor('{"type": "monitor", "monitor": ""}') == ""

    @pytest.mark.parametrize("line", [
        '{"type": "monitor", "monitor": 7}',
        '{"type": "monitor", "monitor": null}',
        '{"type": "monitor"}',
        '{"type": "state", "state": "talk", "monitor": "DP-1"}',
        '{"type": "say", "text": "hola", "monitor": "DP-1"}',
        '{"type": "mood", "mood": "happy"}',
        '{"type": "quit"}',
        '{"type": "frobnicate"}',
        '[1, 2, 3]',
        'null',
        'not json at all',
        '',
    ])
    def test_non_monitor_events_return_none(self, line):
        assert parse_monitor(line) is None

    def test_parse_event_keeps_state_say_quit_contract(self):
        # the new monitor event must not change parse_event's 2-tuple
        assert parse_event('{"type": "state", "state": "talk"}') == ("talk", None)
        assert parse_event('{"type": "say", "text": "hola"}') == (None, "hola")
        assert parse_event('{"type": "quit"}') == ("quit", None)
        assert parse_event('{"type": "monitor", "monitor": "DP-1"}') == (None, None)


class TestStateFallback:
    def test_unknown_name_falls_back_to_idle(self):
        assert WaifuState.coerce("dormir") is WaifuState.IDLE

    def test_states_are_the_pngtuber_set(self):
        assert {s.value for s in WaifuState} == {"idle", "talk", "blink"}


class TestAssets:
    def test_missing_assets_resolve_to_none_no_crash(self, tmp_path,
                                                     monkeypatch):
        monkeypatch.setattr("ana.waifu._WAIFU_DIR", tmp_path)
        assert resolve_asset("idle") is None
        assert resolve_asset("talk") is None

    def test_user_pngs_are_used(self, tmp_path, monkeypatch):
        (tmp_path / "idle.png").write_bytes(b"png")
        (tmp_path / "talk.png").write_bytes(b"png2")
        monkeypatch.setattr("ana.waifu._WAIFU_DIR", tmp_path)
        assert resolve_asset("idle") == tmp_path / "idle.png"
        assert resolve_asset("talk") == tmp_path / "talk.png"

    def test_ana_env_dir_wins_over_home(self, tmp_path, monkeypatch):
        env_dir = tmp_path / "custom"
        env_dir.mkdir()
        (env_dir / "blink.png").write_bytes(b"png3")
        monkeypatch.setattr("ana.waifu._WAIFU_DIR", None)
        monkeypatch.setenv("ANA_WAIFU_DIR", str(env_dir))
        assert resolve_asset("blink") == env_dir / "blink.png"


class TestMoodAssets:
    def test_present_mood_asset_with_dir_seam(self, tmp_path, monkeypatch):
        monkeypatch.setattr("ana.waifu._WAIFU_DIR", tmp_path)
        (tmp_path / "happy.png").write_bytes(b"png")
        assert resolve_mood_asset("happy") == tmp_path / "happy.png"

    def test_suffix_order_matches_state_assets(self, tmp_path, monkeypatch):
        monkeypatch.setattr("ana.waifu._WAIFU_DIR", tmp_path)
        (tmp_path / "curious.gif").write_bytes(b"gif")
        (tmp_path / "curious.webp").write_bytes(b"webp")
        (tmp_path / "alert.gif").write_bytes(b"gif")
        (tmp_path / "alert.png").write_bytes(b"png")
        assert resolve_mood_asset("curious") == tmp_path / "curious.webp"
        assert resolve_mood_asset("alert") == tmp_path / "alert.png"

    def test_absent_mood_asset_is_none(self, tmp_path, monkeypatch):
        monkeypatch.setattr("ana.waifu._WAIFU_DIR", tmp_path)
        assert resolve_mood_asset("sleepy") is None
        assert resolve_mood_asset("unknown") is None

    def test_env_dir_seam_is_honored(self, tmp_path, monkeypatch):
        env_dir = tmp_path / "custom"
        env_dir.mkdir()
        (env_dir / "alert.webp").write_bytes(b"webp")
        monkeypatch.setattr("ana.waifu._WAIFU_DIR", None)
        monkeypatch.setenv("ANA_WAIFU_DIR", str(env_dir))
        assert resolve_mood_asset("alert") == env_dir / "alert.webp"


# ------------------------------------------------ monitor choice (S14)


class TestMonitorChoice:
    def test_preferred_connector_wins(self):
        from ana.waifu import choose_monitor

        names = ["DP-1", "DP-2", "HDMI-A-1"]
        assert choose_monitor(names, "DP-2", "DP-1") == "DP-2"
        assert choose_monitor(names, "HDMI-A-1", "DP-1") == "HDMI-A-1"

    def test_default_avoids_dp1_by_knowledge_of_the_actual_setup(self):
        from ana.waifu import choose_monitor

        names = ["DP-1", "DP-2", "HDMI-A-1"]
        assert choose_monitor(names, None, "DP-1") == "DP-2"

    def test_single_monitor_falls_back_to_it(self):
        from ana.waifu import choose_monitor

        assert choose_monitor(["DP-1"], None, "DP-1") == "DP-1"

    def test_unknown_preferred_name_falls_back_to_avoid_rule(self):
        from ana.waifu import choose_monitor

        names = ["DP-1", "DP-2"]
        assert choose_monitor(names, "HDMI-A-9", "DP-1") == "DP-2"


# ------------------------------------------------------ fifo events


class TestSanitizeForSpeech:
    """Replies are spoken and subtitled: markdown/symbols must never
    reach Piper or the overlay label literally ("leer ** en voz alta")."""

    def test_strips_markdown_for_speech(self):
        from ana.waifu import sanitize_for_speech

        out = sanitize_for_speech(
            "## Título\n**negrita** y _énfasis_ y `código` y "
            "[texto](https://x.example) y ~~tachado~~")
        assert out == "Título negrita y énfasis y código y texto y tachado"

    def test_strips_emojis_and_symbols_keeps_spanish_punctuation(self):
        from ana.waifu import sanitize_for_speech

        out = sanitize_for_speech("¡Hola! 👋 ¿Qué tal? 🎤✨ 🚀")
        assert out == "¡Hola! ¿Qué tal?"

    def test_strips_list_markers_and_collapses_whitespace(self):
        from ana.waifu import sanitize_for_speech

        out = sanitize_for_speech(
            "- primer punto\n2. segundo punto\n\nparrafo")
        assert out == "primer punto segundo punto parrafo"

    def test_plain_spanish_text_is_untouched(self):
        from ana.waifu import sanitize_for_speech

        text = "¡Hola! Soy Ana, tu asistente. ¿En qué te ayudo hoy?"
        assert sanitize_for_speech(text) == text


class TestFifoSend:
    def test_send_overlay_event_writes_json_line(self, tmp_path, monkeypatch):
        import os
        import threading

        from ana.waifu import fifo_path, waifu_send

        monkeypatch.setattr("ana.waifu.fifo_path", lambda: tmp_path / "w.fifo")
        path = tmp_path / "w.fifo"
        os.mkfifo(path)

        lines = []
        def reader():
            with open(path, "r") as fh:
                for line in fh:
                    lines.append(line.strip())
                    break

        t = threading.Thread(target=reader, daemon=True)
        t.start()

        # wait until the reader has opened the FIFO (both sides)
        import time
        for _ in range(30):
            time.sleep(0.02)
            if lines:
                break

        waifu_send({"type": "state", "state": "talk"})
        t.join(timeout=2)
        assert lines == ['{"type": "state", "state": "talk"}']

    def test_say_event_reaches_the_overlay_already_sanitized(
            self, tmp_path, monkeypatch):
        # the subtitle must never show raw **markdown** or emojis
        import json
        import os
        import threading
        import time

        from ana.waifu import fifo_path, waifu_send

        monkeypatch.setattr("ana.waifu.fifo_path", lambda: tmp_path / "w.fifo")
        path = tmp_path / "w.fifo"
        os.mkfifo(path)

        lines = []

        def reader():
            with open(path, "r") as fh:
                for line in fh:
                    lines.append(line.strip())
                    break

        t = threading.Thread(target=reader, daemon=True)
        t.start()
        for _ in range(30):
            time.sleep(0.02)
            if lines:
                break

        waifu_send({"type": "say", "text": "**¡Hola!** 👋 ¿cómo estás?"})
        t.join(timeout=2)
        payload = json.loads(lines[0])
        assert payload["text"] == "¡Hola! ¿cómo estás?"

    def test_missing_fifo_is_a_silent_noop(self, tmp_path, monkeypatch):
        from ana.waifu import fifo_path, waifu_send

        monkeypatch.setattr("ana.waifu.fifo_path", lambda: tmp_path / "no.fifo")
        waifu_send({"type": "state", "state": "talk"})  # no crash, no error


# -------------------------------- corte 4: REPL cableado (T34/S15b)


class TestReplWaifuEvents:
    """The classic REPL drives the overlay exactly like the TUI does."""

    @pytest.fixture
    def cfg(self, tmp_path):
        path = tmp_path / "config.toml"
        write_template(path)
        return path

    @pytest.fixture
    def sent(self, monkeypatch):
        events = []
        monkeypatch.setattr("ana.waifu.waifu_send", events.append)
        return events

    def test_reply_brackets_turn_with_talk_and_idle(self, cfg, sent):
        run_repl(cfg_path=cfg, lines=["hola", "/exit"],
                 stream=lambda msgs, model, system=None: iter(["hola!"]))
        assert sent == [
            {"type": "state", "state": "talk"},
            {"type": "say", "text": "hola!"},
            {"type": "state", "state": "idle"},
            {"type": "quit"},   # closing the chat closes the overlay
        ]

    def test_failed_turn_sends_no_stale_say(self, cfg, sent):
        # turn 1 ok, turn 2 fails: the rollback leaves the OLD assistant
        # reply as history[-1] — the waifu must NOT hear it again, but
        # both turns still bracket with talk/idle so she never sticks.
        replies = iter([iter(["uno"]), ProviderError("boom")])

        def stream(msgs, model, system=None):
            item = next(replies)
            if isinstance(item, Exception):
                raise item
            return item

        run_repl(cfg_path=cfg, lines=["a", "b", "/exit"], stream=stream)
        assert sent == [
            {"type": "state", "state": "talk"},
            {"type": "say", "text": "uno"},
            {"type": "state", "state": "idle"},
            {"type": "state", "state": "talk"},
            {"type": "state", "state": "idle"},
            {"type": "quit"},   # closing the chat closes the overlay
        ]

    def test_session_without_turns_only_sends_quit(self, cfg, sent):
        # commands only (no chat turn): nothing but the closing quit.
        run_repl(cfg_path=cfg, lines=["/exit"],
                 stream=lambda msgs, model, system=None: iter([]))
        assert sent == [{"type": "quit"}]

    def test_voice_turn_stays_talk_until_spoken_then_idle(self, cfg, sent):
        class V:
            def record(self, max_seconds, press):
                raise AssertionError("typed turn must not record")

            def transcribe(self, wav):
                raise AssertionError("typed turn must not transcribe")

            def speak(self, text):
                events.append(("spoken", text))

        events = []
        run_repl(cfg_path=cfg, lines=["hola", "/exit"],
                 stream=lambda msgs, model, system=None: iter(["hola!"]),
                 voice=True, voice_fx=V())
        # talk starts at turn start and stays through the speak; the
        # single idle closes the whole turn.
        assert sent == [
            {"type": "state", "state": "talk"},
            {"type": "say", "text": "hola!"},
            {"type": "state", "state": "idle"},
            {"type": "quit"},   # closing the chat closes the overlay
        ]
        assert events == [("spoken", "hola!")]

    def test_speak_failure_still_returns_to_idle(self, cfg, sent):
        from ana.voice import VoiceError

        class V:
            def record(self, max_seconds, press):
                raise AssertionError("typed turn must not record")

            def transcribe(self, wav):
                raise AssertionError("typed turn must not transcribe")

            def speak(self, text):
                raise VoiceError("piper not installed")

        history = run_repl(
            cfg_path=cfg, lines=["hola", "/exit"],
            stream=lambda msgs, model, system=None: iter(["hola!"]),
            voice=True, voice_fx=V())
        assert sent[-1] == {"type": "quit"}
        assert {"type": "state", "state": "idle"} in sent
        assert history[-1] == {"role": "assistant", "content": "hola!"}


# -------------------------------- corte 3: blink/fade/tamaño (T32)


class TestEnvTuning:
    def test_blink_params_defaults(self, monkeypatch):
        from ana.waifu import blink_params

        monkeypatch.delenv("ANA_WAIFU_BLINK", raising=False)
        interval_ms, duration_ms = blink_params()
        assert 1000 < interval_ms <= 8000   # something human
        assert 60 <= duration_ms <= 500

    def test_blink_params_parse_interval_duration(self, monkeypatch):
        from ana.waifu import blink_params

        monkeypatch.setenv("ANA_WAIFU_BLINK", "2:80")
        assert blink_params() == (2000.0, 80)

    def test_blink_params_bad_input_uses_defaults(self, monkeypatch):
        from ana.waifu import blink_params

        monkeypatch.setenv("ANA_WAIFU_BLINK", "jazz")
        interval_ms, duration_ms = blink_params()
        assert 1000 < interval_ms <= 8000 and 60 <= duration_ms <= 500

    def test_avatar_size_env(self, monkeypatch):
        from ana.waifu import avatar_size

        monkeypatch.setenv("ANA_WAIFU_SIZE", "400")
        assert avatar_size() == 400
        monkeypatch.setenv("ANA_WAIFU_SIZE", " letters")
        assert avatar_size() == 220
        monkeypatch.delenv("ANA_WAIFU_SIZE", raising=False)
        assert avatar_size() == 220


class TestFadeSteps:
    def test_fade_is_a_monotonic_ramp(self):
        from ana.waifu import fade_steps

        r = fade_steps(steps=10)
        assert r[0] == 0.0 and abs(r[-1] - 1.0) < 1e-6
        assert all(b > a for a, b in zip(r, r[1:]))

    def test_fade_steps_count(self):
        from ana.waifu import fade_steps

        assert len(fade_steps(steps=3)) == 3
