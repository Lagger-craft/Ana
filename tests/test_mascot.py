"""ana/mascot.py — bridge to the iNiR shell mascot (show Ana's lines)."""

import json

import pytest

from ana import mascot as mascot_mod
from ana.mascot import mascot_say


def _run_recorder(calls, fail=None):
    def fake_run(cmd, **kwargs):
        calls.append({"cmd": cmd, "kwargs": kwargs})
        if fail is not None:
            raise fail
        class R:
            returncode = 0
        return R()
    return fake_run


class TestMascotSay:
    def test_builds_appear_with_line_command(self, monkeypatch):
        calls = []
        monkeypatch.setattr(mascot_mod.subprocess, "run",
                            _run_recorder(calls))
        monkeypatch.setattr(mascot_mod.shutil, "which",
                            lambda name: "/usr/bin/inir")
        monkeypatch.delenv("ANA_MASCOT", raising=False)
        assert mascot_say("hola Ana") is True
        cmd = calls[0]["cmd"]
        assert cmd[:3] == ["inir", "mascot", "appearWithLine"]
        assert cmd[3] == "ai-oracle"          # pose
        assert cmd[4] == "right"              # edge
        assert cmd[5] == "hola Ana"           # line

    def test_long_lines_are_truncated(self, monkeypatch):
        calls = []
        monkeypatch.setattr(mascot_mod.subprocess, "run",
                            _run_recorder(calls))
        monkeypatch.setattr(mascot_mod.shutil, "which",
                            lambda name: "/usr/bin/inir")
        monkeypatch.delenv("ANA_MASCOT", raising=False)
        mascot_say("x" * 500)
        line = calls[0]["cmd"][5]
        assert len(line) <= 201 and line.endswith("…")

    def test_missing_inir_is_silent_false(self, monkeypatch):
        calls = []
        monkeypatch.setattr(mascot_mod.subprocess, "run",
                            _run_recorder(calls))
        monkeypatch.setattr(mascot_mod.shutil, "which",
                            lambda name: None)
        assert mascot_say("hola") is False
        assert calls == []

    def test_env_disable_skips_spawn(self, monkeypatch):
        calls = []
        monkeypatch.setattr(mascot_mod.subprocess, "run",
                            _run_recorder(calls))
        monkeypatch.setattr(mascot_mod.shutil, "which",
                            lambda name: "/usr/bin/inir")
        monkeypatch.setenv("ANA_MASCOT", "0")
        assert mascot_say("hola") is False
        assert calls == []

    @pytest.mark.parametrize("fail", [
        FileNotFoundError("no inir"),
        TimeoutError("timeout"),
        OSError("bus caído"),
    ])
    def test_failures_never_raise(self, monkeypatch, fail):
        monkeypatch.setattr(mascot_mod.subprocess, "run",
                            _run_recorder([], fail=fail))
        monkeypatch.setattr(mascot_mod.shutil, "which",
                            lambda name: "/usr/bin/inir")
        monkeypatch.delenv("ANA_MASCOT", raising=False)
        assert mascot_say("hola") is False


class TestWaifuSendBridgesToMascot:
    def test_say_event_reaches_the_mascot_sanitized(self, tmp_path,
                                                    monkeypatch):
        from ana.waifu import waifu_send

        seen = []
        monkeypatch.setattr("ana.waifu.mascot_say",
                            lambda line: seen.append(line) or True)
        # no FIFO here: waifu_send still bridges the line
        monkeypatch.setattr("ana.waifu.fifo_path",
                            lambda: tmp_path / "nope.fifo")
        waifu_send({"type": "say", "text": "**¡Hola!** 👋 mundo"})
        assert seen == ["¡Hola! mundo"]     # speech sanitizer applied

    def test_non_say_events_do_not_touch_mascot(self, tmp_path,
                                                monkeypatch):
        from ana.waifu import waifu_send

        seen = []
        monkeypatch.setattr("ana.waifu.mascot_say",
                            lambda line: seen.append(line) or True)
        monkeypatch.setattr("ana.waifu.fifo_path",
                            lambda: tmp_path / "nope.fifo")
        waifu_send({"type": "state", "state": "talk"})
        waifu_send({"type": "mood", "mood": "happy"})
        assert seen == []
