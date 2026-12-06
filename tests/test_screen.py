"""Tests for ana.screen — Umbriel capture gate, pre-capture policy and
local-only helpers (spec odd/tasks/umbriel-screen-context.md, T1/T2/T4).

No real compositor, grim or Ollama: every subprocess seam is injected
(``run=``) or stubbed at the ``ana.screen`` attribute level.
"""

import base64
import subprocess

import pytest

from ana.screen import (
    WindowInfo,
    decide_capture,
    grab_screen,
    identify_focused_window,
    image_part,
    is_local_url,
    parse_focused_window,
)


def _proc(stdout="", rc=0, stderr=""):
    return type("Proc", (), {"stdout": stdout, "stderr": stderr,
                             "returncode": rc})()


class TestParseFocusedWindow:
    """Live `umbriel focused-window` format (verified on this machine):
    ``*kitty\\t<title>\\t[tile WxH+X+Y]`` — the ``*`` marks the focused
    row, same as ``umbriel windows``. Unparseable output fails closed."""

    def test_parses_tab_separated_focused_line(self):
        w = parse_focused_window("*kitty\tSome Title\t[tile 1x1+0+0]\n")
        assert w == WindowInfo(app_id="kitty", title="Some Title")

    def test_parses_line_without_focused_marker(self):
        w = parse_focused_window("org.kde.konsole\tTerm\t[tile 1x1+0+0]")
        assert w == WindowInfo(app_id="org.kde.konsole", title="Term")

    def test_json_output_is_accepted(self):
        w = parse_focused_window('{"app_id": "kitty", "title": "t"}')
        assert w == WindowInfo(app_id="kitty", title="t")

    @pytest.mark.parametrize("raw", [
        "", "   \n",
        "error: cannot find umbriel socket (is the compositor running?)",
        "no focused window",
        "*<none>\tTitle\t[tile 1x1+0+0]",
        "Some Window Title\n",           # a title is not an app id
    ])
    def test_uncertain_output_is_uncertain(self, raw):
        assert parse_focused_window(raw) is None

    def test_json_empty_app_id_fails_closed(self):
        """JSON output with an empty or missing app id is NOT a certain
        identity → no capture (spec T1 fail-closed)."""
        assert parse_focused_window('{"app_id": "", "title": "x"}') is None
        assert parse_focused_window('{"title": "x"}') is None


class TestIdentifyFocusedWindow:
    def test_runs_umbriel_focused_window_and_parses(self):
        seen = []

        def run(cmd, **kw):
            seen.append(cmd)
            return _proc(stdout="*kitty\tTitle\t[tile 1x1+0+0]\n")

        w = identify_focused_window(run=run)
        assert w == WindowInfo(app_id="kitty", title="Title")
        assert seen == [["umbriel", "focused-window"]]

    def test_nonzero_exit_is_uncertain(self):
        assert identify_focused_window(
            run=lambda *a, **k: _proc(rc=1, stdout="")) is None

    def test_missing_umbriel_is_uncertain(self):
        def run(*a, **k):
            raise FileNotFoundError("umbriel")

        assert identify_focused_window(run=run) is None

    def test_timeout_is_uncertain(self):
        def run(*a, **k):
            raise subprocess.TimeoutExpired(cmd="umbriel", timeout=10)

        assert identify_focused_window(run=run) is None


class TestDecideCapture:
    def test_unknown_window_refuses_capture(self):
        d = decide_capture(None, [])
        assert d.allowed is False
        assert d.sensitive is False
        assert "identificar con certeza" in d.message

    def test_confident_non_sensitive_app_allows(self):
        d = decide_capture(WindowInfo("kitty", "t"), ["org.secret"])
        assert d.allowed is True
        assert d.sensitive is False

    def test_confident_sensitive_app_allows_local_only_with_announcement(self):
        d = decide_capture(WindowInfo("secret.app", "t"), ["secret.app"])
        assert d.allowed is True
        assert d.sensitive is True
        assert "secret.app" in d.message
        assert "SOLO local" in d.message


class TestGrabScreen:
    def test_returns_png_bytes_from_grim_stdout(self):
        png = b"\x89PNG\r\n\x1a\n" + b"rest"
        seen = []

        def run(cmd, **kw):
            seen.append(cmd)
            return _proc(stdout=png)

        assert grab_screen(run=run) == png
        assert seen == [["grim", "-"]]   # `-` = grim's stdout operand

    @pytest.mark.parametrize("kw", [
        {"stdout": b"not a png"},            # garbage instead of a capture
        {"stdout": b"", "rc": 1},            # grim failed
        {"stdout": b"\x89PNG\r\n\x1a\n", "rc": 1},
    ])
    def test_failed_or_non_png_capture_is_none(self, kw):
        assert grab_screen(run=lambda *a, **k: _proc(**kw)) is None

    def test_missing_grim_is_none(self):
        def run(*a, **k):
            raise FileNotFoundError("grim")

        assert grab_screen(run=run) is None


class TestImagePart:
    def test_png_bytes_become_a_base64_message_part(self):
        png = b"\x89PNG\r\n\x1a\nfake"
        part = image_part(png)
        assert part["media_type"] == "image/png"
        assert base64.b64decode(part["data"]) == png


class TestLocalUrl:
    @pytest.mark.parametrize("url", [
        "http://127.0.0.1:11434/v1",
        "http://localhost:11434/v1",
        "http://localhost/v1",
        "http://[::1]:11434/v1",
    ])
    def test_loopback_is_local(self, url):
        assert is_local_url(url) is True

    @pytest.mark.parametrize("url", [
        "https://api.openai.com/v1",
        "https://opencode.ai/inference/openai/v1",
        "https://api.anthropic.com/v1",
        "http://192.0.2.1:11434/v1",       # TEST-NET, not loopback
        "http://192.168.1.10:11434/v1",
    ])
    def test_remote_is_not_local(self, url):
        assert is_local_url(url) is False
