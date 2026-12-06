"""Tests for ana.screen — Umbriel capture gate, pre-capture policy and
local-only helpers (spec odd/tasks/umbriel-screen-context.md, T1/T2/T4).

No real compositor, grim or Ollama: every subprocess seam is injected
(``run=``) or stubbed at the ``ana.screen`` attribute level.
"""

import base64
import struct
import subprocess

import pytest

from ana.config import ScreenConfig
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

    def test_xwayland_app_id_parses_to_identity_class_token(self):
        """T7/S6: the documented Xwayland shape
        ``app_id="[Xwayland] Minecraft* 1.21.1"`` — identity is the
        FIRST token after the marker, certain if non-empty; everything
        after it is title noise."""
        w = parse_focused_window(
            "*[Xwayland] Minecraft* 1.21.1\tMinecraft 1.21.1\t"
            "[tile 1x1+0+0]\n")
        assert w is not None
        assert w.app_id == "Minecraft*"
        assert "1.21.1" in w.title      # the remainder is title noise

    def test_xwayland_json_app_id_parses_to_identity_class_token(self):
        w = parse_focused_window(
            '{"app_id": "[Xwayland] steam_app_440", "title": "TF2"}')
        assert w == WindowInfo(app_id="steam_app_440", title="TF2")

    @pytest.mark.parametrize("raw", [
        "*[Xwayland]\tTitle\t[tile 1x1+0+0]",       # no token at all
        "*[Xwayland]   \tTitle\t[tile 1x1+0+0]",    # whitespace only
        '{"app_id": "[Xwayland]", "title": "x"}',
        '{"app_id": "[Xwayland] <none>", "title": "x"}',
    ])
    def test_xwayland_without_a_token_fails_closed(self, raw):
        """T7: the marker without a usable identity token still means
        identity is NOT certain → no capture (fail closed)."""
        assert parse_focused_window(raw) is None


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
        assert d.channel == "local"      # sensitive is ALWAYS local

    def test_cloud_rule_match_routes_to_cloud_channel(self):
        """T6/S6: a non-sensitive app matching a [screen].cloud_apps
        rule captures on the ``cloud`` channel."""
        d = decide_capture(WindowInfo("Minecraft*", "t"), [],
                           cloud_apps=["minecraft"])
        assert d.allowed is True
        assert d.sensitive is False
        assert d.channel == "cloud"

    @pytest.mark.parametrize("app_id, rule", [
        ("steam_app_123", "STEAM"),       # case-insensitive
        ("Fortnite*", "fortnite"),
        ("Minecraft*", "minecraft"),
        ("epic", "epic"),
    ])
    def test_cloud_match_is_case_insensitive_substring(self, app_id, rule):
        d = decide_capture(WindowInfo(app_id, "t"), [], cloud_apps=[rule])
        assert d.channel == "cloud"

    @pytest.mark.parametrize("cloud", [[], ["not-this-app"]])
    def test_non_matching_app_stays_on_the_local_channel(self, cloud):
        d = decide_capture(WindowInfo("kitty", "t"), [], cloud_apps=cloud)
        assert d.allowed is True
        assert d.channel == "local"

    def test_sensitive_wins_over_cloud_on_any_overlap(self):
        """T6: an app on BOTH lists stays local — sensitive priority."""
        d = decide_capture(WindowInfo("secret.app", "t"),
                           ["secret.app"], cloud_apps=["secret"])
        assert d.allowed is True
        assert d.sensitive is True
        assert d.channel == "local"

    def test_unknown_window_never_has_a_cloud_channel(self):
        d = decide_capture(None, [], cloud_apps=["minecraft"])
        assert d.allowed is False
        assert d.channel == "local"


class TestCaptureForContextChannel:
    """T6: capture_for_context takes the FULL ScreenConfig (announce
    seam unchanged) and returns ``(channel, part)`` — ``"cloud"`` only
    for a cloud-routed, non-sensitive capture, announced with the
    cloud model; every other capture keeps the local announcement."""

    PNG = b"\x89PNG\r\n\x1a\nfake"

    def _capture(self, monkeypatch, screen, app_id="kitty"):
        from ana import screen as screen_mod

        monkeypatch.setattr(screen_mod, "identify_focused_window",
                            lambda run=None: WindowInfo(app_id, "T"))
        monkeypatch.setattr(screen_mod, "grab_screen",
                            lambda run=None: self.PNG)
        notes = []
        outcome = screen_mod.capture_for_context(screen, notes.append)
        return outcome, "\n".join(notes)

    def test_cloud_capture_returns_cloud_channel_and_announces_model(
            self, monkeypatch):
        screen = ScreenConfig(cloud_apps=("minecraft",))
        outcome, notes = self._capture(monkeypatch, screen,
                                       app_id="Minecraft*")
        assert outcome is not None
        channel, part = outcome
        assert channel == "cloud"
        assert part["media_type"] == "image/png"
        assert "captura de juego" in notes
        assert "hy4-flash-free" in notes

    def test_default_capture_returns_local_channel_and_announcement(
            self, monkeypatch):
        outcome, notes = self._capture(monkeypatch, ScreenConfig())
        assert outcome is not None
        channel, part = outcome
        assert channel == "local"
        assert part["media_type"] == "image/png"
        assert "solo local con Ollama" in notes

    def test_sensitive_cloud_overlap_stays_local_with_announcement(
            self, monkeypatch):
        screen = ScreenConfig(sensitive_apps=("secret.app",),
                              cloud_apps=("secret",))
        outcome, notes = self._capture(monkeypatch, screen,
                                       app_id="secret.app")
        assert outcome is not None
        channel, _part = outcome
        assert channel == "local"
        assert "SOLO local" in notes
        assert "captura de juego" not in notes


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


def _ffmpeg_png(path, lavfi):
    """Real PNG fixture from an ffmpeg lavfi source (no compositor).

    The live bug needs a genuinely oversized capture: grim's
    full-desktop PNG is ~3.7 MB, which a fake byte string cannot
    reproduce. ``noise`` keeps the oversized fixture realistically
    heavy (~2.8 MB) so the byte-size shrink is deterministic instead
    of fighting PNG's compressibility of plain testsrc. ffmpeg and
    ffprobe are present on this machine.
    """
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", lavfi,
         "-frames:v", "1", str(path)],
        capture_output=True, check=True, timeout=120)
    return path.read_bytes()


def _big_png(tmp_path):
    """Oversized (>1024px, multi-MB) capture fixture."""
    return _ffmpeg_png(
        tmp_path / "big.png",
        "testsrc=size=1920x1080:rate=1,noise=alls=10:allf=t+u")


def _small_png(tmp_path):
    """Capture fixture already within $ANA_IMAGE_MAX_PX."""
    return _ffmpeg_png(tmp_path / "small.png",
                       "testsrc=size=320x240:rate=1")


def _png_size(data):
    """(width, height) from the PNG IHDR — the test's own
    ``_probe_image_size`` equivalent, independent of production code."""
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    assert data[12:16] == b"IHDR"
    return struct.unpack(">II", data[16:24])


class TestCaptureDownscale:
    """The capture path must shrink grim's full-desktop PNG to
    $ANA_IMAGE_MAX_PX (default 1024) BEFORE base64: a 4K capture failed
    end-to-end with Ollama ``HTTP 400: request (4208 tokens) exceeds
    the available context size (4096 tokens)`` and, on a big image, the
    vision turn returned ``finish_reason: length`` with empty text
    because thinking ate the ``vision_max_tokens`` budget. Only the
    umbriel/grim seams are monkeypatched; the ffmpeg probe/shrink
    machinery runs for real on real oversized fixtures."""

    def _capture(self, monkeypatch, png_bytes):
        from ana import screen

        monkeypatch.setattr(screen, "identify_focused_window",
                            lambda *a, **k: WindowInfo("kitty", "Title"))
        monkeypatch.setattr(screen, "grab_screen",
                            lambda *a, **k: png_bytes)
        outcome = screen.capture_for_context(ScreenConfig(), lambda m: None)
        assert outcome is not None, "a permitted capture must yield a part"
        channel, part = outcome
        assert channel == "local"
        assert part["media_type"] == "image/png"
        return base64.b64decode(part["data"])

    def test_full_size_capture_is_downscaled(self, monkeypatch, tmp_path):
        big = _big_png(tmp_path)
        out = self._capture(monkeypatch, big)
        w, h = _png_size(out)
        assert w <= 1024 and h <= 1024, f"capture not downscaled: {w}x{h}"
        assert len(out) < len(big)

    def test_env_zero_disables_downscale(self, monkeypatch, tmp_path):
        monkeypatch.setenv("ANA_IMAGE_MAX_PX", "0")
        big = _big_png(tmp_path)
        assert self._capture(monkeypatch, big) == big

    def test_small_capture_passes_through(self, monkeypatch, tmp_path):
        small = _small_png(tmp_path)
        assert self._capture(monkeypatch, small) == small

    @pytest.mark.parametrize("seam", ["_probe_image_size", "_shrink_image"])
    def test_downscale_failure_falls_back_to_raw_capture(
            self, monkeypatch, tmp_path, seam):
        """Probe or ffmpeg failure must NEVER refuse or lose a
        permitted capture: the raw bytes go out instead (fail-soft)."""
        from ana import screen

        big = _big_png(tmp_path)
        fail = (lambda p: None) if seam == "_probe_image_size" \
            else (lambda p, m: None)
        monkeypatch.setattr(screen, seam, fail)
        assert self._capture(monkeypatch, big) == big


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
