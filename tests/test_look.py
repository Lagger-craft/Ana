"""Tests for ana.look — Wayland screen capture (grim) with a subprocess seam."""

from pathlib import Path

import pytest

from ana import look
from ana.look import LookError, capture


class _Proc:
    def __init__(self, returncode: int = 0, stderr: str = "") -> None:
        self.returncode = returncode
        self.stderr = stderr


def test_capture_runs_grim_on_requested_path(tmp_path, monkeypatch):
    dest = tmp_path / "shot.png"
    seen: dict = {}

    def fake_run(cmd, **kw):
        seen["cmd"] = cmd
        Path(dest).write_bytes(b"fakepng")
        return _Proc(0, "")

    monkeypatch.setattr(look, "_run", fake_run)
    out = capture(str(dest))
    assert out == dest
    assert out.exists()
    assert seen["cmd"][0] == "grim"


def test_capture_picks_a_temp_png_when_no_dest_given(monkeypatch):
    def fake_run(cmd, **kw):
        Path(cmd[-1]).write_bytes(b"fakepng")
        return _Proc(0, "")

    monkeypatch.setattr(look, "_run", fake_run)
    out = capture()
    try:
        assert out.exists()
        assert out.suffix == ".png"
        assert out.name.startswith("ana-look-")
    finally:
        out.unlink(missing_ok=True)


def test_missing_grim_raises_actionable(monkeypatch):
    def fake_run(cmd, **kw):
        raise FileNotFoundError()

    monkeypatch.setattr(look, "_run", fake_run)
    with pytest.raises(LookError, match="grim"):
        capture()


def test_failed_capture_raises_with_stderr(monkeypatch):
    def fake_run(cmd, **kw):
        return _Proc(1, "no compositor related thing")

    monkeypatch.setattr(look, "_run", fake_run)
    with pytest.raises(LookError, match="no compositor"):
        capture()
