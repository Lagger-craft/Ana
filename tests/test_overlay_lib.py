"""ana/overlay.py — non-GTK helper: layer-shell lib discovery (portability).

The overlay LD_PRELOADs libgtk4-layer-shell so it links before
libwayland-client. Arch ships the `.so` symlink; runtime-only installs
(Void labwc) often ship only `.so.0` — or nothing. Discovery must try
the candidates and return None instead of assuming Arch's layout.
Tests never import gi (GTK stays out of the suite).
"""

import pytest

import ana.overlay as overlay_mod


def test_prefers_plain_so_symlink(tmp_path, monkeypatch):
    lib = tmp_path / "libgtk4-layer-shell.so"
    lib.write_bytes(b"elf")
    found = overlay_mod.layer_shell_lib(tmp_path)
    assert found == str(lib)


def test_falls_back_to_soname_when_no_symlink(tmp_path):
    """Void-style runtime package: only libgtk4-layer-shell.so.0 exists."""
    lib = tmp_path / "libgtk4-layer-shell.so.0"
    lib.write_bytes(b"elf")
    found = overlay_mod.layer_shell_lib(tmp_path)
    assert found == str(lib)


def test_returns_none_when_absent(tmp_path):
    assert overlay_mod.layer_shell_lib(tmp_path) is None


def test_default_root_is_usr_lib():
    import os
    if os.path.exists("/usr/lib/libgtk4-layer-shell.so.0"):
        assert overlay_mod.layer_shell_lib() is not None
    else:
        pytest.skip("gtk4-layer-shell not installed on this machine")


# --------------------------------------------------- mood protocol (S2)


def _events(*lines):
    import io
    return io.StringIO("".join(f"{line}\n" for line in lines))


def _collect(seen):
    def apply(state, subtitle, mood):
        seen.append((state, subtitle, mood))
    return apply


def test_apply_receives_none_mood_before_any_mood_event():
    seen = []
    result = overlay_mod.read_events_forever(
        apply=_collect(seen),
        stream=_events('{"type": "say", "text": "hola"}'))
    assert result == overlay_mod.WaifuState.IDLE
    assert seen == [("idle", "hola", None)]


def test_mood_event_updates_only_mood():
    seen = []
    overlay_mod.read_events_forever(
        apply=_collect(seen),
        stream=_events(
            '{"type": "mood", "mood": "happy"}',
            '{"type": "say", "text": "¡hola!"}',
            '{"type": "state", "state": "talk"}',
        ))
    assert seen == [
        ("idle", "", "happy"),
        ("idle", "¡hola!", "happy"),
        ("talk", "¡hola!", "happy"),
    ]


def test_mood_changes_and_invalid_mood_keeps_last_mood():
    seen = []
    overlay_mod.read_events_forever(
        apply=_collect(seen),
        stream=_events(
            '{"type": "mood", "mood": "alert"}',
            '{"type": "mood", "mood": "sleepy"}',
            '{"type": "mood", "mood": "grumpy"}',
            '{"type": "mood", "mood": "neutral"}',
        ))
    assert [call[2] for call in seen] == [
        "alert", "sleepy", "sleepy", "neutral"]
    assert all(call[:2] == ("idle", "") for call in seen)


def test_quit_stops_before_apply_and_eof_returns_idle():
    seen = []
    result = overlay_mod.read_events_forever(
        apply=_collect(seen),
        stream=_events(
            '{"type": "mood", "mood": "curious"}',
            '{"type": "quit"}',
            '{"type": "say", "text": "ignored"}',
        ))
    assert result == overlay_mod.WaifuState.IDLE
    assert seen == [("idle", "", "curious")]


def test_no_apply_callback_still_consumes_events():
    assert overlay_mod.read_events_forever(
        stream=_events('{"type": "mood", "mood": "happy"}')) == \
        overlay_mod.WaifuState.IDLE


def test_monitor_event_leaves_apply_contract_untouched():
    """S8: the FIFO re-anchor event is handled outside read_events_forever."""
    seen = []
    result = overlay_mod.read_events_forever(
        apply=_collect(seen),
        stream=_events(
            '{"type": "monitor", "monitor": "DP-1"}',
            '{"type": "say", "text": "hola"}',
        ))
    assert result == overlay_mod.WaifuState.IDLE
    assert seen == [("idle", "hola", None)]
