"""Tests for ana/react — reactor, sources and watch loop (spec S5)."""

import json
import os
import threading
import time
from types import SimpleNamespace

import pytest

from ana.config import Config, Provider, ReactConfig
from ana import react as react_mod
from ana.react import (BatterySource, FullscreenSource, MoodTicker,
                       NotificationSource, NotifyParser, Reactor,
                       describe_event, fifo_listening, fullscreen_state,
                       notify_fallback, query_fullscreen, read_ac_online,
                       read_capacity, run_watch, set_fullscreen)


def _provider():
    return Provider(name="x", base_url="http://x/v1", default_model="m1")


def _cfg(**react_kwargs):
    return Config(default_provider="x", providers={"x": _provider()},
                  react=ReactConfig(**react_kwargs))


class FakeClock:
    def __init__(self, start=1000.0):
        self.t = start

    def __call__(self):
        return self.t

    def advance(self, seconds):
        self.t += seconds


class TestFifoListening:
    def test_missing_fifo_is_false(self, tmp_path, monkeypatch):
        monkeypatch.setattr(react_mod, "fifo_path",
                            lambda: tmp_path / "nope.fifo")
        assert fifo_listening() is False

    def test_fifo_without_reader_is_false(self, tmp_path, monkeypatch):
        path = tmp_path / "w.fifo"
        os.mkfifo(path)
        monkeypatch.setattr(react_mod, "fifo_path", lambda: path)
        assert fifo_listening() is False

    def test_fifo_with_reader_is_true(self, tmp_path, monkeypatch):
        path = tmp_path / "w.fifo"
        os.mkfifo(path)
        monkeypatch.setattr(react_mod, "fifo_path", lambda: path)
        # O_RDWR open never blocks and counts as a live reader
        holder = os.open(path, os.O_RDWR)
        try:
            assert fifo_listening() is True
        finally:
            os.close(holder)


class TestNotifyFallback:
    def test_uses_ana_app_name(self, monkeypatch):
        calls = []

        def fake_run(cmd, **kwargs):
            calls.append(cmd)

        monkeypatch.setattr(react_mod.subprocess, "run", fake_run)
        notify_fallback("hola")
        assert calls and calls[0][0] == "notify-send"
        assert "Ana" in calls[0]


class TestSysfs:
    def test_read_capacity(self, tmp_path):
        bat = tmp_path / "BAT0"
        bat.mkdir()
        (bat / "capacity").write_text("42\n")
        assert read_capacity(root=tmp_path) == 42

    def test_read_capacity_missing_is_none(self, tmp_path):
        assert read_capacity(root=tmp_path) is None

    def test_read_capacity_bad_value_is_none(self, tmp_path):
        bat = tmp_path / "BAT0"
        bat.mkdir()
        (bat / "capacity").write_text("full\n")
        assert read_capacity(root=tmp_path) is None

    def test_read_ac_online(self, tmp_path):
        ac = tmp_path / "AC"
        ac.mkdir()
        (ac / "online").write_text("1\n")
        assert read_ac_online(root=tmp_path) is True
        (ac / "online").write_text("0\n")
        assert read_ac_online(root=tmp_path) is False

    def test_read_ac_online_absent_is_none(self, tmp_path):
        assert read_ac_online(root=tmp_path) is None


class TestNotifyParser:
    SAMPLE = """\
method call time=1.0 serial=7 path=/org/freedesktop/Notifications; interface=org.freedesktop.Notifications; member=Notify
   string "firefox"
   uint32 0
   string ""
   string "Titulo prueba"
   string "cuerpo"
   array [
   ]
   array [
      dict entry(
         string "urgency"
         variant             byte 1
      )
   ]
   int32 -1
method call time=2.0 serial=8 path=/org/freedesktop/Notifications; interface=org.freedesktop.Notifications; member=GetServerInformation
"""

    def test_emits_app_and_summary_at_next_header(self):
        parser = NotifyParser()
        got = [r for r in (parser.feed(line) for line
                           in self.SAMPLE.splitlines()) if r]
        assert got == [("firefox", "Titulo prueba")]

    def test_flush_emits_pending_record(self):
        parser = NotifyParser()
        for line in self.SAMPLE.splitlines()[:6]:
            parser.feed(line)
        assert parser.flush() == ("firefox", "Titulo prueba")

    def test_non_notify_calls_ignored(self):
        parser = NotifyParser()
        lines = [
            "method call time=1 serial=1 path=/x; member=GetCapabilities",
            '   string "body"',
        ]
        assert [r for r in (parser.feed(l) for l in lines) if r] == []
        assert parser.flush() is None


class TestReactor:
    def _reactor(self, *, listening=True, sent=None, notified=None,
                 capacity=lambda: None, llm_reply=None, fullscreen=False,
                 llm_timeout=None, **cfg_kwargs):
        sent = sent if sent is not None else []
        notified = notified if notified is not None else []
        return Reactor(
            _cfg(**cfg_kwargs),
            send=sent.append,
            notify=notified.append,
            listening=lambda: listening,
            clock=FakeClock(),
            hour=14,
            capacity=capacity,
            llm_reply=llm_reply,
            fullscreen=lambda: fullscreen,
            llm_timeout=llm_timeout,
        ), sent, notified

    def test_disabled_config_does_nothing(self):
        r, sent, notified = self._reactor(enabled=False)
        out = r.react("notification", force=True)
        assert out.status == "disabled"
        assert sent == [] and notified == []

    def test_quiet_hours_suppress_even_force(self):
        r, sent, _ = self._reactor(quiet=(14, 16))
        out = r.react("notification", force=True)
        assert out.status == "quiet"
        assert sent == []

    def test_debounce_then_force(self):
        r, sent, _ = self._reactor(min_interval_seconds=20)
        first = r.react("notification")
        assert first.status == "sent"
        second = r.react("notification")
        assert second.status == "debounced"
        third = r.react("notification", force=True)
        assert third.status == "sent"
        assert len(sent) == 4  # mood + say per delivered reaction

    def test_battery_low_line_carries_pct(self):
        r, sent, _ = self._reactor()
        out = r.react("battery_low", pct=12)
        assert out.status == "sent"
        assert out.line is not None and "12%" in out.line
        say = [e for e in sent if e.get("type") == "say"]
        assert say and "12%" in say[0]["text"]

    def test_battery_low_without_capacity_is_skipped(self):
        r, sent, _ = self._reactor()
        # no pct given and sysfs has no battery on this machine
        out = r.react("battery_low")
        assert out.status == "no_capacity"
        assert sent == []

    def test_no_listener_uses_notify_fallback(self):
        r, sent, notified = self._reactor(listening=False)
        out = r.react("notification")
        assert out.status == "notify"
        assert sent == [] and len(notified) == 1

    def test_no_listener_and_fallback_off_is_noop(self):
        r, sent, notified = self._reactor(listening=False,
                                          fallback_notify=False)
        out = r.react("notification")
        assert out.status == "noop"
        assert sent == [] and notified == []

    def test_llm_replaces_the_local_line(self):
        r, sent, _ = self._reactor(llm=True,
                                   llm_reply=lambda prompt: "¡aviso nuevo!")
        out = r.react("notification", detail="firefox: hola")
        assert out.status == "sent"
        say = [e for e in sent if e.get("type") == "say"]
        assert say[0]["text"] == "¡aviso nuevo!"

    def test_llm_failure_falls_back_to_local_line(self):
        def boom(prompt):
            raise RuntimeError("provider caído")

        r, sent, _ = self._reactor(llm=True, llm_reply=boom)
        out = r.react("notification")
        assert out.status == "sent"
        assert out.line and "{pct}" not in out.line

    def test_llm_never_called_when_disabled(self):
        calls = []

        r, sent, _ = self._reactor(llm=False,
                                   llm_reply=lambda p: calls.append(p) or "x")
        r.react("notification")
        assert calls == []

    def test_mood_ticker_event_sends_only_mood(self):
        r, sent, _ = self._reactor()
        out = r.react("mood")
        assert out.status == "sent"
        assert [e["type"] for e in sent] == ["mood"]
        # not debounced: a second mood goes through immediately
        assert r.react("mood").status == "sent"

    def test_generic_line_is_passed_through(self):
        r, sent, _ = self._reactor()
        out = r.react("generic", line="la compilación terminó")
        assert out.line == "la compilación terminó"
        say = [e for e in sent if e.get("type") == "say"]
        assert say[0]["text"] == "la compilación terminó"

    def test_unknown_kind_raises(self):
        r, _, _ = self._reactor()
        with pytest.raises(ValueError):
            r.react("meteora")

    def test_fullscreen_with_listener_sends_line_and_no_notice(self):
        r, sent, notified = self._reactor(listening=True, fullscreen=True)
        out = r.react("notification", detail="juego: hola")
        assert out.status == "sent"
        assert [e["type"] for e in sent] == ["mood", "say"]
        assert sent[1]["text"] == out.line
        assert notified == []

    def test_fullscreen_without_listener_is_noop_without_notice(self):
        r, sent, notified = self._reactor(listening=False, fullscreen=True)
        out = r.react("notification")
        assert out.status == "noop"
        assert sent == [] and notified == []

    def test_inactive_fullscreen_keeps_the_notify_fallback(self):
        r, sent, notified = self._reactor(listening=False, fullscreen=False)
        out = r.react("notification")
        assert out.status == "notify"
        assert sent == [] and len(notified) == 1

    def test_mood_ticker_is_unaffected_by_fullscreen(self):
        r, sent, notified = self._reactor(fullscreen=True)
        assert r.react("mood").status == "sent"
        assert [e["type"] for e in sent] == ["mood"]
        assert notified == []

    def test_default_seam_queries_fresh_on_every_reaction(self, monkeypatch):
        results = iter([(True, None), (False, None)])
        monkeypatch.setattr(react_mod, "query_fullscreen",
                            lambda: next(results))
        sent, notified = [], []
        r = Reactor(_cfg(), send=sent.append, notify=notified.append,
                    listening=lambda: False, clock=FakeClock(), hour=14)
        first = r.react("notification", force=True)
        second = r.react("notification", force=True)
        assert first.status == "noop"     # no notice while fullscreen
        assert second.status == "notify"  # fresh query, not cached True
        assert len(notified) == 1 and sent == []


class TestDescribeEvent:
    def test_notification(self):
        assert "firefox" in describe_event(
            "notification", detail="firefox: Titulo")

    def test_battery_low(self):
        assert "12" in describe_event("battery_low", pct=12)


def _battery_root(tmp_path, *, online="0", capacity="10", charging=False):
    ac = tmp_path / "AC"
    ac.mkdir()
    (ac / "online").write_text(online + "\n")
    bat = tmp_path / "BAT0"
    bat.mkdir()
    (bat / "capacity").write_text(capacity + "\n")
    (bat / "status").write_text("Discharging" if not charging
                                else "Charging\n")
    return tmp_path


class TestBatterySource:
    def test_low_capacity_emits_battery_low_once(self, tmp_path):
        src = BatterySource(root=_battery_root(tmp_path, online="0",
                                               capacity="10"))
        assert src.poll() == [{"kind": "battery_low", "pct": 10}]
        assert src.poll() == []          # edge: no repeat while still low

    def test_plug_in_emits_battery_ac(self, tmp_path):
        src = BatterySource(root=_battery_root(tmp_path, online="0",
                                               capacity="80"))
        assert src.poll() == []
        (tmp_path / "AC" / "online").write_text("1\n")
        assert src.poll() == [{"kind": "battery_ac"}]
        assert src.poll() == []

    def test_recovery_clears_the_low_flag(self, tmp_path):
        src = BatterySource(root=_battery_root(tmp_path, online="0",
                                               capacity="10"))
        assert src.poll() == [{"kind": "battery_low", "pct": 10}]
        (tmp_path / "BAT0" / "capacity").write_text("80\n")
        assert src.poll() == []
        (tmp_path / "BAT0" / "capacity").write_text("9\n")
        assert src.poll() == [{"kind": "battery_low", "pct": 9}]

    def test_no_battery_yields_nothing(self, tmp_path):
        assert BatterySource(root=tmp_path).poll() == []


class TestMoodTicker:
    def test_pushes_mood_each_interval_and_stops(self):
        clock = FakeClock()
        pushed = []
        stop = threading.Event()

        def push(event):
            pushed.append((event, clock.t))
            if len(pushed) >= 2:
                stop.set()

        ticker = MoodTicker(minutes=15,
                            wait=lambda stop, s: clock.advance(s))
        ticker.run(push, stop)
        assert [e["kind"] for e, _ in pushed] == ["mood", "mood"]
        assert pushed[1][1] - pushed[0][1] == 15 * 60


class TestNotificationSourceRun:
    def test_parses_records_from_a_fake_monitor(self):
        from ana.react import NotificationSource

        class FakeProc:
            stdout = iter([
                "method call time=1 serial=7 path=/org/freedesktop/"
                "Notifications; interface=org.freedesktop.Notifications; "
                "member=Notify",
                '   string "spotify"',
                "   uint32 0",
                '   string ""',
                '   string "Canción nueva"',
                '   string "body"',
                "   int32 -1",
            ])

        pushed = []
        stop = threading.Event()

        def push(event):
            pushed.append(event)
            stop.set()

        src = NotificationSource(popen=lambda *a, **k: FakeProc())
        src.run(push, stop)
        assert pushed == [{"kind": "notification", "app": "spotify",
                           "summary": "Canción nueva"}]


class TestRunWatch:
    @pytest.fixture(autouse=True)
    def _clean_fullscreen_state(self):
        set_fullscreen(False, None)
        yield
        set_fullscreen(False, None)

    @staticmethod
    def _one_shot(event):
        class OneShotSource:
            def run(self, push, stop):
                push(event)
                stop.set()

        return OneShotSource()

    def test_reactor_receives_source_events(self, tmp_path):
        sent = []

        class OneShotSource:
            def run(self, push, stop):
                push({"kind": "command_done"})
                stop.set()

        reactor = Reactor(_cfg(), send=sent.append,
                          notify=lambda line: None, listening=lambda: True,
                          clock=FakeClock(), hour=14)
        run_watch(_cfg(), reactor=reactor, sources=[OneShotSource()])
        kinds = [e["type"] for e in sent]
        assert "mood" in kinds and "say" in kinds


class TestDescribeEventShapes:
    def test_command_done_mentions_the_event(self):
        text = describe_event("command_done", detail="npm build")
        assert "npm build" in text


class TestNotifyParserEagerEmit:
    """Regression (L6): a record must emit at its own int32 terminator,
    not only when the NEXT header arrives — otherwise the last
    notification before a quiet period never reacts."""

    RECORD = """\
method call time=1.0 serial=7 path=/org/freedesktop/Notifications; interface=org.freedesktop.Notifications; member=Notify
   string "firefox"
   uint32 0
   string ""
   string "Ultimo aviso"
   string "cuerpo"
   array [
   ]
   array [
   ]
   int32 -1
"""

    def test_emits_without_a_following_header(self):
        parser = NotifyParser()
        got = [r for r in (parser.feed(line) for line
                           in self.RECORD.splitlines()) if r]
        assert got == [("firefox", "Ultimo aviso")]
        assert parser.flush() is None     # already consumed

    def test_empty_body_still_emits(self):
        record = self.RECORD.replace('string "cuerpo"', 'string ""')
        parser = NotifyParser()
        got = [r for r in (parser.feed(line) for line
                           in record.splitlines()) if r]
        assert got == [("firefox", "Ultimo aviso")]


class TestQueryFullscreen:
    """S8 detection: Umbriel JSON, visible windows, fail closed."""

    @staticmethod
    def _result(windows):
        return SimpleNamespace(returncode=0, stdout=json.dumps(windows))

    def test_visible_fullscreen_reports_its_output_and_umbriel_command(self):
        calls = []

        def run(cmd, **kwargs):
            calls.append((cmd, kwargs))
            return self._result([
                {"visible": False, "fullscreen": True, "output": "DP-2",
                 "focused": True},
                {"visible": True, "fullscreen": False, "output": "DP-1",
                 "focused": True},
                {"visible": True, "fullscreen": True, "output": "HDMI-A-1",
                 "focused": False},
            ])

        assert query_fullscreen(run=run) == (True, "HDMI-A-1")
        assert calls[0][0] == ["umbriel", "windows", "--json"]
        assert calls[0][1].get("timeout") in (3, 3.0)

    def test_focused_fullscreen_wins_when_several_are_visible(self):
        def run(cmd, **kwargs):
            return self._result([
                {"visible": True, "fullscreen": True, "output": "DP-2",
                 "focused": False},
                {"visible": True, "fullscreen": True, "output": "DP-1",
                 "focused": True},
            ])

        assert query_fullscreen(run=run) == (True, "DP-1")

    def test_no_visible_fullscreen_window_is_inactive(self):
        def run(cmd, **kwargs):
            return self._result([{"visible": True, "fullscreen": False,
                                  "output": "DP-1", "focused": True}])

        assert query_fullscreen(run=run) == (False, None)

    def test_active_window_without_connector_has_no_output(self):
        def run(cmd, **kwargs):
            return self._result([{"visible": True, "fullscreen": True,
                                  "focused": True, "output": ""}])

        assert query_fullscreen(run=run) == (True, None)

    def test_missing_binary_is_a_fail_closed_noop(self):
        def run(cmd, **kwargs):
            raise FileNotFoundError("umbriel")

        assert query_fullscreen(run=run) == (False, None)

    def test_timeout_is_a_fail_closed_noop(self):
        def run(cmd, **kwargs):
            raise TimeoutError("umbriel timed out")

        assert query_fullscreen(run=run) == (False, None)

    @pytest.mark.parametrize("stdout", ["not json at all", "{}", "null"])
    def test_garbage_json_is_a_fail_closed_noop(self, stdout):
        def run(cmd, **kwargs):
            return SimpleNamespace(returncode=0, stdout=stdout)

        assert query_fullscreen(run=run) == (False, None)

    def test_nonzero_exit_is_a_fail_closed_noop(self):
        def run(cmd, **kwargs):
            return SimpleNamespace(returncode=1,
                                   stdout=json.dumps([{"visible": True,
                                                       "fullscreen": True}]))

        assert query_fullscreen(run=run) == (False, None)


class TestFullscreenSource:
    """S8 watcher source: edge-triggered, silent on query failure."""

    @staticmethod
    def _source(windows):
        def run(cmd, **kwargs):
            return SimpleNamespace(returncode=0, stdout=json.dumps(windows))

        return FullscreenSource(run=run)

    def test_first_poll_is_silent_then_changes_emit_edges(self):
        windows = []
        source = self._source(windows)
        assert source.poll() == []          # first sample only records

        windows.append({"visible": True, "fullscreen": True,
                        "output": "DP-1", "focused": True})
        assert source.poll() == [{"kind": "fullscreen", "active": True,
                                  "output": "DP-1"}]
        assert source.poll() == []          # unchanged

        windows[0]["output"] = "DP-2"
        assert source.poll() == [{"kind": "fullscreen", "active": True,
                                  "output": "DP-2"}]

        windows.clear()
        assert source.poll() == [{"kind": "fullscreen", "active": False,
                                  "output": None}]
        assert source.poll() == []

    def test_failing_query_is_silent_and_never_raises(self):
        def boom(cmd, **kwargs):
            raise OSError("umbriel missing")

        source = FullscreenSource(run=boom)
        assert source.poll() == []
        assert source.poll() == []

        def garbage(cmd, **kwargs):
            return SimpleNamespace(returncode=0, stdout="<<<")

        source = FullscreenSource(run=garbage)
        assert source.poll() == []
        assert source.poll() == []

    def test_failure_after_active_does_not_fake_a_leave(self):
        windows = [{"visible": True, "fullscreen": True,
                    "output": "DP-1", "focused": True}]
        holder = [True]

        def run(cmd, **kwargs):
            if not holder[0]:
                raise OSError("umbriel gone")
            return SimpleNamespace(returncode=0, stdout=json.dumps(windows))

        source = FullscreenSource(run=run)
        assert source.poll() == []
        windows[0]["output"] = "DP-2"
        assert source.poll() == [{"kind": "fullscreen", "active": True,
                                  "output": "DP-2"}]
        holder[0] = False
        assert source.poll() == []

    def test_run_waits_the_configured_interval(self):
        class FakeStop:
            def __init__(self):
                self.gone = False
                self.waits = []

            def is_set(self):
                return self.gone

            def set(self):
                self.gone = True

            def wait(self, seconds):
                self.waits.append(seconds)
                self.gone = True
                return True

        stop = FakeStop()
        pushed = []
        source = FullscreenSource(interval=0.5)
        event = {"kind": "fullscreen", "active": True, "output": "DP-1"}
        source.poll = lambda: [event]
        source.run(pushed.append, stop)
        assert stop.waits == [0.5]
        assert pushed == [event]


class TestRunWatchFullscreenForwarding:
    """S8: run_watch mirrors fullscreen edges to the overlay FIFO."""

    @pytest.fixture(autouse=True)
    def _clean_fullscreen_state(self):
        set_fullscreen(False, None)
        yield
        set_fullscreen(False, None)

    @staticmethod
    def _run(event, sent):
        class OneShotSource:
            def run(self, push, stop):
                push(event)
                stop.set()

        reactor = Reactor(_cfg(), send=sent.append, notify=lambda line: None,
                          listening=lambda: True, clock=FakeClock(), hour=14,
                          fullscreen=lambda: fullscreen_state()[0])
        run_watch(_cfg(), reactor=reactor, sources=[OneShotSource()],
                  send=sent.append)

    def test_entering_fullscreen_sends_the_connector(self):
        sent = []
        self._run({"kind": "fullscreen", "active": True,
                   "output": "DP-1"}, sent)
        assert {"type": "monitor", "monitor": "DP-1"} in sent
        assert fullscreen_state() == (True, "DP-1")

    def test_leaving_fullscreen_sends_restore(self):
        sent = []
        self._run({"kind": "fullscreen", "active": False,
                   "output": "DP-1"}, sent)
        assert {"type": "monitor", "monitor": ""} in sent
        assert fullscreen_state() == (False, None)

    def test_active_without_output_sends_no_monitor_event(self):
        sent = []
        self._run({"kind": "fullscreen", "active": True,
                   "output": None}, sent)
        assert [e for e in sent if e["type"] == "monitor"] == []
        assert fullscreen_state() == (True, None)

    def test_other_events_still_reach_the_reactor(self):
        class TwoEventsSource:
            def run(self, push, stop):
                push({"kind": "fullscreen", "active": True,
                      "output": "DP-1"})
                push({"kind": "command_done"})
                stop.set()

        sent = []
        reactor = Reactor(_cfg(), send=sent.append, notify=lambda line: None,
                          listening=lambda: True, clock=FakeClock(), hour=14)
        run_watch(_cfg(), reactor=reactor, sources=[TwoEventsSource()],
                  send=sent.append)
        assert {"type": "monitor", "monitor": "DP-1"} in sent
        assert {"type": "say"} in [{"type": e["type"]} for e in sent]


# --------------------------------------- R4-1: LLM stall correction

class TestLlmBoundedCall:
    def test_hung_llm_falls_back_within_timeout(self):
        """R4-1: a hung provider must not stall the caller beyond
        llm_timeout; the local line is delivered instead."""
        import time as _time

        gate = threading.Event()

        def hang(prompt):
            gate.wait(30)
            return "tarde"

        r, sent, _ = TestReactor()._reactor(
            llm=True, llm_reply=hang, llm_timeout=0.1)
        started = _time.monotonic()
        try:
            out = r.react("notification")
        finally:
            gate.set()
        elapsed = _time.monotonic() - started
        assert elapsed < 1.0, f"react stalled {elapsed:.2f}s"
        assert out.status == "sent"
        assert out.line and out.line != "tarde"   # local template won

    def test_llm_timeout_is_configurable_and_defaulted(self):
        from ana.react import LLM_REACTION_TIMEOUT

        r, _, _ = TestReactor()._reactor(llm=True,
                                         llm_reply=lambda p: None)
        assert r._llm_timeout == LLM_REACTION_TIMEOUT
        r2, _, _ = TestReactor()._reactor(llm=True,
                                          llm_reply=lambda p: None,
                                          llm_timeout=3)
        assert r2._llm_timeout == 3


class TestWatchNotBlockedByLlm:
    def test_fullscreen_forwarding_proceeds_while_llm_hangs(self):
        """R4-1: line reactions run on a worker when llm is on, so the
        main loop still forwards the monitor re-anchor immediately."""
        gate = threading.Event()
        flags = {"llm_started": threading.Event(),
                 "monitor": threading.Event()}
        sent = []

        def send(event):
            sent.append(event)
            if event.get("type") == "monitor":
                flags["monitor"].set()

        def hang(prompt):
            flags["llm_started"].set()
            gate.wait(30)
            return None

        class ScriptedSource:
            def run(self, push, stop):
                push({"kind": "command_done"})
                if not flags["llm_started"].wait(3):
                    stop.set()
                    return
                push({"kind": "fullscreen", "active": True,
                      "output": "DP-1"})
                if flags["monitor"].wait(3):
                    stop.set()

        cfg = _cfg(llm=True)
        reactor = Reactor(cfg, send=send, notify=lambda line: None,
                          listening=lambda: True, clock=FakeClock(),
                          hour=14, llm_reply=hang, llm_timeout=30)
        try:
            run_watch(cfg, reactor=reactor, sources=[ScriptedSource()])
        finally:
            gate.set()
        monitors = [e for e in sent if e.get("type") == "monitor"]
        assert flags["llm_started"].is_set(), "llm never ran"
        assert monitors and monitors[0]["monitor"] == "DP-1", \
            "monitor event never forwarded while llm hung"

    def test_mood_stays_inline_when_llm_is_on(self):
        """Mood events never queue behind a hung llm reaction."""
        gate = threading.Event()
        sent = []

        def send(event):
            sent.append(event)
            if event.get("type") == "mood" and len(sent) >= 3:
                gate.set()   # second mood (inline) arrived

        def hang(prompt):
            gate.wait(30)
            return None

        class ScriptedSource:
            def run(self, push, stop):
                push({"kind": "command_done"})
                push({"kind": "mood"})
                gate.wait(3)
                stop.set()

        cfg = _cfg(llm=True)
        reactor = Reactor(cfg, send=send, notify=lambda line: None,
                          listening=lambda: True, clock=FakeClock(),
                          hour=14, llm_reply=hang, llm_timeout=30)
        try:
            run_watch(cfg, reactor=reactor, sources=[ScriptedSource()])
        finally:
            gate.set()
        moods = [e for e in sent if e.get("type") == "mood"]
        assert moods, "inline mood never sent while llm hung"
