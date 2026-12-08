"""S3: catálogo de moods, líneas y quiet hours (módulo puro).

Las líneas van a TTS y a un subtítulo: se comprueba que sean habla llana,
sin emoji, markdown ni saltos de línea.
"""

import ast
import inspect
import unicodedata

import pytest

from ana import mood
from ana.mood import (
    MOODS,
    base_mood,
    battery_low_line,
    parse_quiet,
    pick_mood,
    pick_reaction,
    quiet_now,
)

KINDS = (
    "notification",
    "battery_low",
    "battery_ac",
    "command_done",
    "generic",
)

MARKDOWN = "*_`#[]<>|~\\"


def assert_plain_line(line):
    """Una línea apta para Piper y para el label del overlay."""
    assert isinstance(line, str)
    assert line
    assert line.strip() == line
    assert "\n" not in line and "\r" not in line
    assert not any(char in MARKDOWN for char in line)
    # Los emoji son símbolos (So/Sk); las letras con acento no lo son.
    assert not any(unicodedata.category(char) in ("So", "Sk") for char in line)


class TestCatalogue:
    def test_moods_are_exactly_the_overlay_set(self):
        assert MOODS == ("neutral", "happy", "curious", "alert", "sleepy")

    @pytest.mark.parametrize(
        "hour,expected",
        [
            (0, "sleepy"),
            (5, "sleepy"),
            (6, "curious"),
            (11, "curious"),
            (12, "happy"),
            (17, "happy"),
            (18, "neutral"),
            (21, "neutral"),
            (22, "sleepy"),
            (23, "sleepy"),
        ],
    )
    def test_hour_boundaries(self, hour, expected):
        assert base_mood(hour) == expected

    def test_all_24_hours_are_covered(self):
        expected = {**dict.fromkeys(range(0, 6), "sleepy"),
                    **dict.fromkeys(range(6, 12), "curious"),
                    **dict.fromkeys(range(12, 18), "happy"),
                    **dict.fromkeys(range(18, 22), "neutral"),
                    **dict.fromkeys(range(22, 24), "sleepy")}
        assert {hour: base_mood(hour) for hour in range(24)} == expected


class TestPickMood:
    def test_without_jitter_matches_base_for_every_hour(self, monkeypatch):
        monkeypatch.setattr(mood.random, "random", lambda: 0.99)
        # hour=0 es falsy: el módulo consulta la hora local en ese caso.
        monkeypatch.setattr(mood, "_local_hour", lambda: 0)
        for hour in range(24):
            assert pick_mood(hour) == base_mood(hour)

    def test_jitter_steps_up_exactly_one_place(self, monkeypatch):
        monkeypatch.setattr(mood.random, "random", lambda: 0.0)
        monkeypatch.setattr(mood, "_local_hour", lambda: 0)
        step_up = {"sleepy": "neutral", "neutral": "happy",
                   "happy": "curious", "curious": "curious"}
        for hour in range(24):
            assert pick_mood(hour) == step_up[base_mood(hour)]

    def test_jitter_threshold_is_20_percent(self, monkeypatch):
        seen = []
        for value in (0.199, 0.2, 0.8):
            monkeypatch.setattr(mood.random, "random", lambda value=value: value)
            # 12 = happy; con jitter sube a curious.
            seen.append(pick_mood(12))
        assert seen == ["curious", "happy", "happy"]

    def test_jitter_never_produces_alert(self, monkeypatch):
        monkeypatch.setattr(mood.random, "random", lambda: 0.0)
        monkeypatch.setattr(mood, "_local_hour", lambda: 0)
        assert all(pick_mood(hour) != "alert" for hour in range(24))
        assert all(pick_mood(hour) in MOODS for hour in range(24))

    def test_none_hour_uses_current_local_hour(self, monkeypatch):
        monkeypatch.setattr(mood.random, "random", lambda: 0.9)
        monkeypatch.setattr(mood, "_local_hour", lambda: 3)
        assert pick_mood() == "sleepy"


class TestPickReaction:
    @pytest.mark.parametrize("kind", KINDS)
    def test_kind_returns_known_mood_and_plain_line(self, kind):
        for hour in (0, 6, 12, 18, 22):
            selected_mood, line = pick_reaction(kind, hour)
            assert selected_mood in MOODS
            assert_plain_line(line)

    @pytest.mark.parametrize("kind", KINDS)
    def test_each_kind_has_at_least_two_variants(self, kind):
        lines = {pick_reaction(kind, 12)[1] for _ in range(80)}
        assert len(lines) >= 2

    def test_battery_low_lines_keep_the_placeholder_for_the_caller(self):
        lines = {pick_reaction("battery_low", 12)[1] for _ in range(60)}
        assert lines
        assert all("{pct}" in line for line in lines)

    def test_mood_comes_from_pick_mood(self, monkeypatch):
        monkeypatch.setattr(mood.random, "random", lambda: 0.9)
        assert all(pick_reaction(kind, 12)[0] == "happy" for kind in KINDS)
        monkeypatch.setattr(mood.random, "random", lambda: 0.0)
        assert all(pick_reaction(kind, 12)[0] == "curious" for kind in KINDS)

    def test_generic_reaction_is_a_short_line(self):
        for _ in range(50):
            _, line = pick_reaction("generic", 12)
            assert len(line) <= 72

    @pytest.mark.parametrize("kind", ["", "explosion", "BATTERY_LOW"])
    def test_unknown_kind_names_the_known_kinds(self, kind):
        with pytest.raises(ValueError) as excinfo:
            pick_reaction(kind)
        message = str(excinfo.value)
        assert all(name in message for name in KINDS)


class TestBatteryLowLine:
    @pytest.mark.parametrize("pct", [0, 1, 12, 15, 99, 100])
    def test_fills_pct_and_nothing_else(self, pct, monkeypatch):
        monkeypatch.setattr(mood.random, "choice", lambda variants: variants[0])
        line = battery_low_line(pct)
        assert line == f"La batería está en {pct}%. ¿La enchufás?"
        assert_plain_line(line)

    def test_every_variant_renders_the_number(self):
        for pct in (7, 12, 15):
            lines = {battery_low_line(pct) for _ in range(60)}
            assert len(lines) >= 2
            assert all(f"{pct}%" in line and "{pct}" not in line
                       for line in lines)


class TestParseQuiet:
    @pytest.mark.parametrize(
        "spec,expected",
        [
            ("", (0, 0)),
            ("22:00-08:00", (22, 8)),
            ("9:00-17:30", (9, 17)),
            ("00:00-23:59", (0, 23)),
            ("23:59-00:01", (23, 0)),
        ],
    )
    def test_valid_specs(self, spec, expected):
        assert parse_quiet(spec) == expected

    @pytest.mark.parametrize(
        "spec",
        [
            "22-08",
            "25:00-08:00",
            "22:60-08:00",
            "22:00-24:00",
            "22:00-08:60",
            "22:0-08:00",
            "22:00-8:0",
            "22:00 - 08:00",
            "22:00--08:00",
            "22:00-08:00-extra",
            "basura",
            "-",
        ],
    )
    def test_invalid_specs_explain_the_format(self, spec):
        with pytest.raises(ValueError) as excinfo:
            parse_quiet(spec)
        message = str(excinfo.value)
        assert "22:00-08:00" in message
        assert "H:MM" in message
        assert "0-23" in message and "0-59" in message


class TestQuietNow:
    @pytest.mark.parametrize("hour", [0, 3, 12, 23])
    def test_zero_pair_is_always_off(self, hour):
        assert quiet_now(hour, (0, 0)) is False

    @pytest.mark.parametrize(
        "hour,expected",
        [
            (21, False),
            (22, True),
            (23, True),
            (0, True),
            (3, True),
            (7, True),
            (8, False),
            (12, False),
        ],
    )
    def test_wrap_around_midnight(self, hour, expected):
        assert quiet_now(hour, (22, 8)) is expected

    @pytest.mark.parametrize(
        "hour,expected",
        [(8, False), (9, True), (16, True), (17, False), (23, False)],
    )
    def test_same_day_window(self, hour, expected):
        assert quiet_now(hour, (9, 17)) is expected


class TestPurity:
    def test_only_stdlib_imports_and_no_io_calls(self):
        source = inspect.getsource(mood)
        tree = ast.parse(source)
        imported = set()
        called = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                called.add(node.func.id)
        assert imported <= {"random", "re", "time", "datetime"}
        assert not called & {"open", "print", "input", "exec", "eval"}
