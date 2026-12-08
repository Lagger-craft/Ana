"""Reacciones de Ana: moods, líneas y quiet hours.

Módulo puro: solo decide textos y horarios. No escribe en el FIFO, no
llama a CLI, no lanza subprocess y no toca ningún archivo.
"""

import random
import re
from datetime import datetime

MOODS = ("neutral", "happy", "curious", "alert", "sleepy")

KINDS = (
    "notification",
    "battery_low",
    "battery_ac",
    "command_done",
    "generic",
)

# Escala de jitter: alert queda fuera (solo llega desde un evento explícito).
_STEPS = ("sleepy", "neutral", "happy", "curious")
_JITTER = 0.2

_LINES = {
    "notification": (
        "Tenés una notificación nueva.",
        "Llegó un aviso, mirá por ahí.",
        "Hay algo nuevo en el escritorio.",
    ),
    "battery_low": (
        "La batería está en {pct}%. ¿La enchufás?",
        "Quedan {pct}% de batería. Conviene enchufarla.",
        "Estoy en {pct}% de batería y necesito corriente.",
    ),
    "battery_ac": (
        "Ya estoy enchufada, respiro tranquila.",
        "Volvió la corriente, estoy cargando.",
        "Listo, tengo energía de nuevo.",
    ),
    "command_done": (
        "Listo, terminé.",
        "Hecho, ya podés seguir.",
        "Terminó el comando, todo bien.",
    ),
    "generic": (
        "Te escucho.",
        "¿Qué me decís?",
        "Estoy acá, ¿qué hay?",
    ),
}

_QUIET_RE = re.compile(r"(\d{1,2}):(\d{2})-(\d{1,2}):(\d{2})")
_QUIET_HELP = (
    "quiet_hours inválido: usá H:MM-HH:MM en 24 horas, "
    "por ejemplo '22:00-08:00' (horas 0-23, minutos 0-59)"
)


def _local_hour() -> int:
    """Hora local del momento, sin depender de la config ni del reloj global."""
    return datetime.now().hour


def base_mood(hour: int) -> str:
    """Estado basal según la franja horaria (0-23)."""
    if 0 <= hour <= 5 or 22 <= hour <= 23:
        return "sleepy"
    if 6 <= hour <= 11:
        return "curious"
    if 12 <= hour <= 17:
        return "happy"
    return "neutral"  # 18-21


def pick_mood(hour: int | None = None) -> str:
    """Mood basal con un 20% de probabilidad de subir un paso."""
    selected = base_mood(hour or _local_hour())
    if random.random() < _JITTER and selected in _STEPS:
        index = _STEPS.index(selected)
        return _STEPS[min(index + 1, len(_STEPS) - 1)]
    return selected


def pick_reaction(kind: str, hour: int | None = None) -> tuple[str, str]:
    """Devuelve (mood, línea) para un tipo de evento conocido."""
    variants = _LINES.get(kind)
    if variants is None:
        known = ", ".join(KINDS)
        raise ValueError(f"kind desconocido {kind!r}; conocidos: {known}")
    return pick_mood(hour), random.choice(variants)


def battery_low_line(pct: int) -> str:
    """Llena el placeholder {pct} de una línea de batería baja."""
    return random.choice(_LINES["battery_low"]).format(pct=pct)


def parse_quiet(spec: str) -> tuple[int, int]:
    """Convierte '22:00-08:00' en (22, 8); '' significa sin silencio."""
    if spec == "":
        return (0, 0)
    match = _QUIET_RE.fullmatch(spec)
    if match is None:
        raise ValueError(_QUIET_HELP)
    start_h, start_m, end_h, end_m = (int(group) for group in match.groups())
    if not (0 <= start_h <= 23 and 0 <= end_h <= 23
            and 0 <= start_m <= 59 and 0 <= end_m <= 59):
        raise ValueError(_QUIET_HELP)
    return (start_h, end_h)


def quiet_now(now_hour: int, quiet: tuple[int, int]) -> bool:
    """¿Está ahora dentro de la ventana, con cruce de medianoche?"""
    start, end = quiet
    if start == 0 and end == 0:
        return False
    if start < end:
        return start <= now_hour < end
    return now_hour >= start or now_hour < end
