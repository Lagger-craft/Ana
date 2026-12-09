"""Bridge to the iNiR shell mascot: show Ana's lines on her.

When Ana replies (REPL, TUI, `ana talk`, reactions), the line also
goes to iNiR's mascot via ``inir mascot appearWithLine <pose> <edge>
<line>`` — so answers are visible even when the waifu overlay is not
running (or only shows its placeholder card).

Fail-silent by design: no ``inir`` binary, a disabled mascot
(``mascot.enable`` is off by default in iNiR Settings › Mascot), a
missing session bus or a slow shell all just mean "no mascot line".
Set ``ANA_MASCOT=0`` to opt out entirely.

Poses come from the iNiR catalog (assets/images/mascot/manifest.json);
``ai-oracle`` is the catalog pose for assistant/AI lines.
"""

from __future__ import annotations

import os
import shutil
import subprocess

__all__ = ["mascot_say", "DEFAULT_POSE", "DEFAULT_EDGE", "MAX_LINE"]

DEFAULT_POSE = "ai-oracle"
DEFAULT_EDGE = "right"
MAX_LINE = 200          # a speech bubble, not a wall of text
_TIMEOUT = 3.0


def mascot_say(line: str, pose: str = DEFAULT_POSE,
               edge: str = DEFAULT_EDGE) -> bool:
    """Show ``line`` on the iNiR mascot; True when the call was sent.

    Never raises: the mascot is a nicety, so every failure mode
    (no binary, no bus, timeout, non-zero exit) degrades to False.
    """
    if os.environ.get("ANA_MASCOT", "").strip() == "0":
        return False
    if not shutil.which("inir"):
        return False
    text = (line or "").strip()
    if not text:
        return False
    if len(text) > MAX_LINE:
        text = text[:MAX_LINE].rstrip() + "…"
    try:
        result = subprocess.run(
            ["inir", "mascot", "appearWithLine", pose, edge, text],
            timeout=_TIMEOUT, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, check=False)
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0
