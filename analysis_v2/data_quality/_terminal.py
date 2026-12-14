"""Shared terminal ANSI coloring helper for data_quality modules."""

from __future__ import annotations

_COLOR_CODES: dict[str, str] = {
    "red": "31",
    "green": "32",
    "yellow": "33",
    "blue": "34",
    "magenta": "35",
    "cyan": "36",
    "bold": "1",
}


def colorize(val: str, color: str) -> str:
    """Wrap *val* in ANSI color escape sequence with proper reset."""
    code = _COLOR_CODES.get(color, "0")
    return f"\033[{code}m{val}\033[0m"
