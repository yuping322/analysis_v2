"""
Pure CLI formatting utilities — safe for core/ (no upper-layer deps).

For factor-aware output functions (_to_json, _to_human, list_available_factors,
read_cached_factors, list_categories, read_single_factor, read_factors_by_api,
get_cache_status, read_cached_range),
use ``from analysis_v2.cli_commands._shared import ...`` instead.
"""

from __future__ import annotations

import unicodedata
from typing import Any

import pandas as pd


def _ensure_str(v: Any) -> str:
    if isinstance(v, str):
        return v
    if isinstance(v, tuple):
        return ", ".join(str(x) for x in v)
    return str(v)


def _display_width(s: Any) -> int:
    text = _ensure_str(s)
    width = 0
    for ch in text:
        try:
            if unicodedata.east_asian_width(ch) in ("F", "W", "A"):
                width += 2
            else:
                width += 1
        except (TypeError, ValueError):
            width += 1
    return width


def _print_table(df: pd.DataFrame) -> None:
    cols = [_ensure_str(c) for c in df.columns]
    col_widths = [_display_width(c) for c in cols]
    rows = [[_ensure_str(v) for v in row] for row in df.values]
    for row in rows:
        for i, cell in enumerate(row):
            w = _display_width(cell)
            col_widths[i] = max(col_widths[i], w)

    def _pad(s: str, width: int) -> str:
        text = _ensure_str(s)
        dw = _display_width(text)
        return text + " " * max(0, width - dw)

    header = "  ".join(_pad(cols[i], col_widths[i]) for i in range(len(cols)))
    print(header)
    print("  ".join("-" * col_widths[i] for i in range(len(cols))))
    for row in rows:
        print("  ".join(_pad(row[i], col_widths[i]) for i in range(len(cols))))
