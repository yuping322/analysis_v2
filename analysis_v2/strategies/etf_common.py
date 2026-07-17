"""Shared building blocks for the ETF rotation strategy family.

Single home for the pieces that etf_kalman_rotation / etf_rotation_rsrs /
etf_momentum_gated each used to re-implement inline:

  - ``DEFAULT_ETF_UNIVERSE``  — the canonical 8-ETF rotation pool
  - ``trailing_momentum``     — last/first trailing-window ratio momentum
  - ``top_n_symbols``         — deterministic top-N selection (stable sort)

Per the reuse plan (docs/refactor/strategy_reuse_execution_plan.md), new
ETF strategies compose these primitives instead of re-implementing them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ── Canonical 8-ETF rotation universe (symbol -> display name) ─────────
DEFAULT_ETF_UNIVERSE: dict[str, str] = {
    "510300.SH": "沪深300ETF",
    "510500.SH": "中证500ETF",
    "512100.SH": "中证1000ETF",
    "159915.SZ": "创业板ETF",
    "588000.SH": "科创50ETF",
    "512010.SH": "医药ETF",
    "510150.SH": "消费ETF",
    "516160.SH": "新能源ETF",
}


def trailing_momentum(
    close: pd.DataFrame,
    window: int,
    symbols: pd.Index | list[str] | None = None,
    *,
    require_full_window: bool = False,
) -> pd.Series:
    """Per-symbol trailing momentum: ``close[-1] / close[-(window+1)] - 1``.

    Uses the trailing ``window + 1`` bars; ±inf (zero/invalid base price)
    becomes NaN so it never wins a ranking.

    Args:
        close: date × symbol close panel.
        window: momentum lookback in bars.
        symbols: optional universe restriction (reindexed, missing = NaN).
        require_full_window: if True, return an empty Series when fewer
            than ``window + 1`` bars are available (strict variant);
            otherwise compute over whatever trailing history exists.
    """
    if close is None or close.empty:
        return pd.Series(dtype=float)
    panel = close.reindex(columns=pd.Index(symbols)) if symbols is not None else close
    if require_full_window and len(panel) < window + 1:
        return pd.Series(dtype=float)
    recent = panel.tail(window + 1)
    if recent.empty:
        return pd.Series(np.nan, index=panel.columns, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        mom = (recent.iloc[-1] / recent.iloc[0] - 1.0).replace(
            [np.inf, -np.inf], np.nan
        )
    return mom


def top_n_symbols(scores: pd.Series, n: int) -> pd.Index:
    """Top-N symbols by score, descending, deterministic tie-break.

    Stable sort keeps the earlier symbol on ties, so repeated runs (and
    universe orderings) select identically.
    """
    n = min(int(n), len(scores))
    if n <= 0:
        return pd.Index([])
    sorted_idx = scores.sort_values(ascending=False, kind="stable").index
    return pd.Index(sorted_idx[:n])


__all__ = [
    "DEFAULT_ETF_UNIVERSE",
    "top_n_symbols",
    "trailing_momentum",
]
