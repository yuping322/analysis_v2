"""Shared market regime gate primitive.

Extracted from ``IndustryRotationV1._check_market_gate`` so the v2 research
backtest engine (``docs/research/industry_rotation_research/01_industry_rotation_v2.py``)
and the strategy class can use identical logic without drift.

The gate uses two cross-sectional indicators from a close price panel:
  1. Breadth: trailing ``breadth_window``-day average of daily advance ratio.
     Below ``breadth_threshold`` (default 0.25) → market panic → gate closed.
  2. Vol spike: current day's cross-sectional return std vs its
     ``vol_window``-day rolling mean. Above ``vol_spike_multiple`` (default 2.5x)
     → market panic → gate closed.

Both indicators must be normal for the gate to be open (``is_safe=True``).
"""
from __future__ import annotations

import pandas as pd

# ── Defaults (mirror IndustryRotationV1 class constants) ──
DEFAULT_BREADTH_THRESHOLD: float = 0.25
DEFAULT_VOL_SPIKE_MULTIPLE: float = 2.5
DEFAULT_BREADTH_WINDOW: int = 5
DEFAULT_VOL_WINDOW: int = 60


def check_market_gate(
    close_panel: pd.DataFrame,
    date_idx: int,
    *,
    breadth_threshold: float = DEFAULT_BREADTH_THRESHOLD,
    vol_spike_multiple: float = DEFAULT_VOL_SPIKE_MULTIPLE,
    breadth_window: int = DEFAULT_BREADTH_WINDOW,
    vol_window: int = DEFAULT_VOL_WINDOW,
) -> tuple[bool, dict[str, float]]:
    """Check whether the market is safe to trade on the bar at ``date_idx``.

    Args:
        close_panel: Date-indexed DataFrame of close prices (rows=dates, cols=symbols).
        date_idx: Integer position (positional index) of the bar to evaluate.
        breadth_threshold: Below this advance ratio, breadth gate closes (default 0.25).
        vol_spike_multiple: Above this multiple of rolling mean, vol gate closes (default 2.5).
        breadth_window: Trailing window in trading days for breadth calc (default 5).
        vol_window: Rolling window in trading days for vol baseline (default 60).

    Returns:
        (is_safe, info_dict) where info_dict contains ``"breadth"`` (float in [0,1])
        and ``"vol_ratio"`` (float >= 0).

        is_safe=True when both indicators are normal; False when either signals panic.
        For insufficient history (``date_idx < max(breadth_window, vol_window)`` or
        short slice), returns ``is_safe=True`` with neutral ``breadth=1.0`` and
        ``vol_ratio=0.0`` so the gate does not artificially fire during warmup.
    """
    min_len = max(breadth_window, vol_window)
    if date_idx < min_len:
        return True, {"breadth": 1.0, "vol_ratio": 0.0}

    slice_data = close_panel.iloc[: date_idx + 1]
    if len(slice_data) < min_len:
        return True, {"breadth": 1.0, "vol_ratio": 0.0}

    daily_ret = slice_data.pct_change(fill_method=None).iloc[1:]
    if len(daily_ret) < 2:
        return True, {"breadth": 1.0, "vol_ratio": 0.0}

    # ── Breadth indicator ──
    advance_ratio = (daily_ret > 0).sum(axis=1) / daily_ret.shape[1]
    breadth_val = advance_ratio.tail(breadth_window).mean()

    # ── Vol spike indicator ──
    cs_std = daily_ret.std(axis=1)
    if len(cs_std) >= vol_window + 1:
        cs_std_roll = cs_std.rolling(vol_window, min_periods=vol_window).mean()
        current_std = cs_std.iloc[-1]
        baseline_std = cs_std_roll.iloc[-1]
        if baseline_std > 1e-10:
            vol_ratio = current_std / baseline_std
        else:
            vol_ratio = 1.0
    else:
        vol_ratio = 1.0

    _safe = (breadth_val >= breadth_threshold) and (
        vol_ratio <= vol_spike_multiple
    )
    return bool(_safe), {"breadth": float(breadth_val), "vol_ratio": float(vol_ratio)}
