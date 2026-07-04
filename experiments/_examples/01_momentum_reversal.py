"""Example 01 — 20 日反转因子。

逻辑：
  1. 算 20 日累计收益
  2. 跨截面 rank（每天在股票间排名）
  3. 取负 → 押注"过去跌的多、接下来涨"

输出：宽表因子 (date × symbol)，值越大越看好。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.mining.controllib import (
    long_to_wide, cs_rank, build_forward_returns,
)
from analysis_v2.mining.plugin import register_plugin


@register_plugin(
    "ex_momentum_reversal_20d",
    direction="00_examples",
    description="20 日反转：押注过去 20 日跑输的股票",
    lookback=20,
    skip_days=1,        # 跳过最近 1 日（避免反转）
)
def produce(panel, lookback: int = 20, skip_days: int = 1):
    """20 日反转因子。

    Args:
        panel: PanelContextView
        lookback: 回看窗口（默认 20）
        skip_days: 跳过最近 N 日（默认 1，避免 microstructure noise）
    """
    close = panel.column_wide("close")
    if close is None or close.empty:
        return None

    # N 日累计收益（pct_change + shift 跳过最近 N 日）
    cum_ret = close.pct_change(periods=lookback).shift(skip_days)

    # 跨截面 rank（每天在所有股票间排名）
    ranked = cs_rank(cum_ret)

    # 取负：过去跌得越多（rank 越低），反转后越看好
    factor = -ranked

    # 最后 skip_days + lookback 行 NaN 是预期的（需要历史数据）
    return factor


@register_plugin(
    "ex_momentum_reversal_combo",
    direction="00_examples",
    description="5/20/60 日反转组合（多周期平均）",
    windows=(5, 20, 60),
    skip_days=1,
)
def produce_combo(panel, windows=(5, 20, 60), skip_days: int = 1):
    """多周期反转平均。"""
    close = panel.column_wide("close")
    if close is None or close.empty:
        return None

    parts = []
    for w in windows:
        r = close.pct_change(periods=w).shift(skip_days)
        parts.append(cs_rank(r))
    factor = -sum(parts) / len(parts)
    return factor
