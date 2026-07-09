"""Strategy #10: 穿越牛熊——极简三轮筛选 (Three-Round Screening).

Source: JoinQuant #43194 (侧耳闻鹿鸣)
  Sharpe 3.59, MaxDD 9.3%.

Pipeline:
  Round 1: 000985.XSHG (中证全指), filter ROE > 4
  Round 2: Sort by PB, keep top 100 (lowest PB = cheapest)
  Round 3: Sort by inc_net_profit_year_on_year, keep bottom 50 (ascending → highest growth)
  Dip filter: MA20 < MA200 → buy pullbacks
  Weekly rebalance (Monday), equal-weight

This is a pure-screening (not factor-weighted) strategy.
It implements BaseStrategy from analysis_v2.backtesting.strategies.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.backtesting.strategies.base import BaseStrategy

logger = logging.getLogger(__name__)


# ═════════════════════════════════════════════════════════════════════════
# Pure Functions (testable, no side effects)
# ═════════════════════════════════════════════════════════════════════════


def three_round_screen(
    roe_series: pd.Series,
    pb_series: pd.Series,
    profit_growth_series: pd.Series,
    roe_min: float = 4.0,
    pb_top_n: int = 100,
    growth_top_n: int = 50,
) -> pd.Index:
    """Apply the 3-round screening and return selected stock indices.

    Parameters
    ----------
    roe_series : pd.Series
        ROE values, index = stock identifiers.
    pb_series : pd.Series
        PB ratio values, index = stock identifiers.
    profit_growth_series : pd.Series
        Net profit YoY growth, index = stock identifiers.
    roe_min : float, default=4.0
        Minimum ROE threshold (Round 1).
    pb_top_n : int, default=100
        Keep top-N lowest PB (Round 2).
    growth_top_n : int, default=50
        Keep top-N highest profit growth after ascending sort (Round 3).

    Returns
    -------
    pd.Index
        Selected stock identifiers.
    """
    idx_common = roe_series.index.intersection(pb_series.index).intersection(
        profit_growth_series.index
    )
    if len(idx_common) == 0:
        return pd.Index([])

    roe = roe_series.loc[idx_common]
    pb = pb_series.loc[idx_common]
    growth = profit_growth_series.loc[idx_common]

    # Round 1: ROE > min
    mask_roe = roe > roe_min
    candidates = idx_common[mask_roe]
    if len(candidates) == 0:
        return pd.Index([])

    # Round 2: Sort by PB ascending, keep top N
    pb_candidates = pb.loc[candidates].sort_values()
    top_pb = pb_candidates.index[:pb_top_n]
    if len(top_pb) == 0:
        return pd.Index([])

    # Round 3: Sort by profit growth ascending, keep top N
    # Ascending sort means highest growth ends at the bottom
    growth_candidates = growth.loc[top_pb].sort_values()
    selected = growth_candidates.index[-growth_top_n:]
    return selected


def ma_dip_signal(
    close_panel: pd.DataFrame,
    short_window: int = 20,
    long_window: int = 200,
) -> pd.Series:
    """Return True where MA(short) < MA(long) — dip buy signal.

    Parameters
    ----------
    close_panel : pd.DataFrame
        Close prices, shape (n_dates, n_symbols).
    short_window : int, default=20
        Short MA window.
    long_window : int, default=200
        Long MA window.

    Returns
    -------
    pd.Series
        Boolean Series, True = MA20 < MA200 (buy dip signal).
    """
    if close_panel.shape[0] < long_window:
        return pd.Series(False, index=close_panel.columns)

    ma_short = close_panel.iloc[-short_window:].mean(axis=0)  # type: ignore[arg-type]
    ma_long = close_panel.iloc[-long_window:].mean(axis=0)  # type: ignore[arg-type]
    return ma_short < ma_long


def three_round_composite(
    roe: pd.Series,
    pb: pd.Series,
    profit_growth: pd.Series,
    close_panel: pd.DataFrame,
    roe_min: float = 4.0,
    pb_top_n: int = 100,
    growth_top_n: int = 50,
    short_window: int = 20,
    long_window: int = 200,
) -> pd.Index:
    """Full pipeline: 3-round screen + MA dip filter.

    Returns stock identifiers that pass all filters.
    """
    selected = three_round_screen(
        roe,
        pb,
        profit_growth,
        roe_min=roe_min,
        pb_top_n=pb_top_n,
        growth_top_n=growth_top_n,
    )
    if len(selected) == 0:
        return pd.Index([])

    close_sub = close_panel[close_panel.columns.intersection(selected)]
    if close_sub.shape[1] == 0:
        return selected

    dip = ma_dip_signal(close_sub, short_window, long_window)
    dip_stocks = dip[dip].index
    return selected.intersection(dip_stocks)


# ═════════════════════════════════════════════════════════════════════════
# BaseStrategy subclass
# ═════════════════════════════════════════════════════════════════════════


class Strat10_ThreeRound_Screen(BaseStrategy):
    """穿越牛熊——极简三轮筛选 (Three-Round Screening).

    Strategy #10 migrated from JoinQuant.

    3-round fundamental screen + MA20<MA200 dip filter:
      1. ROE > 4
      2. Keep bottom-100 by PB (cheapest)
      3. Keep bottom-50 by profit growth (highest growth)
      4. MA20 < MA200 (buy dips / pullbacks)
      5. Equal-weight, weekly rebalance

    Tags: value, screening, dip-buying, baseline
    """

    name: str = "Strat10_ThreeRound_Screen"
    version: str = "1.0.0"
    author: str = "JQ/侧耳闻鹿鸣 → analysis_v2"
    description: str = (
        "穿越牛熊三轮筛选: ROE>4 → PB最低100 → "
        "利润增长最高50 → MA20<MA200均线过滤 → 等权周频调仓"
    )
    tags: list[str] = ["value", "screening", "dip-buying", "baseline"]

    required_config_keys: list[str] = [
        "roe_min",
        "pb_top_n",
        "growth_top_n",
        "short_window",
        "long_window",
    ]

    def __init__(
        self,
        roe_min: float = 4.0,
        pb_top_n: int = 100,
        growth_top_n: int = 50,
        short_window: int = 20,
        long_window: int = 200,
    ):
        self.roe_min = roe_min
        self.pb_top_n = pb_top_n
        self.growth_top_n = growth_top_n
        self.short_window = short_window
        self.long_window = long_window

        self._config: dict[str, Any] = {}

    def on_init(self, config: dict) -> None:
        self._config = config
        for key in self.required_config_keys:
            if key in config:
                setattr(self, key, config[key])

    def generate_signals(self, factor: pd.Series, **kwargs) -> pd.Series:
        """3-round screen + MA dip filter packaged as signal generation.

        Requires kwargs:
          roe, pb, profit_growth: pd.Series for screening.
          close_panel: pd.DataFrame (date × symbol) for MA dip filter.

        Returns pd.Series with 1=selected, 0=not.
        """
        roe = kwargs.get("roe")
        pb = kwargs.get("pb")
        profit_growth = kwargs.get("profit_growth")
        close_panel = kwargs.get("close_panel")

        if roe is None or pb is None or profit_growth is None:
            logger.warning("Missing roe/pb/profit_growth kwargs, returning zeros")
            return pd.Series(0, index=factor.index)

        selected = (
            three_round_composite(
                roe,
                pb,
                profit_growth,
                close_panel,
                roe_min=self.roe_min,
                pb_top_n=self.pb_top_n,
                growth_top_n=self.growth_top_n,
                short_window=self.short_window,
                long_window=self.long_window,
            )
            if close_panel is not None
            else three_round_screen(
                roe,
                pb,
                profit_growth,
                roe_min=self.roe_min,
                pb_top_n=self.pb_top_n,
                growth_top_n=self.growth_top_n,
            )
        )

        return pd.Series(
            {idx: 1 if idx in selected else 0 for idx in factor.index},
        )

    def get_weights(self, signals: pd.Series, **kwargs) -> pd.Series:
        """Equal-weight all selected stocks."""
        selected = signals[signals > 0]
        if selected.empty:
            return pd.Series(0.0, index=signals.index)
        w = 1.0 / len(selected)
        weights = pd.Series(0.0, index=signals.index)
        weights[selected.index] = w
        return weights


__all__ = [
    "Strat10_ThreeRound_Screen",
    "ma_dip_signal",
    "three_round_composite",
    "three_round_screen",
]
