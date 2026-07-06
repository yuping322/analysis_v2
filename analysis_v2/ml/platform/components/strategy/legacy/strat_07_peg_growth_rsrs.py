from __future__ import annotations

from scipy import stats

import numpy as np
import pandas as pd

from analysis_v2.backtesting.strategies.base import BaseStrategy


def peg_composite_screen(
    profit_growth_series: pd.Series,
    peg_series: pd.Series,
    market_cap_series: pd.Series,
    growth_pct: float = 0.1,
    peg_pct: float = 0.5,
) -> pd.Index:
    """Composite screen: growth → PEG → small cap.

    Step 1: Keep top `growth_pct` by net_profit_growth_rate (descending)
    Step 2: From survivors, keep bottom `peg_pct` by PEG (ascending — low PEG)
    Step 3: From survivors, pick smallest cap (ascending market_cap)

    Returns index of surviving symbols.
    """
    common = profit_growth_series.index.intersection(peg_series.index).intersection(
        market_cap_series.index
    )
    if len(common) == 0:
        return pd.Index([])

    growth = profit_growth_series[common].dropna()
    growth_top = growth.nlargest(int(len(growth) * growth_pct)).index

    survivors = growth_top.intersection(peg_series.dropna().index)
    if len(survivors) == 0:
        return pd.Index([])

    peg = peg_series[survivors].dropna()
    peg_top = peg.nsmallest(int(len(peg) * peg_pct)).index

    survivors = peg_top.intersection(market_cap_series.dropna().index)
    if len(survivors) == 0:
        return pd.Index([])

    mcap = market_cap_series[survivors].dropna()
    return mcap.sort_values().index


def rsrs_timing_signal(
    high: pd.Series,
    low: pd.Series,
    slope_series: list[float] | None = None,
    window: int = 18,
    norm_window: int = 600,
    score_threshold: float = 0.7,
) -> tuple[str, float]:
    """Compute RSRS timing signal.

    Returns ("BUY"|"SELL"|"KEEP", rsrs_score).
    """
    if len(high) < window or len(low) < window:
        return "KEEP", 0.0

    high_w = high.iloc[-window:].values.astype(float)
    low_w = low.iloc[-window:].values.astype(float)

    if np.std(high_w) < 1e-10 or np.std(low_w) < 1e-10:
        return "KEEP", 0.0

    slope, _intercept, r_value, _p, _std = stats.linregress(low_w, high_w)
    r2 = r_value**2

    if slope_series is not None:
        slope_series.append(slope)
        recent = slope_series[-norm_window:]
        if len(recent) >= 2:
            zscore = (slope - np.mean(recent)) / np.std(recent)
        else:
            zscore = 0.0
    else:
        zscore = 0.0

    rsrs_score = r2 * zscore
    if rsrs_score > score_threshold:
        return "BUY", rsrs_score
    if rsrs_score < -score_threshold:
        return "SELL", rsrs_score
    return "KEEP", rsrs_score


class Strat07_PEG_Growth_RSRS(BaseStrategy):
    """Strategy #7: PEG + Growth + Small Cap + RSRS Timing.

    Screen chain: growth top 10% → PEG bottom 50% → smallest cap
    Timing: RSRS (Resistance Support Relative Strength) on HS300 index
    Rebalance: daily, max 4 stocks
    """

    name = "Strat07_PEG_Growth_RSRS"
    version = "1.0.0"
    description = "PEG + Growth + Small Cap + RSRS Timing"
    tags = ["peg", "growth", "small-cap", "rsrs"]

    def __init__(
        self,
        top_n: int = 4,
        growth_pct: float = 0.1,
        peg_pct: float = 0.5,
        rsrs_window: int = 18,
        rsrs_norm_window: int = 600,
        rsrs_threshold: float = 0.7,
    ):
        self.top_n = top_n
        self.growth_pct = growth_pct
        self.peg_pct = peg_pct
        self.rsrs_window = rsrs_window
        self.rsrs_norm_window = rsrs_norm_window
        self.rsrs_threshold = rsrs_threshold
        self._slope_series: list[float] = []

    def generate_signals(self, factor: pd.Series, **kwargs) -> pd.Series:
        """Generate signals using PEG + growth + small cap composite screen.

        Args:
            factor: unused (signals are from composite screen)
            **kwargs: must include:
                - profit_growth: Series of net_profit_growth_rate
                - peg: Series of PEG values
                - mcap: Series of market_cap values
                - high: Series (index) of index high prices (for RSRS)
                - low: Series (index) of index low prices (for RSRS)
        """
        profit_growth = kwargs.get("profit_growth")
        peg = kwargs.get("peg")
        mcap = kwargs.get("mcap")
        high = kwargs.get("high")
        low = kwargs.get("low")

        if profit_growth is None or peg is None or mcap is None:
            return pd.Series(0, index=factor.index)

        selected = peg_composite_screen(
            profit_growth, peg, mcap, self.growth_pct, self.peg_pct
        )

        if high is not None and low is not None:
            signal, _ = rsrs_timing_signal(
                high,
                low,
                slope_series=self._slope_series,
                window=self.rsrs_window,
                norm_window=self.rsrs_norm_window,
                score_threshold=self.rsrs_threshold,
            )
            if signal == "SELL":
                return pd.Series(0, index=factor.index)

        chosen = set(selected[: self.top_n])
        return pd.Series({idx: 1.0 if idx in chosen else 0.0 for idx in factor.index})

    def get_weights(self, signals: pd.Series, **kwargs) -> pd.Series:
        selected = signals[signals > 0]
        if selected.empty:
            return signals
        return signals / len(selected)
