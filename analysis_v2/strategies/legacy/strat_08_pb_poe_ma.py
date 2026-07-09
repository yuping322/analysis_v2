from __future__ import annotations

import pandas as pd
import numpy as np

from analysis_v2.backtesting.strategies.base import BaseStrategy


def pb_poe_score(roe_series: pd.Series, pb_series: pd.Series) -> pd.Series:
    """Compute PB-POE score = ROE - PB.

    Higher score = better value composite.
    """
    return roe_series - pb_series


def dual_ma_buy_signal(
    close: pd.Series, ma_short: int = 10, ma_long: int = 60
) -> pd.Series:
    """Buy signal: current_price > MA_long AND MA_short > MA_long.

    Returns boolean Series indexed same as input.
    """
    ma_s = close.rolling(ma_short).mean()
    ma_l = close.rolling(ma_long).mean()
    return (close > ma_l) & (ma_s > ma_l)


def dual_ma_sell_signal(
    close: pd.Series, ma_short: int = 10, ma_long: int = 60
) -> pd.Series:
    """Sell signal: current_price < MA_short AND MA_short < MA_long.

    Complementary to buy_signal — a paired logic.
    """
    ma_s = close.rolling(ma_short).mean()
    ma_l = close.rolling(ma_long).mean()
    return (close < ma_s) & (ma_s < ma_l)


def large_cap_screen(
    mcap: pd.Series,
    roe: pd.Series,
    pb: pd.Series,
    mcap_min: float = 800,
    roe_min: float = 7,
    pb_max: float = 20,
) -> pd.Index:
    """Apply large-cap value screen.

    Returns index of symbols passing all three filters.
    """
    mask = (mcap > mcap_min) & (roe > roe_min) & (pb < pb_max)
    return mcap[mask].index


class Strat08_PB_POE_MA(BaseStrategy):
    """Strategy #8: PB-POE + Dual MA — Large-cap value with trend filter.

    Screen: market_cap > 800亿, PB < 20, ROE > 7
    Score:  (ROE - PB) descending, pick top 100 then top 5
    Entry:  MA10 > MA60 AND price > MA60
    Exit:   price < MA10 AND MA10 < MA60 (daily check between rebalance)
    Cycle:  30-day rebalance
    """

    name = "Strat08_PB_POE_MA"
    version = "1.0.0"
    description = "PB-POE + Dual MA large-cap value strategy"
    tags = ["large-cap", "value", "moving-average", "dual-ma"]

    def __init__(
        self,
        top_n: int = 5,
        max_pool: int = 100,
        rebalance_days: int = 30,
        ma_short: int = 10,
        ma_long: int = 60,
        mcap_min: float = 800,
        roe_min: float = 7,
        pb_max: float = 20,
    ):
        self.top_n = top_n
        self.max_pool = max_pool
        self.rebalance_days = rebalance_days
        self.ma_short = ma_short
        self.ma_long = ma_long
        self.mcap_min = mcap_min
        self.roe_min = roe_min
        self.pb_max = pb_max

    def generate_signals(self, factor: pd.Series, **kwargs) -> pd.Series:
        """Generate buy/sell signals using PB-POE score + dual MA.

        Args:
            factor: composite PB-POE score (from pb_poe_score), indexed by symbol
            **kwargs:
                'ma_pass' (pd.Series|pd.Index): boolean or index of symbols passing
                    the dual-MA buy gate. When provided, non-passing symbols are
                    excluded from selection.
                'close_panel' (pd.DataFrame): optional date × symbol close panel;
                    if `ma_pass` is not given, the last row's per-symbol buy
                    signal is computed and applied as the gate.
        """
        factor = factor.copy()
        ma_pass = kwargs.get("ma_pass")
        if ma_pass is None:
            close_panel = kwargs.get("close_panel")
            if close_panel is not None:
                last = close_panel.iloc[-1]
                buy = (
                    dual_ma_buy_signal(
                        close_panel[self.ma_short :], self.ma_short, self.ma_long
                    )
                    if isinstance(close_panel, pd.DataFrame)
                    else None
                )
                if buy is not None:
                    ma_pass = buy.iloc[-1] if hasattr(buy, "iloc") else None
                else:
                    ma_pass = None
                if isinstance(ma_pass, pd.Series):
                    ma_pass = ma_pass[ma_pass].index

        if ma_pass is not None:
            keep = (
                set(ma_pass)
                if not isinstance(ma_pass, pd.Series)
                else set(ma_pass[ma_pass].index)
                if ma_pass.dtype == bool
                else set(ma_pass)
            )
            for sym in factor.index:
                if sym not in keep:
                    factor[sym] = np.nan

        valid = factor.dropna()
        if len(valid) < 1:
            return pd.Series(0, index=factor.index)

        k = min(self.top_n, len(valid))
        selected = valid.nlargest(k).index
        signals = pd.Series(0, index=factor.index, dtype=float)
        signals[selected] = 1.0
        return signals

    def get_weights(self, signals: pd.Series, **kwargs) -> pd.Series:
        selected = signals[signals > 0]
        if selected.empty:
            return signals
        w = signals.copy()
        w[selected.index] = 1.0 / len(selected)
        return w
