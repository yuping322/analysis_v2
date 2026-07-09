"""Strategy #5 — 一致性风控 + 微盘小市值 (Consistency risk-control + micro-cap).

Replicates the JoinQuant strategy "韶华研究之十九，一致性用在微盘控制回撤" (Shaohua).
Core logic:
  1. Micro-cap selection: bottom-N by market cap from 399101.XSHE (small-mid cap 500)
  2. Consistency risk check: % of micro-cap stocks within ±1σ of median return
  3. Bollinger band (120-day) on consistency ratio
  4. Bull/bear gate: index above 240-day MA → ignore consistency; below → enforce
  5. Earnings season filter: skip trading in January–April

Source: https://www.joinquant.com/post/47349
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.backtesting.strategies.base import BaseStrategy

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Pure helper functions
# ---------------------------------------------------------------------------


def min_consistency_check(  # noqa: PLR0913
    returns_series: pd.Series,
    consistency_history: pd.Series | np.ndarray | None = None,
    index_close: pd.Series | None = None,
    chg_med_thresh: float = -2.0,
    bull_ma_days: int = 240,
    boll_window: int = 120,
    consistency_init_mean: float = 0.8,
    consistency_init_std: float = 0.05,
    current_signal: bool = False,  # noqa: FBT001 FBT002
) -> tuple[bool, str]:
    """Market crowding / consistency risk signal.

    Logic (mirrors JoinQuant :func:`min_consistency_check`):
      1. Compute median return and std of micro-cap stock returns
      2. Count % of stocks within ±1 std of median → "consistency ratio"
      3. Bollinger band (120-day rolling) on consistency ratio
      4. Bull/bear gate: if index > 240-day MA → disable check (return ``current_signal``)
      5. SELL: median < -2% AND consistency ≥ upper band → clear
      6. BUY:  median > +2% AND consistency ≥ mean → re-enter

    Parameters
    ----------
    returns_series:
        Daily returns (%) of micro-cap stocks for the current day.
        Used to compute median and std of the cross-section.
    consistency_history:
        Historical consistency ratios (length >= ``boll_window``, or None).
    index_close:
        Benchmark index close prices for bull/bear gate.
        Must have at least ``bull_ma_days`` values.
    chg_med_thresh:
        Median return threshold (%). Default -2.0.
    bull_ma_days:
        Days for bull/bear MA. Default 240.
    boll_window:
        Bollinger band window. Default 120.
    consistency_init_mean:
        Fallback mean when history is too short. Default 0.8.
    consistency_init_std:
        Fallback std when history is too short. Default 0.05.
    current_signal:
        Current consistency signal state (True = cleared / no position).

    Returns
    -------
    (signal, reason):
        signal — True means clear positions, False means normal trading.
        reason — human-readable explanation.
    """
    # ---- 1. Cross-section statistics ----
    if len(returns_series) < 5:
        return current_signal, "insufficient returns data"

    chg_med = float(np.median(returns_series))
    chg_std = float(np.std(returns_series, ddof=1))
    if chg_std < 1e-12:
        return current_signal, "zero std in micro-cap returns"

    lower = chg_med - chg_std
    upper = chg_med + chg_std
    within_band = ((returns_series >= lower) & (returns_series <= upper)).sum()
    consistency_ratio = within_band / len(returns_series)

    # ---- 2. Bull/bear gate (index above 240-day MA = bull, disable) ----
    if index_close is not None and len(index_close) >= bull_ma_days:
        index_ma = float(index_close.tail(bull_ma_days).mean())
        if index_close.iloc[-1] > index_ma:
            reason = (
                f"bull gate: index({index_close.iloc[-1]:.0f}) > "
                f"{bull_ma_days}-day MA({index_ma:.0f}), consistency disabled"
            )
            logger.info("一致性风控: 牛市, 关闭一致性检查")
            return False, reason
        logger.info("一致性风控: 熊市, 打开一致性检查")

    # ---- 3. Bollinger band on consistency history ----
    if consistency_history is not None and len(consistency_history) >= boll_window:
        hist = pd.Series(consistency_history).tail(boll_window)
        c_mean = float(hist.mean())
        c_std = float(hist.std())
    else:
        c_mean = consistency_init_mean
        c_std = consistency_init_std

    c_upper = c_mean + c_std

    logger.info(
        "%s | chg_med=%.2f, chg_std=%.2f, consistency=%.4f, c_mean=%.4f, c_upper=%.4f",
        "一致性风控",
        chg_med,
        chg_std,
        consistency_ratio,
        c_mean,
        c_upper,
    )

    # ---- 4. Signal logic ----
    if chg_med < chg_med_thresh and consistency_ratio >= c_upper:
        return True, (
            f"SELL: median ret {chg_med:.2f}% < {chg_med_thresh}%, "
            f"consistency {consistency_ratio:.4f} >= upper band {c_upper:.4f}"
        )

    if chg_med > abs(chg_med_thresh) and consistency_ratio >= c_mean:
        return False, (
            f"BUY: median ret {chg_med:.2f}% > {abs(chg_med_thresh)}%, "
            f"consistency {consistency_ratio:.4f} >= mean {c_mean:.4f}"
        )

    return current_signal, (
        f"KEEP: med={chg_med:.2f}%, consistency={consistency_ratio:.4f}"
    )


def micro_cap_selection(
    all_stocks_data: pd.DataFrame,
    market_cap_col: str = "circulating_market_cap",
    top_n: int = 5,
    exclude_cols: dict[str, Any] | None = None,
) -> list[str]:
    """Select smallest-cap stocks from the universe.

    Parameters
    ----------
    all_stocks_data:
        DataFrame with columns including ``market_cap_col`` and optionally
        filter columns (ST flag, pause flag, etc.).
    market_cap_col:
        Column name for market cap. Default ``"circulating_market_cap"``.
    top_n:
        Number of stocks to select. Default 5.
    exclude_cols:
        Optional filter dict, e.g. ``{"is_st": False, "is_paused": False}``.

    Returns
    -------
    List of stock codes, sorted by market cap ascending, up to ``top_n``.
    """
    df = all_stocks_data.copy()

    if exclude_cols:
        for col, val in exclude_cols.items():
            if col in df.columns:
                df = df[df[col] == val]

    if market_cap_col not in df.columns:
        msg = f"Column '{market_cap_col}' not found in stock data"
        raise ValueError(msg)

    df = df.dropna(subset=[market_cap_col])
    df = df.sort_values(market_cap_col, ascending=True)
    return df.head(top_n).index.tolist()


def earnings_season_filter(
    date: str | pd.Timestamp,
    months: list[int] | None = None,
) -> bool:
    """Whether the given date falls in earnings-season (no-trade) window.

    Original JoinQuant strategy skips January–April to avoid earnings
    announcement risk.  Adaptable to arbitrary month lists.

    Parameters
    ----------
    date:
        Date to check (string ``"YYYY-MM-DD"`` or ``pd.Timestamp``).
    months:
        List of month numbers to skip. Default ``[1, 2, 3, 4]``.

    Returns
    -------
    True if date falls within skip window (no trading).
    """
    if months is None:
        months = [1, 2, 3, 4]
    dt = pd.Timestamp(date)
    return dt.month in months


# ---------------------------------------------------------------------------
# Strategy class
# ---------------------------------------------------------------------------


class Strat05_Consistency_Risk(BaseStrategy):
    """Micro-cap small-cap selection with consistency risk-control overlay.

    Process per rebalance:
      1. Filter universe: exclude ST, paused,科创板, <20 days listing
      2. Select bottom-N by circulating market cap from small-mid cap 500
      3. Compute consistency ratio each day
      4. Bull/bear gate — ignore consistency if index > 240-day MA
      5. Apply consistency signal: clear if crowded sell, re-enter if crowded buy
      6. Earnings season: January–April skip trading
    """

    name = "Strat05_Consistency_Risk"
    version = "1.0.0"
    author = "JoinQuant / 韶华不负 -> analysis_v2"
    description = (
        "Micro-cap 小市值 + 一致性风控. "
        "Select bottom-5 by cap from 399101, use market crowding consistency "
        "as Bollinger-band risk control with bull/bear gate."
    )
    tags = ["micro-cap", "consistency", "risk-control", "crowding"]  # noqa: RUF012

    def __init__(  # noqa: PLR0913
        self,
        top_n: int = 5,
        chg_med_thresh: float = -2.0,
        bull_ma_days: int = 240,
        boll_window: int = 120,
        earnings_season_months: list[int] | None = None,
        # Params for FactorBasedBacktester interface
        symbols: list[str] | None = None,
        rebalance_freq: str = "weekly",
        initial_capital: float = 1_000_000,
    ):
        self.top_n = top_n
        self.chg_med_thresh = chg_med_thresh
        self.bull_ma_days = bull_ma_days
        self.boll_window = boll_window
        self.earnings_season_months = earnings_season_months or [1, 2, 3, 4]
        self.symbols = symbols or []
        self.rebalance_freq = rebalance_freq
        self.initial_capital = initial_capital

        # Internal state
        self._consistency_history: list[float] = []
        self._consistency_signal: bool = False
        self._timing_signals: list[dict[str, Any]] = []
        self._trade_log: list[dict[str, Any]] = []
        self._nav_history: list[float] = []

    def on_start(self, data: pd.DataFrame | None = None) -> None:
        self._consistency_history.clear()
        self._consistency_signal = False
        self._timing_signals.clear()
        self._trade_log.clear()
        self._nav_history.clear()

    def generate_signals(self, factor: pd.Series, **kwargs) -> pd.Series:
        """Generate entry/exit signals from consistency risk + market cap.

        Requires kwargs:
          - ``"returns"``: Series of daily returns for micro-cap stocks (%)
          - ``"consistency_history"``: optional historical ratios
          - ``"index_close"``: Series of benchmark close prices
          - ``"date"``: current date string
        """
        returns_series = kwargs.get("returns", pd.Series(dtype=float))
        index_close = kwargs.get("index_close")
        date = kwargs.get("date", "")

        # Earnings season filter
        if date and earnings_season_filter(date, self.earnings_season_months):
            logger.info("一致性风控: %s 财报季, 关仓", date)
            return pd.Series(0, index=factor.index)

        # Consistency risk check
        hist = (
            pd.Series(self._consistency_history) if self._consistency_history else None
        )
        signal, reason = min_consistency_check(
            returns_series=returns_series,
            consistency_history=hist,
            index_close=index_close,
            chg_med_thresh=self.chg_med_thresh,
            bull_ma_days=self.bull_ma_days,
            boll_window=self.boll_window,
            current_signal=self._consistency_signal,
        )
        self._consistency_signal = signal
        self._timing_signals.append(
            {
                "date": date,
                "signal": signal,
                "reason": reason,
            }
        )

        # Store consistency ratio for next iteration
        if len(returns_series) >= 5:
            chg_med = float(np.median(returns_series))
            chg_std = float(np.std(returns_series, ddof=1))
            if chg_std > 1e-12:
                lower = chg_med - chg_std
                upper = chg_med + chg_std
                within = ((returns_series >= lower) & (returns_series <= upper)).sum()
                self._consistency_history.append(within / len(returns_series))
                # Keep only last boll_window * 2
                if len(self._consistency_history) > self.boll_window * 2:
                    self._consistency_history = self._consistency_history[
                        -self.boll_window :
                    ]

        if signal:
            return pd.Series(0, index=factor.index)

        # Normal: select top-N by market cap (factor as proxy for cap rank)
        result = pd.Series(0.0, index=factor.index)
        valid = factor.dropna().sort_values().head(self.top_n)
        result[valid.index] = 1.0
        return result

    def get_weights(self, signals: pd.Series, **kwargs) -> pd.Series:
        """Equal-weight selected stocks."""
        selected = signals[signals > 0]
        if len(selected) == 0:
            return signals
        return selected / len(selected)


# Alias for task-spec compat
consistency_risk_signal = min_consistency_check
