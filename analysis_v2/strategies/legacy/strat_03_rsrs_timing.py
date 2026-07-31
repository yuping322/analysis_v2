"""Strategy #3 — Broad-based ETF momentum + RSRS timing + stop-loss.

Replicates the JoinQuant strategy "宽基ETF动量轮动钝化RSRS择时" (DominicLiu).
Core logic: momentum rank → RSRS timing gate → dynamic stop-loss → cash ETF.

Target pool: CSI 300 (000300.XSHG), CSI 500 (000905.XSHG), ChiNext (399006.XSHE)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from analysis_v2.signals.rsrs import compute_rsrs_slope_single
from analysis_v2.strategies.base import BaseStrategy

# ---------------------------------------------------------------------------
# Pure helper functions (from JoinQuant source, adapted)
# ---------------------------------------------------------------------------


def get_ols(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """OLS linear regression (high ~ low) — delegates to canonical helper.

    Thin wrapper around :func:`analysis_v2.signals.rsrs.compute_rsrs_slope_single`
    so the legacy RSRS slope matches ``signals.rsrs`` to numerical precision.
    Both this strategy and ``signals/rsrs.py`` now use the same demean OLS
    solver; the prior ``np.polyfit`` path had small (~1e-7) accumulation
    drift on long lookback windows (see
    docs/refactor/strategy_reuse_execution_plan.md P2b).

    Returns
    -------
    (intercept, slope, r2)
    """
    return compute_rsrs_slope_single(y, x)


def get_zscore(series: np.ndarray) -> float:
    """Z-score of the last element relative to the series distribution."""
    mean = float(np.mean(series))
    std = float(np.std(series))
    if std == 0:
        return 0.0
    return float((series[-1] - mean) / std)


def rsrs_timing_signal(  # noqa: PLR0913
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    n: int = 18,
    m: int = 700,
    score_threshold: float = 0.7,
) -> str:
    """钝化RSRS timing signal — the core innovation.

    1. OLS of low ~ high over last ``n`` days → slope, r²
    2. Rolling z-score of slope over last ``m`` days
    3. Adjust with r² volatility quantile: ``rsrs_score = zscore * r2 ** (2 * ret_quantile)``
    4. Compare against threshold → BUY / SELL / KEEP

    Returns
    -------
    "BUY" | "SELL" | "KEEP"
    """
    total_needed = m + n
    if len(high) < total_needed or len(low) < total_needed or len(close) < total_needed:
        return "KEEP"

    ret = close.pct_change().dropna()
    ret_std = ret.rolling(n).std().dropna()
    if len(ret_std) < m:
        return "KEEP"
    ret_quantile = ret_std.iloc[-m:].rank(pct=True).iloc[-1]

    low_tail = low.iloc[-n:].values
    high_tail = high.iloc[-n:].values
    x = np.arange(n)
    _, slope, r2 = get_ols(low_tail, high_tail)

    slopes: list[float] = []
    for i in range(m):
        lo = low.iloc[i : i + n].values
        hi = high.iloc[i : i + n].values
        if len(lo) == n and len(hi) == n:
            _, s, _ = get_ols(lo, hi)
            slopes.append(s)
    slopes.append(slope)
    slopes_arr = np.array(slopes[-m:])

    zscore = get_zscore(slopes_arr)
    rsrs_score = zscore * r2 ** (2 * ret_quantile)

    if rsrs_score > score_threshold:
        return "BUY"
    if rsrs_score < -score_threshold:
        return "SELL"
    return "KEEP"


def dynamic_stop_loss(
    portfolio_value: float,
    peak_value: float,
    daily_return: float,
    daily_drop_thresh: float = 0.02,
    dd_thresh: float = 0.10,
) -> bool:
    """Dynamic stop-loss check. Returns True when position should be cleared.

    Two conditions (from JoinQuant ``loss_ctrl``):
    1. Daily drop > ``daily_drop_thresh`` — sharp decline
    2. Drawdown from peak > ``dd_thresh`` — max drawdown breach
    """
    if daily_return < -daily_drop_thresh:
        return True
    if peak_value > 0 and (portfolio_value / peak_value - 1) < -dd_thresh:
        return True
    return False


def momentum_rank(close_panel: pd.DataFrame, lookback: int = 29) -> pd.Series:
    """Rank assets by momentum score = annual_return × r².

    For each symbol, OLS ``log(close) ~ time`` over ``lookback`` days,
    then ``score = annual_return * r_squared``.

    Returns
    -------
    Series(symbol → score), sorted descending.
    """
    scores: dict[str, float] = {}
    for sym in close_panel.columns:
        prices = close_panel[sym].dropna().tail(lookback)
        if len(prices) < 5:
            continue
        y = np.log(prices.values)
        x = np.arange(len(y))
        slope, intercept = np.polyfit(x, y, 1)
        annual_return = math.pow(math.exp(slope), 250) - 1
        n_obs = len(y)
        y_pred = slope * x + intercept
        ss_res = float(np.sum((y - y_pred) ** 2))
        ss_tot = float((n_obs - 1) * np.var(y, ddof=1))
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
        scores[sym] = annual_return * r2
    result = pd.Series(scores)
    return result.sort_values(ascending=False)


# ---------------------------------------------------------------------------
# Strategy class
# ---------------------------------------------------------------------------


@dataclass
class RSRSConfig:
    """Per-symbol RSRS parameters matching the original strategy."""

    n: int = 18
    "OLS window (called N in the original strategy)"
    m: int = 700
    "Z-score window (called M in the original strategy)"
    score_threshold: float = 0.7
    lookback: int = 29
    daily_drop_thresh: float = 0.02
    dd_thresh: float = 0.10
    cash_symbol: str = "511880.XSHG"


DEFAULT_RSRS_PARAMS: dict[str, RSRSConfig] = {
    "000300.XSHG": RSRSConfig(n=18, m=700, score_threshold=0.7),
    "000905.XSHG": RSRSConfig(n=18, m=800, score_threshold=1.0),
    "399006.XSHE": RSRSConfig(n=18, m=500, score_threshold=0.4),
}


class Strat03_RSRS_Timing(BaseStrategy):
    """RSRS timing + momentum rotation + stop-loss for broad-based ETFs.

    Flow per rebalance period:
    1. Momentum rank → pick top-1 ETF
    2. RSRS timing gate → BUY/SELL/KEEP
    3. Stop-loss overlay → force-close if thresholds breached
    4. Empty position → buy cash ETF (511880)
    """

    name = "Strat03_RSRS_Timing"
    version = "1.0.0"
    description = (
        "Broad-based ETF momentum rotation + 钝化RSRS timing + dynamic stop-loss. "
        "Replicates JoinQuant strategy #24 by DominicLiu."
    )
    tags: ClassVar[list[str]] = ["rsrs", "timing", "etf", "stop-loss"]
    required_config_keys: ClassVar[list[str]] = ["symbols", "ohlcv"]

    def __init__(
        self,
        symbols: list[str] | None = None,
        rsrs_params: dict[str, RSRSConfig] | None = None,
        rebalance_freq: str = "daily",
        initial_capital: float = 1_000_000,
    ):
        self.symbols = symbols or list(DEFAULT_RSRS_PARAMS.keys())
        if rsrs_params:
            self.rsrs_params = rsrs_params
        else:
            self.rsrs_params = {
                s: DEFAULT_RSRS_PARAMS.get(s, RSRSConfig()) for s in self.symbols
            }
        self.rebalance_freq = rebalance_freq
        self.initial_capital = initial_capital
        self._ohlcv: dict[str, pd.DataFrame] = {}

        self._peak_value: float = 0.0
        self._current_symbol: str | None = None
        self._cash_symbol: str = "511880.XSHG"
        self._nav_history: list[float] = []
        self._trade_log: list[dict[str, Any]] = []
        self._timing_signals: list[dict[str, Any]] = []

    def on_init(self, config: dict) -> None:
        super().on_init(config)
        if "symbols" in config:
            self.symbols = config["symbols"]
        if "rsrs_params" in config:
            self.rsrs_params = config["rsrs_params"]
        if "rebalance_freq" in config:
            self.rebalance_freq = config["rebalance_freq"]
        if "initial_capital" in config:
            self.initial_capital = config["initial_capital"]
        self._peak_value = self.initial_capital

    def generate_signals(self, factor: pd.Series, **kwargs) -> pd.Series:
        """Unused — this strategy is self-contained with its own ``run()``."""
        return pd.Series(0, index=factor.index)

    def get_weights(self, signals: pd.Series, **kwargs) -> pd.Series:
        """Unused — this strategy is self-contained with its own ``run()``."""
        return pd.Series(0.0, index=signals.index)

    def run(self, ohlcv: dict[str, pd.DataFrame] | None = None) -> dict[str, Any]:  # noqa: C901, PLR0912, PLR0915
        """Run the full RSRS timing strategy."""
        data = ohlcv if ohlcv is not None else self._ohlcv
        if not data:
            msg = "ohlcv data required — pass to run() or on_init"
            raise ValueError(msg)

        all_dates = sorted(set().union(*[d.index for d in data.values()]))
        if not all_dates:
            return {"error": "no data"}

        nav = float(self.initial_capital)
        cash = float(self.initial_capital)
        holdings: dict[str, float] = {}
        self._nav_history = [nav]
        self._trade_log = []
        self._timing_signals = []
        self._peak_value = nav

        for date in all_dates:
            date_str = str(date)[:10]

            # 1. Momentum rank
            close_row = {
                sym: float(df.loc[date, "close"])
                for sym, df in data.items()
                if date in df.index
            }
            closes = pd.DataFrame([close_row])
            ranked = momentum_rank(closes, lookback=29)
            top_symbol = ranked.index[0] if len(ranked) > 0 else None

            # 2. RSRS timing for top symbol
            timing = "KEEP"
            cfg: RSRSConfig | None = None
            if top_symbol and top_symbol in data:
                sym_data = data[top_symbol].loc[:date]
                cfg = self.rsrs_params.get(top_symbol, RSRSConfig())
                timing = rsrs_timing_signal(
                    sym_data["high"],
                    sym_data["low"],
                    sym_data["close"],
                    n=cfg.n,
                    m=cfg.m,
                    score_threshold=cfg.score_threshold,
                )
            self._timing_signals.append(
                {"date": date_str, "symbol": top_symbol, "timing": timing}
            )

            # 3. Mark-to-market
            mtm_value = 0.0
            for sym, shares in holdings.items():
                if sym in data and date in data[sym].index:
                    mtm_value += shares * float(data[sym].loc[date, "close"])
            nav = cash + mtm_value
            self._peak_value = max(self._peak_value, nav)

            # 4. Stop-loss check
            prev_nav = self._nav_history[-1]
            daily_ret = nav / prev_nav - 1 if prev_nav > 0 else 0.0
            ddt = cfg.daily_drop_thresh if cfg else 0.02
            ddt_dd = cfg.dd_thresh if cfg else 0.10
            stop_hit = dynamic_stop_loss(nav, self._peak_value, daily_ret, ddt, ddt_dd)

            if stop_hit and holdings:
                for sym in list(holdings):
                    if sym in data and date in data[sym].index:
                        cash += holdings[sym] * float(data[sym].loc[date, "close"])
                holdings.clear()
                nav = cash
                self._trade_log.append({"date": date_str, "action": "stop_loss"})

            # 5. Execute timing signal
            if timing == "SELL" and top_symbol in holdings:
                if top_symbol in data and date in data[top_symbol].index:
                    cash += holdings[top_symbol] * float(
                        data[top_symbol].loc[date, "close"]
                    )
                holdings.pop(top_symbol, None)
                nav = cash
                self._trade_log.append(
                    {"date": date_str, "action": "sell", "symbol": top_symbol}
                )
            elif timing == "BUY" and top_symbol:
                for sym in list(holdings):
                    if sym != top_symbol:
                        if sym in data and date in data[sym].index:
                            cash += holdings[sym] * float(data[sym].loc[date, "close"])
                        holdings.pop(sym, None)

                if (
                    top_symbol not in holdings
                    and top_symbol in data
                    and date in data[top_symbol].index
                ):
                    px = float(data[top_symbol].loc[date, "close"])
                    if px > 0:
                        shares = cash / px
                        holdings[top_symbol] = shares
                        cash = 0.0
                        self._trade_log.append(
                            {
                                "date": date_str,
                                "action": "buy",
                                "symbol": top_symbol,
                                "shares": shares,
                            }
                        )

            # 6. Cash management (empty → money market ETF)
            if not holdings:
                cs = cfg.cash_symbol if cfg else "511880.XSHG"
                if cs in data and date in data[cs].index:
                    px = float(data[cs].loc[date, "close"])
                    if px > 0 and cash > 0:
                        holdings[cs] = cash / px
                        cash = 0.0

            self._nav_history.append(nav)

        nav_series = pd.Series(
            self._nav_history,
            index=[str(d)[:10] for d in all_dates] + [str(all_dates[-1])[:10]],
        )
        returns = nav_series.pct_change().dropna()
        ann_return = float(returns.mean()) * 252
        volatility = float(returns.std()) * np.sqrt(252)
        sharpe = ann_return / volatility if volatility > 0 else 0.0
        peak = nav_series.iloc[0]
        max_dd = 0.0
        for v in nav_series:
            peak = max(peak, v)
            dd = (v - peak) / peak
            max_dd = min(max_dd, dd)

        return {
            "strategy": self.name,
            "ann_return": ann_return,
            "sharpe": sharpe,
            "max_dd": max_dd,
            "volatility": volatility,
            "nav_series": nav_series,
            "trade_log": self._trade_log,
            "timing_signals": self._timing_signals,
            "final_nav": float(nav_series.iloc[-1]),
            "total_return": float(nav_series.iloc[-1] / nav_series.iloc[0] - 1),
        }
