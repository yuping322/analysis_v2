"""Regime-aware backtesting engine.

For each rebalance date:
  1. Detect market regime via RegimeDetector.detect(), LimitRegimeDetector.classify(),
     or a user-supplied callable.
  2. Look up regime-specific adjustments (weight multiplier, cash %, position cap).
  3. Build long/short portfolios with adjusted sizing.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.backtesting.data_prep import align_data
from analysis_v2.backtesting.metrics import calculate_metrics

RegimeDetector = Any


@dataclass
class RegimeConfig:
    regime_detector: Any = None
    regime_map: dict[str, dict[str, float]] = field(default_factory=dict)
    lookback: int = 20
    rebalance_on_regime_change: bool = True


def regime_aware_long_short_backtest(
    factor_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
    regime_config: RegimeConfig,
    long_pct: float = 0.2,
    short_pct: float = 0.2,
    rebalance: str = "monthly",
    transaction_cost: float = 0.001,
    *,
    verbose: bool = False,
) -> dict[str, Any]:
    factor_panel, returns_panel = align_data(factor_panel, returns_panel)
    dates = factor_panel.index
    if len(dates) < 2:
        return _empty_result()
    rebalance_dates = _get_rebalance_dates(dates, rebalance)

    nav: list[float] = [1.0]
    dates_series: list[pd.Timestamp] = [dates[0]]
    long_nav: list[float] = [1.0]
    short_nav: list[float] = [1.0]
    turnovers: list[float] = []
    prev_long: list[str] = []
    prev_short: list[str] = []
    regime_history: list[str] = []
    has_detector = regime_config.regime_detector is not None

    detector = regime_config.regime_detector
    regime_map = regime_config.regime_map
    lookback = regime_config.lookback

    for i in range(1, len(dates)):
        date = dates[i]
        regime_name: str | None = None
        if has_detector and date in rebalance_dates:
            regime_name = _detect_regime(
                detector,
                factor_panel,
                i,
                lookback,
            )

        weights_mult = 1.0
        cash_pct = 0.0
        position_cap: float | None = None

        if regime_name and regime_name in regime_map:
            cfg = regime_map[regime_name]
            weights_mult = cfg.get("weights_mult", 1.0)
            cash_pct = cfg.get("cash_pct", 0.0)
            position_cap = cfg.get("position_cap")

        if regime_name is not None:
            regime_history.append(f"{date.date()}:{regime_name}")

        _rebalance = date in rebalance_dates
        if _rebalance or regime_config.rebalance_on_regime_change:
            if regime_config.rebalance_on_regime_change and regime_name is not None:
                if (
                    i > 1
                    and _detect_regime(
                        detector,
                        factor_panel,
                        i - 1,
                        lookback,
                    )
                    != regime_name
                ):
                    _rebalance = True

        if _rebalance:
            row = factor_panel.loc[date].dropna()
            if len(row) < 2:
                nav.append(nav[-1])
                long_nav.append(long_nav[-1])
                short_nav.append(short_nav[-1])
                dates_series.append(date)
                continue

            sorted_vals = row.sort_values()
            raw_n_long = max(1, int(len(sorted_vals) * long_pct))
            raw_n_short = max(1, int(len(sorted_vals) * short_pct))
            n_long = raw_n_long
            n_short = raw_n_short
            if position_cap is not None:
                n_long = min(n_long, int(position_cap))
                n_short = min(n_short, int(position_cap))

            long_symbols = list(sorted_vals.tail(n_long).index)
            short_symbols = list(sorted_vals.head(n_short).index)

            new_set = set(long_symbols) | set(short_symbols)
            old_set = set(prev_long) | set(prev_short)
            if old_set:
                turnover = len(new_set - old_set) / max(len(new_set | old_set), 1)
            else:
                turnover = 1.0
            turnovers.append(turnover)

            prev_long = long_symbols
            prev_short = short_symbols
        else:
            long_symbols = prev_long
            short_symbols = prev_short

        ret_row = returns_panel.loc[date]
        long_ret = ret_row[long_symbols].mean() if long_symbols else 0.0
        short_ret = ret_row[short_symbols].mean() if short_symbols else 0.0

        gross_ret = (long_ret * weights_mult) - (short_ret * weights_mult)
        cost = transaction_cost * 2
        net_ret = gross_ret * (1 - cash_pct) - cost

        nav.append(nav[-1] * (1 + net_ret))
        cost_per_leg = transaction_cost
        long_nav.append(long_nav[-1] * (1 + long_ret - cost_per_leg))
        short_nav.append(short_nav[-1] * (1 - short_ret - cost_per_leg))
        dates_series.append(date)

    if regime_history and verbose:
        for _entry in regime_history:
            sys.stderr.write(f"regime: {_entry}\n")

    nav_series = pd.Series(nav, index=dates_series)
    returns = nav_series.pct_change().dropna()

    m = calculate_metrics(returns)
    avg_turnover = float(np.mean(turnovers)) if turnovers else 0.0

    nav_arr = np.asarray(nav, dtype=float)
    nav_peak = np.maximum.accumulate(nav_arr)
    dd = (nav_arr - nav_peak) / nav_peak
    max_dd = float(abs(dd.min()) if len(dd) > 0 else 0.0)

    regime_breakdown: dict[str, int] = {}
    if regime_history:
        for entry in regime_history:
            state = entry.split(":")[1]
            regime_breakdown[state] = regime_breakdown.get(state, 0) + 1

    result: dict[str, Any] = {
        "total_return": m.total_return,
        "annual_return": m.annual_return,
        "sharpe": m.sharpe_ratio,
        "max_drawdown": max_dd,
        "volatility": m.volatility,
        "win_rate": m.win_rate,
        "n_dates": len(dates_series),
        "final_nav": float(nav_series.iloc[-1]),
        "regime_breakdown": regime_breakdown,
        "turnover": avg_turnover,
        "nav_series": nav_series,
    }
    return result


def _detect_regime(
    detector: Any,
    factor_panel: pd.DataFrame,
    i: int,
    lookback: int,
) -> str:
    if callable(detector):
        lookback_data = factor_panel.iloc[max(0, i - lookback) : i + 1]
        result = detector(lookback_data)
        if isinstance(result, str):
            return result
        return str(result)

    lookback_data = factor_panel.iloc[max(0, i - lookback) : i + 1]
    if hasattr(detector, "classify"):
        result = detector.classify(prices=lookback_data)
    elif hasattr(detector, "detect"):
        result = detector.detect(prices=lookback_data)
    else:
        return "unknown"
    if isinstance(result, str):
        return result
    if hasattr(result, "value"):
        return result.value
    return str(result)


def _get_rebalance_dates(dates: pd.Index, rebalance: str) -> set:
    dates_idx = pd.DatetimeIndex(dates)
    if rebalance == "daily":
        return set(dates_idx)
    if rebalance == "weekly":
        return {d for d in dates_idx if d.weekday() == 0}
    months = dates_idx.month
    month_starts: set[pd.Timestamp] = set()
    for i in range(1, len(dates_idx)):
        if months[i] != months[i - 1]:
            month_starts.add(dates_idx[i])
    if len(dates_idx) > 0:
        month_starts.add(dates_idx[0])
    return month_starts


def _empty_result() -> dict[str, Any]:
    return {
        "total_return": 0.0,
        "annual_return": 0.0,
        "sharpe": 0.0,
        "max_drawdown": 0.0,
        "volatility": 0.0,
        "win_rate": 0.0,
        "n_dates": 0,
        "final_nav": 1.0,
        "regime_breakdown": {},
    }
