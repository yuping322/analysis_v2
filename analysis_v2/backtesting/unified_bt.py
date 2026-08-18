"""Unified pure-pandas backtest engine — topk/quantile/signal, long/short, T+1/T+0.

Usage:
    from analysis_v2.backtesting.unified_bt import run_backtest
    result = run_backtest(mode="topk", close=close, factor=factor, top_k=10)
    print(result.sharpe, result.total_return)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from .cost_model import DEFAULT_COSTS, TradingCosts
from .risk_stop_loss import StopLossConfig
from .strategy_runner import execute_weights, to_backtest_result


@dataclass
class backtestRunResult:
    total_return: float = 0.0
    annual_return: float = 0.0
    sharpe: float = 0.0
    max_drawdown: float = 0.0
    calmar: float = 0.0
    win_rate: float = 0.0
    avg_turnover: float = 0.0
    total_cost: float = 0.0
    n_days: int = 0
    n_rebalances: int = 0
    equity: pd.Series = field(default_factory=pd.Series)
    daily_return: pd.Series = field(default_factory=pd.Series)
    turnover_series: pd.Series = field(default_factory=pd.Series)
    cost_series: pd.Series = field(default_factory=pd.Series)
    long_positions: pd.Series = field(default_factory=pd.Series)
    short_positions: pd.Series = field(default_factory=pd.Series)
    mode: str = ""
    long_n: int = 0
    short_n: int = 0
    cost_bp: float = DEFAULT_COSTS.cost_bp
    execution_lag_days: int = 1
    stamp_tax: float = 0.0
    stop_loss_config: StopLossConfig | None = None
    breadth_filter_threshold: float = 0.0
    take_profit_pct: float = 0.0
    risk_events: list[dict] = field(default_factory=list)


def run_backtest(
    *,
    mode: Literal["topk", "quantile", "signal"],
    close: pd.DataFrame | None = None,
    factor: pd.DataFrame | None = None,
    signal: pd.DataFrame | None = None,
    top_k: int | None = 30,
    bottom_k: int | None = None,
    top_pct: float | None = None,
    bottom_pct: float | None = None,
    hold_days: int = 5,
    cost_bp: float = DEFAULT_COSTS.cost_bp,
    execution_lag_days: int = 1,
    min_stocks: int = 5,
    stamp_tax: float = DEFAULT_COSTS.stamp_tax,
    stop_loss_config: StopLossConfig | None = None,
    breadth_filter_threshold: float = 0.0,
    take_profit_pct: float = 0.0,
    adv: pd.DataFrame | None = None,
    annualized_vol: pd.DataFrame | None = None,
) -> backtestRunResult:
    assert close is not None, "close required"
    dates = close.index
    symbols = close.columns
    rets = close.pct_change(fill_method=None)
    sc = signal if mode == "signal" else factor
    if sc is None:
        return backtestRunResult(n_days=len(dates))
    w_long = pd.DataFrame(0.0, index=dates, columns=symbols)
    w_short = pd.DataFrame(0.0, index=dates, columns=symbols)
    risk_events: list[dict] = []
    for i, d in enumerate(dates):
        if i % hold_days != 0 and i > 0:
            if stop_loss_config or take_profit_pct > 0:
                if i > 0 and d in rets.index:
                    for sym in list(w_long.columns if not w_long.empty else []):
                        if i >= 2 and sym in close.columns and d in close.index:
                            cp = close.loc[d, sym]
                            prev_d = dates[i - 1]
                            if prev_d in close.index:
                                bp = close.loc[prev_d, sym]
                                if (
                                    stop_loss_config
                                    and stop_loss_config.position_stop_loss_pct > 0
                                ):
                                    loss_pct = (float(cp) - float(bp)) / float(bp)
                                    if (
                                        loss_pct
                                        <= -stop_loss_config.position_stop_loss_pct
                                    ):
                                        w_long.loc[d, sym] = 0.0
                                        risk_events.append(
                                            {
                                                "date": str(d.date())
                                                if hasattr(d, "date")
                                                else str(d),
                                                "type": "stop_loss",
                                                "symbol": sym,
                                            }
                                        )
                                        continue
                                if take_profit_pct > 0 and float(bp) > 0:
                                    gain_pct = (float(cp) - float(bp)) / float(bp)
                                    if gain_pct >= take_profit_pct:
                                        w_long.loc[d, sym] = 0.0
                                        risk_events.append(
                                            {
                                                "date": str(d.date())
                                                if hasattr(d, "date")
                                                else str(d),
                                                "type": "take_profit",
                                                "symbol": sym,
                                            }
                                        )
            continue
        s = sc.loc[d].dropna()
        if len(s) < min_stocks:
            continue

        exposure_multiplier = 1.0
        if breadth_filter_threshold > 0:
            daily_ret = rets.loc[d] if d in rets.index else pd.Series(dtype=float)
            if len(daily_ret) > 0:
                breadth = (daily_ret > 0).sum() / len(daily_ret)
                if breadth < breadth_filter_threshold:
                    exposure_multiplier = 0.6
                    risk_events.append(
                        {
                            "date": str(d.date()) if hasattr(d, "date") else str(d),
                            "type": "breadth_filter",
                            "breadth": float(breadth),
                        }
                    )

        if mode == "topk":
            nl = top_k or 0
            ns = bottom_k or 0
            if nl > 0 and len(s) >= nl:
                w_long.loc[d, s.nlargest(nl).index] = (1.0 / nl) * exposure_multiplier
            if ns > 0 and len(s) >= ns:
                w_short.loc[d, s.nsmallest(ns).index] = (
                    -1.0 / ns
                ) * exposure_multiplier
        elif mode == "quantile":
            pr = s.rank(pct=True)
            if top_pct:
                m = pr >= (1 - top_pct)
                n = m.sum()
                if n > 0:
                    w_long.loc[d, s[m].index] = 1.0 / n
            if bottom_pct:
                m = pr <= bottom_pct
                n = m.sum()
                if n > 0:
                    w_short.loc[d, s[m].index] = -1.0 / n
        elif mode == "signal":
            lm = sc.loc[d] == 1
            sm = sc.loc[d] == -1
            nl = lm.sum()
            ns = sm.sum()
            if nl > 0:
                w_long.loc[d, sc.loc[d, lm].index] = 1.0 / nl
            if ns > 0:
                w_short.loc[d, sc.loc[d, sm].index] = -1.0 / ns
    w_long = w_long.shift(execution_lag_days).fillna(0.0)
    w_short = w_short.shift(execution_lag_days).fillna(0.0)
    w_long = w_long.where(w_long.abs().sum(axis=1) > 0, np.nan).ffill().fillna(0.0)
    w_short = w_short.where(w_short.abs().sum(axis=1) > 0, np.nan).ffill().fillna(0.0)
    w = w_long + w_short

    # Return/turnover/cost math delegated to strategy_runner.execute_weights
    # (ADR-0005). w is already shifted by execution_lag_days above, so pass
    # execution_lag=0 here (execute_weights still applies its own unconditional
    # +1 bar shift before multiplying by returns, matching the prior
    # `w.shift(1) * rets` formula exactly).
    costs = TradingCosts(
        commission=cost_bp / 10000.0, slippage=0.0, stamp_tax=stamp_tax
    )
    exec_result = execute_weights(w, rets, costs=costs, execution_lag=0)
    tur = exec_result.turnover
    cos = exec_result.cost
    net = exec_result.net_returns

    # Market impact cost (optional): use mean ADV and vol across stocks per date
    if adv is not None and annualized_vol is not None:
        from .market_impact import estimate_market_impact_series

        adv_mean = adv.mean(axis=1) if isinstance(adv, pd.DataFrame) else adv
        vol_mean = (
            annualized_vol.mean(axis=1)
            if isinstance(annualized_vol, pd.DataFrame)
            else annualized_vol
        )
        impact = estimate_market_impact_series(
            tur, adv_mean.reindex(dates).ffill(), vol_mean.reindex(dates).ffill()
        ).fillna(0.0)
        cos = cos + impact
        net = net - impact

    eq = (1 + net).cumprod()

    # Portfolio-level drawdown stop
    if stop_loss_config and stop_loss_config.portfolio_max_drawdown_pct > 0:
        peak = eq.cummax()
        dd = (eq - peak) / peak
        if dd.min() < -stop_loss_config.portfolio_max_drawdown_pct:
            risk_events.append(
                {"type": "portfolio_max_drawdown", "max_dd": float(dd.min())}
            )

    n_rebal = sum(
        1
        for i in range(len(dates))
        if i % hold_days == 0 and (w_long.iloc[i] != 0).any()
    )
    result = to_backtest_result(
        net, eq, tur, {"cost_bp": cost_bp, "stamp_tax": stamp_tax}, None
    )
    return backtestRunResult(
        total_return=result.total_return,
        annual_return=result.annual_return,
        sharpe=result.sharpe_ratio,
        max_drawdown=result.max_drawdown,
        calmar=result.calmar_ratio,
        win_rate=result.win_rate,
        avg_turnover=tur.mean(),
        total_cost=cos.sum(),
        n_days=len(dates),
        n_rebalances=n_rebal,
        equity=eq,
        daily_return=net,
        turnover_series=tur,
        cost_series=cos,
        long_positions=(w_long != 0).sum(axis=1),
        short_positions=(w_short != 0).sum(axis=1),
        mode=mode,
        long_n=top_k or 0,
        short_n=bottom_k or 0,
        cost_bp=cost_bp,
        execution_lag_days=execution_lag_days,
        stamp_tax=stamp_tax,
        stop_loss_config=stop_loss_config,
        breadth_filter_threshold=breadth_filter_threshold,
        take_profit_pct=take_profit_pct,
        risk_events=risk_events,
    )


BacktestResult = backtestRunResult
