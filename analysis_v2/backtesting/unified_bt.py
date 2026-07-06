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
    cost_bp: float = 0.8
    execution_lag_days: int = 1


def _metrics(eq, net):
    if len(net) < 2:
        return {"total_return": 0.0, "annual_return": 0.0, "sharpe": 0.0, "max_drawdown": 0.0, "calmar": 0.0, "win_rate": 0.0}
    total = float((1 + net).prod() - 1)
    ann = (1 + total) ** (252 / len(net)) - 1 if len(net) > 0 else 0.0
    vol = float(net.std() * np.sqrt(252)) if net.std() > 0 else 1.0
    sharpe = ann / vol
    mdd = float((eq / eq.cummax() - 1).min())
    calmar = abs(ann / mdd) if mdd < 0 else 0.0
    win = float((net > 0).mean())
    return {"total_return": total, "annual_return": ann, "sharpe": sharpe, "max_drawdown": mdd, "calmar": calmar, "win_rate": win}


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
    cost_bp: float = 0.8,
    execution_lag_days: int = 1,
    min_stocks: int = 5,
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
    for i, d in enumerate(dates):
        if i % hold_days != 0 and i > 0:
            continue
        s = sc.loc[d].dropna()
        if len(s) < min_stocks:
            continue
        if mode == "topk":
            nl = top_k or 0; ns = bottom_k or 0
            if nl > 0 and len(s) >= nl:
                w_long.loc[d, s.nlargest(nl).index] = 1.0 / nl
            if ns > 0 and len(s) >= ns:
                w_short.loc[d, s.nsmallest(ns).index] = -1.0 / ns
        elif mode == "quantile":
            pr = s.rank(pct=True)
            if top_pct:
                m = pr >= (1 - top_pct); n = m.sum()
                if n > 0: w_long.loc[d, s[m].index] = 1.0 / n
            if bottom_pct:
                m = pr <= bottom_pct; n = m.sum()
                if n > 0: w_short.loc[d, s[m].index] = -1.0 / n
        elif mode == "signal":
            lm = sc.loc[d] == 1; sm = sc.loc[d] == -1
            nl = lm.sum(); ns = sm.sum()
            if nl > 0: w_long.loc[d, sc.loc[d, lm].index] = 1.0 / nl
            if ns > 0: w_short.loc[d, sc.loc[d, sm].index] = -1.0 / ns
    w_long = w_long.shift(execution_lag_days).fillna(0.0)
    w_short = w_short.shift(execution_lag_days).fillna(0.0)
    w_long = w_long.where(w_long.abs().sum(axis=1) > 0, np.nan).ffill().fillna(0.0)
    w_short = w_short.where(w_short.abs().sum(axis=1) > 0, np.nan).ffill().fillna(0.0)
    w = w_long + w_short
    gross = (w.shift(1) * rets).sum(axis=1).fillna(0.0)
    tur = w.diff().abs().sum(axis=1).fillna(0.0) / 2
    cos = tur * cost_bp * 0.0001
    net = gross - cos
    eq = (1 + net).cumprod()
    n_rebal = sum(1 for i in range(len(dates)) if i % hold_days == 0 and (w_long.iloc[i] != 0).any())
    m = _metrics(eq, net)
    return backtestRunResult(
        total_return=m["total_return"], annual_return=m["annual_return"], sharpe=m["sharpe"],
        max_drawdown=m["max_drawdown"], calmar=m["calmar"], win_rate=m["win_rate"],
        avg_turnover=tur.mean(), total_cost=cos.sum(), n_days=len(dates), n_rebalances=n_rebal,
        equity=eq, daily_return=net, turnover_series=tur, cost_series=cos,
        long_positions=(w_long != 0).sum(axis=1), short_positions=(w_short != 0).sum(axis=1),
        mode=mode, long_n=top_k or 0, short_n=bottom_k or 0, cost_bp=cost_bp,
        execution_lag_days=execution_lag_days,
    )

BacktestResult = backtestRunResult
