"""Backtesting metrics calculation."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class BacktestMetrics:
    total_return: float = 0.0
    annual_return: float = 0.0
    volatility: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    max_drawdown: float = 0.0
    calmar_ratio: float = 0.0
    win_rate: float = 0.0
    var_95: float = 0.0
    cvar_95: float = 0.0
    turnover_ratio: float = 0.0
    avg_active_share: float = 0.0
    avg_concentration: float = 0.0
    avg_holding_period: float = 0.0
    profit_factor: float = 0.0
    avg_trade_return: float = 0.0
    avg_monthly_trades: float = 0.0
    extra: dict[str, float] = field(default_factory=dict)


def calculate_metrics(
    returns: pd.Series,
    annual_trading_days: int = 252,
    risk_free_rate: float = 0.03,
    weights_history: pd.DataFrame | None = None,
    portfolio_weights: pd.Series | None = None,
    benchmark_weights: pd.Series | None = None,
    trades: list | None = None,
) -> BacktestMetrics:
    returns = returns.dropna()
    if len(returns) == 0:
        m = BacktestMetrics()
        _populate_position_fields(
            m, weights_history, portfolio_weights, benchmark_weights, trades
        )
        return m

    log_returns = np.log1p(returns.clip(lower=-1.0 + 1e-10))
    total_return = float(np.exp(np.sum(log_returns)) - 1)
    n_days = len(returns)
    annual_return = (
        (1 + total_return) ** (annual_trading_days / n_days) - 1 if n_days > 0 else 0.0
    )

    volatility = float(returns.std() * np.sqrt(annual_trading_days))

    daily_rf = risk_free_rate / annual_trading_days
    excess = returns - daily_rf
    sharpe = (
        float(excess.mean() * annual_trading_days / volatility)
        if volatility > 0
        else 0.0
    )

    equity = (1 + returns).cumprod()
    peak = equity.cummax()
    drawdown = (equity - peak) / peak  # 负值表示亏损
    max_drawdown_signed = float(drawdown.min())  # 最负即最大回撤
    max_dd = abs(max_drawdown_signed)

    calmar = (
        float(annual_return / max_dd)
        if abs(max_dd) > 1e-10
        else (float("nan") if abs(max_dd) <= 1e-12 else float(annual_return / max_dd))
    )

    win_rate = float((returns > 0).mean())

    downside = returns[returns < 0]
    downside_std = (
        float(downside.std() * np.sqrt(annual_trading_days))
        if len(downside) > 0
        else 0.0
    )
    sortino = (
        float((annual_return - risk_free_rate) / downside_std)
        if downside_std > 0
        else 0.0
    )

    var_95 = float(returns.quantile(0.05))
    cvar_95 = (
        float(returns[returns <= var_95].mean())
        if len(returns[returns <= var_95]) > 0
        else 0.0
    )

    m = BacktestMetrics(
        total_return=total_return,
        annual_return=annual_return,
        volatility=volatility,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        max_drawdown=max_drawdown_signed,
        calmar_ratio=calmar,
        win_rate=win_rate,
        var_95=var_95,
        cvar_95=cvar_95,
    )
    _populate_position_fields(
        m, weights_history, portfolio_weights, benchmark_weights, trades
    )
    return m


def _populate_position_fields(
    m: BacktestMetrics,
    weights_history: pd.DataFrame | None,
    portfolio_weights: pd.Series | None,
    benchmark_weights: pd.Series | None,
    trades: list | None,
) -> None:
    if weights_history is not None and not weights_history.empty:
        m.turnover_ratio = calculate_turnover(weights_history)
    if portfolio_weights is not None and not portfolio_weights.empty:
        m.avg_concentration = calculate_concentration(portfolio_weights)
        if benchmark_weights is not None and not benchmark_weights.empty:
            m.avg_active_share = calculate_active_share(
                portfolio_weights, benchmark_weights
            )
    if trades is not None:
        m.avg_holding_period = calculate_holding_period(trades)


def calculate_turnover(weights_history: pd.DataFrame) -> float:
    if weights_history.empty or len(weights_history) < 2:
        return 0.0
    aligned = weights_history.fillna(0.0)
    diffs = aligned.diff().abs().iloc[1:]
    turnovers = diffs.sum(axis=1) / 2.0
    return float(turnovers.mean()) if not turnovers.empty else 0.0


def calculate_active_share(
    portfolio_weights: pd.Series, benchmark_weights: pd.Series
) -> float:
    combined = portfolio_weights.index.union(benchmark_weights.index)
    p = portfolio_weights.reindex(combined, fill_value=0.0)
    b = benchmark_weights.reindex(combined, fill_value=0.0)
    return float(0.5 * (p - b).abs().sum())


def calculate_concentration(weights: pd.Series) -> float:
    weights = weights[weights > 0]
    if weights.empty:
        return 0.0
    n = len(weights)
    hhi = float((weights**2).sum())
    if n <= 1:
        return 1.0
    return (hhi - 1.0 / n) / (1.0 - 1.0 / n)


def calculate_holding_period(trades: list) -> float:
    holding_days = []
    for t in trades:
        if hasattr(t, "holding_days"):
            holding_days.append(t.holding_days)
        elif isinstance(t, dict):
            buy = t.get("buy_date")
            sell = t.get("sell_date")
            if buy and sell:
                if hasattr(buy, "date"):
                    buy = buy.date()
                if hasattr(sell, "date"):
                    sell = sell.date()
                if hasattr(buy, "strftime") and hasattr(sell, "strftime"):
                    delta = (sell - buy).days
                    holding_days.append(delta)
    return float(np.mean(holding_days)) if holding_days else 0.0


from ..backtesting.types import PeriodBreakdown, RollingMetrics


def calculate_period_breakdown(
    returns: pd.Series,
) -> PeriodBreakdown:
    if returns.empty:
        return PeriodBreakdown(
            monthly_returns=pd.DataFrame(),
            yearly_returns=pd.Series(),
            monthly_win_rate=0.0,
            yearly_win_rate=0.0,
            best_month=("", 0.0),
            worst_month=("", 0.0),
            best_year=("", 0.0),
            worst_year=("", 0.0),
        )
    if isinstance(returns, pd.DataFrame):
        returns = returns.iloc[:, 0]
    if not isinstance(returns.index, pd.DatetimeIndex):
        return PeriodBreakdown(
            monthly_returns=pd.DataFrame(),
            yearly_returns=pd.Series(),
            monthly_win_rate=0.0,
            yearly_win_rate=0.0,
            best_month=("", 0.0),
            worst_month=("", 0.0),
            best_year=("", 0.0),
            worst_year=("", 0.0),
        )
    monthly = (1 + returns).groupby(
        [returns.index.year, returns.index.month]
    ).prod() - 1
    monthly.name = "return"
    monthly.index.names = ["year", "month"]
    heatmap = monthly.unstack(level="month")

    def _format_month(m):
        if isinstance(m, tuple):
            return f"{int(m[-1]):02d}"
        return f"{int(m):02d}"

    heatmap.columns = [_format_month(m) for m in heatmap.columns]

    yearly = (1 + returns).groupby(returns.index.year).prod() - 1
    yearly.name = "return"

    monthly_win = float((monthly > 0).mean())
    yearly_win = float((yearly > 0).mean()) if len(yearly) > 0 else 0.0

    def _format_best_month(idx):
        if isinstance(idx, tuple):
            return f"{idx[0]}-{idx[1]:02d}"
        return str(idx)

    best_m = (
        (_format_best_month(monthly.idxmax()), float(monthly.max()))
        if len(monthly) > 0
        else ("", 0.0)
    )
    worst_m = (
        (_format_best_month(monthly.idxmin()), float(monthly.min()))
        if len(monthly) > 0
        else ("", 0.0)
    )

    best_y = (
        (str(yearly.idxmax()), float(yearly.max())) if len(yearly) > 0 else ("", 0.0)
    )
    worst_y = (
        (str(yearly.idxmin()), float(yearly.min())) if len(yearly) > 0 else ("", 0.0)
    )

    return PeriodBreakdown(
        monthly_returns=heatmap,
        yearly_returns=yearly,
        monthly_win_rate=monthly_win,
        yearly_win_rate=yearly_win,
        best_month=best_m,
        worst_month=worst_m,
        best_year=best_y,
        worst_year=worst_y,
    )


def calculate_rolling_metrics(
    returns: pd.Series,
    window: int = 60,
    annual_trading_days: int = 252,
    risk_free_rate: float = 0.03,
) -> RollingMetrics:
    if returns.empty or len(returns) < window:
        empty = pd.Series(dtype=float)
        return RollingMetrics(
            rolling_sharpe=empty,
            rolling_volatility=empty,
            rolling_drawdown=empty,
            rolling_win_rate=empty,
            window=window,
        )

    roll_vol = returns.rolling(window).std() * np.sqrt(annual_trading_days)
    daily_rf = risk_free_rate / annual_trading_days
    roll_excess = returns.rolling(window).mean() * annual_trading_days - risk_free_rate
    roll_sharpe = roll_excess / roll_vol.replace(0, np.nan)

    equity = (1 + returns).cumprod()
    rolling_max = equity.rolling(window).max()
    roll_dd = (rolling_max - equity) / rolling_max

    roll_win = returns.rolling(window).apply(lambda x: float((x > 0).mean()), raw=True)

    return RollingMetrics(
        rolling_sharpe=roll_sharpe,
        rolling_volatility=roll_vol,
        rolling_drawdown=roll_dd,
        rolling_win_rate=roll_win,
        window=window,
    )


# ═══════════════════════════════════════════════════════════════════════
# T0 baseline-diagnostic "B tier" metrics — pure statistics, no external
# component dependency (see docs/plans/backend_tasks/T0_baseline_diagnostic.md).
# ═══════════════════════════════════════════════════════════════════════


def calculate_excess_recovery_days(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
) -> float:
    """Trading days for the excess (strategy - benchmark) equity curve to
    recover from its worst drawdown back to the pre-drawdown peak.

    "Recovery" is measured from the trough of the single deepest excess
    drawdown to the first later date on which excess equity closes at or
    above the peak value that preceded that trough. Returns ``0.0`` if the
    excess curve never draws down, and ``nan`` if it draws down but has not
    recovered by the end of the series.
    """
    common = strategy_returns.dropna().align(benchmark_returns.dropna(), join="inner")
    if len(common[0]) < 2:
        return float("nan")
    excess = common[0] - common[1]
    equity = (1 + excess).cumprod()
    peak = equity.cummax()
    drawdown = equity / peak - 1.0
    if (drawdown >= 0).all():
        return 0.0
    trough_pos = int(np.argmin(drawdown.to_numpy()))
    peak_at_trough = peak.iloc[trough_pos]
    after = equity.iloc[trough_pos + 1 :]
    recovered = after[after >= peak_at_trough]
    if recovered.empty:
        return float("nan")
    recovery_pos = equity.index.get_loc(recovered.index[0])
    return float(recovery_pos - trough_pos)


def calculate_excess_period_win_rate(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
    freq: str = "ME",
) -> float:
    """Fraction of resampled periods (default calendar month) with positive
    excess (strategy - benchmark) return.

    Args:
        freq: pandas offset alias for the resample period, e.g. ``"ME"``
            (month-end, default — 月胜率) or ``"W"`` (week — 周胜率).
            Requires a ``DatetimeIndex`` on both inputs.
    """
    common = strategy_returns.dropna().align(benchmark_returns.dropna(), join="inner")
    if len(common[0]) == 0:
        return 0.0
    if not isinstance(common[0].index, pd.DatetimeIndex):
        msg = "strategy_returns/benchmark_returns need a DatetimeIndex"
        raise TypeError(msg)
    excess = common[0] - common[1]
    period_excess = (
        (1 + excess).groupby(pd.Grouper(freq=freq)).apply(lambda x: x.prod() - 1)
    )
    period_excess = period_excess.dropna()
    if period_excess.empty:
        return 0.0
    return float((period_excess > 0).mean())


def calculate_effective_holdings(
    weights: pd.Series | pd.DataFrame,
    threshold: float = 0.001,
) -> float | pd.Series:
    """Count of positions with weight above ``threshold`` (default 0.1%,
    i.e. "权重 > 1‰ 的股票数").

    Args:
        weights: a single weight vector (``Series``, symbol -> weight) or a
            date x symbol weight history (``DataFrame``).

    Returns:
        ``float`` for a single vector, or a per-date ``Series`` of counts
        for a weight history.
    """
    if isinstance(weights, pd.Series):
        return float((weights.abs() > threshold).sum())
    return (weights.abs() > threshold).sum(axis=1).astype(float)


def calculate_market_cap_tier_weights(
    weights: pd.DataFrame,
    market_cap: pd.DataFrame,
    tiers: tuple[float, ...] = (0.7, 0.9),
    labels: tuple[str, ...] = ("small", "mid", "large"),
) -> pd.DataFrame:
    """Portfolio weight sum per market-cap tier, per date ("市值分层分布").

    Tiers are defined per date from the cross-sectional market-cap
    percentile rank over the columns shared by ``weights`` and
    ``market_cap`` (the full universe present in both panels that day, not
    just the held names), so a name's tier reflects its rank among all
    covered symbols, not only the portfolio. ``tiers`` gives the ascending
    cumulative cut points, e.g. ``(0.7, 0.9)`` with the default labels
    means small=[0,70%), mid=[70%,90%), large=[90%,100%].

    Symbols with a missing market-cap value on a given date fall into no
    tier that day (their weight is excluded from every column), so a row's
    total can be less than the portfolio's total weight that day.
    """
    if len(labels) != len(tiers) + 1:
        msg = "labels must have exactly one more entry than tiers"
        raise ValueError(msg)
    idx = weights.index.intersection(market_cap.index)
    cols = weights.columns.intersection(market_cap.columns)
    w = weights.loc[idx, cols]
    cap = market_cap.loc[idx, cols]
    ranks = cap.rank(axis=1, pct=True)
    cut_points = (*tiers, 1.0 + 1e-9)
    out = pd.DataFrame(0.0, index=idx, columns=list(labels))
    lower = 0.0
    for label, upper in zip(labels, cut_points, strict=True):
        mask = (ranks > lower) & (ranks <= upper)
        out[label] = w.where(mask, 0.0).sum(axis=1)
        lower = upper
    return out
