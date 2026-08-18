"""Benchmark comparison metrics — Alpha, Beta, Information Ratio, Capture Ratios."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BenchmarkComparison:
    alpha: float = 0.0
    beta: float = 0.0
    information_ratio: float = 0.0
    tracking_error: float = 0.0
    up_capture: float = 0.0
    down_capture: float = 0.0
    treynor_ratio: float = 0.0
    relative_drawdown: float = 0.0
    rolling_beta: pd.Series | None = None
    beta_stability: float = 0.0


def calculate_alpha_beta(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
    annual_trading_days: int = 252,
    risk_free_rate: float = 0.03,
) -> tuple[float, float]:
    """OLS regression to compute annualized alpha and beta.

    Returns:
        (alpha, beta) where alpha is annualized.

    Note: benchmark_returns must be a RETURN series (small values, typically |v| < 1).
    If the benchmark appears to contain price levels (first value > 1), it will be
    automatically converted to returns to avoid a critical bug where alpha=-1.0
    because the regression treats huge price numbers as returns.
    """
    # Guard against price-level data being accidentally passed instead of returns.
    # Price-level data has values >> 1 (e.g., 4343.88 for CSI 300 index).
    # Return data has values typically in [-1, 1].
    if len(benchmark_returns) > 0 and abs(benchmark_returns.iloc[0]) > 2:
        benchmark_returns = benchmark_returns.pct_change().dropna()
        if benchmark_returns.empty:
            return 0.0, 0.0

    common = strategy_returns.dropna().align(benchmark_returns.dropna(), join="inner")
    if len(common[0]) < 10:
        return 0.0, 0.0
    y = common[0].to_numpy()
    x = common[1].to_numpy()
    daily_rf = risk_free_rate / annual_trading_days
    y_excess = y - daily_rf
    x_excess = x - daily_rf
    beta = (
        np.cov(x_excess, y_excess)[0, 1] / np.var(x_excess)
        if np.var(x_excess) > 0
        else 0.0
    )
    alpha_daily = np.mean(y_excess) - beta * np.mean(x_excess)
    alpha_annual = (1 + alpha_daily) ** annual_trading_days - 1
    return alpha_annual, beta


def calculate_information_ratio(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
    annual_trading_days: int = 252,
) -> tuple[float, float]:
    """Compute information ratio and tracking error.

    Returns:
        (information_ratio, tracking_error)
    """
    if len(benchmark_returns) > 0 and abs(benchmark_returns.iloc[0]) > 2:
        benchmark_returns = benchmark_returns.pct_change().dropna()
    common = strategy_returns.dropna().align(benchmark_returns.dropna(), join="inner")
    if len(common[0]) < 2:
        return 0.0, 0.0
    excess = common[0] - common[1]
    tracking_error = float(excess.std() * np.sqrt(annual_trading_days))
    if tracking_error > 0:
        annual_excess = float(excess.mean() * annual_trading_days)
        ir = annual_excess / tracking_error
    else:
        ir = 0.0
    return ir, tracking_error


def calculate_capture_ratios(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
) -> tuple[float, float]:
    """Compute up-capture and down-capture ratios.

    Up-capture: strategy return / benchmark return on benchmark up days.
    Down-capture: signed strategy return / signed benchmark return on
    benchmark down days.  A strategy that rises while the benchmark falls
    therefore has negative down capture.

    Returns:
        (up_capture, down_capture)
    """
    common = strategy_returns.dropna().align(benchmark_returns.dropna(), join="inner")
    if len(common[0]) < 2:
        return 0.0, 0.0
    strat, bench = common[0], common[1]
    up_mask = bench > 0
    down_mask = bench < 0
    up_sum = bench[up_mask].sum()
    if up_sum != 0:
        up_capture = float(strat[up_mask].sum() / up_sum)
    else:
        up_capture = 0.0
    # Keep the sign: positive strategy returns on benchmark down days are
    # protective and should be represented as negative capture.
    bench_down_sum = bench[down_mask].sum()
    if abs(bench_down_sum) > 1e-10:
        down_capture = float(strat[down_mask].sum() / bench_down_sum)
    else:
        down_capture = 0.0
    return up_capture, down_capture


def calculate_treynor_ratio(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
    annual_trading_days: int = 252,
    risk_free_rate: float = 0.03,
) -> float:
    """Treynor ratio = (annualized return - risk-free rate) / beta."""
    _, beta = calculate_alpha_beta(
        strategy_returns, benchmark_returns, annual_trading_days, risk_free_rate
    )
    if beta <= 0:
        return 0.0
    annual_return = float(
        (1 + strategy_returns.dropna()).prod()
        ** (annual_trading_days / len(strategy_returns.dropna()))
        - 1
    )
    excess = annual_return - risk_free_rate
    return excess / beta if beta > 0 else 0.0


def calculate_rolling_beta(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
    window: int = 60,
) -> pd.Series:
    """Rolling window beta estimation.

    Returns:
        Series of rolling beta values (NaN for windows with insufficient data).
    """
    common = strategy_returns.dropna().align(benchmark_returns.dropna(), join="inner")
    if len(common[0]) < window:
        return pd.Series(dtype=float)
    strat, bench = common[0], common[1]
    rolling_cov = strat.rolling(window).cov(bench)
    rolling_var = bench.rolling(window).var()
    beta = rolling_cov / rolling_var
    return beta.replace([np.inf, -np.inf], np.nan)


def calculate_relative_drawdown(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
) -> float:
    """Maximum relative drawdown of strategy vs benchmark.

    Computed as max drawdown of cumulative excess returns.
    """
    common = strategy_returns.dropna().align(benchmark_returns.dropna(), join="inner")
    if len(common[0]) < 2:
        return 0.0
    excess_cum = (1 + common[0] - common[1]).cumprod()
    peak = excess_cum.cummax()
    dd = (peak - excess_cum) / peak
    return float(dd.max())


def calculate_benchmark_comparison(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
    annual_trading_days: int = 252,
    risk_free_rate: float = 0.03,
    rolling_window: int = 60,
) -> BenchmarkComparison:
    """One-stop benchmark comparison.

    Note: benchmark_returns must be a RETURN series (values typically |v| < 1).
    If the benchmark appears to contain price levels (first value > 2), it will be
    automatically converted to returns to avoid nonsense metrics.
    """
    # Guard against price-level data being accidentally passed instead of returns.
    # Price-level data has values >> 1 (e.g., 4343.88 for CSI 300 index).
    # Return data has values typically in [-1, 1].
    if len(benchmark_returns) > 0 and abs(benchmark_returns.iloc[0]) > 2:
        benchmark_returns = benchmark_returns.pct_change().dropna()
    alpha, beta = calculate_alpha_beta(
        strategy_returns, benchmark_returns, annual_trading_days, risk_free_rate
    )
    ir, te = calculate_information_ratio(
        strategy_returns, benchmark_returns, annual_trading_days
    )
    up_cap, down_cap = calculate_capture_ratios(strategy_returns, benchmark_returns)
    treynor = calculate_treynor_ratio(
        strategy_returns, benchmark_returns, annual_trading_days, risk_free_rate
    )
    rel_dd = calculate_relative_drawdown(strategy_returns, benchmark_returns)
    roll_beta = calculate_rolling_beta(
        strategy_returns, benchmark_returns, rolling_window
    )
    beta_stab = (
        float(roll_beta.dropna().std()) if roll_beta.dropna().shape[0] > 5 else 0.0
    )
    return BenchmarkComparison(
        alpha=alpha,
        beta=beta,
        information_ratio=ir,
        tracking_error=te,
        up_capture=up_cap,
        down_capture=down_cap,
        treynor_ratio=treynor,
        relative_drawdown=rel_dd,
        rolling_beta=roll_beta,
        beta_stability=beta_stab,
    )
