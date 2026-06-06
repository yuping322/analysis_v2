"""Statistical significance tests — Bootstrap CI, t-test, sensitivity analysis."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats


@dataclass
class SignificanceResult:
    sharpe_ci: tuple[float, float] = (0.0, 0.0)
    annual_return_ci: tuple[float, float] = (0.0, 0.0)
    sharpe_t_stat: float = 0.0
    sharpe_p_value: float = 1.0
    return_t_stat: float = 0.0
    return_p_value: float = 1.0
    bootstrap_samples: int = 1000
    confidence_level: float = 0.95


def bootstrap_sharpe_ci(
    returns: pd.Series,
    n_samples: int = 1000,
    confidence_level: float = 0.95,
    annual_trading_days: int = 252,
    risk_free_rate: float = 0.03,
    seed: int | None = None,
) -> tuple[float, float]:
    """Bootstrap confidence interval for Sharpe ratio.

    Returns:
        (lower_bound, upper_bound)
    """
    returns = returns.dropna()
    if len(returns) < 10:
        return (0.0, 0.0)

    rng = np.random.default_rng(seed)
    n = len(returns)
    daily_rf = risk_free_rate / annual_trading_days

    idx = rng.integers(0, n, size=(n_samples, n))
    samples = returns.values[idx]
    excess = samples - daily_rf
    mu = excess.mean(axis=1) * annual_trading_days
    sigma = samples.std(axis=1, ddof=1) * np.sqrt(annual_trading_days)
    if (sigma == 0).all():
        return (np.nan, np.nan)
    sharpe_values = np.divide(mu, sigma, out=np.zeros_like(mu), where=sigma > 0)

    alpha = 1 - confidence_level
    lower = float(np.percentile(sharpe_values, alpha / 2 * 100))
    upper = float(np.percentile(sharpe_values, (1 - alpha / 2) * 100))
    return (lower, upper)


def bootstrap_annual_return_ci(
    returns: pd.Series,
    n_samples: int = 1000,
    confidence_level: float = 0.95,
    annual_trading_days: int = 252,
    seed: int | None = None,
) -> tuple[float, float]:
    """Bootstrap confidence interval for annualized return."""
    returns = returns.dropna()
    if len(returns) < 10:
        return (0.0, 0.0)

    rng = np.random.default_rng(seed)
    n = len(returns)

    idx = rng.integers(0, n, size=(n_samples, n))
    samples = returns.values[idx]
    total_ret = np.prod(1 + samples, axis=1) - 1
    ann_values = (1 + total_ret) ** (annual_trading_days / n) - 1

    alpha = 1 - confidence_level
    lower = float(np.percentile(ann_values, alpha / 2 * 100))
    upper = float(np.percentile(ann_values, (1 - alpha / 2) * 100))
    return (lower, upper)


def t_test_against_benchmark(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
) -> tuple[float, float]:
    """One-sample t-test: is mean excess return significantly different from zero?

    Returns:
        (t_statistic, p_value)
    """
    if isinstance(strategy_returns, pd.DataFrame):
        strategy_returns = strategy_returns.iloc[:, 0]
    if isinstance(benchmark_returns, pd.DataFrame):
        benchmark_returns = benchmark_returns.iloc[:, 0]
    common = strategy_returns.align(benchmark_returns, join="inner")
    if len(common[0]) < 3:
        return (0.0, 1.0)
    excess = common[0] - common[1]
    t_stat, p_val = scipy_stats.ttest_1samp(excess, 0.0)
    return (float(t_stat), float(p_val))


def sensitivity_analysis(
    base_returns_fn: Callable,
    param_name: str,
    param_values: list[Any],
    base_kwargs: dict | None = None,
) -> pd.DataFrame:
    """Parameter sensitivity analysis on a backtest function.

    Args:
        base_returns_fn: Function that takes **kwargs and returns a pd.Series of returns.
        param_name: The parameter name to vary.
        param_values: Values of the parameter to test.
        base_kwargs: Fixed keyword arguments.

    Returns:
        DataFrame with columns: param_value, sharpe_ratio, annual_return, volatility, max_drawdown
    """
    from analysis_v2.backtesting.metrics import calculate_metrics

    if base_kwargs is None:
        base_kwargs = {}

    records = []
    for val in param_values:
        kwargs = dict(base_kwargs)
        kwargs[param_name] = val
        try:
            rets = base_returns_fn(**kwargs)
            if isinstance(rets, pd.Series):
                m = calculate_metrics(rets)
                records.append(
                    {
                        param_name: val,
                        "sharpe_ratio": m.sharpe_ratio,
                        "annual_return": m.annual_return,
                        "volatility": m.volatility,
                        "max_drawdown": m.max_drawdown,
                    }
                )
        except Exception:
            records.append({param_name: val, "sharpe_ratio": None})
    return pd.DataFrame(records)


def calculate_significance(
    returns: pd.Series,
    benchmark_returns: pd.Series | None = None,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    annual_trading_days: int = 252,
    risk_free_rate: float = 0.03,
    seed: int | None = None,
) -> SignificanceResult:
    """One-stop statistical significance computation."""
    rets = returns.dropna()
    if len(rets) < 5:
        return SignificanceResult(
            bootstrap_samples=n_bootstrap, confidence_level=confidence_level
        )

    sharpe_ci = bootstrap_sharpe_ci(
        rets, n_bootstrap, confidence_level, annual_trading_days, risk_free_rate, seed
    )
    ann_ci = bootstrap_annual_return_ci(
        rets, n_bootstrap, confidence_level, annual_trading_days, seed
    )

    t_stat, p_val = 0.0, 1.0
    if benchmark_returns is not None and len(benchmark_returns.dropna()) >= 3:
        t_stat, p_val = t_test_against_benchmark(rets, benchmark_returns)

    return SignificanceResult(
        sharpe_ci=sharpe_ci,
        annual_return_ci=ann_ci,
        sharpe_t_stat=t_stat,
        sharpe_p_value=p_val,
        return_t_stat=t_stat,
        return_p_value=p_val,
        bootstrap_samples=n_bootstrap,
        confidence_level=confidence_level,
    )
