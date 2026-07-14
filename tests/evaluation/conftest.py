"""Shared fixtures for evaluation module tests."""

import numpy as np
import pandas as pd
import pytest

# 提前把 analysis_v2.backtesting.walk_forward 真实导入并缓存进 sys.modules。
#
# 本目录里若干测试文件（test_factor_report.py 等）在模块级用
# sys.modules.setdefault("analysis_v2.backtesting", MagicMock()) 隔离重依赖，
# 这个替换在整条 pytest 会话里一直生效（setdefault 不会被后来者覆盖），会让
# 任何在它之后才发生的 `from analysis_v2.backtesting.walk_forward import X`
# 因为父包对象变成 MagicMock 而找不到真实子模块。conftest.py 在本目录下
# 保证最先加载（先于任何 test_*.py 被收集），在这里预先导入一次，把真实的
# walk_forward 子模块缓存进 sys.modules——后续的
# `from analysis_v2.backtesting.walk_forward import X` 会直接命中缓存，不再
# 依赖父包对象的 __path__ 解析，不受同会话里其他文件的 mock 顺序影响。
import analysis_v2.backtesting.walk_forward  # noqa: F401


def _make_panel(n_dates=100, n_symbols=50, seed=42):
    """Helper: create a standard panel."""
    np.random.seed(seed)
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")
    symbols = [f"S{i:04d}" for i in range(n_symbols)]
    return pd.DataFrame(
        np.random.randn(n_dates, n_symbols), index=dates, columns=symbols
    )


@pytest.fixture
def panel_50x100():
    """50 stocks × 100 trading days of random normal data."""
    return _make_panel(100, 50, seed=42)


@pytest.fixture
def panel_20x50():
    """20 stocks × 50 trading days."""
    return _make_panel(50, 20, seed=42)


@pytest.fixture
def close_and_returns():
    """
    Generate consistent close prices and forward returns.
    Returns:
        close: DataFrame (date x symbol)
        fwd_returns: dict {1: DataFrame(date x symbol)}
    """
    np.random.seed(42)
    dates = pd.date_range("2024-01-01", periods=150, freq="D")
    symbols = [f"S{i:04d}" for i in range(50)]

    # Random walk close prices
    log_rets = np.random.randn(150, 50) * 0.02
    log_prices = np.cumsum(log_rets, axis=0)
    close = 100 * np.exp(log_prices)
    close = pd.DataFrame(close, index=dates, columns=symbols)

    # Forward 1-day return: fwd_ret_t = close_{t+1} / close_t - 1
    fwd_1 = close.pct_change().shift(-1)
    fwd_1 = fwd_1.iloc[:-1].dropna(how="all")
    returns = {1: fwd_1}

    return close, returns


@pytest.fixture
def strong_factor_panel(close_and_returns):
    """
    Strong predictive factor: positively correlated with forward returns.
    factor = 2 * fwd_return + noise → IC should be ~0.8
    """
    close, returns = close_and_returns
    fwd = returns[1]
    np.random.seed(123)
    noise = np.random.randn(*fwd.shape) * 0.01
    factor = 2.0 * fwd.values + noise
    return pd.DataFrame(factor, index=fwd.index, columns=fwd.columns)


@pytest.fixture
def negative_factor_panel(close_and_returns):
    """
    Negative predictive factor: negatively correlated with forward returns.
    factor = -2 * fwd_return + noise → IC should be ~ -0.8
    """
    close, returns = close_and_returns
    fwd = returns[1]
    np.random.seed(456)
    noise = np.random.randn(*fwd.shape) * 0.01
    factor = -2.0 * fwd.values + noise
    return pd.DataFrame(factor, index=fwd.index, columns=fwd.columns)


@pytest.fixture
def random_factor_panel(close_and_returns):
    """
    Random noise factor: no predictive power.
    """
    close, returns = close_and_returns
    fwd = returns[1]
    np.random.seed(99)
    return pd.DataFrame(
        np.random.randn(*fwd.shape), index=fwd.index, columns=fwd.columns
    )


@pytest.fixture
def returns_panel(close_and_returns):
    """Forward 1-day returns panel."""
    return close_and_returns[1]


@pytest.fixture
def close_panel(close_and_returns):
    """Close price panel."""
    return close_and_returns[0]
