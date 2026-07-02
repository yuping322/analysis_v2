"""Shared fixtures for evaluation module tests."""

import numpy as np
import pandas as pd
import pytest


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
