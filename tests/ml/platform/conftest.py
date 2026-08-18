"""Shared fixtures and synthetic data generators for ML platform tests.

Generates reproducible wide-panel (date × symbol) DataFrames with known
statistical properties, so tests can verify exact factor computations
without depending on real market data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="session")
def rng() -> np.random.Generator:
    return np.random.default_rng(42)


@pytest.fixture(scope="session")
def n_dates() -> int:
    return 252  # ~1 trading year


@pytest.fixture(scope="session")
def n_symbols() -> int:
    return 100


@pytest.fixture(scope="session")
def symbols(n_symbols: int) -> list[str]:
    return [f"{i:06d}.SZ" for i in range(1, n_symbols + 1)]


@pytest.fixture(scope="session")
def date_range(n_dates: int) -> pd.DatetimeIndex:
    return pd.bdate_range("2024-01-01", periods=n_dates)


@pytest.fixture(scope="session")
def seed() -> int:
    return 42


@pytest.fixture(scope="session")
def close_panel(
    date_range: pd.DatetimeIndex, symbols: list[str], seed: int
) -> pd.DataFrame:
    """Synthetic close prices — random walk with drift.

    Each symbol gets a log-normal random walk with:
    - 15% annual drift
    - 25% annual vol
    - Starting price ~N(20, 5) clipped to [5, 50]
    """
    rng = np.random.default_rng(seed)
    n = len(date_range)
    k = len(symbols)

    start_prices = np.clip(rng.normal(20, 5, k), 5, 50)
    dr = 0.15 / 252
    vol = 0.25 / np.sqrt(252)

    rets = rng.normal(dr, vol, (n, k))
    prices = start_prices[np.newaxis, :] * np.exp(np.cumsum(rets, axis=0))

    return pd.DataFrame(prices, index=date_range, columns=symbols)


@pytest.fixture(scope="session")
def volume_panel(
    date_range: pd.DatetimeIndex, symbols: list[str], seed: int
) -> pd.DataFrame:
    """Synthetic volume — log-normal, mildly auto-correlated."""
    rng = np.random.default_rng(seed + 1)
    n = len(date_range)
    k = len(symbols)

    base = rng.lognormal(mean=14, sigma=0.8, size=(n, k))
    ar = 0.3
    for i in range(1, n):
        base[i] = ar * base[i - 1] + (1 - ar) * base[i]

    return pd.DataFrame(base.clip(1e6, None), index=date_range, columns=symbols)


@pytest.fixture(scope="session")
def amount_panel(
    date_range: pd.DatetimeIndex, symbols: list[str], seed: int
) -> pd.DataFrame:
    """Synthetic amount (turnover in yuan) — close * volume * factor ≈ yuan."""
    rng = np.random.default_rng(seed + 2)
    n = len(date_range)
    k = len(symbols)

    base = rng.lognormal(mean=18, sigma=0.9, size=(n, k))
    ar = 0.3
    for i in range(1, n):
        base[i] = ar * base[i - 1] + (1 - ar) * base[i]

    return pd.DataFrame(base.clip(5e7, None), index=date_range, columns=symbols)


@pytest.fixture(scope="session")
def high_panel(close_panel: pd.DataFrame, seed: int) -> pd.DataFrame:
    """High approx close * (1 + U[0.005, 0.030])."""
    rng = np.random.default_rng(seed + 3)
    return close_panel * (1 + rng.uniform(0.005, 0.030, close_panel.shape))


@pytest.fixture(scope="session")
def low_panel(close_panel: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Low approx close * (1 - U[0.005, 0.030])."""
    rng = np.random.default_rng(seed + 4)
    return close_panel * (1 - rng.uniform(0.005, 0.030, close_panel.shape))


@pytest.fixture(scope="session")
def pb_panel(close_panel: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Synthetic PB ratio — log-normal ~ N(1.5, 1.0)."""
    rng = np.random.default_rng(seed + 5)
    return pd.DataFrame(
        np.clip(rng.lognormal(mean=0.4, sigma=0.6, size=close_panel.shape), 0.3, 30),
        index=close_panel.index,
        columns=close_panel.columns,
    )


@pytest.fixture(scope="session")
def circ_mv_panel(close_panel: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Synthetic circulating market cap."""
    rng = np.random.default_rng(seed + 6)
    return pd.DataFrame(
        rng.lognormal(mean=22, sigma=1.0, size=close_panel.shape),
        index=close_panel.index,
        columns=close_panel.columns,
    )


@pytest.fixture(scope="session")
def turnover_panel(close_panel: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Synthetic turnover rate."""
    rng = np.random.default_rng(seed + 7)
    return pd.DataFrame(
        np.clip(rng.lognormal(mean=-2, sigma=0.8, size=close_panel.shape), 0.001, 0.5),
        index=close_panel.index,
        columns=close_panel.columns,
    )


@pytest.fixture(scope="session")
def large_net_inflow_panel(close_panel: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Synthetic large net inflow — centered at 0 with wide tails."""
    rng = np.random.default_rng(seed + 8)
    return pd.DataFrame(
        rng.laplace(loc=0, scale=1e7, size=close_panel.shape),
        index=close_panel.index,
        columns=close_panel.columns,
    )


@pytest.fixture(scope="session")
def industry_df() -> pd.DataFrame:
    """Synthetic industry classification with 20 industry codes."""
    symbols = [f"{i:06d}.SZ" for i in range(1, 101)]
    ind_codes = [f"IND_{i % 20:02d}" for i in range(100)]
    return pd.DataFrame({"symbol": symbols, "industry_code": ind_codes})


@pytest.fixture(scope="session")
def close_index_panel(date_range: pd.DatetimeIndex, seed: int) -> pd.Series:
    """Synthetic CSI500 close index."""
    rng = np.random.default_rng(seed + 9)
    n = len(date_range)
    rets = rng.normal(0.0005, 0.012, n)
    prices = 6000 * np.exp(np.cumsum(rets))
    return pd.Series(prices, index=date_range, name="close_index")
