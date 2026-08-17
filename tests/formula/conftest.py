"""Shared fixtures for formula / expression engine tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def single_stock_ohlcv() -> pd.DataFrame:
    """单票 OHLCV，60 个交易日。"""
    dates = pd.date_range("2026-01-01", periods=60, freq="D")
    n = len(dates)
    return pd.DataFrame(
        {
            "open": 100.0 + np.arange(n) * 0.1,
            "high": 105.0 + np.arange(n) * 0.1,
            "low": 95.0 + np.arange(n) * 0.1,
            "close": 100.0 + np.arange(n) * 0.2,
            "volume": 1_000_000.0 + np.arange(n) * 1_000,
            "amount": (100.0 + np.arange(n) * 0.2)
            * (1_000_000.0 + np.arange(n) * 1_000),
        },
        index=dates,
    )


@pytest.fixture
def single_stock_ohlcv_extended() -> pd.DataFrame:
    """单票 OHLCV，含 market_cap / total_shares。"""
    dates = pd.date_range("2026-01-01", periods=30, freq="D")
    n = len(dates)
    close = 100.0 + np.arange(n) * 0.5
    return pd.DataFrame(
        {
            "open": close - 0.5,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": np.full(n, 2_000_000.0),
            "amount": close * np.full(n, 2_000_000.0),
            "market_cap": close * 1e9,
            "total_shares": np.full(n, 1e7),
        },
        index=dates,
    )


@pytest.fixture
def close_panel() -> pd.DataFrame:
    """Panel: index=date, columns=symbol（用于 evaluate_panel_expression）。"""
    dates = pd.date_range("2026-01-01", periods=10, freq="D")
    symbols = ["A", "B", "C"]
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        rng.random((len(dates), len(symbols))) * 10 + 50,
        index=dates,
        columns=symbols,
    )


@pytest.fixture
def close_panel_deterministic() -> pd.DataFrame:
    """可预测的 panel，便于截面 rank 断言。"""
    dates = pd.date_range("2026-01-01", periods=3, freq="D")
    symbols = ["A", "B", "C"]
    return pd.DataFrame(
        [
            [1.0, 2.0, 3.0],
            [3.0, 2.0, 1.0],
            [2.0, 2.0, 2.0],
        ],
        index=dates,
        columns=symbols,
    )
