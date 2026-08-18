"""Tests for backtesting/regime_aware.py."""

import pandas as pd
import pytest

from analysis_v2.backtesting.regime_aware import (
    RegimeConfig,
    _get_rebalance_dates,
    regime_aware_long_short_backtest,
)


def _panel(dates, symbols):
    return pd.DataFrame(
        {s: [1.0 + i * 0.1] * len(dates) for i, s in enumerate(symbols)}, index=dates
    )


def _returns(dates, symbols):
    return pd.DataFrame(
        {
            s: [0.01 * (-1 if i % 2 == 0 else 1)] * len(dates)
            for i, s in enumerate(symbols)
        },
        index=dates,
    )


def test_regime_aware_basic():
    dates = pd.date_range("2026-01-01", periods=60, freq="D")
    symbols = [f"S{i}" for i in range(30)]
    factor = _panel(dates, symbols)
    ret = _returns(dates, symbols)

    config = RegimeConfig(
        regime_detector=None,
        regime_map={
            "DEFAULT": {"weight_mult": 1.0, "cash_pct": 0.0},
        },
    )
    result = regime_aware_long_short_backtest(
        factor, ret, config, long_pct=0.2, short_pct=0.2
    )
    assert "total_return" in result
    assert "final_nav" in result
    assert result["final_nav"] > 0


def test_regime_aware_with_callable_detector():
    dates = pd.date_range("2026-01-01", periods=60, freq="D")
    symbols = [f"S{i}" for i in range(30)]
    factor = _panel(dates, symbols)
    ret = _returns(dates, symbols)

    def dummy_detector(panel):
        return "TRENDING"

    config = RegimeConfig(
        regime_detector=dummy_detector,
        regime_map={
            "TRENDING": {"weight_mult": 1.2, "cash_pct": 0.0},
            "RANGING": {"weight_mult": 0.8, "cash_pct": 0.2},
        },
    )
    result = regime_aware_long_short_backtest(
        factor, ret, config, long_pct=0.2, short_pct=0.2
    )
    assert "total_return" in result
    assert "regime_breakdown" in result
    assert len(result["regime_breakdown"]) > 0


def test_regime_aware_empty_panels():
    empty = pd.DataFrame()
    config = RegimeConfig(regime_map={"DEFAULT": {"weight_mult": 1.0, "cash_pct": 0.0}})
    result = regime_aware_long_short_backtest(empty, empty, config)
    assert "total_return" in result
    assert result["n_dates"] == 0


def test_get_rebalance_dates():
    dates = pd.date_range("2026-01-01", periods=30, freq="D")
    daily = _get_rebalance_dates(dates, "daily")
    assert len(daily) == 30

    monthly = _get_rebalance_dates(dates, "monthly")
    assert len(monthly) <= 2

    weekly = _get_rebalance_dates(dates, "weekly")
    assert len(weekly) > 0

    quarterly = _get_rebalance_dates(dates, "quarterly")
    assert len(quarterly) >= 1
