"""Tests for single factor backtesting engine."""
import numpy as np
import pandas as pd
import pytest

from analysis_v2.backtesting.engine import single_factor_backtest
from analysis_v2.backtesting.metrics import calculate_metrics, BacktestMetrics
from tests.fixtures_integration import sample_ohlcv_data, sample_factor_panel


def test_single_factor_returns_valid_equity_curve():
    ohlcv = sample_ohlcv_data(n_stocks=3, n_days=126)
    panels = sample_factor_panel(n_stocks=3, n_days=126)
    factor_name = "factor_0"
    factor = panels[factor_name]

    result = single_factor_backtest(
        ohlcv=ohlcv,
        factor=factor,
        factor_name=factor_name,
        initial_capital=1000000,
        n_quantiles=5,
    )

    assert len(result.equity_curve) > 0
    assert result.total_return != 0.0
    assert result.sharpe_ratio != 0.0


def test_long_only_vs_long_short():
    ohlcv = sample_ohlcv_data(n_stocks=3, n_days=126)
    panels = sample_factor_panel(n_stocks=3, n_days=126)
    factor = panels["factor_0"]

    long_result = single_factor_backtest(
        ohlcv=ohlcv, factor=factor, factor_name="f",
        initial_capital=1000000, direction="long",
    )
    both_result = single_factor_backtest(
        ohlcv=ohlcv, factor=factor, factor_name="f",
        initial_capital=1000000, direction="both",
    )

    assert long_result.total_return != 0.0
    assert both_result.total_return != 0.0


def test_commission_and_slippage_reduce_returns():
    ohlcv = sample_ohlcv_data(n_stocks=3, n_days=126)
    panels = sample_factor_panel(n_stocks=3, n_days=126)
    factor = panels["factor_0"]

    result_no_cost = single_factor_backtest(
        ohlcv=ohlcv, factor=factor, factor_name="f",
        initial_capital=1000000, commission=0.0, slippage=0.0,
    )
    result_with_cost = single_factor_backtest(
        ohlcv=ohlcv, factor=factor, factor_name="f",
        initial_capital=1000000, commission=0.003, slippage=0.001,
    )

    assert result_with_cost.total_return <= result_no_cost.total_return + 1e-10


def test_empty_data_returns_graceful_result():
    empty_ohlcv = pd.DataFrame()
    empty_factor = pd.Series(dtype=float)

    result = single_factor_backtest(
        ohlcv=empty_ohlcv, factor=empty_factor, factor_name="empty",
        initial_capital=1000000,
    )

    assert result.total_return == 0.0
    assert len(result.equity_curve) == 0


def test_single_stock_universe():
    ohlcv = sample_ohlcv_data(n_stocks=1, n_days=63)
    panels = sample_factor_panel(n_stocks=1, n_days=63)
    factor = panels["factor_0"]

    result = single_factor_backtest(
        ohlcv=ohlcv, factor=factor, factor_name="f",
        initial_capital=1000000,
    )

    assert len(result.equity_curve) > 0


def test_calculate_metrics():
    returns = pd.Series(np.random.normal(0.001, 0.02, 252))
    metrics = calculate_metrics(returns)

    assert isinstance(metrics, BacktestMetrics)
    assert metrics.total_return != 0.0
    assert metrics.sharpe_ratio != 0.0
    assert metrics.max_drawdown <= 0.0
    assert metrics.volatility > 0.0
