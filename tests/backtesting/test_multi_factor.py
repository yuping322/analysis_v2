"""Tests for multi-factor backtesting and strategy comparison."""
import numpy as np
import pandas as pd
import pytest

from analysis_v2.backtesting.multi_factor import (
    multi_factor_backtest,
    equal_weight_scheme,
    ic_ir_weight_scheme,
)
from analysis_v2.backtesting.comparison import compare_strategies
from tests.fixtures_integration import sample_ohlcv_data, sample_factor_panel


def test_multi_factor_composite_signal():
    ohlcv = sample_ohlcv_data(n_stocks=3, n_days=126)
    panels = sample_factor_panel(n_stocks=3, n_days=126, n_factors=3)

    result = multi_factor_backtest(
        ohlcv=ohlcv,
        factors=panels,
        factor_names=["factor_0", "factor_1", "factor_2"],
        initial_capital=1000000,
        weight_scheme="equal",
    )

    assert len(result.equity_curve) > 0
    assert result.total_return != 0.0


def test_different_weight_schemes():
    ohlcv = sample_ohlcv_data(n_stocks=3, n_days=126)
    panels = sample_factor_panel(n_stocks=3, n_days=126, n_factors=2)

    result_equal = multi_factor_backtest(
        ohlcv=ohlcv, factors=panels,
        factor_names=["factor_0", "factor_1"],
        initial_capital=1000000, weight_scheme="equal",
    )
    result_icir = multi_factor_backtest(
        ohlcv=ohlcv, factors=panels,
        factor_names=["factor_0", "factor_1"],
        initial_capital=1000000, weight_scheme="ic_ir",
    )

    assert result_equal.total_return != 0.0
    assert result_icir.total_return != 0.0


def test_compare_strategies():
    ohlcv = sample_ohlcv_data(n_stocks=3, n_days=126)
    panels = sample_factor_panel(n_stocks=3, n_days=126, n_factors=2)

    strategies = {
        "equal_weight": {"factor_names": ["factor_0", "factor_1"], "weight_scheme": "equal"},
        "single_factor": {"factor_names": ["factor_0"], "weight_scheme": "equal"},
    }

    results = compare_strategies(
        ohlcv=ohlcv,
        factors=panels,
        strategies=strategies,
        initial_capital=1000000,
    )

    assert len(results) == 2
    for name, r in results.items():
        assert len(r.equity_curve) > 0


def test_equal_weight_scheme():
    weights = equal_weight_scheme(["a", "b", "c"])
    assert np.isclose(sum(weights), 1.0)
    assert len(weights) == 3
    assert all(w == pytest.approx(1 / 3) for w in weights)


def test_ic_ir_weight_scheme():
    factor_rets = {
        "f1": pd.Series(np.random.normal(0.001, 0.02, 100)),
        "f2": pd.Series(np.random.normal(0.002, 0.02, 100)),
    }
    weights = ic_ir_weight_scheme(factor_rets)
    assert np.isclose(sum(weights.values()), 1.0, atol=0.01)
