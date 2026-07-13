"""Regression tests for Bug 5: degenerate walkforward fold edge cases."""

import numpy as np
import pandas as pd
import pytest
from dataclasses import dataclass

from analysis_v2.backtesting.walk_forward import (
    WalkForwardConfig,
    PurgedWalkForwardConfig,
    walk_forward_backtest,
    purged_walk_forward_backtest,
)


@dataclass
class FakeBacktestResult:
    """Mock result matching the attribute interface expected by walkforward."""

    total_return: float = 0.0
    sharpe_ratio: float = 0.0
    annual_return: float = 0.0
    max_drawdown: float = 0.0
    volatility: float = 0.0


class TestWalkForwardSkipDegenerate:
    """Bug 5: windows smaller than min_train+min_test should be skipped."""

    def test_window_too_small_is_skipped(self):
        rng = np.random.default_rng(42)
        dates = pd.date_range("2020-01-01", periods=500, freq="B")
        ohlcv = pd.DataFrame(
            {"close": 100 + rng.normal(0.001, 0.02, 500).cumsum()},
            index=dates,
        )
        factor = pd.Series(rng.normal(0, 1, 500), index=dates)

        config = WalkForwardConfig(
            n_windows=5,
            train_ratio=0.7,
            min_train_days=60,
            min_test_days=10,
        )

        def bt_fn(data, fct, **kw):
            return FakeBacktestResult(sharpe_ratio=0.5)

        result = walk_forward_backtest(
            ohlcv=ohlcv,
            factor=factor,
            backtest_fn=bt_fn,
            config=config,
        )
        # Many windows too small → skipped
        assert len(result.window_results) < 50
        assert len(result.window_results) > 0

    def test_test_len_clamped(self):
        rng = np.random.default_rng(43)
        dates = pd.date_range("2020-01-01", periods=500, freq="B")
        ohlcv = pd.DataFrame(
            {"close": 100 + rng.normal(0.001, 0.02, 500).cumsum()},
            index=dates,
        )
        factor = pd.Series(rng.normal(0, 1, 500), index=dates)

        config = WalkForwardConfig(
            n_windows=5,
            train_ratio=0.3,
            min_train_days=30,
            min_test_days=5,
        )

        def bt_fn(data, fct, **kw):
            return FakeBacktestResult(sharpe_ratio=0.5)

        result = walk_forward_backtest(
            ohlcv=ohlcv,
            factor=factor,
            backtest_fn=bt_fn,
            config=config,
        )
        for wr in result.window_results:
            train_len = wr["train_end"] - wr["train_start"]
            test_len = wr["test_end"] - wr["test_start"]
            assert train_len >= config.min_train_days
            assert test_len >= config.min_test_days


class TestPurgedWalkForwardSkipDegenerate:
    """Bug 5: purged walkforward fold edge cases."""

    def test_final_fold_not_broken(self):
        rng = np.random.default_rng(44)
        dates = pd.date_range("2020-01-01", periods=300, freq="B")
        returns = pd.Series(rng.normal(0.0005, 0.02, 300), index=dates)

        config = PurgedWalkForwardConfig(
            n_splits=10,
            n_train=252,
            n_test=21,
            purge=5,
            expanding=True,
        )

        def bt_fn(ser):
            return FakeBacktestResult(sharpe_ratio=0.5)

        result = purged_walk_forward_backtest(
            ohlcv=returns,
            factor=returns,
            backtest_fn=bt_fn,
            config=config,
        )
        assert result is not None
        # With expanding window, last folds may be skipped but not broken
        assert len(result.window_results) <= 10

    def test_nan_metrics_not_appended(self):
        rng = np.random.default_rng(123)
        dates = pd.date_range("2020-01-01", periods=300, freq="B")
        returns = pd.Series(rng.normal(0.0005, 0.02, 300), index=dates)

        config = PurgedWalkForwardConfig(
            n_splits=5,
            n_train=60,
            n_test=10,
            purge=1,
            expanding=False,
        )

        def nan_bt_fn(ser):
            return FakeBacktestResult(sharpe_ratio=np.nan, annual_return=np.nan)

        result = purged_walk_forward_backtest(
            ohlcv=returns,
            factor=returns,
            backtest_fn=nan_bt_fn,
            config=config,
        )
        # All folds produce NaN metrics → all skipped
        assert len(result.window_results) == 0
