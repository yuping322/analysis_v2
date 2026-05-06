"""Tests for walk-forward validation."""
import numpy as np
import pandas as pd
import pytest

from analysis_v2.backtesting.walk_forward import (
    WalkForwardConfig, WalkForwardResult, walk_forward_backtest,
)


def test_walk_forward_config_defaults():
    cfg = WalkForwardConfig()
    assert cfg.n_windows == 5
    assert cfg.train_ratio == 0.7
    assert cfg.min_train_days == 252


def test_walk_forward_result_defaults():
    r = WalkForwardResult()
    assert r.avg_oos_sharpe == 0.0
    assert r.stability_score == 0.0


def test_walk_forward_backtest_errors_on_small_data():
    ohlcv = pd.DataFrame({"close": [100] * 50})
    factor = pd.Series([1] * 50)
    cfg = WalkForwardConfig(n_windows=3, min_train_days=100)
    result = walk_forward_backtest(ohlcv, factor, cfg, lambda **kw: None)
    assert result.avg_oos_sharpe == 0.0
