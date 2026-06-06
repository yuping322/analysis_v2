"""Unit tests for evaluation module."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

logging.basicConfig(level=logging.WARNING)

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))


def _make_wide(n_dates: int = 100, n_stocks: int = 200, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=n_dates, freq="D")
    syms = [f"{i:06d}.XSHE" for i in range(n_stocks)]
    factor_vals = rng.normal(size=(n_dates, n_stocks))
    ret_vals = rng.normal(loc=0.001, scale=0.02, size=(n_dates, n_stocks))
    f_w = pd.DataFrame(factor_vals, index=dates, columns=syms)
    r_w = pd.DataFrame(ret_vals, index=dates, columns=syms)
    return f_w, r_w


def test_evaluate_factor_random():
    from analysis_v2.ml.alpha_lab.evaluation import evaluate_factor

    f_w, r_w = _make_wide()
    res = evaluate_factor("test", "test", f_w, r_w)
    assert res.name == "test"
    assert res.n_dates > 50
    assert 0.0 <= res.total_score <= 100.0
    assert res.grade in ["A+", "A", "A-", "B+", "B", "B-", "C+", "C", "C-", "D"]


def test_evaluate_factor_real_factor():
    from analysis_v2.ml.alpha_lab.data import load_factor_panel
    from analysis_v2.ml.alpha_lab.evaluation import evaluate_factor

    fp, rp, _ = load_factor_panel(years=(2026,), min_coverage=0.5, cache_to_parquet=True)
    f_w = fp["market_cap"].unstack(level=1)
    r_w = rp["future_return_1d"].unstack(level=1)
    common_dates = f_w.index.intersection(r_w.index)
    common_syms = f_w.columns.intersection(r_w.columns)
    f_w = f_w.loc[common_dates, common_syms]
    r_w = r_w.loc[common_dates, common_syms]
    res = evaluate_factor("market_cap", "market_cap", f_w, r_w)
    assert res.error is None or res.grade != "D"
    assert 0.0 <= res.total_score <= 100.0


def test_walk_forward_eval_random():
    from analysis_v2.ml.alpha_lab.evaluation import walk_forward_eval

    f_w, r_w = _make_wide()
    res = walk_forward_eval("test", "test", f_w, r_w, n_splits=3, train_years=0.3, val_years=0.1)
    assert res.n_splits > 0
    assert isinstance(res.avg_train_ic_ir, float)
    assert isinstance(res.avg_val_ic_ir, float)


def test_walk_forward_eval_insufficient_data():
    from analysis_v2.ml.alpha_lab.evaluation import walk_forward_eval

    f_w, r_w = _make_wide(n_dates=20, n_stocks=20)
    res = walk_forward_eval("test", "test", f_w, r_w)
    assert res.n_splits == 0
    assert not res.passed


def test_backtest_runner_random():
    from analysis_v2.ml.alpha_lab.evaluation import run_backtest

    f_w, r_w = _make_wide()
    res = run_backtest("test", "test", f_w, r_w, n_quantiles=5)
    assert res.name == "test"
    assert isinstance(res.sharpe_ratio, float)
    assert isinstance(res.max_drawdown, float)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
