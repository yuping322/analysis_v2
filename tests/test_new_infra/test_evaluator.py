"""Tests for ml/pipelines/evaluator.py"""

import numpy as np
import pandas as pd
import pytest
from analysis_v2.ml.pipelines.evaluator import LongShortEvaluator


def _df(n_dates=10, n_symbols=20):
    dates_list = (
        sorted(pd.date_range("2026-02-01", periods=n_dates, freq="D")) * n_symbols
    )
    symbols = [f"S{si}" for _ in range(n_dates) for si in range(n_symbols)]
    np.random.seed(42)
    return pd.DataFrame(
        {
            "date": dates_list,
            "symbol": symbols,
            "y_pred": np.random.rand(len(dates_list)),
            "y_true": np.random.randn(len(dates_list)) * 0.02,
        }
    )


def test_eval_quantile():
    df = _df()
    e = LongShortEvaluator()
    r = e.evaluate(df, method="quantile", top_pct=0.3, bottom_pct=0.3)
    assert "sharpe" in r
    assert r["n_records"] > 0
    assert r["n_dates"] > 1


def test_eval_top_n():
    df = _df()
    e = LongShortEvaluator()
    r = e.evaluate(df, method="top_n", top_n=3)
    assert "sharpe" in r
    assert r["n_dates"] > 1


def test_eval_rank_weighted():
    df = _df()
    e = LongShortEvaluator()
    r = e.evaluate(df, method="rank_weighted")
    assert "sharpe" in r


def test_eval_small_sample():
    df = pd.DataFrame(
        {
            "date": ["2026-01-01", "2026-01-01"],
            "symbol": ["A", "B"],
            "y_pred": [0.5, 0.6],
            "y_true": [0.01, -0.01],
        }
    )
    e = LongShortEvaluator()
    r = e.evaluate(df, method="quantile")
    assert "error" in r


def test_eval_missing_columns():
    e = LongShortEvaluator()
    with pytest.raises(ValueError, match="missing required columns"):
        e.evaluate(pd.DataFrame({"a": [1]}))


def test_eval_empty_df():
    e = LongShortEvaluator()
    with pytest.raises(ValueError, match="cannot be empty"):
        e.evaluate(pd.DataFrame({"date": [], "symbol": [], "y_pred": [], "y_true": []}))


def test_eval_invalid_method():
    e = LongShortEvaluator()
    with pytest.raises(ValueError, match="method"):
        e.evaluate(_df(), method="invalid")
