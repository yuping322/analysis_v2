"""Tests for evaluation/statistics/regime_conditional.py."""

import numpy as np
import pandas as pd
import pytest

from analysis_v2.evaluation.statistics import regime_conditional as rc_mod


def _factor_returns(dates, symbols):
    np.random.seed(42)
    factor = pd.DataFrame(
        {s: np.random.randn(len(dates)).cumsum() for s in symbols}, index=dates
    )
    returns = pd.DataFrame(
        {s: np.random.randn(len(dates)) * 0.02 for s in symbols}, index=dates
    )
    return factor, returns


def test_regime_conditional_ic_basic():
    dates = pd.date_range("2026-01-01", periods=60, freq="D")
    symbols = [f"S{i}" for i in range(30)]
    factor, returns = _factor_returns(dates, symbols)
    regime_labels = pd.Series(np.random.choice(["BULL", "BEAR"], size=60), index=dates)

    result = rc_mod.test_regime_conditional_ic(factor, returns, regime_labels)
    assert isinstance(result, rc_mod.RegimeConditionalICResult)
    assert isinstance(result.full_sample_ic, float)
    assert len(result.regime_ic) > 0
    assert len(result.regime_n_days) > 0
    assert result.significance in (
        "significant",
        "not_significant",
        "insufficient_groups",
    )


def test_regime_conditional_ic_too_few_dates():
    dates = pd.date_range("2026-01-01", periods=3, freq="D")
    symbols = ["A", "B"]
    factor, returns = _factor_returns(dates, symbols)
    regime_labels = pd.Series(["X", "Y", "X"], index=dates)
    result = rc_mod.test_regime_conditional_ic(factor, returns, regime_labels)
    assert result.significance == "insufficient_dates"


def test_regime_conditional_ic_single_regime():
    dates = pd.date_range("2026-01-01", periods=30, freq="D")
    symbols = [f"S{i}" for i in range(20)]
    factor, returns = _factor_returns(dates, symbols)
    regime_labels = pd.Series(["ONLY"] * 30, index=dates)

    result = rc_mod.test_regime_conditional_ic(factor, returns, regime_labels)
    assert result.significance == "insufficient_groups"


def test_realization_chain_basic():
    dates = pd.date_range("2026-01-01", periods=200, freq="D")
    a = pd.Series(np.random.randn(200).cumsum(), index=dates)
    b = pd.Series(np.random.randn(200).cumsum(), index=dates)

    results = rc_mod.test_realization_chain(a, b, max_lag=10)
    assert len(results) > 0
    for lag, r in results.items():
        assert r.pair_name == f"lag_{lag:+d}"
        assert isinstance(r.max_corr_value, float)


def test_realization_chain_too_short():
    dates = pd.date_range("2026-01-01", periods=5, freq="D")
    a = pd.Series([1.0] * 5, index=dates)
    b = pd.Series([2.0] * 5, index=dates)

    results = rc_mod.test_realization_chain(a, b, max_lag=3)
    assert results == {}


def test_regime_timing_mannwhitney():
    dates = pd.date_range("2026-01-01", periods=100, freq="D")
    rets = pd.Series(np.random.randn(100) * 0.02, index=dates)
    labels = pd.Series(np.random.choice(["LOW", "HIGH"], size=100), index=dates)

    result = rc_mod.test_regime_timing_significance(rets, labels, method="mannwhitney")
    assert result.method == "mannwhitney"
    assert isinstance(result.significant, bool)
    assert result.p_value >= 0.0


def test_regime_timing_anova():
    dates = pd.date_range("2026-01-01", periods=100, freq="D")
    rets = pd.Series(np.random.randn(100) * 0.02, index=dates)
    labels = pd.Series(np.random.choice(["LOW", "MID", "HIGH"], size=100), index=dates)

    result = rc_mod.test_regime_timing_significance(rets, labels, method="anova")
    assert result.method == "anova"


def test_regime_timing_single_group():
    dates = pd.date_range("2026-01-01", periods=50, freq="D")
    rets = pd.Series(np.random.randn(50), index=dates)
    labels = pd.Series(["ONLY"] * 50, index=dates)

    result = rc_mod.test_regime_timing_significance(rets, labels)
    assert result.significant is False
    assert result.p_value == 1.0


def test_regime_timing_too_few_samples():
    dates = pd.date_range("2026-01-01", periods=5, freq="D")
    rets = pd.Series(np.random.randn(5), index=dates)
    labels = pd.Series(["A", "A", "A", "B", "B"], index=dates)

    result = rc_mod.test_regime_timing_significance(rets, labels, method="mannwhitney")
    assert result.significant is False
