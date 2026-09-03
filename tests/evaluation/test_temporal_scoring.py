"""Tests for temporal scoring."""

import numpy as np
import pandas as pd

from analysis_v2.evaluation.statistics.scoring.temporal_scoring import (
    CompositeScoreResult,
    TemporalFactorScore,
    TemporalScoreConfig,
    compute_temporal_score,
    percentile_normalize,
    zscore_normalize,
)


def test_temporal_score_config():
    c = TemporalScoreConfig()
    assert c.normalization_method == "percentile"
    assert c.percentile_rolling_window == 252


def test_factor_score():
    s = pd.Series([1, 2, 3])
    fs = TemporalFactorScore(
        factor_name="momentum",
        raw_values=s,
        normalized_values=s,
        scores=s,
        score_components={"norm": s},
    )
    assert fs.factor_name == "momentum"
    assert len(fs.raw_values) == 3


def test_percentile_normalize():
    series = pd.Series(np.random.randn(300))
    normalized = percentile_normalize(series, window=252)
    assert len(normalized) == len(series)
    assert 0 <= normalized.iloc[-1] <= 1 if not pd.isna(normalized.iloc[-1]) else True


def test_zscore_normalize():
    series = pd.Series(np.random.randn(300))
    normalized = zscore_normalize(series, window=252)
    assert len(normalized) == len(series)


def test_zscore_normalize_short_series():
    series = pd.Series([1, 2, 3])
    normalized = zscore_normalize(series, window=5)
    assert len(normalized) == 3


def test_compute_temporal_score_basic():
    factors = {
        "momentum": pd.Series(np.random.randn(300) + 0.01),
        "volatility": pd.Series(np.random.randn(300) * 0.01),
    }
    result = compute_temporal_score(factors)
    assert isinstance(result, CompositeScoreResult)
    assert "momentum" in result.composite.columns


def test_compute_temporal_score_single_factor():
    factors = {"momentum": pd.Series(np.random.randn(300))}
    result = compute_temporal_score(factors)
    assert "momentum" in result.composite.columns


def test_compute_temporal_score_empty():
    result = compute_temporal_score({})
    assert result.composite.empty
    assert result.weights == {}
