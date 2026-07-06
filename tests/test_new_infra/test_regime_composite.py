"""Tests for signals/regime_composite.py."""

import numpy as np
import pandas as pd
import pytest

from analysis_v2.signals.regime_composite import (
    CompositeRegimeSignal,
    GMMRegimeClassifier,
    QuantileRegimeClassifier,
    RegimeCompositeConfig,
    reduce_regime_labels,
)


# ── CompositeRegimeSignal ───────────────────────────────────────


def test_composite_regime_signal_basic():
    dates = pd.date_range("2026-01-01", periods=100, freq="D")
    premium = pd.Series(np.random.randn(100).cumsum(), index=dates)
    n_up = pd.Series(np.random.randint(0, 50, 100), index=dates)
    spread = pd.Series(np.random.rand(100) * 5, index=dates)

    signal = CompositeRegimeSignal(RegimeCompositeConfig(lookback=20, smooth_window=3))
    score = signal.compute(premium, n_up, spread)
    assert isinstance(score, pd.Series)
    assert len(score) == len(dates)
    assert not score.isna().all()


def test_composite_regime_signal_short_series():
    dates = pd.date_range("2026-01-01", periods=5, freq="D")
    premium = pd.Series(np.random.randn(5), index=dates)
    n_up = pd.Series(np.random.randint(0, 10, 5), index=dates)

    signal = CompositeRegimeSignal()
    score = signal.compute(premium, n_up)
    # too short for z-score (need >5)
    assert isinstance(score, pd.Series)
    assert len(score) == 5


def test_composite_regime_signal_empty():
    signal = CompositeRegimeSignal()
    premium = pd.Series(dtype=float)
    n_up = pd.Series(dtype=float)
    score = signal.compute(premium, n_up)
    assert isinstance(score, pd.Series)
    assert score.empty


# ── GMMRegimeClassifier ─────────────────────────────────────────


def test_gmm_fit_predict():
    np.random.seed(42)
    dates = pd.date_range("2026-01-01", periods=100, freq="D")
    f1 = pd.Series(np.random.randn(100), index=dates)
    f2 = pd.Series(np.random.randn(100), index=dates)

    clf = GMMRegimeClassifier(n_states=3)
    clf.fit(f1, f2)
    labels = clf.predict(f1, f2)
    assert len(labels) == 100
    assert len(set(labels)) <= 3

    proba = clf.predict_proba(f1, f2)
    assert proba.shape == (100, 3)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_gmm_predict_before_fit():
    clf = GMMRegimeClassifier()
    with pytest.raises(RuntimeError, match="call fit"):
        clf.predict(pd.Series([1.0]))


def test_gmm_empty_features():
    clf = GMMRegimeClassifier()
    with pytest.raises(ValueError, match="at least one feature"):
        clf.fit()


# ── QuantileRegimeClassifier ────────────────────────────────────


def test_quantile_classify_basic():
    dates = pd.date_range("2026-01-01", periods=100, freq="D")
    series = pd.Series(np.random.randn(100).cumsum(), index=dates)

    clf = QuantileRegimeClassifier(n_quantiles=5, lookback=20)
    labels = clf.classify(series)
    assert len(labels) == 100
    assert (labels.dtype == object) or isinstance(labels.dtype, pd.StringDtype)
    assert labels.notna().any()


def test_quantile_classify_all_nan():
    dates = pd.date_range("2026-01-01", periods=20, freq="D")
    series = pd.Series([np.nan] * 20, index=dates)
    clf = QuantileRegimeClassifier(n_quantiles=3, lookback=10)
    labels = clf.classify(series)
    assert len(labels) == 20


# ── reduce_regime_labels ────────────────────────────────────────


def test_reduce_regime_labels_2state():
    labels = pd.Series(["EXTREME_LOW", "LOW", "MID", "HIGH", "EXTREME_HIGH"])
    reduced = reduce_regime_labels(labels, target=2)
    assert list(reduced) == ["LOW", "LOW", "MID", "HIGH", "HIGH"]


def test_reduce_regime_labels_3state():
    labels = pd.Series(["EXTREME_LOW", "LOW", "MID", "HIGH", "EXTREME_HIGH"])
    reduced = reduce_regime_labels(labels, target=3)
    assert list(reduced) == ["LOW", "LOW", "MID", "HIGH", "HIGH"]


def test_reduce_regime_labels_invalid():
    with pytest.raises(ValueError, match="unsupported"):
        reduce_regime_labels(pd.Series(["LOW"]), target=5)
