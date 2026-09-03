"""Regression tests for quality_gate.py's turnover calculation.

Two bugs fixed together:
1. quantize_factor()'s vectorized path cast non-integer float ranks
   directly to pandas "Int64" (a *safe* cast, which rejects non-integer
   values) without flooring first — it raised TypeError on any ordinary
   factor panel and had zero callers anywhere in the repo, so this was
   never caught.
2. QualityAnalyzer._calculate_turnover_ratio used mean(|Δfactor|) /
   mean(|factor|) as a turnover proxy — a factor-value-change ratio, not
   portfolio turnover. A factor can change value substantially day to day
   while its rank (and therefore top-quantile portfolio membership) stays
   fixed, and vice versa. Replaced with the module's own (previously
   unused) quantile_turnover(), the standard alphalens-style top-quantile
   membership-change metric.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.evaluation.statistics.quality_gate import (
    QualityAnalyzer,
    quantize_factor,
)


def test_quantize_factor_does_not_raise_on_ordinary_data():
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2022-01-01", periods=40)
    cols = [f"S{i:03d}" for i in range(25)]
    factor = pd.DataFrame(rng.normal(size=(40, 25)), index=dates, columns=cols)

    labels = quantize_factor(factor, quantiles=5)
    valid = labels.to_numpy(dtype="float64", na_value=np.nan)
    valid = valid[~np.isnan(valid)]
    assert valid.min() >= 1
    assert valid.max() <= 5
    # every label must be a whole number (1..5), not a leftover fraction
    assert np.array_equal(valid, np.floor(valid))


def test_turnover_ratio_is_bounded_fraction():
    rng = np.random.default_rng(2)
    dates = pd.bdate_range("2022-01-01", periods=60)
    cols = [f"S{i:03d}" for i in range(30)]
    factor = pd.DataFrame(rng.normal(size=(60, 30)), index=dates, columns=cols)

    qa = QualityAnalyzer()
    ratio = qa._calculate_turnover_ratio(factor)
    assert 0.0 <= ratio <= 1.0


def test_turnover_ratio_reflects_rank_stability_not_value_magnitude():
    """A factor whose cross-sectional ranking never changes (even though
    the constant it's built from has large magnitude) must show ~zero
    top-quantile turnover — the old value-change proxy would have scored
    this as having *some* turnover only if the raw values moved, missing
    that rank/portfolio membership is what actually matters.
    """
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2022-01-01", periods=60)
    cols = [f"S{i:03d}" for i in range(30)]

    # Same cross-sectional ranking every day (values scaled by a growing
    # multiplier so |value| and day-to-day |Δvalue| are large, but rank
    # order — and therefore top-quantile membership — never changes).
    base_ranking = rng.normal(size=30)
    scale = np.linspace(1.0, 50.0, 60)
    persistent_rank = pd.DataFrame(
        np.outer(scale, base_ranking), index=dates, columns=cols
    )

    qa = QualityAnalyzer()
    ratio = qa._calculate_turnover_ratio(persistent_rank)
    assert ratio == 0.0, f"expected zero turnover for rank-stable factor, got {ratio}"
