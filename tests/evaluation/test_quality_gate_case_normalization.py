"""Regression test: QualityAnalyzer._analyze_ic's column-case-normalization
fix must apply to every period in ic_by_period, not just the primary one.

A prior fix (documented in _analyze_ic as "Bug fix (P0)") handled a
factor/returns column-case mismatch by uppercasing both factor_panel and
primary_returns when their initial column intersection came back empty.
But returns_by_period's non-primary periods were never renamed — so once
factor_panel got uppercased, cross_sectional_ic(factor_panel, rp) for any
period other than periods[0] compared uppercase factor columns against the
still-mixed-case rp columns, silently found zero overlap, and dropped that
period from ic_by_period instead of raising (the entries are only added
"if len(v) >= min_periods").
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.evaluation.statistics.quality_gate import QualityAnalyzer


def _make_case_mismatched_panels(seed: int = 11, n_dates: int = 120, n_stocks: int = 30):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-01", periods=n_dates)
    upper_cols = [f"S{i:03d}" for i in range(n_stocks)]
    lower_cols = [c.lower() for c in upper_cols]

    # factor_panel uses uppercase symbols; returns panels (as if sourced
    # from a different upstream step) use lowercase — the mismatch that
    # triggers the normalization branch.
    factor_panel = pd.DataFrame(
        rng.normal(size=(n_dates, n_stocks)), index=dates, columns=upper_cols
    )
    returns_1 = pd.DataFrame(
        rng.normal(scale=0.02, size=(n_dates, n_stocks)), index=dates, columns=lower_cols
    )
    returns_5 = pd.DataFrame(
        rng.normal(scale=0.02, size=(n_dates, n_stocks)), index=dates, columns=lower_cols
    )
    return factor_panel, {1: returns_1, 5: returns_5}


def test_ic_by_period_populated_for_every_period_despite_case_mismatch():
    factor_panel, returns_panel = _make_case_mismatched_panels()

    analyzer = QualityAnalyzer(config={"periods": [1, 5], "min_periods": 20})
    result = analyzer.validate_factor(factor_panel, returns_panel, factor_name="f1")

    assert 1 in result.ic_analysis.ic_by_period, "primary period missing from ic_by_period"
    assert 5 in result.ic_analysis.ic_by_period, (
        "non-primary period silently dropped from ic_by_period — the "
        "case-normalization fix did not propagate to returns_by_period"
    )
    assert np.isfinite(result.ic_analysis.ic_by_period[5])
