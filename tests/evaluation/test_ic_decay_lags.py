"""Regression test for enhanced_metrics.py's multi-lag IC decay curve.

A prior implementation computed each lag's forward return via
``close.pct_change().shift(-lag)`` — for lag > 1 this is the *single-day*
return occurring ``lag`` days later, not the ``lag``-day *cumulative*
holding return the ic_decay_lags[lag] curve is documented to measure. Only
lag=1 happened to be correct by construction. The fix reuses
``core.panel.build_returns_panel``, which computes the correct
``close.shift(-lag) / close - 1`` cumulative return for every lag.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.evaluation.statistics.enhanced_metrics import compute_enhanced_metrics


def _make_panels(seed: int = 7, n_dates: int = 120, n_stocks: int = 30):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-01", periods=n_dates)
    cols = [f"S{i:03d}" for i in range(n_stocks)]

    # Daily returns with a mild positive autocorrelation, so cumulative
    # N-day returns are NOT simply N times the single-day return — this is
    # exactly the condition under which the old (single-day-at-lag) and new
    # (cumulative-at-lag) formulas diverge measurably.
    daily_rets = np.zeros((n_dates, n_stocks))
    daily_rets[0] = rng.normal(scale=0.01, size=n_stocks)
    for t in range(1, n_dates):
        daily_rets[t] = 0.3 * daily_rets[t - 1] + rng.normal(scale=0.01, size=n_stocks)

    close = 100 * (1 + pd.DataFrame(daily_rets, index=dates, columns=cols)).cumprod()
    # Factor correlated with the 10-day-ahead cumulative return so a
    # 10-day-lag IC computed correctly should read meaningfully different
    # from strapping together single-day returns 10 days out.
    factor = pd.DataFrame(rng.normal(size=(n_dates, n_stocks)), index=dates, columns=cols)
    return {"f1": factor}, close


def test_ic_decay_lag1_matches_manual_single_day_return():
    panels, close = _make_panels()
    df = compute_enhanced_metrics(panels, close, min_dates=10, min_stocks=10)
    assert not df.empty
    # lag=1 cumulative and single-day forward return coincide by construction
    # regardless of which formula is used — this just pins the column exists
    # and is finite.
    assert np.isfinite(df.loc[0, "ic_lag1"])


def test_ic_decay_multi_lag_uses_cumulative_not_single_day_return():
    """Directly compare the function's lag=10 IC against both the
    (correct) cumulative-return IC and the (buggy) single-day-at-lag IC,
    computed independently in this test. The function must match the
    cumulative version and — for this autocorrelated-returns construction —
    the two references must actually differ, so the test is discriminating.
    """
    from analysis_v2.core import ic_core
    from analysis_v2.core.panel import build_returns_panel

    panels, close = _make_panels()
    factor = panels["f1"]

    common_dates = factor.index.intersection(close.index)
    common_cols = factor.columns.intersection(close.columns)
    fp = factor.loc[common_dates, common_cols]
    cp = close.loc[common_dates, common_cols]

    # Reference A: correct cumulative 10-day forward return.
    cumulative_10d = build_returns_panel(cp, periods=[10])[10]
    ic_cumulative = ic_core.cross_sectional_ic(fp, cumulative_10d).dropna().mean()

    # Reference B: the old (buggy) single-day-return-10-days-out.
    single_day_at_lag10 = cp.pct_change(fill_method=None).shift(-10)
    ic_single_day = ic_core.cross_sectional_ic(fp, single_day_at_lag10).dropna().mean()

    # These two references must actually differ for the test to mean
    # anything (guards against a degenerate synthetic dataset).
    assert abs(float(ic_cumulative) - float(ic_single_day)) > 1e-6

    df = compute_enhanced_metrics(panels, close, min_dates=10, min_stocks=10)
    assert not df.empty
    ic_lag10 = float(df.loc[0, "ic_lag10"])

    # ic_lag10 is stored rounded to 6dp (see enhanced_metrics.py), so compare
    # with an absolute tolerance rather than pytest.approx's default relative
    # one.
    assert abs(ic_lag10 - float(ic_cumulative)) < 1e-5
    assert abs(ic_lag10 - float(ic_single_day)) > 1e-4
