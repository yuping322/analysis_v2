"""Regression test: OverfittingDetector._test_economic_robustness must align
``economic_indicators`` to ``factor_panel`` by date, not by array position.

A prior implementation built the expansion/recession mask from
``economic_indicators``'s own index, then did
``factor_panel.index[expansion_mask[:len(factor_panel)]]`` — a positional
slice-then-boolean-index that ignores date labels entirely. Whenever
``economic_indicators`` isn't already stored in the exact same order as
``factor_panel.index`` (a different frequency, a different start date, or
simply a differently-ordered DataFrame), this silently pairs the wrong
economic-regime label with the wrong factor/return dates instead of
raising or matching by date.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.evaluation.statistics.robustness.overfitting import OverfittingDetector


def test_economic_robustness_matches_by_date_not_position():
    n = 100
    dates = pd.bdate_range("2022-01-03", periods=n)
    cols = [f"S{i:03d}" for i in range(20)]

    rng = np.random.default_rng(3)
    returns = pd.DataFrame(rng.normal(scale=0.02, size=(n, 20)), index=dates, columns=cols)

    # Factor whose informativeness genuinely depends on calendar date: IC is
    # strongly positive (~+0.3) for the first half of `dates` and strongly
    # negative (~-0.3) for the second half.
    factor = pd.DataFrame(index=dates, columns=cols, dtype=float)
    for i, d in enumerate(dates):
        target_ic = 0.3 if i < n // 2 else -0.3
        r_std = returns.loc[d] / (returns.loc[d].std() + 1e-12)
        noise = rng.normal(size=20)
        factor.loc[d] = target_ic * r_std.to_numpy() + np.sqrt(
            max(1e-6, 1 - target_ic**2)
        ) * noise

    # economic_indicators covers the SAME set of dates but stored in
    # REVERSED order, with "high growth" assigned to gdp_growth's own first
    # 50 storage positions — which, after the reversal, are the *latest*
    # calendar dates (the -0.3 IC half), not the earliest ones.
    reversed_dates = dates[::-1]
    growth_values = np.concatenate([np.full(n // 2, 0.05), np.full(n // 2, 0.01)])
    gdp_growth = pd.Series(growth_values, index=reversed_dates)
    economic_indicators = pd.DataFrame({"gdp_growth": gdp_growth})

    detector = OverfittingDetector()
    result = detector._test_economic_robustness(factor, returns, economic_indicators)

    # Correct date alignment: "expansion" (high growth) is the LATEST half
    # of calendar dates, which is the -0.3-IC half by construction.
    assert result.expansion_performance < 0, (
        f"expansion_performance={result.expansion_performance:.3f} — expected "
        "it to land on the late-dates (-0.3 IC) half once growth is matched "
        "by actual date rather than by array position"
    )
    assert result.recession_performance > 0, (
        f"recession_performance={result.recession_performance:.3f} — expected "
        "it to land on the early-dates (+0.3 IC) half"
    )
