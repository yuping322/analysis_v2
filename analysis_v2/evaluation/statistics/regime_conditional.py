"""Regime-conditional IC and significance testing.

Implements:
- test_regime_conditional_ic() — IC split by market regime
- test_realization_chain() — cross-lag correlation tests (兑现链)
- test_regime_timing_significance() — ANOVA/Mann-Whitney tests
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import f_oneway, mannwhitneyu, pearsonr

from analysis_v2.core.ic_core import cross_sectional_ic

logger = logging.getLogger(__name__)

# ── Result types ───────────────────────────────────────────────


@dataclass
class RegimeConditionalICResult:
    """Results from regime-conditional IC analysis."""

    full_sample_ic: float
    regime_ic: dict[str, float] = field(default_factory=dict)
    regime_ir: dict[str, float] = field(default_factory=dict)
    regime_n_days: dict[str, int] = field(default_factory=dict)
    anova_p_value: float | None = None
    significance: str = ""
    """'significant' if anova_p < 0.05."""


@dataclass
class RealizationChainResult:
    """Cross-lag correlations for a single pair."""

    pair_name: str
    correlations: dict[int, float] = field(default_factory=dict)
    p_values: dict[int, float] = field(default_factory=dict)
    max_corr_lag: int = 0
    max_corr_value: float = 0.0


@dataclass
class RegimeTimingTestResult:
    """Results from regime timing significance tests."""

    method: str
    statistic: float
    p_value: float
    significant: bool


# ── Core functions ─────────────────────────────────────────────


def test_regime_conditional_ic(
    factor: pd.DataFrame,
    forward_returns: pd.DataFrame,
    regime_labels: pd.Series,
) -> RegimeConditionalICResult:
    """Compute IC split by market regime.

    Parameters
    ----------
    factor : pd.DataFrame
        date × symbol DataFrame of factor values.
    forward_returns : pd.DataFrame
        date × symbol DataFrame of forward returns (same shape as factor).
    regime_labels : pd.Series
        Indexed by date, values are regime names (e.g. 'ICE', 'HEAT').

    Returns
    -------
    RegimeConditionalICResult
    """
    result = RegimeConditionalICResult(full_sample_ic=0.0)

    common_dates = factor.index.intersection(forward_returns.index).intersection(
        regime_labels.index
    )
    if len(common_dates) < 5:
        result.significance = "insufficient_dates"
        return result

    f = factor.loc[common_dates]
    r = forward_returns.loc[common_dates]
    labs = regime_labels.loc[common_dates]

    # Full sample IC（委托 core.ic_core 的规范实现，唯一 IC 源）
    ics: list[float] = (
        cross_sectional_ic(f, r, method="rank", min_stocks=10).dropna().tolist()
    )

    result.full_sample_ic = float(np.mean(ics)) if ics else 0.0

    # Per-regime IC
    regimes = sorted(labs.unique())
    regime_ic_groups: dict[str, list[float]] = {}
    for regime in regimes:
        regime_dates = common_dates[labs.values == regime]
        regime_ics: list[float] = (
            cross_sectional_ic(
                f.loc[regime_dates], r.loc[regime_dates], method="rank", min_stocks=10
            )
            .dropna()
            .tolist()
        )

        n_days = len(regime_ics)
        result.regime_n_days[regime] = n_days
        if n_days >= 5:
            ic_mean = float(np.mean(regime_ics))
            ic_std = float(np.std(regime_ics, ddof=1))
            result.regime_ic[regime] = ic_mean
            result.regime_ir[regime] = (ic_mean / ic_std) if ic_std > 1e-10 else 0.0
        else:
            result.regime_ic[regime] = 0.0
            result.regime_ir[regime] = 0.0

        # ANOVA 分组直接复用上面算好的 regime_ics，避免重复截面 IC 计算
        if n_days >= 5:
            regime_ic_groups[regime] = regime_ics

    # ANOVA across regimes (are IC distributions different?)
    ic_groups = list(regime_ic_groups.values())

    if len(ic_groups) >= 2:
        _f_stat, p_val = f_oneway(*ic_groups)
        result.anova_p_value = float(p_val)
        result.significance = "significant" if p_val < 0.05 else "not_significant"
    else:
        result.anova_p_value = None
        result.significance = "insufficient_groups"

    return result


def test_realization_chain(
    series_a: pd.Series,
    series_b: pd.Series,
    max_lag: int = 10,
) -> dict[int, RealizationChainResult]:
    """Test cross-lag correlations between two time series.

    For lag k in -max_lag..max_lag:
        corr(series_a[t], series_b[t+k])

    Positive k: series_a leads series_b.
    Negative k: series_b leads series_a.

    Used for 兑现链 tests (premium → n_up, n_up → premium, etc.).

    Returns
    -------
    dict[int, RealizationChainResult]
        Indexed by lag.
    """
    a = series_a.dropna().sort_index()
    b = series_b.dropna().sort_index()
    common = a.index.intersection(b.index)
    a = a[common]
    b = b[common]

    n = len(a)
    if n < max_lag * 3:
        logger.warning("too few observations for realization chain: %d", n)
        return {}

    corrs: dict[int, float] = {}
    pvals: dict[int, float] = {}

    for lag in range(-max_lag, max_lag + 1):
        if lag == 0:
            continue
        if lag > 0:
            x, y = a.values[: n - lag], b.values[lag:]
        else:
            x, y = a.values[-lag:], b.values[:lag]

        if len(x) < 10:
            continue
        r, p = pearsonr(x, y)
        corrs[lag] = round(float(r), 4)
        pvals[lag] = float(p)

    best_lag = max(corrs, key=lambda k: abs(corrs[k])) if corrs else 0
    best_val = corrs.get(best_lag, 0.0)

    return {
        lag: RealizationChainResult(
            pair_name=f"lag_{lag:+d}",
            correlations={lag: corrs[lag]},
            p_values={lag: pvals.get(lag, 1.0)},
            max_corr_lag=int(best_lag),
            max_corr_value=float(best_val),
        )
        for lag in corrs
    }


def test_regime_timing_significance(
    returns: pd.Series,
    regime_labels: pd.Series,
    method: Literal["anova", "mannwhitney"] = "mannwhitney",
) -> RegimeTimingTestResult:
    """Test whether returns differ significantly across regimes.

    For 2 regimes: Mann-Whitney U test (method='mannwhitney').
    For 3+ regimes: ANOVA (method='anova').

    Parameters
    ----------
    returns : pd.Series
        Daily return series indexed by date.
    regime_labels : pd.Series
        Regime labels indexed by date.
    method : {'anova', 'mannwhitney'}
        Test method.

    Returns
    -------
    RegimeTimingTestResult
    """
    common = returns.index.intersection(regime_labels.index)
    rets = returns.loc[common]
    labs = regime_labels.loc[common]

    unique = labs.unique()
    groups = {r: rets[labs == r].dropna().values for r in unique}

    if len(unique) < 2:
        return RegimeTimingTestResult(
            method=method,
            statistic=0.0,
            p_value=1.0,
            significant=False,
        )

    if method == "mannwhitney" and len(unique) == 2:
        labels_sorted = sorted(unique)
        g1 = groups[labels_sorted[0]]
        g2 = groups[labels_sorted[1]]
        if len(g1) < 3 or len(g2) < 3:
            return RegimeTimingTestResult(
                method=method,
                statistic=0.0,
                p_value=1.0,
                significant=False,
            )
        u_stat, p_val = mannwhitneyu(g1, g2, alternative="two-sided")
        return RegimeTimingTestResult(
            method=method,
            statistic=float(u_stat),
            p_value=float(p_val),
            significant=bool(p_val < 0.05),
        )

    # ANOVA for 2+ groups
    valid_groups = [g for g in groups.values() if len(g) >= 3]
    if len(valid_groups) < 2:
        return RegimeTimingTestResult(
            method="anova",
            statistic=0.0,
            p_value=1.0,
            significant=False,
        )
    f_stat, p_val = f_oneway(*valid_groups)
    return RegimeTimingTestResult(
        method="anova",
        statistic=float(f_stat),
        p_value=float(p_val),
        significant=bool(p_val < 0.05),
    )
