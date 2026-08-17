"""Factor correlation module — re-exports from core.factor_correlation.

Core statistical functions now live in analysis_v2.core.factor_correlation
(single source of truth). This module re-imports them and adds
CLI/printing helpers.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.core.factor_correlation import (
    FactorCorrelationResult,
    compute_factor_correlation,
    compute_factor_orthogonality,
    effective_number_of_bets,
    partial_ic,
)
from analysis_v2.core.ic_core import cross_sectional_ic

logger = logging.getLogger(__name__)

# Re-export for backward compatibility
__all__ = [
    "FactorCorrelationResult",
    "compute_factor_correlation",
    "compute_factor_orthogonality",
    "compute_rank_ic",
    "dedup_by_correlation",
    "effective_number_of_bets",
    "partial_ic",
    "run_correlation_report",
]


def compute_rank_ic(factor_wide: pd.DataFrame, rets: pd.DataFrame) -> pd.Series:
    """Compute daily cross-sectional rank IC between factor and forward returns.

    Parameters
    ----------
    factor_wide : DataFrame with dates as index, symbols as columns
    rets        : Forward return DataFrame with same index/column structure

    Returns
    -------
    Series of daily rank IC values (indexed by date).
    """
    return cross_sectional_ic(factor_wide, rets, method="rank", min_stocks=30)


def dedup_by_correlation(
    factors: list[dict],
    factor_values: dict[str, pd.Series],
    threshold: float = 0.7,
) -> tuple[list[dict], dict]:
    """Greedily deduplicate factors by IC time-series correlation.

    Starting from the highest-scored factor, keep it, then skip any
    subsequent factor whose IC time-series has correlation > threshold
    with any kept factor.

    Args:
        factors: Scored factors sorted descending by score.
        factor_values: Mapping of factor name -> daily IC Series.
        threshold: Correlation threshold (default 0.7).

    Returns:
        (selected_factors, redundant_map) where redundant_map maps
        factor name -> {"correlated_with": <name>, "correlation": <value>}.
    """
    selected: list[dict] = []
    redundant_map: dict[str, dict[str, Any]] = {}

    kept_ic: dict[str, pd.Series] = {}

    for factor in factors:
        name = factor.get("name") or factor.get("factor_name", "")
        if not name:
            selected.append(factor)
            continue
        ic_series = factor_values.get(name)
        if (
            ic_series is None
            or not isinstance(ic_series, pd.Series)
            or ic_series.dropna().empty
        ):
            selected.append(factor)
            continue

        redundant = False
        for kept_name, kept_ic_series in kept_ic.items():
            common = ic_series.align(kept_ic_series, join="inner")
            if len(common[0]) < 10:
                continue
            corr = float(common[0].corr(common[1]))
            if corr > threshold:
                redundant_map[name] = {
                    "correlated_with": kept_name,
                    "correlation": round(corr, 4),
                }
                redundant = True
                break

        if not redundant:
            selected.append(factor)
            kept_ic[name] = ic_series

    return selected, redundant_map


def run_correlation_report(
    factor_panels: dict[str, pd.DataFrame],
    collinearity_threshold: float = 0.7,
    max_pairs: int = 10,
) -> FactorCorrelationResult:
    """Compute factor correlation and print a summary report.

    Convenience wrapper around :func:`compute_factor_correlation` that
    prints a human-readable summary suitable for CLI output.

    Args:
        factor_panels: {factor_name: date x symbol DataFrame}
        collinearity_threshold: |corr| above this value flags near-collinear pairs
        max_pairs: Maximum number of near-collinear pairs to display

    Returns:
        FactorCorrelationResult (same as compute_factor_correlation)
    """
    result = compute_factor_correlation(
        factor_panels, collinearity_threshold=collinearity_threshold
    )

    n = len(result.correlation_matrix)
    if n < 2:
        print(f"  Insufficient factors for correlation analysis ({n}).")
        return result

    con = result.condition_number
    c_label = "  HIGH collinearity" if con > 30 else ""
    print(
        f"  Factors: {n},  Effective N (ENB): {result.effective_number_of_bets:.1f}"
    )
    print(f"  Condition number: {con:.1f}{c_label}")

    if result.near_collinear_pairs:
        sorted_pairs = sorted(
            result.near_collinear_pairs, key=lambda x: -abs(x[2])
        )
        display = sorted_pairs[:max_pairs]
        print(f"\n  Near-collinear pairs (|r| > {collinearity_threshold}):")
        for a, b, corr in display:
            flag = " !" if abs(corr) > 0.85 else ""
            print(f"    {a:<30s} x {b:<30s}  r={corr:+.3f}{flag}")
        if len(sorted_pairs) > max_pairs:
            print(f"    ... and {len(sorted_pairs) - max_pairs} more pairs")
    else:
        print(
            f"\n  No near-collinear pairs (|r| <= {collinearity_threshold})."
        )

    corr_abs = result.correlation_matrix.abs().copy()
    np.fill_diagonal(corr_abs.to_numpy().copy(), 0)
    avg_corr = corr_abs.mean(axis=1).sort_values(ascending=False)

    print("\n  Most redundant factors (highest avg |r|):")
    for fname in avg_corr.head(5).index:
        print(f"    {fname:<35s} {avg_corr[fname]:.3f}")

    print("\n  Most unique factors (lowest avg |r|):")
    for fname in avg_corr.tail(5).index:
        print(f"    {fname:<35s} {avg_corr[fname]:.3f}")

    return result
