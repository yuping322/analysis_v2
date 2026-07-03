"""Factor correlation module — re-exports from core.factor_correlation.

Core statistical functions now live in analysis_v2.core.factor_correlation
(single source of truth). This module re-imports them and adds
CLI/printing helpers.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from analysis_v2.core.factor_correlation import (
    FactorCorrelationResult,
    compute_factor_correlation,
    compute_factor_orthogonality,
    effective_number_of_bets,
    partial_ic,
)

logger = logging.getLogger(__name__)

# Re-export for backward compatibility
__all__ = [
    "FactorCorrelationResult",
    "compute_factor_correlation",
    "compute_factor_orthogonality",
    "effective_number_of_bets",
    "partial_ic",
    "run_correlation_report",
]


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
