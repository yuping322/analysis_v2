"""Pre-flight data validation for factor evaluation.

Checks input data quality before running the full evaluation pipeline,
catching common issues early (NaN rates, constant columns, date gaps, etc.).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class DataValidationResult:
    """Pre-flight data validation result."""

    passed: bool = False
    factor_name: str = ""
    n_dates: int = 0
    n_stocks: int = 0
    nan_rate: float = 0.0
    constant_columns: int = 0
    extreme_outliers: int = 0
    date_gaps: int = 0
    min_stocks_per_date: int = 0
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def validate_factor_data(
    factor_panel: pd.DataFrame,
    returns_panel: pd.DataFrame | dict[int, pd.DataFrame] | None = None,
    factor_name: str = "factor",
    min_dates: int = 30,
    min_stocks: int = 10,
    max_nan_rate: float = 0.5,
    max_constant_ratio: float = 0.3,
    outlier_zscore: float = 10.0,
) -> DataValidationResult:
    """Pre-flight validation of factor panel data.

    Args:
        factor_panel: Factor data (date x symbol).
        returns_panel: Optional returns for additional checks.
        factor_name: Factor name for error messages.
        min_dates: Minimum required trading days.
        min_stocks: Minimum required stocks per date.
        max_nan_rate: Maximum allowed NaN fraction.
        max_constant_ratio: Maximum allowed fraction of constant columns.
        outlier_zscore: Z-score threshold for outlier detection.

    Returns:
        DataValidationResult with passed=True/False and detailed diagnostics.
    """
    result = DataValidationResult(factor_name=factor_name)

    if factor_panel is None or factor_panel.empty:
        result.passed = False
        result.errors.append("Factor panel is None or empty")
        return result

    result.n_dates = len(factor_panel)
    result.n_stocks = factor_panel.shape[1]

    # 1. Check minimum dimensions
    if result.n_dates < min_dates:
        msg = f"Too few dates: {result.n_dates} < {min_dates}"
        result.errors.append(msg)
        result.passed = False
        return result

    if result.n_stocks < min_stocks:
        msg = f"Too few stocks: {result.n_stocks} < {min_stocks}"
        result.errors.append(msg)
        result.passed = False
        return result

    # 2. NaN rate
    total_cells = factor_panel.size
    nan_count = factor_panel.isna().sum().sum()
    result.nan_rate = nan_count / total_cells if total_cells > 0 else 1.0
    if result.nan_rate > max_nan_rate:
        msg = f"NaN rate too high: {result.nan_rate:.1%} > {max_nan_rate:.0%}"
        result.errors.append(msg)
        result.passed = False

    # 3. Constant / near-constant columns
    nunique = factor_panel.nunique(dropna=False)
    const_cols = nunique[nunique <= 1].index.tolist()
    result.constant_columns = len(const_cols)
    const_ratio = (
        result.constant_columns / result.n_stocks if result.n_stocks > 0 else 0
    )
    if const_ratio > max_constant_ratio:
        msg = f"Too many constant columns: {result.constant_columns}/{result.n_stocks} ({const_ratio:.1%})"
        result.warnings.append(msg)

    # 4. Extreme outliers (per-column z-score)
    with np.errstate(invalid="ignore", divide="ignore"):
        col_mean = factor_panel.mean()
        col_std = factor_panel.std(ddof=0)
        col_std = col_std.replace(0, np.nan)
        z_scores = (factor_panel - col_mean).abs().div(col_std)
        result.extreme_outliers = int((z_scores > outlier_zscore).sum().sum())
    if result.extreme_outliers > 0:
        result.warnings.append(
            f"{result.extreme_outliers} extreme outliers (|z|>{outlier_zscore})"
        )

    # 5. Date gaps
    if isinstance(factor_panel.index, pd.DatetimeIndex):
        date_diff = pd.Series(factor_panel.index).diff().dropna()
        if len(date_diff) > 1:
            median_gap = date_diff.median()
            large_gaps = (date_diff > median_gap * 3).sum()
            result.date_gaps = int(large_gaps)
            if large_gaps > len(date_diff) * 0.05:
                result.warnings.append(
                    f"{large_gaps} large date gaps detected (>{median_gap * 3})"
                )

    # 6. Min stocks per date
    stocks_per_date = factor_panel.notna().sum(axis=1)
    result.min_stocks_per_date = int(stocks_per_date.min())
    if result.min_stocks_per_date < min_stocks:
        msg = (
            f"Min stocks per date too low: {result.min_stocks_per_date} < {min_stocks}"
        )
        result.warnings.append(msg)

    # 7. Returns alignment check
    if returns_panel is not None:
        if isinstance(returns_panel, dict):
            rp = next(iter(returns_panel.values()))
        else:
            rp = returns_panel
        common_dates = factor_panel.index.intersection(rp.index)
        common_stocks = factor_panel.columns.intersection(rp.columns)
        if len(common_dates) < min_dates:
            result.errors.append(
                f"Only {len(common_dates)} common dates with returns panel"
            )
            result.passed = False
        if len(common_stocks) < min_stocks:
            result.errors.append(
                f"Only {len(common_stocks)} common stocks with returns panel"
            )
            result.passed = False

    # Default: passed if no errors
    if not result.errors:
        result.passed = True

    return result


def print_validation_report(result: DataValidationResult) -> str:
    """Format validation result as a human-readable report string."""
    lines = [
        f"Data Validation Report — {result.factor_name}",
        f"  Passed: {result.passed}",
        f"  Dates: {result.n_dates}, Stocks: {result.n_stocks}",
        f"  NaN rate: {result.nan_rate:.1%}",
        f"  Constant columns: {result.constant_columns}",
        f"  Extreme outliers: {result.extreme_outliers}",
        f"  Date gaps: {result.date_gaps}",
        f"  Min stocks/date: {result.min_stocks_per_date}",
    ]
    if result.warnings:
        lines.append("  Warnings:")
        for w in result.warnings:
            lines.append(f"    - {w}")
    if result.errors:
        lines.append("  Errors:")
        for e in result.errors:
            lines.append(f"    - {e}")
    return "\n".join(lines)
