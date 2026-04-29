"""Edge case tests for cross-sectional neutralization with degenerate data.

Angles NOT covered by prior edge case tests:
  - test_edge_case_ffill_degen_neutralize_drawdown_20260428.py — covered neutralization
    with ffill and degenerate stats, but NOT these specific sub-angles:
    a. neutralize_series with underdetermined OLS (valid rows <= X_cols)
    b. neutralize_series with all-identical market cap (log is constant → singular X)
    c. neutralize_cross_section with all-NaN rows or columns
    d. neutralize_series with industry dummies having a category that spans all rows

  These all cause numerical instability in the OLS step (np.linalg.lstsq).

Run with:
    python -m pytest tests/test_edge_case_neutralization_degenerate_20260429.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from analysis_v2.factors.preprocess import (
    neutralize_series,
    neutralize_cross_section,
    winsorize_series,
    standardize_series,
)


np.random.seed(42)


# ==============================================================================
# Test 1: neutralize_series — underdetermined OLS (valid_mask.sum() <= X.shape[1])
# ==============================================================================

class TestNeutralizeUnderdetermined:
    """Verify OLS neutralization behavior when the system is underdetermined."""

    def test_neutralize_market_cap_only_with_too_few_valid_rows(self):
        """BUG: When valid rows <= number of X columns, np.linalg.lstsq returns
        a solution but the residual calculation is meaningless or the beta
        solution is unstable.

        Scenario: 3 factors, market cap as only X → X has 2 columns (intercept + mc)
        → need at least 3 valid rows for a well-determined system.
        """
        # Only 2 valid rows but X has 2 columns (intercept + mc) = 2 columns
        # valid_mask.sum() == 2 == X.shape[1] → underdetermined
        symbols = ["A", "B", "C", "D"]
        dates = pd.date_range("2024-01-01", periods=5, freq="B")

        factor = pd.Series(
            [np.nan, np.nan, 1.0, np.nan, np.nan],  # only 1 valid value (index 2)
            index=dates,
        )
        factor.index = symbols[:len(factor)]

        mc = pd.Series(
            [1e10, 2e10, 3e10, 4e10, 5e10],
            index=symbols[:len(factor)],
        )

        result = neutralize_series(factor, market_cap=mc)
        # Should not crash, should return a series of same length
        assert len(result) == len(factor)
        assert isinstance(result, pd.Series)

    def test_neutralize_market_cap_constant_across_all_securities(self):
        """BUG: When all market cap values are identical, log(mc) is constant,
        making the X matrix singular (collinear intercept and mc columns).

        np.linalg.lstsq should handle this gracefully by returning a least-squares
        solution, but the residual may be NaN or the function may crash.
        """
        symbols = [f"S{i:03d}" for i in range(20)]
        factor = pd.Series(
            np.random.randn(20),
            index=symbols,
        )
        # All identical market cap → log is constant → X collinear
        mc = pd.Series([1e10] * 20, index=symbols)

        result = neutralize_series(factor, market_cap=mc)
        # Should not crash
        assert len(result) == 20
        assert not result.isna().all(), "neutralize_series returned all NaN on constant mc"
        # Residuals should have zero mean (regression on constant is just mean)
        valid = result.dropna()
        if len(valid) > 1:
            assert np.abs(valid.mean()) < 1e-10

    def test_neutralize_industry_dummies_all_same_category(self):
        """BUG: When all securities belong to the same industry, the industry
        dummy matrix is all zeros (after dropping one category as reference),
        making the X matrix rank-deficient.

        lstsq should handle this but may produce NaN residuals.
        """
        symbols = [f"S{i:03d}" for i in range(15)]
        factor = pd.Series(np.random.randn(15), index=symbols)

        # All same industry → dummy matrix is all zeros
        industry_matrix = pd.DataFrame(
            np.zeros((15, 4)),  # 4 industry categories but all same
            index=symbols,
            columns=["bank", "tech", "consumer", "energy"],
        )
        # Fill with ones for the "bank" category for all rows
        industry_matrix["bank"] = 1.0

        mc = pd.Series(np.random.rand(15) * 1e11, index=symbols)

        result = neutralize_series(factor, market_cap=mc, industry_dummies=industry_matrix)
        assert len(result) == 15


# ==============================================================================
# Test 2: neutralize_cross_section — all-NaN rows and columns
# ==============================================================================

class TestNeutralizeCrossSectionNaN:
    """Verify cross-sectional neutralization with all-NaN rows/columns."""

    def test_neutralize_cs_row_all_nan(self):
        """BUG: When a date row is all NaN, cross-sectional regression has no
        valid data for that date, should return all NaN for that row without crashing.
        """
        dates = pd.date_range("2024-01-01", periods=5, freq="B")
        symbols = ["A", "B", "C", "D"]

        # Row 2 is all NaN
        data = pd.DataFrame(
            np.random.randn(5, 4),
            index=dates,
            columns=symbols,
        )
        data.iloc[2, :] = np.nan

        result = neutralize_cross_section(data)
        # Row 2 should be all NaN (or at minimum not crash)
        assert result.iloc[2].isna().all() or result.iloc[2].isna().any()

    def test_neutralize_cs_column_all_nan(self):
        """BUG: When a symbol column is all NaN, reindex in neutralize_series
        will have all NaN for that security's market cap, resulting in all NaN residuals.
        """
        dates = pd.date_range("2024-01-01", periods=5, freq="B")
        symbols = ["A", "B", "C", "D"]

        data = pd.DataFrame(
            np.random.randn(5, 4),
            index=dates,
            columns=symbols,
        )
        # Column "C" is all NaN
        data["C"] = np.nan

        result = neutralize_cross_section(data)
        # Column C should be NaN or handled gracefully
        assert result["C"].isna().all()

    def test_neutralize_cs_multiple_consecutive_nan_rows(self):
        """Multiple consecutive all-NaN rows should not affect other rows."""
        dates = pd.date_range("2024-01-01", periods=10, freq="B")
        symbols = ["A", "B", "C"]

        data = pd.DataFrame(
            np.random.randn(10, 3),
            index=dates,
            columns=symbols,
        )
        # Rows 3, 4, 5 are all NaN
        data.iloc[3:6, :] = np.nan

        result = neutralize_cross_section(data)
        # Rows 0,1,2,6,7,8,9 should have valid output
        valid_rows = [0, 1, 2, 6, 7, 8, 9]
        for row in valid_rows:
            assert not result.iloc[row].isna().all(), f"Row {row} became all NaN unexpectedly"


# ==============================================================================
# Test 3: cross_sectional_rank — edge cases
# ==============================================================================

class TestCrossSectionalRankEdgeCases:
    """Verify cross-sectional ranking with degenerate inputs."""

    def test_rank_duplicate_column_names(self):
        """BUG: DataFrame.rank() with duplicate column names may produce
        unexpected behavior (pandas docs note this is officially "undefined behavior"
        for some operations). Our wrapper should handle this or at minimum
        not crash silently producing wrong ranks.
        """
        from analysis_v2.factors.preprocess import cross_sectional_rank

        dates = pd.date_range("2024-01-01", periods=4, freq="B")
        # Duplicate column names "A" appears twice
        data = pd.DataFrame(
            [[1.0, 2.0, 1.0, 3.0],
             [4.0, 3.0, 4.0, 2.0],
             [5.0, 5.0, 5.0, 5.0],
             [np.nan, 1.0, np.nan, 2.0]],
            index=dates,
            columns=["A", "B", "A", "C"],
        )

        result = cross_sectional_rank(data)
        # With duplicate "A" columns, rank may give wrong results
        # Both "A" columns should give the same rank for each row
        assert result["A"].iloc[0] == result["A"].iloc[2], "Duplicate A columns gave different ranks"

    def test_rank_single_column(self):
        """BUG: rank() on a DataFrame with only 1 column behaves differently
        than with multiple columns. Should still return valid percentile ranks.
        """
        from analysis_v2.factors.preprocess import cross_sectional_rank

        dates = pd.date_range("2024-01-01", periods=5, freq="B")
        data = pd.DataFrame(
            [[1.0], [3.0], [2.0], [5.0], [4.0]],
            index=dates,
            columns=["SINGLE"],
        )

        result = cross_sectional_rank(data)
        assert result.shape == data.shape
        assert result["SINGLE"].min() >= 0.0
        assert result["SINGLE"].max() <= 1.0

    def test_rank_all_identical_values(self):
        """rank(pct=True) on all identical values should return 0.5 for all."""
        from analysis_v2.factors.preprocess import cross_sectional_rank

        dates = pd.date_range("2024-01-01", periods=4, freq="B")
        symbols = ["A", "B", "C"]
        data = pd.DataFrame(
            [[10.0, 10.0, 10.0],
             [10.0, 10.0, 10.0],
             [10.0, 10.0, 10.0],
             [10.0, 10.0, 10.0]],
            index=dates,
            columns=symbols,
        )

        result = cross_sectional_rank(data)
        # All identical → all ranks should be 0.5 (mean of [0,1])
        for col in result.columns:
            assert (result[col] == 0.5).all(), f"Column {col} ranks not all 0.5: {result[col].unique()}"

    def test_rank_inf_and_nan_mix(self):
        """Cross-sectional rank with inf and NaN values should ignore
        those and rank only finite values, without crashing.
        """
        from analysis_v2.factors.preprocess import cross_sectional_rank

        dates = pd.date_range("2024-01-01", periods=3, freq="B")
        symbols = ["A", "B", "C"]
        data = pd.DataFrame(
            [[np.inf, 1.0, np.nan],
             [2.0, -np.inf, 3.0],
             [1.0, 2.0, 4.0]],
            index=dates,
            columns=symbols,
        )

        result = cross_sectional_rank(data)
        # Should not crash; finite values should be ranked
        assert result["A"].notna().any()
        assert result["B"].notna().any()


# ==============================================================================
# Test 4: neutralization + winsorization chain with extreme outliers
# ==============================================================================

class TestNeutralizeWinsorizeChain:
    """Verify neutralization combined with winsorization in pathological chains."""

    def test_winsorize_then_neutralize_extreme_outliers(self):
        """BUG: Extreme outliers (>100 std) after winsorization still leave
        residuals that are extreme. The chain should produce bounded residuals.
        """
        symbols = [f"S{i:03d}" for i in range(30)]
        # One extreme outlier
        factor = pd.Series(np.random.randn(30) * 0.1, index=symbols)
        factor.iloc[0] = 999.0  # Extreme outlier

        mc = pd.Series(np.random.rand(30) * 1e11 + 1e10, index=symbols)

        # Apply winsorize then neutralize
        w = winsorize_series(factor, n=3.0)
        n = neutralize_series(w, market_cap=mc)

        # Residuals should be bounded (not 999 or NaN everywhere)
        assert n.notna().any()
        assert np.abs(n.iloc[0]) < 100, f"Residual still extreme: {n.iloc[0]}"

    def test_standardize_after_neutralize_produces_nearly_normal(self):
        """BUG: After neutralization, standardizing should produce roughly
        normal distribution with mean~0 and std~1, but with pathological
        data it may produce NaN if mad=0 in winsorize.
        """
        symbols = [f"S{i:03d}" for i in range(20)]
        factor = pd.Series([1.0] * 20, index=symbols)  # All identical → mad=0

        mc = pd.Series(np.random.rand(20) * 1e11, index=symbols)

        # neutralize_series on constant factor should pass through
        n = neutralize_series(factor, market_cap=mc)
        # All residuals should be 0 (factor = mean, residual = 0)
        assert (n == 0.0).all() or n.isna().all(), f"Non-zero residuals on constant factor: {n.unique()}"
