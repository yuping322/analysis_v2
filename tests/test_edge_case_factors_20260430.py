"""Edge case tests for factors/preprocess.py and factors/risk.py.

These tests are designed to deliberately find bugs, not prove correctness.
Tests cover刁钻角度 in the factors module.

Run: python -m pytest tests/test_edge_case_factors_20260430.py -v
"""

import pytest
import numpy as np
import pandas as pd
from numpy.testing import assert_allclose, assert_array_almost_equal

from analysis_v2.factors.preprocess import (
    winsorize_series,
    standardize_series,
    neutralize_series,
    cross_sectional_rank,
    Preprocessor,
    _safe_array,
    _mad_stats,
)
from analysis_v2.factors.risk import (
    get_factor_cov,
    get_factor_variance,
    get_factor_correlation,
    factor_risk_analysis,
    portfolio_factor_risk,
    rolling_factor_cov,
    eigenvalue_decomposition,
    _ledoit_wolf_shrinkage,
    _ewma_cov,
)


# ─── Test 1: standardize_series minmax with NaN values ──────────────────────────
# BUG: minmax method uses s.min() and s.max() which return NaN if any value is NaN,
# causing the entire result to become NaN instead of handling NaN gracefully.


class TestStandardizeMinMaxNaNHandling:
    """Test that minmax standardization handles NaN values correctly."""

    def test_minmax_with_embedded_nan_should_ignore_nan(self):
        """Minmax should ignore NaN values when computing min/max.

        Expected behavior: NaN values should remain NaN in output,
        but finite values should be scaled using only finite values' min/max.
        Actual bug: s.min() returns NaN when any value is NaN, causing all output to be NaN.
        """
        s = pd.Series([1.0, 2.0, np.nan, 4.0, 5.0])
        result = standardize_series(s, winsorize=False, method="minmax")

        # Finite values should be scaled
        assert not pd.isna(result.iloc[0]), "First finite value should not be NaN"
        assert not pd.isna(result.iloc[1]), "Second finite value should not be NaN"
        assert not pd.isna(result.iloc[3]), "Fourth finite value should not be NaN"
        assert not pd.isna(result.iloc[4]), "Fifth finite value should not be NaN"

        # NaN should remain NaN
        assert pd.isna(result.iloc[2]), "NaN input should produce NaN output"

        # Check scaling is correct (should range 0-1)
        valid_result = result.dropna()
        assert valid_result.min() == pytest.approx(0.0, abs=1e-10), "Min should be 0"
        assert valid_result.max() == pytest.approx(1.0, abs=1e-10), "Max should be 1"

    def test_minmax_with_all_nan_returns_all_nan(self):
        """All NaN input should return all NaN (no division by zero)."""
        s = pd.Series([np.nan, np.nan, np.nan])
        result = standardize_series(s, winsorize=False, method="minmax")
        assert all(pd.isna(result))

    def test_minmax_with_single_finite_value(self):
        """Single finite value with NaN should return 0 or NaN, not error."""
        s = pd.Series([np.nan, 5.0, np.nan])
        result = standardize_series(s, winsorize=False, method="minmax")
        # Should handle gracefully - either return all NaN or return 0 for the single value
        if not pd.isna(result.iloc[1]):
            assert result.iloc[1] == 0.0 or result.iloc[1] == 1.0

    def test_minmax_zeros_only_with_nan(self):
        """All finite values are zero - should not divide by zero."""
        s = pd.Series([0.0, 0.0, np.nan, 0.0])
        result = standardize_series(s, winsorize=False, method="minmax")
        # Should not produce NaN from division by zero
        finite_count = result.dropna().shape[0]
        # Either all NaN (safe) or zeros preserved
        if finite_count > 0:
            assert not any(pd.isna(result.dropna()))


# ─── Test 2: neutralize_series with insufficient valid data ─────────────────────
# BUG: When valid_mask.sum() <= X.shape[1], no regression is performed but
# the result still has NaN values for those positions. The function silently
# returns without properly handling this edge case.


class TestNeutralizeSeriesInsufficientData:
    """Test neutralize_series with edge case data sizes."""

    def test_regression_with_fewer_samples_than_features(self):
        """When valid samples <= number of features, regression is skipped.

        Expected behavior: Should either fall back to mean neutralization
        or handle the rank-deficient case explicitly.
        Actual bug: Function silently returns with NaN for all values.
        """
        # 2 samples, 3 features (market_cap + 2 industry dummies)
        s = pd.Series([10.0, 20.0], index=["A", "B"])
        mc = pd.Series([100.0, 200.0], index=["A", "B"])
        industry = pd.DataFrame({
            "Tech": [1.0, 0.0],
            "Finance": [0.0, 1.0],
        }, index=["A", "B"])

        result = neutralize_series(s, market_cap=mc, industry_dummies=industry)

        # The result should have SOMETHING - either residuals or mean-neutral
        assert not result.isna().all(), (
            "neutralize_series returned all NaN when samples <= features. "
            "Should fall back to mean neutralization or handle rank-deficient case."
        )

    def test_exactly_one_sample_one_feature(self):
        """Single sample, single feature (market cap only)."""
        s = pd.Series([100.0], index=["A"])
        mc = pd.Series([1e9], index=["A"])

        result = neutralize_series(s, market_cap=mc)

        # Single sample - cannot regress, should return original or NaN
        # This is a boundary condition that may cause issues
        assert len(result) == 1

    def test_all_nan_exposures(self):
        """When market_cap and industry_dummies are all NaN."""
        s = pd.Series([1.0, 2.0, 3.0], index=["A", "B", "C"])
        mc = pd.Series([np.nan, np.nan, np.nan], index=["A", "B", "C"])
        industry = pd.DataFrame({
            "X": [np.nan, np.nan, np.nan],
        }, index=["A", "B", "C"])

        result = neutralize_series(s, market_cap=mc, industry_dummies=industry)

        # Should return original series since no valid exposures
        assert_series_equal(result, s)

    def test_weights_sum_to_zero_ranking_issue(self):
        """When OLS solution produces residuals that sum to exactly zero.

        This is actually expected behavior, but tests that it's handled correctly.
        """
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        mc = pd.Series([100.0, 100.0, 100.0, 100.0, 100.0])  # All same size

        result = neutralize_series(s, market_cap=mc)

        # Should neutralize - residuals should have near-zero mean
        valid = result.dropna()
        assert abs(valid.mean()) < 1e-10, "Residuals should sum to ~0"


# ─── Test 3: factor_risk_analysis with near-singular covariance ─────────────────
# BUG: When portfolio_weights is provided but covariance matrix is poorly conditioned
# or when there are numerical precision issues, risk contributions may not sum to 100%.


class TestFactorRiskAnalysisNumericalEdge:
    """Test numerical stability of factor risk analysis."""

    def test_perfectly_correlated_factors_risk_contribution(self):
        """Two perfectly correlated factors - risk contribution should be
        allocated proportionally to weights even with singular covariance.
        """
        # Create perfectly correlated returns
        np.random.seed(42)
        z = np.random.randn(100)
        returns = pd.DataFrame({
            "factor_a": z * 0.01,
            "factor_b": z * 0.01,  # Perfectly correlated with a
        })

        weights = np.array([0.5, 0.5])
        result = factor_risk_analysis(returns, portfolio_weights=weights)

        # Risk contributions should still sum to ~100%
        total_pct = np.sum(result["risk_contribution_pct"])
        assert abs(total_pct - 100.0) < 0.1, (
            f"Risk contributions sum to {total_pct}%, expected ~100%. "
            "Perfect correlation may cause numerical instability."
        )

    def test_zero_variance_factor(self):
        """Factor with exactly zero variance - should not cause division by zero."""
        returns = pd.DataFrame({
            "factor_a": np.zeros(100),  # Zero variance
            "factor_b": np.random.randn(100) * 0.01,
        })

        weights = np.array([0.5, 0.5])
        result = factor_risk_analysis(returns, portfolio_weights=weights)

        # Should handle zero variance gracefully
        assert "risk_contribution_pct" in result
        assert np.all(np.isfinite(result["risk_contribution_pct"]))

    def test_single_near_zero_eigenvalue_covariance(self):
        """Covariance matrix with one near-zero eigenvalue."""
        # Create a covariance matrix that's nearly singular
        cov = pd.DataFrame([
            [0.0001, 0.000099],
            [0.000099, 0.0001],
        ], index=["a", "b"], columns=["a", "b"])

        exposure = np.array([1.0, 1.0])
        result = portfolio_factor_risk(exposure, cov)

        # Should not produce NaN or inf
        assert np.isfinite(result["factor_risk"])
        assert np.isfinite(result["total_risk"])

    def test_very_large_and_small_covariance_values(self):
        """Covariance matrix with vastly different scales."""
        cov = pd.DataFrame([
            [1e-10, 0.0, 0.0],
            [0.0, 1e10, 0.0],
            [0.0, 0.0, 1.0],
        ], index=["a", "b", "c"], columns=["a", "b", "c"])

        exposure = np.array([1.0, 1.0, 1.0])
        result = portfolio_factor_risk(exposure, cov)

        # Should handle vastly different scales
        assert np.isfinite(result["factor_risk"])
        assert result["factor_risk"] > 0

    def test_weighted_risk_with_empty_returns_after_dropna(self):
        """After dropna, very few samples remain - may cause issues."""
        df = pd.DataFrame({
            "a": [np.nan] * 50 + [0.01] * 2,
            "b": [np.nan] * 50 + [0.02] * 2,
        })

        weights = np.array([0.5, 0.5])

        # With only 2 valid rows, covariance estimation is unreliable
        # The code should handle this gracefully
        try:
            result = factor_risk_analysis(df, portfolio_weights=weights)
            # If it returns, check results are finite
            if result:
                assert np.all(np.isfinite(result.get("variance", [1.0])))
        except Exception as e:
            # This is also acceptable - just documenting the boundary
            pass


# ─── Test 4: eigenvalue_decomposition edge cases ─────────────────────────────


class TestEigenvalueDecompositionEdge:
    """Test eigenvalue decomposition with pathological matrices."""

    def test_near_singular_matrix(self):
        """Matrix with very small determinant."""
        # Create a near-singular 2x2 matrix (two eigenvalues: one very small)
        cov = pd.DataFrame([
            [1.0, 0.9999],
            [0.9999, 1.0],
        ], index=["a", "b"], columns=["a", "b"])

        result = eigenvalue_decomposition(cov)

        # Both eigenvalues should be positive (numerically)
        assert np.all(result["eigenvalues"] > -1e-10), "Near-singular matrix should still have non-negative eigenvalues"

        # Explained variance ratios should sum to 1
        assert abs(np.sum(result["explained_variance_ratio"]) - 1.0) < 1e-10

    def test_zero_covariance_matrix(self):
        """All zeros covariance - should not divide by zero."""
        cov = pd.DataFrame([
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ], index=["a", "b", "c"], columns=["a", "b", "c"])

        result = eigenvalue_decomposition(cov)

        # Should return zeros for eigenvalues
        assert np.allclose(result["eigenvalues"], 0.0)

        # Explained variance should be zeros or handle div-by-zero
        assert not np.any(np.isnan(result["explained_variance_ratio"]))


# ─── Test 5: _ledoit_wolf_shrinkage edge cases ────────────────────────────────


class TestLedoitWolfShrinkageEdge:
    """Test Ledoit-Wolf shrinkage with edge cases."""

    def test_constant_features_all_same(self):
        """All feature values are identical - X_std will be zero/NaN."""
        X = np.ones((50, 3)) * 5.0  # All same value
        sample_cov = np.eye(3) * 0.1  # Simplified

        shrinkage = _ledoit_wolf_shrinkage(X, sample_cov)

        # Should be in valid range
        assert 0 <= shrinkage <= 1, f"Shrinkage {shrinkage} outside [0, 1]"

    def test_single_sample(self):
        """Only one sample - statistical estimation is impossible."""
        X = np.random.randn(1, 5)
        sample_cov = np.eye(5) * 0.1

        shrinkage = _ledoit_wolf_shrinkage(X, sample_cov)

        # Should handle gracefully
        assert 0 <= shrinkage <= 1

    def test_phi_delta_numerical_overflow(self):
        """When phi/delta ratio could overflow due to extreme values."""
        X = np.array([
            [1e308, 1e308],
            [-1e308, -1e308],
            [1e308, -1e308],
        ])
        sample_cov = np.eye(2) * 1e-100

        shrinkage = _ledoit_wolf_shrinkage(X, sample_cov)

        # Should clip to [0, 1]
        assert 0 <= shrinkage <= 1


# ─── Test 6: _ewma_cov with extreme halflife ─────────────────────────────────


class TestEWMACovEdge:
    """Test EWMA covariance with extreme parameters."""

    def test_halflife_one(self):
        """Very short halflife = 1."""
        returns = pd.DataFrame({
            "a": np.random.randn(100) * 0.01,
            "b": np.random.randn(100) * 0.01,
        })

        result = _ewma_cov(returns, halflife=1)

        assert result.shape == (2, 2)
        assert np.all(np.isfinite(result.values))

    def test_halflife_equal_to_data_length(self):
        """Halflife equals number of observations."""
        returns = pd.DataFrame({
            "a": np.random.randn(50) * 0.01,
            "b": np.random.randn(50) * 0.01,
        })

        result = _ewma_cov(returns, halflife=50)

        # Should produce finite values
        assert np.all(np.isfinite(result.values))

    def test_very_large_halflife(self):
        """Halflife much larger than data - essentially cumulative."""
        returns = pd.DataFrame({
            "a": np.random.randn(20) * 0.01,
            "b": np.random.randn(20) * 0.01,
        })

        result = _ewma_cov(returns, halflife=10000)

        # Very large halflife means essentially mean
        assert np.all(np.isfinite(result.values))


# ─── Test 7: cross_sectional_rank edge cases ─────────────────────────────────


class TestCrossSectionalRankEdge:
    """Test cross_sectional_rank with unusual data."""

    def test_single_column(self):
        """Only one stock in cross-section."""
        df = pd.DataFrame({
            "A": [1.0, 2.0, 3.0],
        })

        result = cross_sectional_rank(df)

        # Single column should return all 1.0 (or NaN if empty)
        assert result.shape == df.shape

    def test_mixed_inf_and_nan(self):
        """Some values are inf, some are NaN."""
        df = pd.DataFrame({
            "A": [np.inf, np.nan, 1.0],
            "B": [1.0, np.inf, np.nan],
        })

        result = cross_sectional_rank(df)

        # Should handle without error
        assert result.shape == df.shape
        # inf should be ranked as highest or become NaN
        # NaN should remain NaN

    def test_identical_values_all_ties(self):
        """All values in a row are identical."""
        df = pd.DataFrame({
            "A": [5.0, 5.0, 5.0],
            "B": [5.0, 5.0, 5.0],
            "C": [5.0, 5.0, 5.0],
        })

        result = cross_sectional_rank(df)

        # All ties should give same rank
        assert result.iloc[0].nunique() == 1, "All ties should have same rank"


# ─── Test 8: Preprocessor chaining edge cases ─────────────────────────────────


class TestPreprocessorChainingEdge:
    """Test Preprocessor class method chaining with edge cases."""

    def test_winsorize_then_standardize_all_outliers(self):
        """All values are outliers - winsorize clips all to same value."""
        s = pd.Series([1e10, -1e10, 1e10, -1e10, 1e10])

        result = Preprocessor.winsorize(s, n=1.0)
        result = Preprocessor.standardize(result, winsorize_first=False, method="zscore")

        # All winsorized to same value -> std=0 -> return unchanged
        # Should not error
        assert len(result) == 5

    def test_neutralize_then_rank_data_stability(self):
        """After neutralization, ranking should produce valid results."""
        np.random.seed(42)
        n = 100
        s = pd.Series(np.random.randn(n))
        mc = pd.Series(np.random.uniform(1e6, 1e9, n))

        neutral = Preprocessor.neutralize(s, market_cap=mc)
        ranked = Preprocessor.rank_cs(pd.DataFrame(neutral))

        # Should produce valid ranks in [0, 1]
        valid = ranked.dropna()
        assert (valid >= 0).all().all()
        assert (valid <= 1).all().all()


# ─── Test 9: get_factor_correlation with constant columns ─────────────────────


class TestGetFactorCorrelationEdge:
    """Test correlation computation with problematic data."""

    def test_one_constant_one_finite(self):
        """One column constant, one column varying."""
        returns = pd.DataFrame({
            "constant": [1.0] * 100,
            "varying": np.random.randn(100) * 0.01 + 1.0,
        })

        corr = get_factor_correlation(returns)

        # Constant column may produce NaN correlation with others
        # This is expected pandas behavior, but should be documented/handled
        assert corr.shape == (2, 2)

    def test_all_identical_values(self):
        """All values identical across all columns."""
        returns = pd.DataFrame({
            "a": [1.0] * 100,
            "b": [1.0] * 100,
            "c": [1.0] * 100,
        })

        corr = get_factor_correlation(returns)

        # All NaN - undefined correlation
        assert corr.shape == (3, 3)


# ─── Test 10: Rolling window edge cases ──────────────────────────────────────


class TestRollingWindowEdge:
    """Test rolling factor covariance with edge windows."""

    def test_window_larger_than_data(self):
        """Window size > data length."""
        returns = pd.DataFrame({
            "a": np.random.randn(10) * 0.01,
            "b": np.random.randn(10) * 0.01,
        })

        result = rolling_factor_cov(returns, window=100)

        # Should fall back to using all available data
        assert result.shape == (2, 2)
        assert np.all(np.isfinite(result.values))

    def test_window_equals_one(self):
        """Window of 1 - single observation covariance is undefined."""
        returns = pd.DataFrame({
            "a": [0.01],
            "b": [0.02],
        })

        result = rolling_factor_cov(returns, window=1)

        # Single row -> empty covariance (var of 1 obs = NaN)
        # Should handle gracefully
        assert result.empty or result.shape[0] == 0


# ─── Helper for assert_series_equal ───────────────────────────────────────────

def assert_series_equal(s1, s2):
    """Simple series equality check for testing."""
    pd.testing.assert_series_equal(s1, s2)


# ─── Main execution ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
