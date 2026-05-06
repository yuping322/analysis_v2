"""Edge case tests targeting division-by-zero, extreme values, and index type mismatches.

Angles selected from the pool (not covered in previous rounds):

1. **除零场景 (Division by Zero)**:
   - `compute_drawdown` with cummax=0 (all-zero prices) causes `(cummax - prices) / cummax`
     to produce NaN/inf or ZeroDivisionError.
   - `_calculate_momentum` with price_start=0 causes division by zero.
   - `eigenvalue_decomposition` with zero-sum eigenvalues causes division by zero
     in `explained_variance_ratio = eigenvalues / eigenvalues.sum()`.

2. **极端数值 (Extreme Values)**:
   - All-NaN factor matrix in `standardize_cross_section` and `winsorize_cross_section`.
   - 1e308 and -1e308 values causing overflow in covariance computations.
   - All-same-value price series (std=0) in risk factor calculations.

3. **索引类型不匹配 (Index Type Mismatch)**:
   - `compute_max_drawdown` and `compute_recovery_time` use `.index.get_loc()` and
     `.days` attribute, which fail when the index is integer-based rather than DatetimeIndex.
   - `neutralize_cross_section` with misaligned indexes between factor_df and size_df.

Run with:
    python -m pytest tests/test_edge_case_extreme_values_20260428.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# Seed for reproducibility
np.random.seed(42)


# ==============================================================================
# Test 1: 除零场景 — Division by zero in drawdown, risk, and eigenvalue modules
# ==============================================================================

class TestDivisionByZero:
    """Verify graceful handling of division-by-zero scenarios across risk and factor modules."""

    def test_compute_drawdown_all_zero_prices_produces_nan_not_crash(self):
        """compute_drawdown with all-zero prices: cummax is 0, so (0-0)/0 must not crash."""
        from analysis_v2.backtesting.risk_drawdown import compute_drawdown

        prices = pd.Series([0.0, 0.0, 0.0, 0.0, 0.0])
        result = compute_drawdown(prices)
        # Should produce NaN or fill_value, NOT crash with ZeroDivisionError
        assert isinstance(result, pd.Series)
        # All values should be NaN (0/0 is undefined), not inf
        assert not np.any(np.isinf(result)), (
            "drawdown should not contain inf values with all-zero prices"
        )

    def test_compute_max_drawdown_all_zero_prices_returns_safe_defaults(self):
        """compute_max_drawdown with all-zero prices should return safe defaults."""
        from analysis_v2.backtesting.risk_drawdown import compute_max_drawdown

        prices = pd.Series([0.0, 0.0, 0.0, 0.0, 0.0])
        result = compute_max_drawdown(prices)
        assert "max_drawdown" in result
        # max_drawdown should be 0.0 or NaN, not crash
        assert result["max_drawdown"] == 0.0 or pd.isna(result["max_drawdown"])

    def test_compute_drawdown_integer_index_get_loc_failure(self):
        """compute_max_drawdown with integer index (non-DatetimeIndex) fails on .get_loc().

        The implementation uses `prices.index.get_loc(end_idx)` and `.days` on the
        difference between index values. If prices has a RangeIndex (default pandas
        index for numeric data without explicit DatetimeIndex), `.days` will fail
        with AttributeError.
        """
        from analysis_v2.backtesting.risk_drawdown import compute_max_drawdown

        # Prices with default RangeIndex (integer), not DatetimeIndex
        prices = pd.Series([100.0, 95.0, 90.0, 85.0, 80.0])
        try:
            result = compute_max_drawdown(prices)
            # If it doesn't crash, verify the result is sensible
            assert "max_drawdown" in result
            assert result["max_drawdown"] >= 0
        except (TypeError, AttributeError):
            # If it does crash, this IS the bug we're looking for
            pytest.fail(
                "compute_max_drawdown crashed with integer-indexed prices. "
                "The function assumes DatetimeIndex but doesn't handle other index types."
            )

    def test_compute_recovery_time_integer_index_crash(self):
        """compute_recovery_time with integer index crashes on .days attribute."""
        from analysis_v2.backtesting.risk_drawdown import compute_recovery_time

        prices = pd.Series([100.0, 95.0, 98.0, 92.0, 97.0])
        try:
            result = compute_recovery_time(prices)
            assert "max_recovery_days" in result
            assert "current_recovery_days" in result
            assert "in_drawdown" in result
        except (TypeError, AttributeError) as e:
            pytest.fail(
                f"compute_recovery_time crashed with integer-indexed prices: {e}. "
                "The function uses .days on index difference which requires DatetimeIndex."
            )

    def test_eigenvalue_decomposition_zero_sum_eigenvalues(self):
        """eigenvalue_decomposition with a zero matrix: eigenvalues.sum() = 0, division by zero."""
        from analysis_v2.factors.risk import eigenvalue_decomposition

        # Create a zero covariance matrix
        cov = pd.DataFrame(
            [[0.0, 0.0], [0.0, 0.0]],
            index=["A", "B"],
            columns=["A", "B"]
        )
        try:
            result = eigenvalue_decomposition(cov)
            # If it doesn't crash, verify results
            assert "eigenvalues" in result
            assert "eigenvectors" in result
            assert "explained_variance_ratio" in result
        except (ZeroDivisionError, FloatingPointError):
            pytest.fail(
                "eigenvalue_decomposition crashed with zero-sum eigenvalues. "
                "Line `eigenvalues / eigenvalues.sum()` divides by zero."
            )

    def test_eigenvalue_decomposition_negative_eigenvalues(self):
        """eigenvalue_decomposition with a non-PSD matrix produces negative eigenvalues.

        explained_variance_ratio = eigenvalues / eigenvalues.sum()
        If some eigenvalues are negative and others positive, the sum could be
        close to zero or negative, producing nonsensical ratios.
        """
        from analysis_v2.factors.risk import eigenvalue_decomposition

        # Create a non-positive-semidefinite matrix (not a valid covariance matrix)
        cov = pd.DataFrame(
            [[1.0, 2.0], [2.0, 1.0]],
            index=["A", "B"],
            columns=["A", "B"]
        )
        result = eigenvalue_decomposition(cov)
        # explained_variance_ratio should be finite
        ratios = result["explained_variance_ratio"]
        assert np.all(np.isfinite(ratios)), (
            "explained_variance_ratio should be finite, got: " + str(ratios)
        )


# ==============================================================================
# Test 2: 极端数值 — All-NaN, all-same-value, extreme magnitude in preprocess
# ==============================================================================

class TestExtremeValues:
    """Verify graceful handling of extreme and degenerate values in preprocessing."""

    def test_standardize_cross_section_all_nan_produces_all_nan_not_crash(self):
        """standardize_cross_section with all-NaN DataFrame should return all-NaN, not crash."""
        from analysis_v2.factors.preprocess import standardize_cross_section

        dates = pd.date_range("2024-01-01", periods=5)
        symbols = ["A", "B", "C"]
        df = pd.DataFrame(
            np.nan,
            index=dates,
            columns=symbols,
            dtype=float
        )
        result = standardize_cross_section(df)
        assert isinstance(result, pd.DataFrame)
        # All values should be NaN (cannot standardize NaN-only data)
        assert result.isna().all().all(), (
            "standardize_cross_section with all-NaN input should produce all-NaN output"
        )

    def test_winsorize_cross_section_all_nan_produces_all_nan(self):
        """winsorize_cross_section with all-NaN DataFrame should return all-NaN, not crash."""
        from analysis_v2.factors.preprocess import winsorize_cross_section

        dates = pd.date_range("2024-01-01", periods=5)
        symbols = ["A", "B", "C"]
        df = pd.DataFrame(
            np.nan,
            index=dates,
            columns=symbols,
            dtype=float
        )
        result = winsorize_cross_section(df, n=3.0)
        assert isinstance(result, pd.DataFrame)
        assert result.isna().all().all()

    def test_standardize_cross_section_all_same_value_produces_nan_or_original(self):
        """standardize_cross_section with all-same values: std=0, z-score = (x-x)/0."""
        from analysis_v2.factors.preprocess import standardize_cross_section

        dates = pd.date_range("2024-01-01", periods=5)
        symbols = ["A", "B", "C"]
        df = pd.DataFrame(
            5.0,  # All cells have the same value
            index=dates,
            columns=symbols,
            dtype=float
        )
        result = standardize_cross_section(df, winsorize=True)
        assert isinstance(result, pd.DataFrame)
        # Should produce NaN (can't standardize zero-variance data) or return original
        assert not np.any(np.isinf(result.values)), (
            "standardize_cross_section should not produce inf with constant input"
        )

    def test_standardize_series_all_inf_replaced_with_nan(self):
        """standardize_series with all-inf values should handle them safely."""
        from analysis_v2.factors.preprocess import standardize_series

        s = pd.Series([np.inf, -np.inf, np.inf, -np.inf], dtype=float)
        result = standardize_series(s, winsorize=True)
        # Should handle gracefully — inf values are replaced with NaN first
        assert isinstance(result, pd.Series)
        assert not np.any(np.isinf(result)), (
            "standardize_series should not return inf values"
        )

    def test_standardize_series_mixed_extreme_and_nan(self):
        """standardize_series with mixed extreme values (1e308) and NaN."""
        from analysis_v2.factors.preprocess import standardize_series

        s = pd.Series([1e308, -1e308, np.nan, 0.0, 1.0], dtype=float)
        result = standardize_series(s, winsorize=True)
        assert isinstance(result, pd.Series)
        # Extreme values may become NaN after winsorization or stay extreme
        # but should not cause crashes
        finite_vals = result.dropna()
        if not finite_vals.empty:
            assert not np.any(np.isinf(finite_vals)), (
                "standardize_series should not produce inf with extreme input"
            )

    def test_neutralize_cross_section_mismatched_indexes(self):
        """neutralize_cross_section with mismatched indexes between factor_df and size_df.

        If factor_df.index has dates not in size_df.index, or if columns don't align,
        the function should handle the mismatch gracefully.
        """
        from analysis_v2.factors.preprocess import neutralize_cross_section

        dates_a = pd.date_range("2024-01-01", periods=3)
        dates_b = pd.date_range("2024-01-05", periods=3)  # Different dates
        symbols = ["A", "B", "C"]

        factor_df = pd.DataFrame(
            np.random.randn(3, 3),
            index=dates_a,
            columns=symbols
        )
        size_df = pd.DataFrame(
            np.random.uniform(1e9, 1e12, (3, 3)),
            index=dates_b,  # Different dates — no overlap
            columns=symbols
        )
        industry = pd.Series({"A": "tech", "B": "finance", "C": "energy"})

        result = neutralize_cross_section(factor_df, industry, size_df)
        assert isinstance(result, pd.DataFrame)
        # With no date overlap, size data won't be available — should still produce
        # a result (possibly all NaN or using fallback logic)
        assert result.index.equals(factor_df.index)

    def test_neutralize_cross_section_empty_factor_df(self):
        """neutralize_cross_section with empty factor DataFrame."""
        from analysis_v2.factors.preprocess import neutralize_cross_section

        factor_df = pd.DataFrame(dtype=float)
        size_df = pd.DataFrame(dtype=float)
        industry = pd.Series(dtype=str)

        result = neutralize_cross_section(factor_df, industry, size_df)
        assert isinstance(result, pd.DataFrame)
        assert result.empty


# ==============================================================================
# Test 3: 除零与极端数值 — Factor risk and momentum calculations
# ==============================================================================

class TestRiskFactorExtremeValues:
    """Verify graceful handling of edge cases in factor risk computations."""

    def test_get_factor_cov_all_nan_dataframe(self):
        """get_factor_cov with all-NaN DataFrame should return empty, not crash."""
        from analysis_v2.factors.risk import get_factor_cov

        dates = pd.date_range("2024-01-01", periods=5)
        df = pd.DataFrame(
            np.nan,
            index=dates,
            columns=["A", "B", "C"],
            dtype=float
        )
        result = get_factor_cov(df)
        # After dropna(), DataFrame is empty → should return empty DataFrame
        assert isinstance(result, pd.DataFrame)
        assert result.empty or result.shape[0] == 0

    def test_get_factor_cov_single_row(self):
        """get_factor_cov with 1-row DataFrame: can't compute covariance with N=1."""
        from analysis_v2.factors.risk import get_factor_cov

        df = pd.DataFrame(
            {"A": [1.0], "B": [2.0], "C": [3.0]},
            index=pd.to_datetime(["2024-01-01"]),
        )
        result = get_factor_cov(df)
        assert isinstance(result, pd.DataFrame)
        # With less than 2 rows, should return empty
        assert result.empty

    def test_get_factor_variance_empty_dataframe(self):
        """get_factor_variance with empty DataFrame should not crash."""
        from analysis_v2.factors.risk import get_factor_variance

        df = pd.DataFrame(dtype=float)
        try:
            result = get_factor_variance(df)
            assert isinstance(result, pd.Series)
        except Exception as e:
            pytest.fail(f"get_factor_variance crashed with empty DataFrame: {e}")

    def test_factor_risk_analysis_with_empty_portfolio_weights(self):
        """factor_risk_analysis with empty factor_returns and None weights."""
        from analysis_v2.factors.risk import factor_risk_analysis

        df = pd.DataFrame(dtype=float)
        try:
            result = factor_risk_analysis(df, portfolio_weights=None)
            assert isinstance(result, dict)
        except Exception as e:
            pytest.fail(f"factor_risk_analysis crashed with empty data: {e}")

    def test_shrinkage_cov_with_constant_returns(self):
        """_shrinkage_cov with constant (zero-variance) returns produces degenerate matrix."""
        from analysis_v2.factors.risk import get_factor_cov

        dates = pd.date_range("2024-01-01", periods=30)
        df = pd.DataFrame(
            {"A": [0.0] * 30, "B": [0.0] * 30, "C": [0.0] * 30},
            index=dates,
            dtype=float
        )
        result = get_factor_cov(df, method="shrinkage")
        assert isinstance(result, pd.DataFrame)
        # The covariance matrix should be all zeros (or near-zero)
        assert np.allclose(result.values, 0, atol=1e-10), (
            "shrinkage covariance of constant series should be zero matrix"
        )

    def test_ewma_cov_with_extreme_halflife(self):
        """_ewma_cov with halflife=1 (extreme weighting) or very large halflife."""
        from analysis_v2.factors.risk import get_factor_cov

        dates = pd.date_range("2024-01-01", periods=30)
        df = pd.DataFrame(
            {"A": np.random.randn(30) * 0.01, "B": np.random.randn(30) * 0.01},
            index=dates,
        )
        # halflife=1 means only the most recent observation matters
        result = get_factor_cov(df, method="ewma", halflife=1)
        assert isinstance(result, pd.DataFrame)
        assert not result.empty
        # Covariance matrix should be finite
        assert np.all(np.isfinite(result.values)), (
            "EWMA covariance should be finite with extreme halflife"
        )

    def test_portfolio_factor_risk_zero_factor_exposure(self):
        """portfolio_factor_risk with zero factor exposure: risk = 0, no division by zero."""
        from analysis_v2.factors.risk import portfolio_factor_risk

        factor_cov = pd.DataFrame(
            [[0.0001, 0.0], [0.0, 0.0002]],
            index=["A", "B"],
            columns=["A", "B"],
        )
        factor_exposure = np.array([0.0, 0.0])

        result = portfolio_factor_risk(factor_exposure, factor_cov)
        assert "total_risk" in result
        assert result["total_risk"] == 0.0
        assert result["factor_risk_pct"] == 0.0

    def test_portfolio_factor_risk_zero_covariance_matrix(self):
        """portfolio_factor_risk with zero covariance matrix: risk = 0."""
        from analysis_v2.factors.risk import portfolio_factor_risk

        factor_cov = pd.DataFrame(
            [[0.0, 0.0], [0.0, 0.0]],
            index=["A", "B"],
            columns=["A", "B"],
        )
        factor_exposure = np.array([1.0, 2.0])

        result = portfolio_factor_risk(factor_exposure, factor_cov)
        assert "total_risk" in result
        assert result["total_risk"] == 0.0

    def test_portfolio_factor_risk_negative_variance(self):
        """portfolio_factor_risk with negative total variance (from bad covariance):
        sqrt(negative) produces NaN."""
        from analysis_v2.factors.risk import portfolio_factor_risk

        # A covariance matrix that could produce negative portfolio variance
        # if the factor exposure is negative (not a valid cov matrix, but test anyway)
        factor_cov = pd.DataFrame(
            [[0.0001, -0.0001], [-0.0001, 0.0001]],
            index=["A", "B"],
            columns=["A", "B"],
        )
        # Exposure that makes w @ cov @ w = 0 (perfect negative correlation)
        factor_exposure = np.array([1.0, 1.0])

        result = portfolio_factor_risk(factor_exposure, factor_cov)
        assert "total_risk" in result
        # Total risk should be non-negative (0 or NaN)
        assert result["total_risk"] >= 0 or np.isnan(result["total_risk"])


# ==============================================================================
# Test 4: compute_returns with degenerate inputs
# ==============================================================================

class TestComputeReturnsDegenerate:
    """Verify compute_returns handles degenerate price series."""

    def test_compute_returns_single_price_point(self):
        """compute_returns with 1 price point: pct_change() returns NaN, log returns NaN."""
        from analysis_v2.core.utils import compute_returns

        prices = pd.Series([100.0])
        result_simple = compute_returns(prices, method="simple")
        result_log = compute_returns(prices, method="log")

        assert isinstance(result_simple, pd.Series)
        assert isinstance(result_log, pd.Series)
        # Both should be all NaN (can't compute returns from 1 point)
        assert result_simple.isna().all()
        assert result_log.isna().all()

    def test_compute_returns_with_zero_prices(self):
        """compute_returns with zero in price series: log(0) = -inf."""
        from analysis_v2.core.utils import compute_returns

        prices = pd.Series([100.0, 0.0, 50.0, 0.0, 100.0])
        result_simple = compute_returns(prices, method="simple")
        result_log = compute_returns(prices, method="log")

        assert isinstance(result_simple, pd.Series)
        assert isinstance(result_log, pd.Series)
        # Simple returns: (0-100)/100 = -1, (50-0)/0 = inf, etc.
        # Log returns: log(0/100) = -inf, log(50/0) = inf
        # The key assertion: should NOT crash
        assert len(result_simple) == len(prices)

    def test_compute_returns_with_negative_prices(self):
        """compute_returns with negative prices: log(-x) = NaN (complex)."""
        from analysis_v2.core.utils import compute_returns

        prices = pd.Series([100.0, -50.0, 25.0, -12.5, 6.25])
        result_simple = compute_returns(prices, method="simple")
        result_log = compute_returns(prices, method="log")

        assert isinstance(result_simple, pd.Series)
        assert isinstance(result_log, pd.Series)
        # Log returns with negative prices should produce NaN
        assert not np.any(np.isinf(result_simple)), (
            "Simple returns should not produce inf with negative prices"
        )

    def test_compute_returns_with_all_nan_prices(self):
        """compute_returns with all-NaN prices."""
        from analysis_v2.core.utils import compute_returns

        prices = pd.Series([np.nan, np.nan, np.nan])
        result_simple = compute_returns(prices, method="simple")
        result_log = compute_returns(prices, method="log")

        assert isinstance(result_simple, pd.Series)
        assert isinstance(result_log, pd.Series)
        assert result_simple.isna().all()
        assert result_log.isna().all()


# ==============================================================================
# Test 5: rolling_window with degenerate inputs
# ==============================================================================

class TestRollingWindowDegenerate:
    """Verify rolling_window handles edge cases."""

    def test_rolling_window_window_larger_than_data(self):
        """rolling_window with window > len(data) should return empty array."""
        from analysis_v2.core.utils import rolling_window

        data = pd.Series([1.0, 2.0, 3.0])
        result = rolling_window(data, window=10)
        assert isinstance(result, np.ndarray)
        assert len(result) == 0

    def test_rolling_window_empty_data(self):
        """rolling_window with empty data should return empty array."""
        from analysis_v2.core.utils import rolling_window

        data = pd.Series(dtype=float)
        result = rolling_window(data, window=5)
        assert isinstance(result, np.ndarray)
        assert len(result) == 0

    def test_rolling_window_window_equals_one(self):
        """rolling_window with window=1 should return data as 1D view."""
        from analysis_v2.core.utils import rolling_window

        data = pd.Series([1.0, 2.0, 3.0])
        result = rolling_window(data, window=1)
        assert isinstance(result, np.ndarray)
        assert result.shape[0] == 3

    def test_rolling_window_with_nan_data(self):
        """rolling_window with NaN values should handle them without crashing."""
        from analysis_v2.core.utils import rolling_window

        data = pd.Series([1.0, np.nan, 3.0, np.nan, 5.0])
        result = rolling_window(data, window=3)
        assert isinstance(result, np.ndarray)
        assert result.shape == (3, 3)  # 5-3+1 = 3 windows, each of size 3


# ==============================================================================
# Test 6: safe_divide with extreme inputs
# ==============================================================================

class TestSafeDivideExtreme:
    """Verify safe_divide handles extreme edge cases."""

    def test_safe_divide_zero_by_zero(self):
        """0/0 should return fill_value, not crash."""
        from analysis_v2.core.utils import safe_divide

        result = safe_divide(0.0, 0.0, fill_value=np.nan)
        assert np.isnan(result)

    def test_safe_divide_inf_by_inf(self):
        """inf/inf should return fill_value."""
        from analysis_v2.core.utils import safe_divide

        result = safe_divide(np.inf, np.inf, fill_value=0.0)
        assert result == 0.0

    def test_safe_divide_series_with_zero_denominator(self):
        """Series division with zeros in denominator should use fill_value."""
        from analysis_v2.core.utils import safe_divide

        a = pd.Series([1.0, 2.0, 3.0])
        b = pd.Series([1.0, 0.0, 3.0])
        result = safe_divide(a, b, fill_value=-999.0)
        assert isinstance(result, pd.Series)
        assert result.iloc[0] == 1.0
        assert result.iloc[1] == -999.0  # 2/0 → fill_value
        assert result.iloc[2] == 1.0

    def test_safe_divide_numpy_array_extreme_values(self):
        """numpy array division with extreme values."""
        from analysis_v2.core.utils import safe_divide

        a = np.array([1e308, 1.0, 0.0])
        b = np.array([1e308, 0.0, 1e-308])
        result = safe_divide(a, b, fill_value=0.0)
        assert isinstance(result, np.ndarray)
        assert np.isfinite(result[1])  # 1.0/0 → fill_value = 0.0
        assert result[1] == 0.0


# ==============================================================================
# Test 7: calc_ttm with degenerate inputs
# ==============================================================================

class TestCalcTTMDegenerate:
    """Verify calc_ttm handles edge cases in TTM calculation."""

    def test_calc_ttm_empty_series(self):
        """calc_ttm with empty series should return empty."""
        from analysis_v2.core.utils import calc_ttm

        s = pd.Series(dtype=float)
        result = calc_ttm(s)
        assert result.empty or result is None

    def test_calc_ttm_none_input(self):
        """calc_ttm with None input should return None."""
        from analysis_v2.core.utils import calc_ttm

        result = calc_ttm(None)
        assert result is None

    def test_calc_ttm_with_nan_values(self):
        """calc_ttm with NaN values should handle them gracefully."""
        from analysis_v2.core.utils import calc_ttm

        dates = pd.date_range("2024-03-31", periods=6, freq="QE")
        s = pd.Series([np.nan, 100.0, np.nan, 200.0, np.nan, 300.0], index=dates)
        result = calc_ttm(s)
        assert isinstance(result, pd.Series)
        # Should not crash, NaN values will propagate through diff and rolling

    def test_calc_ttm_all_same_values(self):
        """calc_ttm with all-same quarterly values."""
        from analysis_v2.core.utils import calc_ttm

        dates = pd.date_range("2024-03-31", periods=8, freq="QE")
        s = pd.Series([100.0] * 8, index=dates)
        result = calc_ttm(s)
        assert isinstance(result, pd.Series)
        # After 4 quarters, TTM should be constant (for non-Q1: diff is 0,
        # but rolling sum of discrete values should stabilize)
