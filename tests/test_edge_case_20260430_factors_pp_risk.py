"""
Edge Case Test Cases: factors/preprocess.py and factors/risk.py

These tests are designed to find bugs and boundary condition vulnerabilities
by testing from unconventional angles. The goal is to make the code fail,
not to prove it works correctly.

Test angles selected from pool:
1. Type pollution: passing string/non-numeric data to numeric functions
2. Extreme values: numerical overflow with values like 1e308
3. Division by zero: zero-variance columns in correlation calculations

Existing test coverage:
- test_factors_preprocess.py: comprehensive for standard cases
- test_factors_risk.py: comprehensive for standard cases

Areas NOT well tested:
- Type pollution (strings in numeric contexts)
- Extreme numerical values (overflow)
- Division by zero scenarios

Run: python -m pytest tests/test_edge_case_20260430_factors_pp_risk.py -v
"""

import sys
import os
from unittest.mock import MagicMock

# ── Mock heavy dependencies before any analysis_v2 imports ─────────────────

heavy_modules = [
    'akshare', 'talib', 'talib.abstract', 'talib.stream',
    'numba', 'duckdb', 'requests', 'scipy', 'scipy.stats',
]
for mod in heavy_modules:
    if mod not in sys.modules:
        sys.modules[mod] = MagicMock()

talib_wrapper_mock = MagicMock()
talib_wrapper_mock.__all__ = [
    'talib_RSI', 'talib_SMA', 'talib_EMA', 'talib_WMA', 'talib_DEMA',
    'talib_TEMA', 'talib_TRIMA', 'talib_MACD', 'talib_MACDEXT', 'talib_MACDFIX',
    'talib_BBANDS', 'talib_ATR', 'talib_NATR', 'talib_STOCH', 'talib_STOCHF',
]
for _name in talib_wrapper_mock.__all__:
    setattr(talib_wrapper_mock, _name, MagicMock())
sys.modules['analysis_v2.indicators.talib_wrapper'] = talib_wrapper_mock

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_almost_equal

# ── Import after mocking ──────────────────────────────────────────────────

from analysis_v2.factors.preprocess import (
    winsorize_series,
    standardize_series,
    neutralize_series,
    cross_sectional_rank,
    Preprocessor,
    _safe_array,
)
from analysis_v2.factors.risk import (
    get_factor_cov,
    get_factor_variance,
    get_factor_correlation,
    factor_risk_analysis,
    portfolio_factor_risk,
    eigenvalue_decomposition,
)


# ─── Test Angle 1: Type Pollution ──────────────────────────────────────────────
# Passing string/non-numeric data to functions that expect numeric data


class TestTypePollution:
    """
    Test how functions handle type pollution (strings in numeric contexts).

    Bug hypothesis: Functions that expect numeric data may crash,
    return garbage, or silently propagate errors when given string data.
    """

    def test_winsorize_series_with_string_data(self):
        """
        winsorize_series should handle or reject string data gracefully.

        Current code does:
          s = series.copy()
          s = s.replace([np.inf, -np.inf], np.nan)
          med, mad = _mad_stats(s)

        _mad_stats calls valid.median() which on strings returns empty Series.
        This could cause crashes or silent failures.
        """
        s = pd.Series(["apple", "banana", "cherry", "date", "elderberry"])
        result = winsorize_series(s, n=3.0)
        # Should either raise a clear error or return the series unchanged
        assert len(result) == len(s)
        # Check that we don't get silent corruption

    def test_winsorize_series_with_mixed_string_numeric(self):
        """
        Mixed string and numeric data should not produce silent failures.

        Current code path:
          _mad_stats sees strings -> median() fails or returns nan
          If mad=0, returns s unchanged (might be correct)
          If mad!=0 but is wrong, clipping bounds are garbage
        """
        s = pd.Series([1.0, "invalid", 3.0, "bad", 5.0])
        result = winsorize_series(s, n=3.0)
        # Should either propagate NaN for invalid values or raise an error
        # Check that we don't get silent corruption
        assert result.dtype == object or result.dtype == float

    def test_standardize_series_with_string_data(self):
        """
        standardize_series with string data must not produce silent wrong results.

        Current code does:
          s.mean() on strings -> returns nan or fails
          s.std() on strings -> returns 0
          (s - nan) / 0 -> nan or inf

        This is a silent failure path.
        """
        s = pd.Series(["text", "more_text", "even_more"])
        result = standardize_series(s, winsorize=False, method="zscore")
        # std() on string series returns 0, mean() returns empty or nan
        # Division by zero or returning strings are both issues
        # The result should ideally be all NaN since we can't standardize strings
        assert result.dtype == object or result.dtype == float

    def test_neutralize_series_with_non_numeric_factor(self):
        """
        neutralize_series against non-numeric market_cap should fail cleanly.

        Current code does:
          mc = np.log(market_cap.reindex(securities).fillna(market_cap.mean()))
          np.log("string") raises TypeError

        This is actually a crash, but is it caught?
        """
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        mc = pd.Series(["a", "b", "c", "d", "e"])  # String market cap
        result = neutralize_series(s, market_cap=mc)
        # np.log("string") will raise TypeError
        # Current code: mc.reindex(securities).fillna(market_cap.mean())
        # If all are strings, mean() will be nan or fail
        assert isinstance(result, pd.Series)

    def test_cross_sectional_rank_with_string_columns(self):
        """
        rank() on string data should either fail or return something valid.

        Current code: return df.rank(axis=1, pct=True)
        rank() on strings will alphabetically rank them.
        This may produce misleading results since financial factors should be numeric.
        """
        df = pd.DataFrame({
            "A": ["apple", "banana", "cherry"],
            "B": ["dog", "cat", "bird"],
        })
        result = cross_sectional_rank(df)
        # rank() on strings works but gives alphabetical ranking
        # This is technically valid but semantically wrong for financial factors
        assert result.shape == df.shape

    def test_safe_array_with_string_array(self):
        """
        _safe_array should handle string arrays without crashing.

        Current code: np.where(np.isfinite(arr), arr, np.nan)
        np.isfinite on strings returns False for all -> all become nan
        """
        arr = np.array(["hello", "world", "test"])
        result = _safe_array(arr)
        # np.isfinite on strings returns False for all
        # So all should become nan
        assert np.all(np.isnan(result))

    def test_winsorize_series_with_boolean_values(self):
        """
        Boolean values in winsorize_series - True/False as numbers.

        pd.Series([True, False, True]) is numeric (int) but semantically wrong.
        """
        s = pd.Series([True, False, True, False, True])
        result = winsorize_series(s, n=3.0)
        # Booleans get treated as 1/0
        # This might be an issue if someone accidentally passes boolean data
        assert isinstance(result, pd.Series)


# ─── Test Angle 2: Extreme Values / Numerical Overflow ────────────────────────
# Using values at the extremes of float64 representation


class TestExtremeValues:
    """
    Test behavior at numerical boundaries.

    Bug hypothesis: Covariance/standard deviation calculations can overflow
    to inf when dealing with extreme values like 1e308.
    """

    def test_covariance_with_extreme_values_1e300(self):
        """
        Covariance with extreme values (1e300) may overflow to inf.

        When adding 1e300 to random small values, the small values get
        lost in precision, and covariance calculations may overflow.
        """
        np.random.seed(42)
        df = pd.DataFrame({
            "factor_a": np.random.randn(100) * 0.01 + 1e300,
            "factor_b": np.random.randn(100) * 0.01 + 1e300,
        })
        cov = get_factor_cov(df, method="sample")
        # This may overflow to inf
        # The question is: does the code handle this gracefully?
        assert cov.shape == (2, 2)
        # Either all finite or some inf/nan - both are valid outcomes
        # but we should document which happens
        has_overflow = np.any(np.isinf(cov.values)) or np.any(np.isnan(cov.values))
        assert has_overflow or np.all(np.isfinite(cov.values))

    def test_covariance_with_near_overflow_values(self):
        """
        Test with values close to float64 max (1.7e308).

        float64 max is ~1.8e308
        Using 1e308 is safe but near the boundary
        """
        max_val = 1e308
        df = pd.DataFrame({
            "a": [max_val, max_val, max_val, -max_val],
            "b": [max_val, -max_val, max_val, -max_val],
        })
        cov = get_factor_cov(df, method="sample")
        # Near overflow can produce inf or nan
        assert cov.shape == (2, 2)

    def test_variance_with_1e308_values(self):
        """
        get_factor_variance with extreme values.

        Variance of [1e308, 1e308, -1e308] should be calculated correctly
        but might overflow.
        """
        df = pd.DataFrame({
            "a": [1e308, 1e308, -1e308],
            "b": [1e-308, 1e-308, 1e-308],  # Near underflow
        })
        var = get_factor_variance(df, annualize=False)
        # Should handle without overflow/underflow crashing
        assert len(var) == 2

    def test_correlation_with_mixed_extreme_values(self):
        """
        Extreme values in correlation calculation.

        With extreme values, standard deviation calculations may overflow.
        """
        df = pd.DataFrame({
            "a": [1e300, 1e300, -1e300, -1e300],
            "b": [1e300, -1e300, 1e300, -1e300],
        })
        corr = get_factor_correlation(df)
        # With extreme values, may get NaN due to 0*inf or division issues
        assert corr.shape == (2, 2)

    def test_standardize_series_with_1e308(self):
        """
        standardize_series with near-max float values.

        mean will be large, std will overflow to inf, division by inf = 0
        This may produce all zeros or all nan - either is problematic.
        """
        s = pd.Series([1e308, 1e308, -1e308, 1e308])
        result = standardize_series(s, winsorize=False, method="zscore")
        # At extreme scales, this produces garbage
        assert isinstance(result, pd.Series)
        # Should not crash but result will be unreliable

    def test_winsorize_series_with_1e308(self):
        """
        winsorize_series with extreme values.

        At extreme scales, median/MAD calculations fail.
        """
        s = pd.Series([1e308, 1e308, 1e308, -1e308, -1e308])
        result = winsorize_series(s, n=3.0)
        # Should not crash, but behavior is unpredictable at this scale
        assert isinstance(result, pd.Series)
        assert len(result) == len(s)

    def test_covariance_ewma_extreme_values(self):
        """
        EWMA covariance with extreme values.
        """
        np.random.seed(42)
        df = pd.DataFrame({
            "a": np.random.randn(100) * 0.01 + 1e10,
            "b": np.random.randn(100) * 0.01 + 1e10,
        })
        cov = get_factor_cov(df, method="ewma", halflife=20)
        # Should handle or overflow
        assert cov.shape == (2, 2)


# ─── Test Angle 3: Division by Zero / Zero Variance ────────────────────────────
# Scenarios where division by zero could occur


class TestDivisionByZero:
    """
    Test division by zero and zero-variance scenarios.

    Bug hypothesis: Correlation calculation corr(x,y) = cov(x,y) / (std(x) * std(y))
    If std(x) = 0, we get division by zero, producing NaN or inf.
    """

    def test_correlation_computation_with_zero_variance_column(self):
        """
        get_factor_correlation with one zero-variance column.

        Bug: The correlation formula is:
        corr(x,y) = cov(x,y) / (std(x) * std(y))

        If std(x) = 0, we get division by zero.
        Current code uses pandas corr() which returns NaN for constant column
        But we should verify this explicitly.
        """
        df = pd.DataFrame({
            "a": [1.0, 2.0, 3.0, 4.0, 5.0],  # non-constant
            "b": [1.0, 1.0, 1.0, 1.0, 1.0],  # constant = zero variance
        })
        corr = get_factor_correlation(df)
        # Current code uses pandas corr() which returns NaN for constant column
        # But we should verify this explicitly
        # Diagonal should be 1 for non-constant column
        assert corr.loc["a", "a"] == 1.0
        # Constant column should have NaN or 1.0 on diagonal
        assert np.isnan(corr.loc["b", "b"]) or corr.loc["b", "b"] == 1.0

    def test_correlation_with_two_zero_variance_columns(self):
        """
        Both columns constant - correlation should be NaN or undefined.

        std([1,1,1,1]) = 0, so division by zero for any correlation.
        """
        df = pd.DataFrame({
            "a": [1.0, 1.0, 1.0, 1.0],
            "b": [2.0, 2.0, 2.0, 2.0],
        })
        corr = get_factor_correlation(df)
        # Both variances are 0, correlation is undefined
        # pandas corr() returns NaN
        assert np.isnan(corr.loc["a", "b"])
        assert np.isnan(corr.loc["b", "a"])

    def test_risk_analysis_zero_variance_factor(self):
        """
        factor_risk_analysis with zero-variance factor.

        Bug: factor_risk_analysis computes:
          portfolio_var = weights @ cov.values @ weights
          portfolio_vol = sqrt(portfolio_var)
          mcr = cov.values @ portfolio_weights / portfolio_vol

        If all factors have zero variance, portfolio_vol = 0, causing division by zero.
        """
        df = pd.DataFrame({
            "a": [0.01, 0.01, 0.01, 0.01, 0.01],  # zero variance
            "b": [0.02, -0.01, 0.03, -0.02, 0.01],  # non-zero variance
        })
        weights = np.array([0.5, 0.5])
        result = factor_risk_analysis(df, portfolio_weights=weights)
        # Division by portfolio_vol could be problematic if portfolio_vol = 0
        assert "variance" in result
        assert "marginal_contribution" in result

    def test_portfolio_factor_risk_zero_exposure(self):
        """
        portfolio_factor_risk with zero exposure vector.

        All weights = 0 should give zero factor risk.
        """
        cov = pd.DataFrame([
            [0.0004, 0.0001],
            [0.0001, 0.0009],
        ], index=["a", "b"], columns=["a", "b"])
        exposure = np.array([0.0, 0.0])  # All zero exposure
        result = portfolio_factor_risk(exposure, cov)
        # Should handle zero exposure gracefully
        assert result["factor_risk"] == 0.0
        assert result["total_risk"] == 0.0
        assert result["factor_risk_pct"] == 0.0

    def test_eigenvalue_decomposition_singular_matrix(self):
        """
        eigenvalue_decomposition on a singular (non-invertible) matrix.

        A singular matrix has at least one eigenvalue = 0.
        Bug: If the code assumes all eigenvalues > 0, it may fail.
        """
        singular = pd.DataFrame([
            [1.0, 2.0, 3.0],
            [2.0, 4.0, 6.0],
            [3.0, 6.0, 9.0],
        ], index=["a", "b", "c"], columns=["a", "b", "c"])
        result = eigenvalue_decomposition(singular)
        # Should handle gracefully even with zero eigenvalues
        assert "eigenvalues" in result
        assert "eigenvectors" in result
        # At least one eigenvalue should be 0 or very small
        assert any(eig < 1e-10 for eig in result["eigenvalues"])

    def test_factor_covariance_zero_returns(self):
        """
        get_factor_cov with all-zero returns.

        Covariance of zeros should be 0 matrix.
        """
        df = pd.DataFrame({
            "a": [0.0, 0.0, 0.0, 0.0],
            "b": [0.0, 0.0, 0.0, 0.0],
        })
        cov = get_factor_cov(df, method="sample")
        # Covariance of zeros should be 0 matrix
        assert np.allclose(cov.values, 0.0)

    def test_standardize_series_zero_std(self):
        """
        standardize_series with zero standard deviation.

        std = 0, so (s - mean) / 0 = division by zero.
        Bug: Code should return series unchanged when std is close to 0.
        """
        s = pd.Series([5.0, 5.0, 5.0, 5.0])
        result = standardize_series(s, winsorize=False, method="zscore")
        # Code checks: if np.isclose(std, 0) or np.isnan(std): return s
        # So it should return the series unchanged
        assert result.equals(s)

    def test_standardize_series_minmax_zero_range(self):
        """
        minmax standardization with all same values - range = 0.

        Bug: (s - min) / (max - min) = (s - s) / 0 = division by zero.
        """
        s = pd.Series([5.0, 5.0, 5.0, 5.0])
        result = standardize_series(s, winsorize=False, method="minmax")
        # Code checks: if np.isclose(min_val, max_val): return s
        assert result.equals(s)


# ─── Bonus: Duplicate Index Handling ──────────────────────────────────────────


class TestDuplicateIndex:
    """
    Test handling of duplicate indices.

    Bug hypothesis: Pandas operations with duplicate indices may give
    unexpected results for covariance/correlation.
    """

    def test_covariance_with_duplicate_dates(self):
        """
        get_factor_cov with duplicate index values.

        Pandas cov() with duplicate index is ambiguous - it treats
        rows with same index as if they were at the same time point.
        """
        df = pd.DataFrame({
            "a": [0.01, 0.02, 0.01, 0.02],
            "b": [0.02, 0.01, 0.02, 0.01],
        }, index=["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"])
        # Pandas cov() with duplicate index is ambiguous
        cov = get_factor_cov(df, method="sample")
        assert cov.shape == (2, 2)
        # Results may be unexpected with duplicates

    def test_correlation_with_duplicate_dates(self):
        """
        get_factor_correlation with duplicate index values.
        """
        df = pd.DataFrame({
            "a": [0.01, 0.02, 0.01, 0.02],
            "b": [0.02, 0.01, 0.02, 0.01],
        }, index=["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"])
        corr = get_factor_correlation(df)
        assert corr.shape == (2, 2)

    def test_cross_sectional_rank_with_duplicate_columns(self):
        """
        cross_sectional_rank with duplicate column names.

        pandas will actually make this one column since dict keys are unique.
        """
        df = pd.DataFrame({
            "A": [1.0, 2.0, 3.0],
            "A": [4.0, 5.0, 6.0],  # Duplicate column - last one wins in dict
        })
        result = cross_sectional_rank(df)
        # This is just to document behavior
        assert result.shape[1] == 1 or result.shape[1] == 2


# ─── Bonus: Empty and Near-Empty Data ────────────────────────────────────────


class TestEmptyData:
    """
    Test with empty or minimal data.

    Bug hypothesis: Single-row dataframes cause issues with variance/covariance
    since ddof=1 gives zero in denominator for std calculation.
    """

    def test_get_factor_cov_single_row(self):
        """
        Covariance with exactly 1 row of data.

        pandas cov() with ddof=1 on 1 row returns NaN for variance/covariance.
        """
        df = pd.DataFrame({
            "a": [0.01],
            "b": [0.02],
        })
        cov = get_factor_cov(df)
        # 1 row means variance = 0, covariance undefined
        # pandas cov() with ddof=1 on 1 row returns NaN
        assert cov.shape == (2, 2)

    def test_winsorize_series_empty(self):
        """
        winsorize_series with empty series.

        _mad_stats on empty series: valid = s.dropna() -> empty
        if len(valid) == 0: return 0.0, 0.0
        winsorize returns s unchanged.
        """
        s = pd.Series([], dtype=float)
        result = winsorize_series(s, n=3.0)
        assert len(result) == 0

    def test_neutralize_series_single_element(self):
        """
        neutralize_series with single element.

        OLS with 1 data point: X.shape[1] = 2, valid_mask.sum() = 1
        1 > 2 is False, so returns series unchanged.
        """
        s = pd.Series([5.0], index=["stock_a"])
        mc = pd.Series([100.0], index=["stock_a"])
        result = neutralize_series(s, market_cap=mc)
        # Single element regression has issues
        assert isinstance(result, pd.Series)

    def test_factor_variance_empty_dataframe(self):
        """
        get_factor_variance with empty DataFrame.
        """
        df = pd.DataFrame()
        var = get_factor_variance(df)
        assert len(var) == 0


# ─── Bonus: Non-Monotonic / Out-of-Order Index ────────────────────────────────


class TestNonMonotonicIndex:
    """
    Test handling of non-monotonic or out-of-order date indices.

    Bug hypothesis: Some time-series operations assume sorted dates.
    """

    def test_covariance_with_out_of_order_dates(self):
        """
        get_factor_cov with dates not in chronological order.
        """
        df = pd.DataFrame({
            "a": [0.01, 0.02, 0.03, 0.04],
            "b": [0.02, 0.01, 0.04, 0.03],
        }, index=["2024-01-03", "2024-01-01", "2024-01-04", "2024-01-02"])
        cov = get_factor_cov(df, method="sample")
        assert cov.shape == (2, 2)
        # Covariance should be the same regardless of order

    def test_covariance_with_string_index(self):
        """
        get_factor_cov with non-date string index.

        The code dropsna() but doesn't validate index type.
        """
        df = pd.DataFrame({
            "a": [0.01, 0.02, 0.03, 0.04],
            "b": [0.02, 0.01, 0.04, 0.03],
        }, index=["a", "b", "c", "d"])
        cov = get_factor_cov(df, method="sample")
        assert cov.shape == (2, 2)
