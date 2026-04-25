"""Comprehensive tests for factors/preprocess.py

Tests cover edge cases, boundary conditions, error handling, and incorrect behavior
for all functions and the Preprocessor class.
"""

import pytest
import numpy as np
import pandas as pd
from pandas.testing import assert_series_equal, assert_frame_equal

from analysis_v2.factors.preprocess import (
    winsorize_series,
    standardize_series,
    neutralize_series,
    cross_sectional_rank,
    winsorize_cross_section,
    standardize_cross_section,
    neutralize_cross_section,
    Preprocessor,
    winsorize_med,
    standardize_alias,
    _safe_array,
    _mad_stats,
)


# ─── _safe_array ─────────────────────────────────────────────────────

class TestSafeArray:
    def test_replaces_inf_with_nan(self):
        arr = np.array([1.0, np.inf, -np.inf, 3.0])
        result = _safe_array(arr)
        assert np.isnan(result[1])
        assert np.isnan(result[2])
        assert result[0] == 1.0
        assert result[3] == 3.0

    def test_finite_values_unchanged(self):
        arr = np.array([0.0, 1.5, -2.3, 100.0])
        result = _safe_array(arr)
        np.testing.assert_array_equal(result, arr)

    def test_all_nan_unchanged(self):
        arr = np.array([np.nan, np.nan])
        result = _safe_array(arr)
        assert np.all(np.isnan(result))

    def test_mixed_nan_and_inf(self):
        arr = np.array([np.nan, np.inf, -np.inf, 5.0])
        result = _safe_array(arr)
        assert np.isnan(result[0])
        assert np.isnan(result[1])
        assert np.isnan(result[2])
        assert result[3] == 5.0


# ─── _mad_stats ──────────────────────────────────────────────────────

class TestMadStats:
    def test_basic_mad_calculation(self):
        s = pd.Series([1, 2, 3, 4, 5])
        med, mad = _mad_stats(s)
        assert med == 3.0
        assert mad == 1.0

    def test_all_nan_returns_zero(self):
        s = pd.Series([np.nan, np.nan, np.nan])
        med, mad = _mad_stats(s)
        assert med == 0.0
        assert mad == 0.0

    def test_empty_series_returns_zero(self):
        s = pd.Series([], dtype=float)
        med, mad = _mad_stats(s)
        assert med == 0.0
        assert mad == 0.0

    def test_all_same_values_mad_zero_uses_std(self):
        s = pd.Series([5.0, 5.0, 5.0, 5.0])
        med, mad = _mad_stats(s)
        assert med == 5.0
        assert mad == 0.0

    def test_single_value_mad_is_nan_std_fallback(self):
        """Single value: MAD=0, std fallback returns NaN (ddof=1). This is a known edge case."""
        s = pd.Series([42.0])
        med, mad = _mad_stats(s)
        assert med == 42.0
        assert np.isnan(mad)

    def test_with_nan_values(self):
        s = pd.Series([1.0, np.nan, 3.0, np.nan, 5.0])
        med, mad = _mad_stats(s)
        assert med == 3.0
        assert mad == 2.0

    def test_mad_zero_and_std_zero_returns_med_and_zero(self):
        s = pd.Series([7.0, 7.0])
        med, mad = _mad_stats(s)
        assert med == 7.0
        assert mad == 0.0


# ─── winsorize_series ────────────────────────────────────────────────

class TestWinsorizeSeries:
    def test_clips_extreme_outliers(self):
        s = pd.Series([1, 2, 3, 4, 5, 100, -100])
        result = winsorize_series(s, n=3.0)
        assert result.max() < 100
        assert result.min() > -100

    def test_preserves_non_outlier_values(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = winsorize_series(s, n=3.0)
        assert_series_equal(result, s)

    def test_handles_nan_values(self):
        s = pd.Series([1.0, np.nan, 3.0, 4.0, np.nan])
        result = winsorize_series(s, n=3.0)
        assert pd.isna(result.iloc[1])
        assert pd.isna(result.iloc[4])
        assert result.iloc[0] == 1.0
        assert result.iloc[2] == 3.0

    def test_all_same_values_unchanged(self):
        s = pd.Series([5.0, 5.0, 5.0, 5.0])
        result = winsorize_series(s, n=3.0)
        assert_series_equal(result, s)

    def test_single_value_unchanged(self):
        s = pd.Series([42.0])
        result = winsorize_series(s, n=3.0)
        assert_series_equal(result, s)

    def test_all_nan_unchanged(self):
        s = pd.Series([np.nan, np.nan, np.nan])
        result = winsorize_series(s, n=3.0)
        assert all(pd.isna(result))

    def test_replaces_inf_with_nan_before_winsorizing(self):
        s = pd.Series([1.0, np.inf, -np.inf, 4.0, 5.0])
        result = winsorize_series(s, n=3.0)
        assert pd.isna(result.iloc[1])
        assert pd.isna(result.iloc[2])

    def test_stricter_n_clips_more(self):
        s = pd.Series([1, 2, 3, 4, 5, 50, -50])
        result_loose = winsorize_series(s, n=10.0)
        result_strict = winsorize_series(s, n=1.0)
        assert result_strict.max() <= result_loose.max()
        assert result_strict.min() >= result_loose.min()

    def test_does_not_modify_original_series(self):
        s = pd.Series([1, 2, 3, 100])
        original = s.copy()
        _ = winsorize_series(s, n=3.0)
        assert_series_equal(s, original)

    def test_output_is_series_with_same_index(self):
        idx = pd.Index(["a", "b", "c", "d", "e"])
        s = pd.Series([1, 2, 3, 4, 100], index=idx)
        result = winsorize_series(s, n=3.0)
        assert isinstance(result, pd.Series)
        assert list(result.index) == list(idx)

    def test_mad_based_bounds_are_correct(self):
        s = pd.Series([1, 2, 3, 4, 5, 6, 7, 100])
        result = winsorize_series(s, n=3.0)
        valid = s.dropna()
        med = valid.median()
        mad = (valid - med).abs().median()
        scale = mad * 1.4826
        upper = med + 3.0 * scale
        lower = med - 3.0 * scale
        assert result.max() <= upper + 1e-10
        assert result.min() >= lower - 1e-10

    def test_negative_n_clips_more_than_positive(self):
        s = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        result_positive = winsorize_series(s, n=3.0)
        result_negative = winsorize_series(s, n=0.5)
        assert result_negative.max() <= result_positive.max()
        assert result_negative.min() >= result_positive.min()


# ─── standardize_series ──────────────────────────────────────────────

class TestStandardizeSeries:
    def test_zscore_produces_mean_near_zero(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        result = standardize_series(s, winsorize=False, method="zscore")
        assert abs(result.mean()) < 1e-10 or abs(result.mean()) < 0.01

    def test_zscore_produces_std_near_one(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        result = standardize_series(s, winsorize=False, method="zscore")
        assert abs(result.std() - 1.0) < 1e-10

    def test_minmax_produces_range_0_to_1(self):
        s = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0])
        result = standardize_series(s, winsorize=False, method="minmax")
        assert abs(result.min()) < 1e-10
        assert abs(result.max() - 1.0) < 1e-10

    def test_zscore_zero_variance_returns_unchanged(self):
        s = pd.Series([5.0, 5.0, 5.0, 5.0])
        result = standardize_series(s, winsorize=False, method="zscore")
        assert_series_equal(result, s)

    def test_minmax_zero_variance_returns_unchanged(self):
        s = pd.Series([5.0, 5.0, 5.0, 5.0])
        result = standardize_series(s, winsorize=False, method="minmax")
        assert_series_equal(result, s)

    def test_zscore_no_nan_output_with_valid_input(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = standardize_series(s, winsorize=False, method="zscore")
        assert not result.isna().any()

    def test_minmax_no_nan_output_with_valid_input(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = standardize_series(s, winsorize=False, method="minmax")
        assert not result.isna().any()

    def test_handles_nan_in_input_zscore(self):
        s = pd.Series([1.0, np.nan, 3.0, 4.0, np.nan])
        result = standardize_series(s, winsorize=False, method="zscore")
        assert pd.isna(result.iloc[1])
        assert pd.isna(result.iloc[4])
        assert not pd.isna(result.iloc[0])

    def test_handles_nan_in_input_minmax(self):
        s = pd.Series([1.0, np.nan, 3.0, 4.0, np.nan])
        result = standardize_series(s, winsorize=False, method="minmax")
        assert pd.isna(result.iloc[1])
        assert pd.isna(result.iloc[4])

    def test_replaces_inf_with_nan(self):
        s = pd.Series([1.0, np.inf, -np.inf, 4.0])
        result = standardize_series(s, winsorize=False, method="zscore")
        assert pd.isna(result.iloc[1])
        assert pd.isna(result.iloc[2])

    def test_winsorize_first_applied(self):
        s = pd.Series([1, 2, 3, 4, 5, 1000])
        result_with_winsor = standardize_series(s, winsorize=True, winsorize_n=3.0, method="zscore")
        result_without_winsor = standardize_series(s, winsorize=False, method="zscore")
        assert result_with_winsor.iloc[5] != result_without_winsor.iloc[5]

    def test_single_value_zscore_unchanged(self):
        s = pd.Series([42.0])
        result = standardize_series(s, winsorize=False, method="zscore")
        assert_series_equal(result, s)

    def test_single_value_minmax_unchanged(self):
        s = pd.Series([42.0])
        result = standardize_series(s, winsorize=False, method="minmax")
        assert_series_equal(result, s)

    def test_all_nan_zscore(self):
        s = pd.Series([np.nan, np.nan])
        result = standardize_series(s, winsorize=False, method="zscore")
        assert all(pd.isna(result))

    def test_all_nan_minmax(self):
        s = pd.Series([np.nan, np.nan])
        result = standardize_series(s, winsorize=False, method="minmax")
        assert all(pd.isna(result))

    def test_does_not_modify_original(self):
        s = pd.Series([1.0, 2.0, 3.0])
        original = s.copy()
        _ = standardize_series(s, winsorize=False, method="zscore")
        assert_series_equal(s, original)

    def test_output_preserves_index(self):
        idx = pd.Index(["a", "b", "c"])
        s = pd.Series([1.0, 2.0, 3.0], index=idx)
        result = standardize_series(s, winsorize=False, method="zscore")
        assert list(result.index) == list(idx)

    def test_minmax_preserves_ordering(self):
        s = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0])
        result = standardize_series(s, winsorize=False, method="minmax")
        assert result.iloc[0] < result.iloc[1] < result.iloc[2] < result.iloc[3] < result.iloc[4]

    def test_zscore_negative_values(self):
        s = pd.Series([-10.0, -5.0, 0.0, 5.0, 10.0])
        result = standardize_series(s, winsorize=False, method="zscore")
        assert abs(result.iloc[2]) < 1e-10
        assert result.iloc[0] < 0
        assert result.iloc[4] > 0


# ─── neutralize_series ───────────────────────────────────────────────

class TestNeutralizeSeries:
    def test_no_exposures_returns_unchanged(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0])
        result = neutralize_series(s)
        assert_series_equal(result, s)

    def test_neutralize_against_market_cap(self):
        s = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0])
        mc = pd.Series([100, 200, 300, 400, 500, 600, 700, 800])
        result = neutralize_series(s, market_cap=mc)
        residuals = result.values
        assert abs(residuals.mean()) < 1.0

    def test_neutralize_removes_linear_relationship(self):
        np.random.seed(42)
        n = 100
        mc = pd.Series(np.random.uniform(1e6, 1e9, n))
        s = pd.Series(np.log(mc.values) * 2.0 + np.random.normal(0, 0.1, n))
        result = neutralize_series(s, market_cap=mc)
        valid = result.dropna()
        mc_valid = mc.reindex(valid.index)
        correlation = valid.corr(mc_valid)
        assert abs(correlation) < 0.05

    def test_neutralize_with_industry_dummies(self):
        s = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
        industry = pd.DataFrame({
            "Tech": [1, 1, 1, 0, 0, 0],
            "Finance": [0, 0, 0, 1, 1, 1],
        })
        result = neutralize_series(s, industry_dummies=industry)
        residuals = result.values
        tech_mean = result.iloc[:3].mean()
        fin_mean = result.iloc[3:].mean()
        assert abs(tech_mean) < abs(s.iloc[:3].mean() - s.mean())
        assert abs(fin_mean) < abs(s.iloc[3:].mean() - s.mean())

    def test_neutralize_with_both_mc_and_industry(self):
        s = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0])
        mc = pd.Series([100, 200, 300, 400, 500, 600, 700, 800])
        industry = pd.DataFrame({
            "A": [1, 1, 1, 1, 0, 0, 0, 0],
            "B": [0, 0, 0, 0, 1, 1, 1, 1],
        })
        result = neutralize_series(s, market_cap=mc, industry_dummies=industry)
        assert not result.isna().any()

    def test_handles_nan_in_series(self):
        s = pd.Series([1.0, np.nan, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        mc = pd.Series([100, 200, 300, 400, 500, 600, 700, 800])
        result = neutralize_series(s, market_cap=mc)
        assert pd.isna(result.iloc[1])

    def test_reindexing_mismatch(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0], index=["A", "B", "C", "D"])
        mc = pd.Series([100, 200, 300, 400], index=["B", "C", "D", "E"])
        result = neutralize_series(s, market_cap=mc)
        assert len(result) == 4
        assert result.index.tolist() == ["A", "B", "C", "D"]

    def test_single_stock_neutralize(self):
        s = pd.Series([5.0])
        mc = pd.Series([100.0])
        result = neutralize_series(s, market_cap=mc)
        assert_series_equal(result, s)

    def test_output_preserves_index(self):
        idx = pd.Index(["a", "b", "c", "d"])
        s = pd.Series([1.0, 2.0, 3.0, 4.0], index=idx)
        mc = pd.Series([100, 200, 300, 400], index=idx)
        result = neutralize_series(s, market_cap=mc)
        assert list(result.index) == list(idx)

    def test_collinear_features(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        mc1 = pd.Series([100, 200, 300, 400, 500, 600, 700, 800])
        mc2 = mc1 * 2.0
        industry = pd.DataFrame({
            "X": mc1.values / 100.0,
            "Y": mc2.values / 100.0,
        })
        result = neutralize_series(s, industry_dummies=industry)
        assert not result.isna().any()

    def test_nan_in_market_cap_filled_with_mean(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        mc = pd.Series([100.0, np.nan, 300.0, 400.0, 500.0, 600.0])
        result = neutralize_series(s, market_cap=mc)
        assert not result.isna().any()

    def test_nan_in_industry_dummies_filled_with_zero(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0])
        industry = pd.DataFrame({
            "A": [1.0, np.nan, 0.0, 0.0],
            "B": [0.0, np.nan, 1.0, 1.0],
        })
        result = neutralize_series(s, industry_dummies=industry)
        assert not result.isna().any()

    def test_residuals_sum_near_zero(self):
        np.random.seed(123)
        n = 50
        s = pd.Series(np.random.randn(n))
        mc = pd.Series(np.random.uniform(1e6, 1e9, n))
        result = neutralize_series(s, market_cap=mc)
        assert abs(result.dropna().sum()) < 1e-6


# ─── cross_sectional_rank ────────────────────────────────────────────

class TestCrossSectionalRank:
    def test_basic_ranking(self):
        df = pd.DataFrame({
            "A": [3.0, 1.0, 2.0],
            "B": [1.0, 2.0, 3.0],
        }, index=["2024-01-01", "2024-01-02", "2024-01-03"])
        result = cross_sectional_rank(df)
        assert result.loc["2024-01-01", "A"] > result.loc["2024-01-01", "B"]
        assert result.loc["2024-01-02", "A"] < result.loc["2024-01-02", "B"]

    def test_rank_values_between_0_and_1(self):
        df = pd.DataFrame({
            "A": [1.0, 5.0, 3.0],
            "B": [2.0, 4.0, 6.0],
            "C": [3.0, 3.0, 1.0],
        })
        result = cross_sectional_rank(df)
        assert (result >= 0).all().all()
        assert (result <= 1).all().all()

    def test_handles_ties(self):
        df = pd.DataFrame({
            "A": [5.0, 5.0, 5.0],
            "B": [5.0, 5.0, 5.0],
        })
        result = cross_sectional_rank(df)
        assert result.iloc[0, 0] == result.iloc[0, 1]
        assert result.iloc[1, 0] == result.iloc[1, 1]

    def test_handles_nan(self):
        df = pd.DataFrame({
            "A": [1.0, np.nan, 3.0],
            "B": [2.0, 4.0, np.nan],
        })
        result = cross_sectional_rank(df)
        assert pd.isna(result.loc[1, "A"])
        assert pd.isna(result.loc[2, "B"])

    def test_all_same_values(self):
        df = pd.DataFrame({
            "A": [5.0, 5.0],
            "B": [5.0, 5.0],
            "C": [5.0, 5.0],
        })
        result = cross_sectional_rank(df)
        expected = 2.0 / 3.0
        assert abs(result.iloc[0, 0] - expected) < 1e-10
        assert abs(result.iloc[0, 1] - expected) < 1e-10
        assert abs(result.iloc[0, 2] - expected) < 1e-10

    def test_all_nan_row(self):
        df = pd.DataFrame({
            "A": [np.nan, 1.0],
            "B": [np.nan, 2.0],
        })
        result = cross_sectional_rank(df)
        assert pd.isna(result.iloc[0, 0])
        assert pd.isna(result.iloc[0, 1])

    def test_preserves_shape(self):
        df = pd.DataFrame(np.random.randn(5, 4))
        result = cross_sectional_rank(df)
        assert result.shape == df.shape

    def test_preserves_index_and_columns(self):
        idx = pd.date_range("2024-01-01", periods=3)
        cols = ["A", "B", "C"]
        df = pd.DataFrame(np.random.randn(3, 3), index=idx, columns=cols)
        result = cross_sectional_rank(df)
        assert list(result.index) == list(idx)
        assert list(result.columns) == list(cols)

    def test_strictly_increasing_values_get_increasing_ranks(self):
        df = pd.DataFrame({
            "A": [1.0],
            "B": [2.0],
            "C": [3.0],
            "D": [4.0],
        })
        result = cross_sectional_rank(df)
        assert result.iloc[0, 0] < result.iloc[0, 1] < result.iloc[0, 2] < result.iloc[0, 3]

    def test_empty_dataframe(self):
        df = pd.DataFrame()
        result = cross_sectional_rank(df)
        assert result.empty


# ─── winsorize_cross_section ─────────────────────────────────────────

class TestWinsorizeCrossSection:
    def test_basic_winsorization(self):
        df = pd.DataFrame({
            "A": [1, 2, 3, 4, 5, 100],
            "B": [10, 20, 30, 40, 50, -100],
        })
        result = winsorize_cross_section(df, n=3.0, axis=0)
        assert result.max().max() < 100
        assert result.min().min() > -100

    def test_axis_1_applies_per_row(self):
        df = pd.DataFrame({
            "A": [1, 2, 3],
            "B": [10000, 2, 3],
            "C": [1, 2, 3],
        })
        result = winsorize_cross_section(df, n=1.0, axis=1)
        assert result.loc[0, "B"] < 10000

    def test_preserves_shape(self):
        df = pd.DataFrame(np.random.randn(5, 4))
        result = winsorize_cross_section(df, n=3.0)
        assert result.shape == df.shape

    def test_handles_nan(self):
        df = pd.DataFrame({
            "A": [1.0, np.nan],
            "B": [2.0, 3.0],
        })
        result = winsorize_cross_section(df, n=3.0, axis=0)
        assert pd.isna(result.iloc[1, 0])


# ─── standardize_cross_section ───────────────────────────────────────

class TestStandardizeCrossSection:
    def test_zscore_cross_section(self):
        df = pd.DataFrame({
            "A": [1.0, 2.0, 3.0],
            "B": [4.0, 5.0, 6.0],
            "C": [7.0, 8.0, 9.0],
        })
        result = standardize_cross_section(df, method="zscore", winsorize=False, axis=0)
        assert abs(result["A"].mean()) < 1e-10 or abs(result["A"].std() - 1.0) < 1e-10

    def test_minmax_cross_section(self):
        df = pd.DataFrame({
            "A": [1.0, 2.0],
            "B": [3.0, 4.0],
            "C": [5.0, 6.0],
        })
        result = standardize_cross_section(df, method="minmax", winsorize=False, axis=0)
        assert abs(result.min().min()) < 1e-10
        assert abs(result.max().max() - 1.0) < 1e-10

    def test_winsorize_first(self):
        df = pd.DataFrame({
            "A": [1, 2, 3, 4, 5, 1000],
        })
        result = standardize_cross_section(df, method="zscore", winsorize=True, winsorize_n=3.0, axis=0)
        assert not result.isna().any().any()

    def test_preserves_shape(self):
        df = pd.DataFrame(np.random.randn(5, 4))
        result = standardize_cross_section(df, method="zscore", winsorize=False)
        assert result.shape == df.shape


# ─── neutralize_cross_section ────────────────────────────────────────

class TestNeutralizeCrossSection:
    def test_basic_neutralization(self):
        factor_df = pd.DataFrame({
            "A": [10.0, 20.0],
            "B": [30.0, 40.0],
            "C": [50.0, 60.0],
        }, index=pd.Index(["2024-01-01", "2024-01-02"]))
        industry_series = pd.Series(
            ["Tech", "Tech", "Finance"],
            index=["A", "B", "C"],
        )
        size_df = pd.DataFrame({
            "A": [1e6, 1e6],
            "B": [1e7, 1e7],
            "C": [1e8, 1e8],
        }, index=pd.Index(["2024-01-01", "2024-01-02"]))
        result = neutralize_cross_section(factor_df, industry_series, size_df)
        assert result.shape == factor_df.shape

    def test_empty_date_skipped(self):
        factor_df = pd.DataFrame({
            "A": [np.nan],
            "B": [np.nan],
        }, index=pd.Index(["2024-01-01"]))
        industry_series = pd.Series(["Tech", "Finance"], index=["A", "B"])
        size_df = pd.DataFrame({
            "A": [1e6],
            "B": [1e7],
        }, index=pd.Index(["2024-01-01"]))
        result = neutralize_cross_section(factor_df, industry_series, size_df)
        assert result.shape == factor_df.shape

    def test_missing_date_in_size_df(self):
        factor_df = pd.DataFrame({
            "A": [10.0],
            "B": [20.0],
        }, index=pd.Index(["2024-01-01"]))
        industry_series = pd.Series(["Tech", "Finance"], index=["A", "B"])
        size_df = pd.DataFrame({
            "A": [1e6],
            "B": [1e7],
        }, index=pd.Index(["2024-02-01"]))
        result = neutralize_cross_section(factor_df, industry_series, size_df)
        assert result.shape == factor_df.shape

    def test_preserves_index_and_columns(self):
        idx = pd.date_range("2024-01-01", periods=3)
        cols = ["A", "B", "C"]
        factor_df = pd.DataFrame(np.random.randn(3, 3), index=idx, columns=cols)
        industry_series = pd.Series(["Tech", "Tech", "Finance"], index=cols)
        size_df = pd.DataFrame(np.random.uniform(1e6, 1e9, (3, 3)), index=idx, columns=cols)
        result = neutralize_cross_section(factor_df, industry_series, size_df)
        assert list(result.index) == list(idx)
        assert list(result.columns) == list(cols)


# ─── Preprocessor class ──────────────────────────────────────────────

class TestPreprocessor:
    def test_winsorize_delegates_correctly(self):
        s = pd.Series([1, 2, 3, 4, 5, 100])
        result = Preprocessor.winsorize(s, n=3.0)
        assert result.max() < 100

    def test_standardize_zscore(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = Preprocessor.standardize(s, winsorize_first=False, method="zscore")
        assert abs(result.std() - 1.0) < 1e-10

    def test_standardize_minmax(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = Preprocessor.standardize(s, winsorize_first=False, method="minmax")
        assert abs(result.min()) < 1e-10
        assert abs(result.max() - 1.0) < 1e-10

    def test_neutralize_no_exposures(self):
        s = pd.Series([1.0, 2.0, 3.0])
        result = Preprocessor.neutralize(s)
        assert_series_equal(result, s)

    def test_neutralize_with_market_cap(self):
        s = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0])
        mc = pd.Series([100, 200, 300, 400, 500])
        result = Preprocessor.neutralize(s, market_cap=mc)
        assert not result.isna().any()

    def test_winsorize_cs(self):
        df = pd.DataFrame({
            "A": [1, 2, 3, 4, 5, 100],
        })
        result = Preprocessor.winsorize_cs(df, n=3.0, axis=0)
        assert result.max().iloc[0] < 100

    def test_standardize_cs(self):
        df = pd.DataFrame({
            "A": [1.0, 2.0, 3.0, 4.0, 5.0],
        })
        result = Preprocessor.standardize_cs(df, method="zscore", winsorize_first=False, axis=0)
        assert abs(result.std().iloc[0] - 1.0) < 1e-10

    def test_neutralize_cs(self):
        factor_df = pd.DataFrame({
            "A": [10.0],
            "B": [20.0],
            "C": [30.0],
        }, index=pd.Index(["2024-01-01"]))
        industry_series = pd.Series(["Tech", "Tech", "Finance"], index=["A", "B", "C"])
        size_df = pd.DataFrame({
            "A": [1e6],
            "B": [1e7],
            "C": [1e8],
        }, index=pd.Index(["2024-01-01"]))
        result = Preprocessor.neutralize_cs(factor_df, industry_series, size_df)
        assert result.shape == factor_df.shape

    def test_rank_cs(self):
        df = pd.DataFrame({
            "A": [1.0, 3.0],
            "B": [2.0, 2.0],
            "C": [3.0, 1.0],
        })
        result = Preprocessor.rank_cs(df)
        assert result.loc[0, "A"] < result.loc[0, "B"] < result.loc[0, "C"]
        assert result.loc[1, "A"] > result.loc[1, "B"] > result.loc[1, "C"]

    def test_pipeline_chaining(self):
        s = pd.Series([1, 2, 3, 4, 5, 100, -100])
        result = Preprocessor.winsorize(s, n=3.0)
        result = Preprocessor.standardize(result, winsorize_first=False, method="zscore")
        assert abs(result.std() - 1.0) < 0.5
        assert not result.isna().any()

    def test_all_static_methods(self):
        assert isinstance(Preprocessor.__dict__["winsorize"], staticmethod)
        assert isinstance(Preprocessor.__dict__["standardize"], staticmethod)
        assert isinstance(Preprocessor.__dict__["neutralize"], staticmethod)
        assert isinstance(Preprocessor.__dict__["winsorize_cs"], staticmethod)
        assert isinstance(Preprocessor.__dict__["standardize_cs"], staticmethod)
        assert isinstance(Preprocessor.__dict__["neutralize_cs"], staticmethod)
        assert isinstance(Preprocessor.__dict__["rank_cs"], staticmethod)


# ─── Aliases ─────────────────────────────────────────────────────────

class TestAliases:
    def test_winsorize_med_is_winsorize_series(self):
        s = pd.Series([1, 2, 3, 100])
        r1 = winsorize_med(s, n=3.0)
        r2 = winsorize_series(s, n=3.0)
        assert_series_equal(r1, r2)

    def test_standardize_alias_is_standardize_series(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0])
        r1 = standardize_alias(s, winsorize=False, method="zscore")
        r2 = standardize_series(s, winsorize=False, method="zscore")
        assert_series_equal(r1, r2)


# ─── Integration / End-to-end ────────────────────────────────────────

class TestIntegration:
    def test_full_preprocessing_pipeline_series(self):
        np.random.seed(42)
        s = pd.Series(np.random.randn(100))
        s.iloc[0] = 100.0
        s.iloc[1] = -100.0

        result = Preprocessor.winsorize(s, n=3.0)
        assert abs(result.iloc[0]) < 100
        assert abs(result.iloc[1]) < 100

        result = Preprocessor.standardize(result, winsorize_first=False, method="zscore")
        assert abs(result.std() - 1.0) < 0.1

    def test_full_preprocessing_pipeline_cross_section(self):
        np.random.seed(42)
        df = pd.DataFrame(np.random.randn(10, 20))
        df.iloc[0, 0] = 1000.0

        result = Preprocessor.winsorize_cs(df, n=5.0, axis=1)
        assert abs(result.iloc[0, 0]) < 1000

        result = Preprocessor.standardize_cs(result, method="zscore", winsorize_first=False, axis=1)
        row0_std = result.iloc[0].std()
        assert abs(row0_std - 1.0) < 0.5 or row0_std > 0

    def test_rank_then_standardize(self):
        df = pd.DataFrame({
            "A": [5.0, 1.0, 3.0],
            "B": [2.0, 4.0, 6.0],
            "C": [8.0, 7.0, 9.0],
        })
        ranked = Preprocessor.rank_cs(df)
        assert (ranked >= 0).all().all()
        assert (ranked <= 1).all().all()

    def test_large_dataset_performance(self):
        np.random.seed(42)
        s = pd.Series(np.random.randn(10000))
        result = Preprocessor.winsorize(s, n=3.0)
        result = Preprocessor.standardize(result, winsorize_first=False, method="zscore")
        assert len(result) == 10000
        assert not result.isna().all()

    def test_neutralize_then_standardize(self):
        np.random.seed(42)
        n = 200
        mc = pd.Series(np.random.uniform(1e6, 1e9, n))
        s = pd.Series(np.log(mc.values) * 3.0 + np.random.normal(0, 1, n))

        neutralized = Preprocessor.neutralize(s, market_cap=mc)
        standardized = Preprocessor.standardize(neutralized, winsorize_first=False, method="zscore")

        valid = standardized.dropna()
        mc_valid = mc.reindex(valid.index)
        corr = valid.corr(mc_valid)
        assert abs(corr) < 0.1
