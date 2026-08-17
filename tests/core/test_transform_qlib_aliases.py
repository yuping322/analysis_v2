"""Tests for qlib-style expression aliases added to transform.py.

Covers: ts_sum, ts_mean, ts_std, ts_rank, ts_min, ts_max,
ts_argmin, ts_argmax, Scale, Delta, Corr, Cov.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.core.transform import SAFE_EXPR_FUNCS


@pytest.fixture
def panel_data():
    dates = pd.date_range("2024-01-01", periods=20, freq="B")
    symbols = ["a", "b", "c"]
    idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
    return pd.Series(np.arange(60, dtype=float), index=idx)


@pytest.fixture
def panel_data2():
    dates = pd.date_range("2024-01-01", periods=20, freq="B")
    symbols = ["a", "b", "c"]
    idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
    return pd.Series(np.arange(60, 120, dtype=float), index=idx)


class TestTsSum:
    def test_basic(self, panel_data):
        fn = SAFE_EXPR_FUNCS["ts_sum"]
        result = fn(panel_data, 3)
        assert isinstance(result, pd.Series)
        assert len(result) == 60
        # safe_sma uses min_periods=w//2 = 1, so rolling sum = rolling mean * 3
        # For [0, 1, 2, 3, ...]: position 0 = 0*3=0, position 1 = 0.5*3=1.5
        assert result.iloc[0] == 0.0
        assert result.iloc[1] == 1.5

    def test_window_larger_than_data_uses_min_periods(self, panel_data):
        """When window > data length, min_periods=window//2 controls NaN."""
        fn = SAFE_EXPR_FUNCS["ts_sum"]
        # With 20 trading days per symbol and window=30 (min_periods=15),
        # the first 14 periods are NaN, the remaining 6 should be valid.
        result = fn(panel_data, 30)
        assert isinstance(result, pd.Series)
        n_valid = result.notna().sum()
        assert n_valid > 0, (
            f"Expected some valid values, got all NaN (n_valid={n_valid})"
        )
        assert not result.isna().all()


class TestTsMean:
    def test_basic(self, panel_data):
        fn = SAFE_EXPR_FUNCS["ts_mean"]
        result = fn(panel_data, 3)
        assert isinstance(result, pd.Series)
        assert len(result) == 60

    def test_same_as_sma(self, panel_data):
        from analysis_v2.core.transform import safe_sma

        fn = SAFE_EXPR_FUNCS["ts_mean"]
        result1 = fn(panel_data, 3)
        result2 = safe_sma(panel_data, 3)
        pd.testing.assert_series_equal(result1, result2)


class TestTsStd:
    def test_basic(self, panel_data):
        fn = SAFE_EXPR_FUNCS["ts_std"]
        result = fn(panel_data, 3)
        assert isinstance(result, pd.Series)
        assert len(result) == 60

    def test_constant_series_returns_zero(self, panel_data):
        fn = SAFE_EXPR_FUNCS["ts_std"]
        const = panel_data * 0  # all zeros
        result = fn(const, 3)
        assert result.isna().all() or (result.fillna(0) == 0).all()


class TestTsRank:
    def test_basic(self, panel_data):
        fn = SAFE_EXPR_FUNCS["ts_rank"]
        result = fn(panel_data, 3)
        assert isinstance(result, pd.Series)
        assert len(result) == 60

    def test_rank_between_0_and_1(self, panel_data):
        fn = SAFE_EXPR_FUNCS["ts_rank"]
        result = fn(panel_data, 5)
        valid = result.dropna()
        if len(valid) > 0:
            assert valid.between(0, 1).all()


class TestTsMin:
    def test_basic(self, panel_data):
        fn = SAFE_EXPR_FUNCS["ts_min"]
        result = fn(panel_data, 3)
        assert isinstance(result, pd.Series)
        assert len(result) == 60

    def test_min_decreasing(self, panel_data):
        fn = SAFE_EXPR_FUNCS["ts_min"]
        result = fn(panel_data, 10)
        valid = result.dropna()
        # For increasing data, rolling min should be increasing
        if len(valid) > 1:
            diffs = valid.diff().dropna()
            assert (diffs >= 0).all()


class TestTsMax:
    def test_basic(self, panel_data):
        fn = SAFE_EXPR_FUNCS["ts_max"]
        result = fn(panel_data, 3)
        assert isinstance(result, pd.Series)
        assert len(result) == 60

    def test_max_increasing(self, panel_data):
        fn = SAFE_EXPR_FUNCS["ts_max"]
        result = fn(panel_data, 10)
        valid = result.dropna()
        if len(valid) > 1:
            diffs = valid.diff().dropna()
            assert (diffs >= 0).all()


class TestTsArgmin:
    def test_basic(self, panel_data):
        fn = SAFE_EXPR_FUNCS["ts_argmin"]
        result = fn(panel_data, 3)
        assert isinstance(result, pd.Series)
        assert len(result) == 60

    def test_monotonic_increasing(self, panel_data):
        fn = SAFE_EXPR_FUNCS["ts_argmin"]
        # For strictly increasing data, argmin should be the oldest
        result = fn(panel_data, 10)
        valid = result.dropna()
        if len(valid) > 0:
            assert (valid == 0).all()


class TestTsArgmax:
    def test_basic(self, panel_data):
        fn = SAFE_EXPR_FUNCS["ts_argmax"]
        result = fn(panel_data, 3)
        assert isinstance(result, pd.Series)
        assert len(result) == 60

    def test_monotonic_increasing(self, panel_data):
        fn = SAFE_EXPR_FUNCS["ts_argmax"]
        result = fn(panel_data, 10)
        valid = result.dropna()
        if len(valid) > 0:
            assert (valid == 9).all()  # newest is max


class TestScale:
    def test_basic(self, panel_data):
        fn = SAFE_EXPR_FUNCS["Scale"]
        result = fn(panel_data)
        assert isinstance(result, pd.Series)
        assert len(result) == 60

    def test_with_scaling_factor(self, panel_data):
        fn = SAFE_EXPR_FUNCS["Scale"]
        result = fn(panel_data, a=2)
        unscaled = fn(panel_data, a=1)
        pd.testing.assert_series_equal(result, unscaled * 2)

    def test_zero_data_does_not_crash(self, panel_data):
        fn = SAFE_EXPR_FUNCS["Scale"]
        zeros = panel_data * 0
        result = fn(zeros)
        assert result.notna().all()


class TestDelta:
    def test_basic(self, panel_data):
        fn = SAFE_EXPR_FUNCS["Delta"]
        result = fn(panel_data, 3)
        assert isinstance(result, pd.Series)
        assert len(result) == 60

    def test_period_1_is_lag_diff(self, panel_data):
        fn = SAFE_EXPR_FUNCS["Delta"]
        result = fn(panel_data, 1)
        # safe_delta uses x.diff(w) = consecutive-row difference
        # For [0, 1, 2, 3, ...]: position 0=NaN, position 1=1-0=1, position 2=2-1=1
        assert np.isnan(result.iloc[0])
        assert result.iloc[1] == 1.0
        assert result.iloc[2] == 1.0
        assert result.iloc[3] == 1.0


class TestCorr:
    def test_basic(self, panel_data, panel_data2):
        fn = SAFE_EXPR_FUNCS["Corr"]
        result = fn(panel_data, panel_data2, 3)
        assert isinstance(result, pd.Series)
        assert len(result) == 60

    def test_identical_series(self, panel_data):
        fn = SAFE_EXPR_FUNCS["Corr"]
        result = fn(panel_data, panel_data, 5)
        valid = result.dropna()
        if len(valid) > 0:
            assert (valid == 1.0).all()

    def test_negatively_correlated(self, panel_data):
        fn = SAFE_EXPR_FUNCS["Corr"]
        neg = -panel_data
        result = fn(panel_data, neg, 5)
        valid = result.dropna()
        if len(valid) > 0:
            assert (valid == -1.0).all()


class TestCov:
    def test_basic(self, panel_data, panel_data2):
        fn = SAFE_EXPR_FUNCS["Cov"]
        result = fn(panel_data, panel_data2, 3)
        assert isinstance(result, pd.Series)
        assert len(result) == 60

    def test_identical_series_positive_cov(self, panel_data):
        fn = SAFE_EXPR_FUNCS["Cov"]
        result = fn(panel_data, panel_data, 5)
        valid = result.dropna()
        if len(valid) > 0:
            assert (valid >= 0).all()


class TestEdgeCases:
    """Cross-function edge cases."""

    def test_empty_series(self):
        idx = pd.MultiIndex.from_product(
            [pd.DatetimeIndex([]), pd.Index([])], names=["date", "symbol"]
        )
        empty = pd.Series([], dtype=float, index=idx)
        for name in [
            "ts_sum",
            "ts_mean",
            "ts_std",
            "ts_min",
            "ts_max",
            "Scale",
            "Delta",
        ]:
            fn = SAFE_EXPR_FUNCS[name]
            result = fn(empty, 3 if name != "Scale" else 1)
            assert isinstance(result, pd.Series)

    def test_single_element(self):
        dates = pd.DatetimeIndex(["2024-01-01"])
        symbols = ["a"]
        idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
        single = pd.Series([42.0], index=idx)
        for name in ["ts_sum", "ts_mean", "ts_std", "Scale", "Delta"]:
            fn = SAFE_EXPR_FUNCS[name]
            result = fn(single, 3 if name != "Scale" else 1)
            assert isinstance(result, pd.Series)
            assert len(result) == 1

    def test_nan_values_propagate(self):
        dates = pd.date_range("2024-01-01", periods=10, freq="B")
        symbols = ["a", "b"]
        idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
        data = pd.Series(np.arange(20, dtype=float), index=idx)
        data.iloc[0] = np.nan
        data.iloc[5] = np.nan
        for name in ["ts_sum", "ts_mean", "ts_std", "Scale", "Delta"]:
            fn = SAFE_EXPR_FUNCS[name]
            result = fn(data, 3 if name != "Scale" else 1)
            assert isinstance(result, pd.Series)
            assert len(result) == 20

    def test_non_multiindex_input(self):
        """Functions should still work on non-MultiIndex Series."""
        s = pd.Series(np.arange(10, dtype=float))
        for name in ["ts_sum", "ts_mean", "ts_std", "ts_min", "ts_max"]:
            fn = SAFE_EXPR_FUNCS[name]
            result = fn(s, 3)
            assert isinstance(result, pd.Series)
            assert len(result) == 10


class TestTsSumEdgeCases:
    """Extended edge cases for ts_sum."""

    def test_window_one_returns_identity(self):
        """ts_sum with window=1 should return the input unchanged."""
        dates = pd.date_range("2024-01-01", periods=20, freq="B")
        symbols = ["a", "b", "c"]
        idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
        data = pd.Series(np.arange(60, dtype=float), index=idx)
        fn = SAFE_EXPR_FUNCS["ts_sum"]
        result = fn(data, 1)
        pd.testing.assert_series_equal(result, data)

    def test_all_nan_input_returns_all_nan(self):
        """ts_sum with all-NaN input should return all-NaN."""
        dates = pd.date_range("2024-01-01", periods=20, freq="B")
        symbols = ["a", "b"]
        idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
        data = pd.Series(np.nan, index=idx)
        fn = SAFE_EXPR_FUNCS["ts_sum"]
        result = fn(data, 5)
        assert result.isna().all()

    def test_negative_window_edges(self):
        """ts_sum with negative window defaults to abs value."""
        dates = pd.date_range("2024-01-01", periods=5, freq="B")
        symbols = ["a"]
        idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
        data = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=idx)
        fn = SAFE_EXPR_FUNCS["ts_sum"]
        try:
            result = fn(data, -3)
            # Window is abs(-3) = 3 internally
            assert result.notna().sum() > 0
        except ValueError:
            # Also acceptable: negative window raises
            pass


class TestTsMeanEdgeCases:
    """Extended edge cases for ts_mean."""

    def test_window_one(self):
        """ts_mean with window=1 should return the input unchanged."""
        dates = pd.date_range("2024-01-01", periods=20, freq="B")
        symbols = ["a", "b"]
        idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
        data = pd.Series(np.arange(40, dtype=float), index=idx)
        fn = SAFE_EXPR_FUNCS["ts_mean"]
        result = fn(data, 1)
        pd.testing.assert_series_equal(result, data)

    def test_constant_input(self):
        """ts_mean on constant values should return the same constant (where non-NaN)."""
        dates = pd.date_range("2024-01-01", periods=10, freq="B")
        symbols = ["a"]
        idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
        data = pd.Series([42.0] * 10, index=idx)
        fn = SAFE_EXPR_FUNCS["ts_mean"]
        result = fn(data, 5)
        valid = result.dropna()
        assert (valid == 42.0).all()


class TestTsStdEdgeCases:
    """Edge cases for ts_std."""

    def test_single_element_per_group(self):
        """ts_std with window > data length should be all NaN (min_periods not met)."""
        dates = pd.date_range("2024-01-01", periods=3, freq="B")
        symbols = ["a", "b"]
        idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
        data = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0, 60.0], index=idx)
        fn = SAFE_EXPR_FUNCS["ts_std"]
        result = fn(data, 100)
        assert result.isna().all()

    def test_two_elements_per_group(self):
        """ts_std with 2 elements and window=2 (min_periods=1) should compute."""
        dates = pd.date_range("2024-01-01", periods=2, freq="B")
        symbols = ["a"]
        idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
        data = pd.Series([0.0, 10.0], index=idx)
        fn = SAFE_EXPR_FUNCS["ts_std"]
        result = fn(data, 2)
        # min_periods=1 -> first value NaN (only 1 obs for std), second value computed
        assert np.isnan(result.iloc[0])
        assert result.iloc[1] > 0


class TestTsRankEdgeCases:
    """Edge cases for ts_rank."""

    def test_constant_input_rank(self):
        """ts_rank on constant values should give 0.5 or NaN depending on min_periods."""
        dates = pd.date_range("2024-01-01", periods=10, freq="B")
        symbols = ["a", "b"]
        idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
        data = pd.Series([5.0] * 20, index=idx)
        fn = SAFE_EXPR_FUNCS["ts_rank"]
        result = fn(data, 5)
        valid = result.dropna()
        if len(valid) > 0:
            assert (valid >= 0).all() and (valid <= 1).all()


class TestTsMinMaxEdgeCases:
    """Edge cases for ts_min and ts_max."""

    def test_window_one_ts_min(self):
        """ts_min with window=1 returns input unchanged."""
        dates = pd.date_range("2024-01-01", periods=5, freq="B")
        symbols = ["a"]
        idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
        data = pd.Series([3.0, 1.0, 4.0, 1.5, 2.0], index=idx)
        fn = SAFE_EXPR_FUNCS["ts_min"]
        result = fn(data, 1)
        pd.testing.assert_series_equal(result, data)

    def test_window_one_ts_max(self):
        """ts_max with window=1 returns input unchanged."""
        dates = pd.date_range("2024-01-01", periods=5, freq="B")
        symbols = ["a"]
        idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
        data = pd.Series([3.0, 1.0, 4.0, 1.5, 2.0], index=idx)
        fn = SAFE_EXPR_FUNCS["ts_max"]
        result = fn(data, 1)
        pd.testing.assert_series_equal(result, data)

    def test_ts_min_constant(self):
        """ts_min on constant values returns same constant where valid."""
        dates = pd.date_range("2024-01-01", periods=5, freq="B")
        symbols = ["a"]
        idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
        data = pd.Series([7.0] * 5, index=idx)
        fn = SAFE_EXPR_FUNCS["ts_min"]
        result = fn(data, 3)
        valid = result.dropna()
        if len(valid) > 0:
            assert (valid == 7.0).all()


class TestScaleEdgeCases:
    """Edge cases for Scale."""

    def test_all_zero_input(self):
        """Scale on all-zero data should handle division-by-zero gracefully."""
        dates = pd.date_range("2024-01-01", periods=10, freq="B")
        symbols = ["a", "b"]
        idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
        data = pd.Series([0.0] * 20, index=idx)
        fn = SAFE_EXPR_FUNCS["Scale"]
        result = fn(data)
        # Should be non-NaN because of + 1e-12
        assert result.notna().all()
        assert (result == 0.0).all()


class TestDeltaEdgeCases:
    """Edge cases for Delta."""

    def test_delta_window_larger_than_data(self):
        """Delta with window > data length returns all NaN."""
        dates = pd.date_range("2024-01-01", periods=5, freq="B")
        symbols = ["a"]
        idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
        data = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=idx)
        fn = SAFE_EXPR_FUNCS["Delta"]
        result = fn(data, 100)
        assert result.isna().all()

    def test_delta_window_one_matches_consecutive_diff(self):
        """Delta with window=1 should return consecutive diffs (x - x.shift(1))."""
        dates = pd.date_range("2024-01-01", periods=5, freq="B")
        symbols = ["a"]
        idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
        data = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=idx)
        fn = SAFE_EXPR_FUNCS["Delta"]
        result = fn(data, 1)
        assert np.isnan(result.iloc[0])
        assert result.iloc[1] == 1.0
        assert result.iloc[2] == 1.0
        assert result.iloc[3] == 1.0
        assert result.iloc[4] == 1.0


class TestGroupByWithUnnamedLevels:
    """All qlib-style functions that use groupby(level='symbol') must handle unnamed levels."""

    @staticmethod
    def _make_unnamed_series(shift=0):
        dates = pd.date_range("2024-01-01", periods=10, freq="B")
        symbols = ["a", "b"]
        idx = pd.MultiIndex.from_product([dates, symbols])  # NO names!
        return pd.Series(np.arange(shift, shift + 20, dtype=float), index=idx)

    def test_ts_sum_unnamed_works(self):
        """ts_sum does not use groupby so it works on unnamed MultiIndex."""
        fn = SAFE_EXPR_FUNCS["ts_sum"]
        result = fn(self._make_unnamed_series(), 3)
        assert isinstance(result, pd.Series)
        assert len(result) == 20

    def test_ts_mean_unnamed_works(self):
        """ts_mean does not use groupby so it works on unnamed MultiIndex."""
        fn = SAFE_EXPR_FUNCS["ts_mean"]
        result = fn(self._make_unnamed_series(), 3)
        assert isinstance(result, pd.Series)
        assert len(result) == 20

    def test_ts_std_unnamed_works(self):
        """ts_std does not use groupby so it works on unnamed MultiIndex."""
        fn = SAFE_EXPR_FUNCS["ts_std"]
        result = fn(self._make_unnamed_series(), 3)
        assert isinstance(result, pd.Series)
        assert len(result) == 20

    def test_ts_min_unnamed_works(self):
        """ts_min does not use groupby so it works on unnamed MultiIndex."""
        fn = SAFE_EXPR_FUNCS["ts_min"]
        result = fn(self._make_unnamed_series(), 3)
        assert isinstance(result, pd.Series)
        assert len(result) == 20

    def test_ts_max_unnamed_works(self):
        """ts_max does not use groupby so it works on unnamed MultiIndex."""
        fn = SAFE_EXPR_FUNCS["ts_max"]
        result = fn(self._make_unnamed_series(), 3)
        assert isinstance(result, pd.Series)
        assert len(result) == 20

    def test_ts_rank_unnamed_raises_key_error(self):
        """ts_rank uses groupby(level='symbol') so it fails on unnamed MultiIndex."""
        fn = SAFE_EXPR_FUNCS["ts_rank"]
        with pytest.raises(KeyError, match="Level symbol"):
            fn(self._make_unnamed_series(), 3)

    def test_ts_argmin_unnamed_raises_key_error(self):
        """ts_argmin uses groupby(level='symbol') so it fails on unnamed MultiIndex."""
        fn = SAFE_EXPR_FUNCS["ts_argmin"]
        with pytest.raises(KeyError, match="Level symbol"):
            fn(self._make_unnamed_series(), 5)

    def test_ts_argmax_unnamed_raises_key_error(self):
        """ts_argmax uses groupby(level='symbol') so it fails on unnamed MultiIndex."""
        fn = SAFE_EXPR_FUNCS["ts_argmax"]
        with pytest.raises(KeyError, match="Level symbol"):
            fn(self._make_unnamed_series(), 5)

    def test_scale_unnamed_raises_key_error(self):
        """Scale uses groupby(level='symbol') so it fails on unnamed MultiIndex."""
        fn = SAFE_EXPR_FUNCS["Scale"]
        with pytest.raises(KeyError, match="Level symbol"):
            fn(self._make_unnamed_series())

    def test_corr_unnamed_raises_key_error(self):
        """Corr uses groupby(level='symbol') so it fails on unnamed MultiIndex."""
        fn = SAFE_EXPR_FUNCS["Corr"]
        with pytest.raises(KeyError, match="Level symbol"):
            fn(self._make_unnamed_series(), self._make_unnamed_series(shift=20), 3)

    def test_cov_unnamed_raises_key_error(self):
        """Cov uses groupby(level='symbol') so it fails on unnamed MultiIndex."""
        fn = SAFE_EXPR_FUNCS["Cov"]
        with pytest.raises(KeyError, match="Level symbol"):
            fn(self._make_unnamed_series(), self._make_unnamed_series(shift=20), 3)
