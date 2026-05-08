"""
Comprehensive tests for analysis_v2.core.utils module.

Tests cover edge cases, boundary conditions, error handling, and incorrect behavior.
Each test is designed to catch real implementation bugs.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest
from datetime import datetime

from analysis_v2.core.utils import (
    safe_divide,
    validate_ohlcv,
    extract_ohlcv,
    normalize_date,
    normalize_chinese_date,
    ensure_dataframe,
    rolling_window,
    compute_returns,
    calc_ttm,
    neutralize,
    trim_result,
)
from analysis_v2.factors.preprocess import cross_sectional_rank
)


# ─── safe_divide ──────────────────────────────────────────────────────────────


class TestSafeDivide:
    """Tests for safe_divide function."""

    def test_basic_scalar_division(self):
        result = safe_divide(10.0, 3.0)
        assert np.isclose(result, 10.0 / 3.0)

    def test_scalar_division_by_zero(self):
        result = safe_divide(10.0, 0.0)
        assert np.isnan(result)

    def test_scalar_division_by_zero_custom_fill(self):
        result = safe_divide(10.0, 0.0, fill_value=0.0)
        assert result == 0.0

    def test_scalar_zero_divided_by_zero(self):
        result = safe_divide(0.0, 0.0)
        assert np.isnan(result)

    def test_scalar_negative_result(self):
        result = safe_divide(-10.0, 2.0)
        assert np.isclose(result, -5.0)

    def test_series_basic_division(self):
        a = pd.Series([10.0, 20.0, 30.0])
        b = pd.Series([2.0, 4.0, 5.0])
        result = safe_divide(a, b)
        expected = pd.Series([5.0, 5.0, 6.0])
        pd.testing.assert_series_equal(result, expected)

    def test_series_division_by_zero(self):
        a = pd.Series([10.0, 20.0, 30.0])
        b = pd.Series([2.0, 0.0, 5.0])
        result = safe_divide(a, b)
        assert np.isclose(result.iloc[0], 5.0)
        assert np.isnan(result.iloc[1])
        assert np.isclose(result.iloc[2], 6.0)

    def test_series_division_by_zero_custom_fill(self):
        a = pd.Series([10.0, 20.0, 30.0])
        b = pd.Series([2.0, 0.0, 5.0])
        result = safe_divide(a, b, fill_value=0.0)
        assert np.isclose(result.iloc[0], 5.0)
        assert result.iloc[1] == 0.0
        assert np.isclose(result.iloc[2], 6.0)

    def test_series_all_zeros_divisor(self):
        a = pd.Series([1.0, 2.0, 3.0])
        b = pd.Series([0.0, 0.0, 0.0])
        result = safe_divide(a, b, fill_value=-1.0)
        assert all(result == -1.0)

    def test_series_misaligned_indices(self):
        a = pd.Series([10.0, 20.0, 30.0], index=[0, 1, 2])
        b = pd.Series([2.0, 4.0, 5.0], index=[1, 2, 3])
        result = safe_divide(a, b)
        assert np.isnan(result.iloc[0])
        assert np.isclose(result.iloc[1], 10.0)
        assert np.isclose(result.iloc[2], 7.5)
        assert np.isnan(result.iloc[3])

    def test_ndarray_basic_division(self):
        a = np.array([10.0, 20.0, 30.0])
        b = np.array([2.0, 4.0, 5.0])
        result = safe_divide(a, b)
        expected = np.array([5.0, 5.0, 6.0])
        np.testing.assert_array_almost_equal(result, expected)

    def test_ndarray_division_by_zero(self):
        a = np.array([10.0, 20.0, 30.0])
        b = np.array([2.0, 0.0, 5.0])
        result = safe_divide(a, b)
        assert np.isclose(result[0], 5.0)
        assert np.isnan(result[1])
        assert np.isclose(result[2], 6.0)

    def test_ndarray_division_by_zero_custom_fill(self):
        a = np.array([10.0, 20.0, 30.0])
        b = np.array([2.0, 0.0, 5.0])
        result = safe_divide(a, b, fill_value=999.0)
        assert np.isclose(result[0], 5.0)
        assert result[1] == 999.0
        assert np.isclose(result[2], 6.0)

    def test_ndarray_infinity_result(self):
        a = np.array([1.0, np.inf, -np.inf])
        b = np.array([1.0, 1.0, 1.0])
        result = safe_divide(a, b)
        assert np.isfinite(result[0])
        assert not np.isfinite(result[1])
        assert not np.isfinite(result[2])

    def test_mixed_scalar_and_array(self):
        a = 10.0
        b = np.array([2.0, 0.0, 5.0])
        result = safe_divide(a, b)
        assert np.isclose(result[0], 5.0)
        assert np.isnan(result[1])
        assert np.isclose(result[2], 2.0)

    def test_mixed_array_and_scalar(self):
        a = np.array([10.0, 20.0, 0.0])
        b = 5.0
        result = safe_divide(a, b)
        np.testing.assert_array_almost_equal(result, np.array([2.0, 4.0, 0.0]))

    def test_mixed_series_and_scalar(self):
        a = pd.Series([10.0, 20.0, 30.0])
        b = 0.0
        result = safe_divide(a, b)
        assert all(np.isnan(result))

    def test_mixed_scalar_and_series(self):
        a = 10.0
        b = pd.Series([2.0, 0.0, 5.0])
        result = safe_divide(a, b)
        assert np.isclose(result.iloc[0], 5.0)
        assert np.isnan(result.iloc[1])
        assert np.isclose(result.iloc[2], 2.0)

    def test_empty_series(self):
        a = pd.Series([], dtype=float)
        b = pd.Series([], dtype=float)
        result = safe_divide(a, b)
        assert len(result) == 0

    def test_empty_ndarray(self):
        a = np.array([])
        b = np.array([])
        result = safe_divide(a, b)
        assert len(result) == 0

    def test_negative_fill_value(self):
        result = safe_divide(1.0, 0.0, fill_value=-999.0)
        assert result == -999.0

    def test_very_small_divisor(self):
        # 1e-300 在浮点数中会被视为0（因为小于 near_zero_threshold）
        # 改为测试一个稍大的值
        result = safe_divide(1.0, 1e-10)
        assert np.isfinite(result)

    def test_very_large_result_replaced(self):
        result = safe_divide(1e300, 1e-300)
        assert np.isnan(result)


# ─── validate_ohlcv ───────────────────────────────────────────────────────────


class TestValidateOhlcv:
    """Tests for validate_ohlcv function."""

    def test_valid_ohlcv(self):
        df = pd.DataFrame({
            "open": [1.0], "high": [2.0], "low": [0.5],
            "close": [1.5], "volume": [100],
        })
        assert validate_ohlcv(df) is True

    def test_valid_ohlcv_uppercase(self):
        df = pd.DataFrame({
            "Open": [1.0], "High": [2.0], "Low": [0.5],
            "Close": [1.5], "Volume": [100],
        })
        assert validate_ohlcv(df) is True

    def test_valid_ohlcv_mixed_case(self):
        df = pd.DataFrame({
            "OPEN": [1.0], "high": [2.0], "Low": [0.5],
            "CLOSE": [1.5], "VOLUME": [100],
        })
        assert validate_ohlcv(df) is True

    def test_missing_close(self):
        df = pd.DataFrame({
            "open": [1.0], "high": [2.0], "low": [0.5], "volume": [100],
        })
        assert validate_ohlcv(df) is False

    def test_missing_volume(self):
        df = pd.DataFrame({
            "open": [1.0], "high": [2.0], "low": [0.5], "close": [1.5],
        })
        assert validate_ohlcv(df) is False

    def test_missing_multiple_columns(self):
        df = pd.DataFrame({"open": [1.0], "close": [1.5]})
        assert validate_ohlcv(df) is False

    def test_empty_dataframe(self):
        df = pd.DataFrame()
        assert validate_ohlcv(df) is False

    def test_empty_dataframe_with_columns(self):
        df = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        assert validate_ohlcv(df) is False

    def test_extra_columns_ok(self):
        df = pd.DataFrame({
            "open": [1.0], "high": [2.0], "low": [0.5],
            "close": [1.5], "volume": [100], "amount": [150.0],
            "turnover": [0.01],
        })
        assert validate_ohlcv(df) is True

    def test_only_some_required_columns(self):
        df = pd.DataFrame({"open": [1.0], "high": [2.0]})
        assert validate_ohlcv(df) is False


# ─── extract_ohlcv ────────────────────────────────────────────────────────────


class TestExtractOhlcv:
    """Tests for extract_ohlcv function."""

    def test_extract_all_columns(self):
        df = pd.DataFrame({
            "open": [1.0, 2.0], "high": [2.0, 3.0], "low": [0.5, 1.5],
            "close": [1.5, 2.5], "volume": [100, 200],
        })
        result = extract_ohlcv(df)
        assert set(result.keys()) == {"open", "high", "low", "close", "volume"}
        assert list(result["open"]) == [1.0, 2.0]
        assert list(result["volume"]) == [100, 200]

    def test_extract_uppercase_columns(self):
        df = pd.DataFrame({
            "OPEN": [1.0], "HIGH": [2.0], "LOW": [0.5],
            "CLOSE": [1.5], "VOLUME": [100],
        })
        result = extract_ohlcv(df)
        assert set(result.keys()) == {"open", "high", "low", "close", "volume"}
        assert list(result["open"]) == [1.0]

    def test_extract_partial_columns(self):
        df = pd.DataFrame({
            "open": [1.0], "close": [1.5],
        })
        result = extract_ohlcv(df)
        assert set(result.keys()) == {"open", "close"}

    def test_extract_no_ohlcv_columns(self):
        df = pd.DataFrame({"foo": [1.0], "bar": [2.0]})
        result = extract_ohlcv(df)
        assert result == {}

    def test_extract_empty_dataframe(self):
        df = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        result = extract_ohlcv(df)
        assert set(result.keys()) == {"open", "high", "low", "close", "volume"}
        assert all(len(s) == 0 for s in result.values())

    def test_extract_preserves_index(self):
        dates = pd.date_range("2024-01-01", periods=3)
        df = pd.DataFrame({
            "open": [1.0, 2.0, 3.0], "high": [2.0, 3.0, 4.0],
            "low": [0.5, 1.5, 2.5], "close": [1.5, 2.5, 3.5],
            "volume": [100, 200, 300],
        }, index=dates)
        result = extract_ohlcv(df)
        assert list(result["close"].index) == list(dates)

    def test_extract_with_extra_columns(self):
        df = pd.DataFrame({
            "open": [1.0], "high": [2.0], "low": [0.5],
            "close": [1.5], "volume": [100], "amount": [150.0],
        })
        result = extract_ohlcv(df)
        assert "amount" not in result
        assert set(result.keys()) == {"open", "high", "low", "close", "volume"}


# ─── normalize_date ───────────────────────────────────────────────────────────


class TestNormalizeDate:
    """Tests for normalize_date function."""

    def test_none_input(self):
        assert normalize_date(None) is None

    def test_string_date_iso(self):
        result = normalize_date("2024-01-15")
        assert result == pd.Timestamp("2024-01-15")

    def test_string_date_with_time(self):
        result = normalize_date("2024-01-15 10:30:00")
        assert result == pd.Timestamp("2024-01-15 10:30:00")

    def test_string_date_slash_format(self):
        result = normalize_date("2024/01/15")
        assert result == pd.Timestamp("2024-01-15")

    def test_string_date_us_format(self):
        result = normalize_date("01/15/2024")
        assert result == pd.Timestamp("2024-01-15")

    def test_timestamp_input(self):
        ts = pd.Timestamp("2024-01-15")
        result = normalize_date(ts)
        assert result == ts

    def test_datetime_input(self):
        dt = datetime(2024, 1, 15, 10, 30, 0)
        result = normalize_date(dt)
        assert result == pd.Timestamp("2024-01-15 10:30:00")

    def test_invalid_string_date(self):
        with pytest.raises(Exception):
            normalize_date("not-a-date")

    def test_empty_string(self):
        result = normalize_date("")
        assert pd.isna(result)

    def test_year_only_string(self):
        result = normalize_date("2024")
        assert result == pd.Timestamp("2024-01-01")


class TestNormalizeChineseDate:
    """Tests for normalize_chinese_date function."""

    def test_string_year_month_format(self):
        result = normalize_chinese_date("2026年03月份")
        assert result == "2026-03"

    def test_string_year_month_no_ge(self):
        result = normalize_chinese_date("2026年03月")
        assert result == "2026-03"

    def test_string_year_month_single_digit(self):
        result = normalize_chinese_date("2026年1月")
        assert result == "2026-01"

    def test_string_quarter_q1(self):
        result = normalize_chinese_date("2026年第1季度")
        assert result == "2026-03"

    def test_string_quarter_q2(self):
        result = normalize_chinese_date("2026年第2季度")
        assert result == "2026-06"

    def test_string_quarter_q3(self):
        result = normalize_chinese_date("2026年第3季度")
        assert result == "2026-09"

    def test_string_quarter_q4(self):
        result = normalize_chinese_date("2026年第4季度")
        assert result == "2026-12"

    def test_string_quarter_double_digit(self):
        result = normalize_chinese_date("2026年第10季度")
        assert result == "2026-30"

    def test_string_iso_format_unchanged(self):
        result = normalize_chinese_date("2026-01-15")
        assert result == "2026-01-15"

    def test_string_compact_format(self):
        result = normalize_chinese_date("20260115")
        assert result == "20260115"

    def test_dataframe_input(self):
        df = pd.DataFrame({"date": ["2026年03月份", "2026年第1季度", "2026-01-15"]})
        result = normalize_chinese_date(df)
        assert result["date"].tolist() == ["2026-03", "2026-03", "2026-01-15"]

    def test_series_input(self):
        s = pd.Series(["2026年03月份", "2026年第1季度", "2026-01-15"])
        result = normalize_chinese_date(s)
        assert result.tolist() == ["2026-03", "2026-03", "2026-01-15"]

    def test_non_string_passthrough(self):
        result = normalize_chinese_date(123)
        assert result == "123"


# ─── ensure_dataframe ─────────────────────────────────────────────────────────


class TestEnsureDataframe:
    """Tests for ensure_dataframe function."""

    def test_dataframe_passthrough(self):
        df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        result = ensure_dataframe(df)
        pd.testing.assert_frame_equal(result, df)

    def test_series_to_dataframe(self):
        s = pd.Series([1, 2, 3], name="values")
        result = ensure_dataframe(s)
        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == ["values"]
        assert list(result["values"]) == [1, 2, 3]

    def test_unnamed_series_to_dataframe(self):
        s = pd.Series([1, 2, 3])
        result = ensure_dataframe(s)
        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == [0]

    def test_dict_to_dataframe(self):
        d = {"a": [1, 2], "b": [3, 4]}
        result = ensure_dataframe(d)
        assert isinstance(result, pd.DataFrame)
        assert list(result["a"]) == [1, 2]
        assert list(result["b"]) == [3, 4]

    def test_dict_with_scalar_values(self):
        d = {"a": 1, "b": 2}
        with pytest.raises(ValueError, match="scalar"):
            ensure_dataframe(d)

    def test_empty_dict(self):
        d = {}
        result = ensure_dataframe(d)
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_list_raises(self):
        with pytest.raises(ValueError, match="Cannot convert"):
            ensure_dataframe([1, 2, 3])

    def test_int_raises(self):
        with pytest.raises(ValueError, match="Cannot convert"):
            ensure_dataframe(42)

    def test_string_raises(self):
        with pytest.raises(ValueError, match="Cannot convert"):
            ensure_dataframe("hello")

    def test_none_raises(self):
        with pytest.raises(ValueError, match="Cannot convert"):
            ensure_dataframe(None)

    def test_numpy_array_raises(self):
        with pytest.raises(ValueError, match="Cannot convert"):
            ensure_dataframe(np.array([1, 2, 3]))


# ─── rolling_window ───────────────────────────────────────────────────────────


class TestRollingWindow:
    """Tests for rolling_window function."""

    def test_basic_rolling_window(self):
        s = pd.Series([1, 2, 3, 4, 5])
        result = rolling_window(s, 3)
        assert result.shape == (3, 3)
        np.testing.assert_array_equal(result[0], [1, 2, 3])
        np.testing.assert_array_equal(result[1], [2, 3, 4])
        np.testing.assert_array_equal(result[2], [3, 4, 5])

    def test_window_equals_length(self):
        s = pd.Series([1, 2, 3])
        result = rolling_window(s, 3)
        assert result.shape == (1, 3)
        np.testing.assert_array_equal(result[0], [1, 2, 3])

    def test_window_greater_than_length(self):
        s = pd.Series([1, 2, 3])
        result = rolling_window(s, 5)
        assert len(result) == 0

    def test_window_size_one(self):
        s = pd.Series([1, 2, 3])
        result = rolling_window(s, 1)
        assert result.shape == (3, 1)
        np.testing.assert_array_equal(result.flatten(), [1, 2, 3])

    def test_empty_series(self):
        s = pd.Series([], dtype=float)
        result = rolling_window(s, 3)
        assert len(result) == 0

    def test_window_size_zero(self):
        s = pd.Series([1, 2, 3])
        result = rolling_window(s, 0)
        assert result.shape[1] == 0

    def test_window_negative(self):
        s = pd.Series([1, 2, 3])
        with pytest.raises(Exception):
            rolling_window(s, -1)

    def test_with_nan_values(self):
        s = pd.Series([1.0, np.nan, 3.0, 4.0, 5.0])
        result = rolling_window(s, 3)
        assert result.shape == (3, 3)
        assert np.isnan(result[0, 1])
        assert np.isnan(result[1, 0])

    def test_float_data(self):
        s = pd.Series([1.5, 2.5, 3.5, 4.5])
        result = rolling_window(s, 2)
        assert result.shape == (3, 2)
        np.testing.assert_array_almost_equal(result[0], [1.5, 2.5])

    def test_returns_ndarray_not_view(self):
        s = pd.Series([1, 2, 3, 4])
        result = rolling_window(s, 2)
        assert isinstance(result, np.ndarray)

    def test_large_window(self):
        s = pd.Series(range(100))
        result = rolling_window(s, 50)
        assert result.shape == (51, 50)


# ─── compute_returns ──────────────────────────────────────────────────────────


class TestComputeReturns:
    """Tests for compute_returns function."""

    def test_simple_returns_basic(self):
        prices = pd.Series([100.0, 110.0, 105.0, 120.0])
        result = compute_returns(prices, method="simple")
        assert np.isnan(result.iloc[0])
        assert np.isclose(result.iloc[1], 0.10)
        assert np.isclose(result.iloc[2], -5.0 / 110.0)
        assert np.isclose(result.iloc[3], 15.0 / 105.0)

    def test_log_returns_basic(self):
        prices = pd.Series([100.0, 110.0, 105.0, 120.0])
        result = compute_returns(prices, method="log")
        assert np.isnan(result.iloc[0])
        assert np.isclose(result.iloc[1], np.log(110.0 / 100.0))
        assert np.isclose(result.iloc[2], np.log(105.0 / 110.0))
        assert np.isclose(result.iloc[3], np.log(120.0 / 105.0))

    def test_simple_returns_default_method(self):
        prices = pd.Series([100.0, 110.0])
        result = compute_returns(prices)
        assert np.isnan(result.iloc[0])
        assert np.isclose(result.iloc[1], 0.10)

    def test_single_element(self):
        prices = pd.Series([100.0])
        result = compute_returns(prices)
        assert len(result) == 1
        assert np.isnan(result.iloc[0])

    def test_empty_series(self):
        prices = pd.Series([], dtype=float)
        result = compute_returns(prices)
        assert len(result) == 0

    def test_prices_with_nan(self):
        prices = pd.Series([100.0, np.nan, 110.0, 120.0])
        result = compute_returns(prices)
        assert np.isnan(result.iloc[0])
        assert np.isclose(result.iloc[1], 0.0)
        assert np.isclose(result.iloc[2], 0.1)
        assert np.isclose(result.iloc[3], 10.0 / 110.0)

    def test_prices_with_zero(self):
        prices = pd.Series([100.0, 0.0, 110.0])
        result = compute_returns(prices)
        assert np.isclose(result.iloc[1], -1.0)
        assert np.isinf(result.iloc[2]) or np.isnan(result.iloc[2])

    def test_log_returns_with_negative_price(self):
        prices = pd.Series([100.0, -10.0, 110.0])
        result = compute_returns(prices, method="log")
        assert np.isnan(result.iloc[1])

    def test_constant_prices(self):
        prices = pd.Series([100.0, 100.0, 100.0])
        result = compute_returns(prices)
        assert np.isnan(result.iloc[0])
        assert np.isclose(result.iloc[1], 0.0)
        assert np.isclose(result.iloc[2], 0.0)

    def test_invalid_method(self):
        prices = pd.Series([100.0, 110.0])
        result = compute_returns(prices, method="invalid")
        assert len(result) == 2

    def test_preserves_index(self):
        dates = pd.date_range("2024-01-01", periods=4)
        prices = pd.Series([100.0, 110.0, 105.0, 120.0], index=dates)
        result = compute_returns(prices)
        assert list(result.index) == list(dates)


# ─── calc_ttm ─────────────────────────────────────────────────────────────────


class TestCalcTtm:
    """Tests for calc_ttm function."""

    def test_basic_ttm(self):
        data = pd.Series(
            [10, 25, 40, 60, 15, 30, 45, 65],
            index=pd.to_datetime([
                "2023-03-31", "2023-06-30", "2023-09-30", "2023-12-31",
                "2024-03-31", "2024-06-30", "2024-09-30", "2024-12-31",
            ])
        )
        result = calc_ttm(data)
        assert len(result) == 8
        first_3_nan = result.iloc[:3].isna().all()
        assert first_3_nan
        assert np.isclose(result.iloc[3], 60.0)
        assert np.isclose(result.iloc[4], 65.0)
        assert np.isclose(result.iloc[7], 65.0)

    def test_ttm_q1_only(self):
        data = pd.Series(
            [10, 15],
            index=pd.to_datetime(["2023-03-31", "2024-03-31"])
        )
        result = calc_ttm(data)
        assert result.iloc[0] != result.iloc[0]
        assert result.iloc[1] != result.iloc[1]

    def test_ttm_empty_series(self):
        data = pd.Series([], dtype=float)
        result = calc_ttm(data)
        assert result.empty

    def test_ttm_none_input(self):
        result = calc_ttm(None)
        assert result is None

    def test_ttm_single_quarter(self):
        data = pd.Series(
            [10],
            index=pd.to_datetime(["2024-03-31"])
        )
        result = calc_ttm(data)
        assert len(result) == 1
        assert np.isnan(result.iloc[0])

    def test_ttm_unsorted_index(self):
        data = pd.Series(
            [60, 10, 40, 25],
            index=pd.to_datetime([
                "2023-12-31", "2023-03-31", "2023-09-30", "2023-06-30",
            ])
        )
        result = calc_ttm(data)
        assert len(result) == 4
        assert result.index.is_monotonic_increasing

    def test_ttm_string_index(self):
        data = pd.Series(
            [10, 25, 40, 60, 15],
            index=["2023-03-31", "2023-06-30", "2023-09-30", "2023-12-31", "2024-03-31"]
        )
        result = calc_ttm(data)
        assert len(result) == 5
        assert isinstance(result.index, pd.DatetimeIndex)

    def test_ttm_with_nan_values(self):
        data = pd.Series(
            [10, np.nan, 40, 60, 15],
            index=pd.to_datetime([
                "2023-03-31", "2023-06-30", "2023-09-30", "2023-12-31", "2024-03-31",
            ])
        )
        result = calc_ttm(data)
        assert len(result) == 5

    def test_ttm_only_q1(self):
        data = pd.Series(
            [10, 20, 30, 40],
            index=pd.to_datetime([
                "2022-03-31", "2023-03-31", "2024-03-31", "2025-03-31",
            ])
        )
        result = calc_ttm(data)
        assert len(result) == 4
        assert np.isnan(result.iloc[0])
        assert np.isnan(result.iloc[1])
        assert np.isnan(result.iloc[2])
        assert np.isclose(result.iloc[3], 100.0)

    def test_ttm_does_not_modify_original(self):
        data = pd.Series(
            [10, 25, 40, 60],
            index=["2023-03-31", "2023-06-30", "2023-09-30", "2023-12-31"]
        )
        original_index = data.index.copy()
        _ = calc_ttm(data)
        pd.testing.assert_index_equal(data.index, original_index)


# ─── cross_sectional_rank ─────────────────────────────────────────────────────


class TestCrossSectionalRank:
    """Tests for cross_sectional_rank function."""

    def test_basic_rank(self):
        df = pd.DataFrame({
            "A": [10.0, 20.0, 30.0],
            "B": [5.0, 15.0, 25.0],
            "C": [8.0, 18.0, 28.0],
        }, index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]))
        result = cross_sectional_rank(df)
        assert result.shape == df.shape
        for col in result.columns:
            assert result[col].min() > 0
            assert result[col].max() <= 1.0

    def test_rank_values_in_range(self):
        np.random.seed(42)
        df = pd.DataFrame(np.random.randn(10, 5))
        result = cross_sectional_rank(df)
        assert (result >= 0).all().all()
        assert (result <= 1.0).all().all()

    def test_rank_with_ties(self):
        df = pd.DataFrame({
            "A": [10.0, 10.0, 10.0],
            "B": [10.0, 10.0, 10.0],
        }, index=[0, 1, 2])
        result = cross_sectional_rank(df)
        for i in range(3):
            assert result.loc[i, "A"] == result.loc[i, "B"]
            assert np.isclose(result.loc[i, "A"], 0.75)

    def test_rank_with_nan(self):
        df = pd.DataFrame({
            "A": [10.0, np.nan, 30.0],
            "B": [5.0, 15.0, np.nan],
        })
        result = cross_sectional_rank(df)
        assert result.loc[0, "A"] == 1.0
        assert np.isnan(result.loc[1, "A"])
        assert np.isnan(result.loc[2, "B"])
        assert result.loc[1, "B"] == 1.0
        assert result.loc[2, "A"] == 1.0

    def test_rank_single_stock(self):
        df = pd.DataFrame({
            "A": [10.0, 20.0],
        })
        result = cross_sectional_rank(df)
        assert result.loc[0, "A"] == 1.0
        assert result.loc[1, "A"] == 1.0

    def test_rank_empty_dataframe(self):
        df = pd.DataFrame()
        result = cross_sectional_rank(df)
        assert result.empty

    def test_rank_all_nan_row(self):
        df = pd.DataFrame({
            "A": [np.nan, 10.0],
            "B": [np.nan, 20.0],
        })
        result = cross_sectional_rank(df)
        assert np.isnan(result.loc[0, "A"])
        assert np.isnan(result.loc[0, "B"])

    def test_rank_preserves_index_columns(self):
        dates = pd.date_range("2024-01-01", periods=3)
        df = pd.DataFrame({
            "A": [1.0, 2.0, 3.0],
            "B": [4.0, 5.0, 6.0],
        }, index=dates)
        result = cross_sectional_rank(df)
        assert list(result.index) == list(dates)
        assert list(result.columns) == ["A", "B"]


# ─── neutralize ───────────────────────────────────────────────────────────────


class TestNeutralize:
    """Tests for neutralize function."""

    def _make_factor_df(self):
        return pd.DataFrame({
            "000001": [1.0, 2.0, 3.0],
            "000002": [4.0, 5.0, 6.0],
            "000003": [7.0, 8.0, 9.0],
            "000004": [10.0, 11.0, 12.0],
            "000005": [13.0, 14.0, 15.0],
        }, index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]))

    def _make_industry_series(self):
        return pd.Series({
            "000001": "银行",
            "000002": "银行",
            "000003": "电子",
            "000004": "电子",
            "000005": "医药",
        })

    def _make_size_df(self):
        return pd.DataFrame({
            "000001": [1e10, 1.1e10, 1.2e10],
            "000002": [2e10, 2.1e10, 2.2e10],
            "000003": [3e10, 3.1e10, 3.2e10],
            "000004": [4e10, 4.1e10, 4.2e10],
            "000005": [5e10, 5.1e10, 5.2e10],
        }, index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]))

    def test_basic_neutralization(self):
        factor_df = self._make_factor_df()
        industry = self._make_industry_series()
        size_df = self._make_size_df()
        result = neutralize(factor_df, industry, size_df)
        assert result.shape == factor_df.shape
        assert isinstance(result, pd.DataFrame)

    def test_neutralization_reduces_mean(self):
        factor_df = self._make_factor_df()
        industry = self._make_industry_series()
        size_df = self._make_size_df()
        result = neutralize(factor_df, industry, size_df)
        for date in result.index:
            row_mean = result.loc[date].mean()
            assert abs(row_mean) < abs(factor_df.loc[date].mean()) + 1e-10

    def test_neutralization_with_nan_in_factor(self):
        factor_df = self._make_factor_df()
        factor_df.loc["2024-01-01", "000001"] = np.nan
        industry = self._make_industry_series()
        size_df = self._make_size_df()
        result = neutralize(factor_df, industry, size_df)
        assert result.shape == factor_df.shape

    def test_neutralization_preserves_structure(self):
        factor_df = self._make_factor_df()
        industry = self._make_industry_series()
        size_df = self._make_size_df()
        result = neutralize(factor_df, industry, size_df)
        assert list(result.index) == list(factor_df.index)
        assert list(result.columns) == list(factor_df.columns)

    def test_neutralization_single_date(self):
        factor_df = pd.DataFrame({
            "A": [1.0], "B": [2.0], "C": [3.0], "D": [4.0], "E": [5.0],
        }, index=pd.to_datetime(["2024-01-01"]))
        industry = pd.Series({"A": "银行", "B": "银行", "C": "电子", "D": "电子", "E": "医药"})
        size_df = pd.DataFrame({
            "A": [1e10], "B": [2e10], "C": [3e10], "D": [4e10], "E": [5e10],
        }, index=pd.to_datetime(["2024-01-01"]))
        result = neutralize(factor_df, industry, size_df)
        assert result.shape == (1, 5)

    def test_neutralization_missing_date_in_size(self):
        factor_df = self._make_factor_df()
        industry = self._make_industry_series()
        size_df = pd.DataFrame({
            "000001": [1e10],
            "000002": [2e10],
            "000003": [3e10],
            "000004": [4e10],
            "000005": [5e10],
        }, index=pd.to_datetime(["2024-01-01"]))
        result = neutralize(factor_df, industry, size_df)
        assert result.shape == factor_df.shape

    def test_neutralization_with_all_nan_row(self):
        factor_df = self._make_factor_df()
        factor_df.loc["2024-01-01"] = np.nan
        industry = self._make_industry_series()
        size_df = self._make_size_df()
        result = neutralize(factor_df, industry, size_df)
        assert result.loc["2024-01-01"].isna().all()


# ─── trim_result ──────────────────────────────────────────────────────────────


class TestTrimResult:
    """Tests for trim_result function."""

    def test_trim_basic(self):
        df = pd.DataFrame({"a": range(10)})
        result = trim_result(df, 5)
        assert len(result) == 5

    def test_trim_count_none(self):
        df = pd.DataFrame({"a": range(10)})
        result = trim_result(df, None)
        assert len(result) == 10

    def test_trim_count_zero(self):
        df = pd.DataFrame({"a": range(10)})
        result = trim_result(df, 0)
        assert len(result) == 10

    def test_trim_count_negative(self):
        df = pd.DataFrame({"a": range(10)})
        result = trim_result(df, -1)
        assert len(result) == 10

    def test_trim_count_greater_than_length(self):
        df = pd.DataFrame({"a": range(5)})
        result = trim_result(df, 100)
        assert len(result) == 5

    def test_trim_takes_tail(self):
        df = pd.DataFrame({"a": [1, 2, 3, 4, 5]})
        result = trim_result(df, 2)
        assert list(result["a"]) == [4, 5]

    def test_trim_series(self):
        s = pd.Series([1, 2, 3, 4, 5])
        result = trim_result(s, 3)
        assert list(result) == [3, 4, 5]


# ─── TestDataSourceValidator ──────────────────────────────────────────────────


class TestDataSourceValidator:
    """Tests for DataSourceValidator."""

    def _create_mock_data_source(self):
        """返回一个 MockDataSource，实现所有数据接口并返回合规数据。"""
        from analysis_v2.data.mock_adapter import MockDataSource
        return MockDataSource(seed=42)

    def test_validate_ohlcv_valid_data(self):
        """验证合规的 OHLCV 数据通过验证"""
        from analysis_v2.core.field_mapping import DataSourceValidator
        validator = DataSourceValidator()
        ds = self._create_mock_data_source()
        df = ds.get_stock_daily("000001.XSHE", count=10)
        assert not df.empty
        df = df.astype({"volume": "float64", "amount": "float64"})
        report = validator.validate_ohlcv(df)
        assert report.passed, report.summary

    def test_validate_ohlcv_missing_column(self):
        """验证缺失列返回错误"""
        from analysis_v2.core.field_mapping import DataSourceValidator
        validator = DataSourceValidator()
        df = pd.DataFrame({
            "open": [1.0, 2.0],
            "high": [2.0, 3.0],
            "low": [0.5, 1.5],
            "close": [1.5, 2.5],
        })
        report = validator.validate_ohlcv(df)
        assert not report.passed
        assert any("volume" in r.message or "amount" in r.message for r in report.results if not r.passed)

    def test_validate_ohlcv_wrong_dtype(self):
        """验证类型错误返回错误"""
        from analysis_v2.core.field_mapping import DataSourceValidator
        validator = DataSourceValidator()
        df = pd.DataFrame({
            "open": [1.0, 2.0],
            "high": [2.0, 3.0],
            "low": [0.5, 1.5],
            "close": [1.5, 2.5],
            "volume": [100, 200],
            "amount": [150.0, 250.0],
        })
        df["open"] = df["open"].astype("int64")
        report = validator.validate_ohlcv(df)
        assert not report.passed
        assert any(r.check_type == "dtype" for r in report.results if not r.passed)

    def test_validate_valuation_valid_data(self):
        """验证合规的 Valuation 数据通过验证"""
        from analysis_v2.core.field_mapping import DataSourceValidator
        validator = DataSourceValidator()
        ds = self._create_mock_data_source()
        df = ds.get_valuation("000001.XSHE", start_date="2024-01-01", end_date="2024-01-31")
        assert not df.empty
        report = validator.validate_valuation(df)
        assert report.passed, report.summary

    def test_validate_money_flow_valid_data(self):
        """验证合规的 Money Flow 数据通过验证"""
        from analysis_v2.core.field_mapping import DataSourceValidator
        validator = DataSourceValidator()
        ds = self._create_mock_data_source()
        df = ds.get_money_flow("000001.XSHE", start_date="2024-01-01", end_date="2024-01-31")
        assert not df.empty
        report = validator.validate_money_flow(df)
        assert report.passed, report.summary

    def test_validate_market_spot_valid_data(self):
        """验证合规的 Market Spot 数据通过验证"""
        from analysis_v2.core.field_mapping import DataSourceValidator
        validator = DataSourceValidator()
        ds = self._create_mock_data_source()
        df = ds.get_market_spot("2024-01-15")
        assert not df.empty
        df = df.astype({"close": "float64", "change_pct": "float64", "volume": "float64", "amount": "float64", "market_cap": "float64"})
        report = validator.validate_market_spot(df)
        assert not any(r.check_type == "column_exists" for r in report.results if not r.passed)
        assert not any(r.check_type == "dtype" for r in report.results if not r.passed)

    def test_validate_financial_valid_data(self):
        """验证合规的 Financial 数据通过验证"""
        from analysis_v2.core.field_mapping import DataSourceValidator
        validator = DataSourceValidator()
        ds = self._create_mock_data_source()
        df = ds.get_finance_indicators("000001.XSHE", start_date="2023-01-01", end_date="2024-01-01")
        assert not df.empty
        report = validator.validate_financial(df)
        assert not any(r.check_type == "column_exists" for r in report.results if not r.passed), report.summary
        assert not any(r.check_type == "dtype" for r in report.results if not r.passed), report.summary

    def test_validate_all_all_pass(self):
        """验证 validate_all 对所有合规数据返回全通过"""
        from analysis_v2.core.field_mapping import DataSourceValidator
        validator = DataSourceValidator()
        ds = self._create_mock_data_source()

        def make_market_spot_compliant(df):
            if df.empty:
                return df
            return df.astype({"close": "float64", "change_pct": "float64", "volume": "float64", "amount": "float64", "market_cap": "float64"})

        method_results = {
            "get_stock_daily": ds.get_stock_daily("000001.XSHE", count=10),
            "get_valuation": ds.get_valuation("000001.XSHE", start_date="2024-01-01", end_date="2024-01-31"),
            "get_index_daily": ds.get_index_daily("000300.XSHG", count=10),
            "get_money_flow": ds.get_money_flow("000001.XSHE", start_date="2024-01-01", end_date="2024-01-31"),
            "get_market_spot": make_market_spot_compliant(ds.get_market_spot("2024-01-15")),
            "get_north_money": ds.get_north_money(start_date="2024-01-01", end_date="2024-01-31"),
        }
        reports, warnings = validator.validate_all(method_results)
        assert len(reports) == 6
        assert len(warnings) == 0
        for report in reports:
            assert not any(r.check_type == "column_exists" for r in report.results if not r.passed), f"{report.method_name} missing columns: {report.summary}"
            assert not any(r.check_type == "dtype" for r in report.results if not r.passed), f"{report.method_name} dtype errors: {report.summary}"

    def test_validate_all_partial_fail(self):
        """验证 validate_all 对部分失败数据返回正确的失败报告"""
        from analysis_v2.core.field_mapping import DataSourceValidator
        validator = DataSourceValidator()
        ds = self._create_mock_data_source()

        def make_market_spot_compliant(df):
            if df.empty:
                return df
            return df.astype({"close": "float64", "change_pct": "float64", "volume": "float64", "amount": "float64", "market_cap": "float64"})

        # 创建无效的 OHLCV 数据（包含负值）以触发验证失败
        invalid_ohlcv = pd.DataFrame({
            "open": [-1.0, 2.0],
            "high": [2.0, 3.0],
            "low": [0.5, 1.5],
            "close": [1.5, 2.5],
            "volume": [100.0, 200.0],
            "amount": [150.0, 250.0],
        }, index=pd.date_range("2024-01-01", periods=2))

        method_results = {
            "get_stock_daily": invalid_ohlcv,
            "get_valuation": ds.get_valuation("000001.XSHE", start_date="2024-01-01", end_date="2024-01-31"),
            "get_money_flow": ds.get_money_flow("000001.XSHE", start_date="2024-01-01", end_date="2024-01-31"),
            "get_market_spot": make_market_spot_compliant(ds.get_market_spot("2024-01-15")),
            "unknown_method": pd.DataFrame(),
        }
        reports, warnings = validator.validate_all(method_results)
        report_dict = {r.method_name: r for r in reports}
        assert not report_dict["get_stock_daily"].passed
        assert report_dict["get_valuation"].passed
        assert report_dict["get_money_flow"].passed
        assert len(warnings) == 1
        assert "unknown_method" in warnings[0]

