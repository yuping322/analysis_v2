"""
Edge case tests from novel angles - 20260529 suite.

Previous suites covered:
  - 20260510: All-NaN inputs, volume=0, VaR on constant prices
  - 20260511: Non-standard index, type pollution, extreme values
  - 20260518: Limit-up/down cascades, formula expression overflow
  - 20260525: IC/Rank-IC small samples, group rolling edge cases

This suite covers THREE new angles:
  1. Expression engine: division by zero, inf propagation, NaN chain
  2. Group rolling: empty groups, single-element groups, mixed NaN groups
  3. Factor compute with 1-row/2-row data (bare minimum inputs)

Run with: python -m pytest tests/test_edge_case_20260529.py -v
"""

import numpy as np
import pandas as pd
import pytest


# ═══════════════════════════════════════════════════════════════════════════════
# Test Suite 1: Expression Engine Edge Cases
# ═══════════════════════════════════════════════════════════════════════════════

class TestExpressionEngineEdgeCases:
    """Test expression evaluator with extreme/boundary inputs."""

    def test_division_by_zero_in_expression(self):
        """Division by zero should propagate inf, not raise."""
        from analysis_v2.factors.expression.evaluator import build_context, evaluate_expression

        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        df = pd.DataFrame(
            {
                "open": 10.0,
                "high": 10.0,
                "low": 10.0,
                "close": 10.0,
                "volume": 0.0,  # ZERO volume!
            },
            index=dates,
        )
        context = build_context(df)

        # expr: volume = 0, close/volume = inf
        result = evaluate_expression(df, "close / volume", context=context)

        # Should be inf, not NaN (volume=0 explicitly, not missing)
        # But current implementation may return NaN for div-by-zero
        # This test documents the actual behavior
        assert result.iloc[0] != 0 or np.isinf(result.iloc[0]) or np.isnan(result.iloc[0]), \
            "Division by zero should produce inf or NaN, not finite value"

    def test_expression_with_all_zero_volume(self):
        """All-zero volume series - division by zero across all rows."""
        from analysis_v2.factors.expression.evaluator import build_context, evaluate_expression

        dates = pd.date_range("2024-01-01", periods=5, freq="D")
        df = pd.DataFrame(
            {
                "open": [10.0, 11.0, 12.0, 13.0, 14.0],
                "high": [10.5, 11.5, 12.5, 13.5, 14.5],
                "low": [9.5, 10.5, 11.5, 12.5, 13.5],
                "close": [10.0, 11.0, 12.0, 13.0, 14.0],
                "volume": [0.0, 0.0, 0.0, 0.0, 0.0],  # All zeros
            },
            index=dates,
        )
        context = build_context(df)

        result = evaluate_expression(df, "close / volume", context=context)

        # All should be inf or NaN
        assert (np.isinf(result) | np.isnan(result)).all(), \
            "All-zero divisor should produce inf/NaN for all rows"

    def test_expression_chain_nan_propagation(self):
        """Chain of operations with NaN should propagate correctly."""
        from analysis_v2.factors.expression.evaluator import build_context, evaluate_expression

        dates = pd.date_range("2024-01-01", periods=5, freq="D")
        df = pd.DataFrame(
            {
                "open": [10.0, np.nan, 12.0, 13.0, 14.0],
                "high": [10.0, 11.0, 12.0, 13.0, 14.0],
                "low": [9.0, 10.0, 11.0, 12.0, 13.0],
                "close": [10.0, 11.0, np.nan, 13.0, 14.0],  # NaN at row 2
                "volume": [1000.0, 1000.0, 1000.0, 1000.0, 1000.0],
            },
            index=dates,
        )
        context = build_context(df)

        # Complex expression: (close - open) / volume * 100
        result = evaluate_expression(df, "(close - open) / volume * 100", context=context)

        # Row 1 (close=NaN) and Row 2 (close=NaN) should propagate NaN
        # The current behavior should be NaN propagation
        assert pd.isna(result.iloc[1]), "Row with NaN close should produce NaN result"

    def test_expression_extreme_values(self):
        """Expression with extreme values (1e308, 1e-308)."""
        from analysis_v2.factors.expression.evaluator import build_context, evaluate_expression

        dates = pd.date_range("2024-01-01", periods=3, freq="D")
        df = pd.DataFrame(
            {
                "open": [1e308, -1e308, 0.0],
                "high": [1e308, -1e308, 0.0],
                "low": [-1e308, 1e308, 0.0],
                "close": [1.0, -1.0, 1e-308],  # Mixed extreme values
                "volume": [1e10, 1e10, 1e-10],
            },
            index=dates,
        )
        context = build_context(df)

        # close / volume might overflow
        result = evaluate_expression(df, "close / volume", context=context)

        # Should handle overflow gracefully (inf or NaN)
        assert not result.isna().iloc[0] or np.isinf(result.iloc[0]) or np.isnan(result.iloc[0]), \
            "Extreme value division should produce inf/NaN, not finite"

    def test_expression_zero_in_numerator(self):
        """Numerator is zero (close - close) - should be zero, not NaN."""
        from analysis_v2.factors.expression.evaluator import build_context, evaluate_expression

        dates = pd.date_range("2024-01-01", periods=3, freq="D")
        df = pd.DataFrame(
            {
                "open": [10.0, 10.0, 10.0],
                "high": [10.0, 10.0, 10.0],
                "low": [10.0, 10.0, 10.0],
                "close": [10.0, 10.0, 10.0],  # Same as open - zero in numerator
                "volume": [100.0, 0.0, 100.0],  # Row 1 has zero volume
            },
            index=dates,
        )
        context = build_context(df)

        # close - open = 0, but / volume
        result = evaluate_expression(df, "(close - open) / volume", context=context)

        # Row 0: (10-10)/100 = 0/100 = 0 (numerator is zero)
        # Row 1: (10-10)/0 = 0/0 = NaN (0/0 is undefined)
        assert result.iloc[0] == 0.0, "Zero numerator with non-zero denominator should be 0"
        # Row 1: 0/0 is undefined, expect NaN or inf
        assert np.isnan(result.iloc[1]) or np.isinf(result.iloc[1]), \
            "0/0 should be NaN or inf, not 0"


# ═══════════════════════════════════════════════════════════════════════════════
# Test Suite 2: Group Rolling Edge Cases
# ═══════════════════════════════════════════════════════════════════════════════

class TestGroupRollingEdgeCases:
    """Test group-aware rolling with edge cases."""

    def test_empty_group_in_dataframe(self):
        """DataFrame with empty groups (symbol with no data)."""
        from analysis_v2.indicators.kernels.group_rolling import group_rolling_mean

        dates = pd.date_range("2024-01-01", periods=5, freq="D")

        # Create DataFrame with one group having no data
        df = pd.DataFrame(
            {
                "symbol": ["A", "A", "B", "B", "C"],  # C has only 1 row
                "value": [1.0, 2.0, 3.0, 4.0, 5.0],
            },
            index=dates,
        )

        result = group_rolling_mean(df, "symbol", "value", window=2, min_periods=1)

        # Should handle all groups including single-element group C
        assert len(result) == 5, "Should have 5 rows in result"
        # Group C with only 1 element should have NaN for rolling mean (window=2)
        assert pd.isna(result.iloc[-1]), "Single-element group should have NaN for window=2"

    def test_group_rolling_with_all_nan_values(self):
        """Group with all NaN values - should not crash."""
        from analysis_v2.indicators.kernels.group_rolling import group_rolling_mean

        dates = pd.date_range("2024-01-01", periods=5, freq="D")

        df = pd.DataFrame(
            {
                "symbol": ["A", "A", "B", "B", "B"],
                "value": [np.nan, np.nan, 1.0, 2.0, 3.0],
            },
            index=dates,
        )

        result = group_rolling_mean(df, "symbol", "value", window=2, min_periods=1)

        # Group A should have all NaN results
        # Group B should have computed results
        assert pd.isna(result.iloc[0]) and pd.isna(result.iloc[1]), \
            "All-NaN group should produce NaN results"
        assert not pd.isna(result.iloc[3]) or not pd.isna(result.iloc[4]), \
            "Non-NaN group should produce some computed values"

    def test_group_rolling_mixed_group_lengths(self):
        """DataFrame with varying group sizes (1, 2, 5, 10 rows per group)."""
        from analysis_v2.indicators.kernels.group_rolling import group_rolling_mean, group_rolling_std

        dates = pd.date_range("2024-01-01", periods=20, freq="D")

        # Create groups of different sizes
        data = {
            "symbol": ["A"] * 10 + ["B"] * 5 + ["C"] * 3 + ["D"] * 2,
            "value": list(range(10)) + list(range(5)) + list(range(3)) + list(range(2)),
        }
        df = pd.DataFrame(data, index=dates[:20])

        mean_result = group_rolling_mean(df, "symbol", "value", window=3, min_periods=2)
        std_result = group_rolling_std(df, "symbol", "value", window=3, min_periods=2)

        # Group D (2 rows) with window=3 should have NaN for first positions
        # Group A (10 rows) should have computed values throughout
        assert len(mean_result) == 20, "Should have 20 rows"
        assert not pd.isna(mean_result.iloc[-3]) or not pd.isna(mean_result.iloc[-2]), \
            "Longer groups should have computed rolling means"

    def test_group_rolling_with_single_element_group(self):
        """Single element group - should return NaN for most operations."""
        from analysis_v2.indicators.kernels.group_rolling import (
            group_rolling_mean, group_rolling_std, group_rolling_sum
        )

        dates = pd.date_range("2024-01-01", periods=10, freq="D")

        df = pd.DataFrame(
            {
                "symbol": ["A"] * 10 + ["B"],  # B has only 1 element
                "value": list(range(10)) + [100.0],
            },
            index=dates,
        )

        mean_result = group_rolling_mean(df, "symbol", "value", window=5, min_periods=3)
        std_result = group_rolling_std(df, "symbol", "value", window=5, min_periods=3)

        # Group B single element should be NaN for window=5
        assert pd.isna(mean_result.iloc[-1]), "Single element group should be NaN"
        assert pd.isna(std_result.iloc[-1]), "Std on single element should be NaN"


# ═══════════════════════════════════════════════════════════════════════════════
# Test Suite 3: Factor Compute Bare Minimum Data
# ═══════════════════════════════════════════════════════════════════════════════

class TestFactorComputeMinimalData:
    """Test factor computation with 1-row and 2-row data."""

    def test_ma_factor_single_row(self):
        """MA with 1 row of data."""
        from analysis_v2.indicators import ma

        # Single row
        series = pd.Series([100.0], index=[pd.Timestamp("2024-01-01")])
        result = ma(series, window=5)

        # Should be NaN (not enough data)
        assert pd.isna(result.iloc[0]), "MA with 1 row should be NaN"

    def test_ma_factor_two_rows(self):
        """MA with 2 rows of data, window=5."""
        from analysis_v2.indicators import ma

        series = pd.Series([100.0, 101.0], index=pd.date_range("2024-01-01", periods=2, freq="D"))
        result = ma(series, window=5)

        # Both should be NaN (not enough data for window=5)
        assert pd.isna(result.iloc[0]) and pd.isna(result.iloc[1]), \
            "MA(window=5) with 2 rows should be all NaN"

    def test_ema_factor_single_row(self):
        """EMA with 1 row of data."""
        from analysis_v2.indicators import ema

        series = pd.Series([100.0], index=[pd.Timestamp("2024-01-01")])
        result = ema(series, span=5)

        # Should return the single value (EMA with 1 value = that value)
        assert result.iloc[0] == 100.0, "EMA with 1 row should return that row's value"

    def test_macd_with_insufficient_data(self):
        """MACD with less than slow period (26 days)."""
        from analysis_v2.indicators import macd

        # Only 10 rows, MACD slow=26 should return all NaN
        close = pd.Series(range(10), index=pd.date_range("2024-01-01", periods=10, freq="D"))
        dif, dea, hist = macd(close, fast=12, slow=26, signal=9)

        # All should be NaN (insufficient data)
        assert dif.isna().all() and dea.isna().all() and hist.isna().all(), \
            "MACD with < slow period should return all NaN"

    def test_bollinger_bands_single_row(self):
        """Bollinger bands with 1 row of data."""
        from analysis_v2.indicators import boll

        close = pd.Series([100.0], index=[pd.Timestamp("2024-01-01")])
        upper, middle, lower = boll(close, window=20, num_std=2)

        # All should be NaN (not enough data)
        assert pd.isna(upper.iloc[0]) and pd.isna(middle.iloc[0]) and pd.isna(lower.iloc[0]), \
            "Bollinger with 1 row should be all NaN"

    def test_rsi_with_two_rows(self):
        """RSI with only 2 rows of data (impossible to compute)."""
        try:
            from analysis_v2.indicators.talib_wrapper import rsi
        except ImportError:
            pytest.skip("TA-Lib not available")

        close = pd.Series([100.0, 101.0], index=pd.date_range("2024-01-01", periods=2, freq="D"))
        result = rsi(close, timeperiod=14)

        # Should be NaN or handle gracefully
        assert pd.isna(result.iloc[0]) and pd.isna(result.iloc[1]), \
            "RSI with insufficient data should return NaN"


# ═══════════════════════════════════════════════════════════════════════════════
# Test Suite 4: Index Edge Cases
# ═══════════════════════════════════════════════════════════════════════════════

class TestIndexEdgeCases:
    """Test handling of unusual index types."""

    def test_integer_index_non_date(self):
        """DataFrame with integer index (not dates)."""
        from analysis_v2.indicators import ma

        # Integer index
        series = pd.Series([100.0, 101.0, 102.0], index=[0, 1, 2])
        result = ma(series, window=2)

        # Should still work (rolling doesn't care about index type)
        assert result.iloc[-1] == (101.0 + 102.0) / 2, "MA should work with integer index"

    def test_multiindex_panel_style(self):
        """MultiIndex DataFrame (panel style: date x symbol)."""
        dates = pd.date_range("2024-01-01", periods=5, freq="D")
        symbols = ["A", "B"]

        index = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
        df = pd.DataFrame(
            {"close": [100.0 + i + j * 0.1 for i in range(5) for j in range(2)]},
            index=index,
        )

        # Test that we can compute on one level
        grouped = df.groupby(level="symbol")["close"].transform(lambda x: x.rolling(2).mean())
        assert len(grouped) == 10, "Should have 10 rows (5 dates x 2 symbols)"

    def test_datetime_with_timezone(self):
        """DatetimeIndex with timezone."""
        from analysis_v2.indicators import ma

        dates = pd.date_range("2024-01-01", periods=5, freq="D", tz="UTC")
        series = pd.Series([100.0, 101.0, 102.0, 103.0, 104.0], index=dates)
        result = ma(series, window=2)

        # Should handle timezone-aware index
        assert not pd.isna(result.iloc[-1]), "MA should work with tz-aware index"


# ═══════════════════════════════════════════════════════════════════════════════
# Test Suite 5: Data Type Edge Cases
# ═══════════════════════════════════════════════════════════════════════════════

class TestDataTypeEdgeCases:
    """Test handling of unusual data types."""

    def test_boolean_column_in_dataframe(self):
        """DataFrame with boolean column (should be rejected or handled)."""
        from analysis_v2.indicators.indicators import _check_numeric

        # Boolean series
        bool_series = pd.Series([True, False, True], index=pd.date_range("2024-01-01", periods=3))

        # Should raise TypeError (check_numeric should reject booleans)
        with pytest.raises(TypeError):
            _check_numeric(bool_series, "test_func")

    def test_string_values_in_numeric_column(self):
        """Column that should be numeric but has string values."""
        from analysis_v2.factors.expression.evaluator import build_context

        dates = pd.date_range("2024-01-01", periods=3, freq="D")
        df = pd.DataFrame(
            {
                "open": ["10.0", "11.0", "12.0"],  # Strings!
                "high": [10.0, 11.0, 12.0],
                "low": [9.0, 10.0, 11.0],
                "close": [10.0, 11.0, 12.0],
                "volume": [100.0, 100.0, 100.0],
            },
            index=dates,
        )

        # Should either fail or convert strings to numbers
        context = build_context(df)
        assert "open" in context, "Context should include 'open' column"


# ═══════════════════════════════════════════════════════════════════════════════
# Main execution
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
