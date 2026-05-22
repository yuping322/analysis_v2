"""
Expression Engine Function Registry Tests

Validates:
- ts_mean and TS_MEAN are registered in EXPRESSION_FUNCS
- All documented functions are usable in expressions
- compute_formula works with ts_mean function
"""

import pandas as pd
import pytest

from analysis_v2.factors.expression.functions import EXPRESSION_FUNCS
from analysis_v2.factors.expression.compute import compute_formula
from analysis_v2.factors.expression.compiler import compile_formula, validate_formula


class TestExpressionFunctionRegistry:
    """Test that all required functions are registered in EXPRESSION_FUNCS."""

    def test_ts_mean_registered(self):
        """ts_mean must be registered in EXPRESSION_FUNCS."""
        assert "TS_MEAN" in EXPRESSION_FUNCS, (
            "TS_MEAN not found in EXPRESSION_FUNCS. "
            "This causes Volume1M, close_max_div_min_1m and other factors to fail."
        )

    def test_volatility_functions_registered(self):
        """volatility functions should be accessible via expression engine."""
        # Note: These are separate factor classes, not expression functions
        # But their rolling window variants should work
        assert "STD" in EXPRESSION_FUNCS, (
            "STD (standard deviation) should be registered"
        )
        assert "AVE" in EXPRESSION_FUNCS, "AVE (average) should be registered"

    def test_cached_ttm_function_available(self):
        """Cached TTM calculation should be available for financial factors."""
        # Check get_ttm is importable (source of _cached_ttm)
        from analysis_v2.core.fin_cache import get_ttm

        assert callable(get_ttm), "get_ttm should be callable"


class TestTsMeanComputation:
    """Test ts_mean function computation in expressions."""

    @pytest.fixture
    def ohlcv_data(self):
        """Sample OHLCV data for testing."""
        dates = pd.date_range("2026-01-01", periods=60, freq="D")
        return pd.DataFrame(
            {
                "open": [100.0 + i * 0.1 for i in range(60)],
                "high": [105.0 + i * 0.1 for i in range(60)],
                "low": [95.0 + i * 0.1 for i in range(60)],
                "close": [100.0 + i * 0.2 for i in range(60)],
                "volume": [1000000 + i * 1000 for i in range(60)],
            },
            index=dates,
        )

    def test_compute_ts_mean_volume(self, ohlcv_data):
        """ts_mean(volume, N) should compute rolling mean of volume."""
        expr = "TS_MEAN(VOLUME, 5)"
        result = compute_formula(expr, ohlcv_data)

        assert result is not None, "compute_formula returned None"
        assert len(result) == len(ohlcv_data), "Result length mismatch"
        # First 4 values should be NaN (rolling window not full)
        assert pd.isna(result.iloc[0]), "First value should be NaN (incomplete window)"
        assert not pd.isna(result.iloc[-1]), "Last value should be computed"

    def test_compute_ts_mean_close(self, ohlcv_data):
        """ts_mean(close, N) should compute rolling mean of close price."""
        expr = "TS_MEAN(CLOSE, 20)"
        result = compute_formula(expr, ohlcv_data)

        assert result is not None
        assert len(result) == len(ohlcv_data)
        # Rolling mean should be computed (not NaN for complete window)
        assert not pd.isna(result.iloc[25]), "Mid value should be computed"

    def test_ts_mean_in_complex_expression(self, ohlcv_data):
        """ts_mean should work in complex expressions."""
        # This is the expression used by Volume1M factor
        expr = "(VOLUME - TS_MEAN(VOLUME, 20)) / TS_MEAN(VOLUME, 20) * 100"
        result = compute_formula(expr, ohlcv_data)

        assert result is not None
        assert len(result) == len(ohlcv_data)
        # Last value should be non-NaN
        assert not pd.isna(result.iloc[-1]), "Complex expression should compute"

    def test_ts_mean_case_insensitive(self, ohlcv_data):
        """ts_mean should work with various capitalizations."""
        for expr in ["ts_mean(VOLUME, 5)", "TS_MEAN(VOLUME, 5)", "Ts_Mean(VOLUME, 5)"]:
            result = compute_formula(expr, ohlcv_data)
            assert result is not None, f"Failed with expression: {expr}"


class TestExpressionCompilerFunctions:
    """Test that all functions in EXPRESSION_FUNCS compile correctly."""

    @pytest.fixture
    def ohlcv_data(self):
        """Sample OHLCV data for testing."""
        dates = pd.date_range("2026-01-01", periods=100, freq="D")
        return pd.DataFrame(
            {
                "open": [100.0 + i * 0.1 for i in range(100)],
                "high": [105.0 + i * 0.1 for i in range(100)],
                "low": [95.0 + i * 0.1 for i in range(100)],
                "close": [100.0 + i * 0.2 for i in range(100)],
                "volume": [1000000 + i * 1000 for i in range(100)],
            },
            index=dates,
        )

    def test_all_registered_functions_compute(self, ohlcv_data):
        """All functions in EXPRESSION_FUNCS should compute without error."""
        # Test core functions that might have been missing
        critical_functions = [
            ("TS_MEAN(VOLUME, 5)", "ts_mean - critical for Volume1M factor"),
            ("STD(VOLUME, 20)", "standard deviation"),
            ("AVE(VOLUME, 20)", "average"),
            ("SMA(CLOSE, 5)", "simple moving average"),
            ("EMA(CLOSE, 5)", "exponential moving average"),
            ("REF(CLOSE, 1)", "reference to previous bar"),
            ("HHV(HIGH, 20)", "highest high"),
            ("LLV(LOW, 20)", "lowest low"),
        ]

        for expr, description in critical_functions:
            result = compute_formula(expr, ohlcv_data)
            assert result is not None, (
                f"Failed to compute '{expr}' ({description}). "
                f"Check that function is registered in EXPRESSION_FUNCS."
            )

    def test_validate_ts_mean_expression(self):
        """TS_MEAN should pass validation."""
        expr = "TS_MEAN(CLOSE, 20)"
        valid, errors, warnings = validate_formula(expr)
        assert valid, f"TS_MEAN validation failed: {errors}"


class TestExpressionFactorWithTsMean:
    """Test ExpressionFactor class with ts_mean expressions."""

    def test_expression_factor_with_ts_mean(self):
        """ExpressionFactor should handle ts_mean expressions."""
        from analysis_v2.factors.base import ExpressionFactor

        dates = pd.date_range("2026-01-01", periods=60, freq="D")
        df = pd.DataFrame(
            {
                "open": [100.0 + i * 0.1 for i in range(60)],
                "high": [105.0 + i * 0.1 for i in range(60)],
                "low": [95.0 + i * 0.1 for i in range(60)],
                "close": [100.0 + i * 0.2 for i in range(60)],
                "volume": [1000000 + i * 1000 for i in range(60)],
            },
            index=dates,
        )

        factor = ExpressionFactor(
            name="test_ts_mean_factor",
            expression="TS_MEAN(VOLUME, 20)",
        )

        # Test that compute doesn't raise NameError for ts_mean
        result = factor._evaluate_expression(df)
        assert result is not None
        assert len(result) == len(df)
