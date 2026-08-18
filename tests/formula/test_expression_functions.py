"""
Expression Engine Function Registry Tests

Validates:
- ts_mean and TS_MEAN are registered in EXPRESSION_FUNCS
- All documented functions are usable in expressions
- compute_formula works with ts_mean function
"""

import numpy as np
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
        valid, errors, _warnings = validate_formula(expr)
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


class TestNewOperators:
    """QuantGPT 算子集成测试。"""

    def test_elementwise_ops(self):
        from analysis_v2.factors.expression.functions import (
            scale,
            sign,
            sigmoid,
        )

        s = pd.Series([-2, -1, 0, 1, 2], dtype=float)
        assert (sign(s) == pd.Series([-1, -1, 0, 1, 1])).all()
        assert sigmoid(s).between(0, 1).all()
        assert scale(s).max() <= 1.0
        assert scale(s).min() >= 0.0

    def test_ts_ops(self):
        from analysis_v2.factors.expression.functions import decay_linear, ts_zscore

        s = pd.Series(range(20), dtype=float)
        assert not decay_linear(s, 5).isna().all()
        z = ts_zscore(s, 5)
        assert len(z) == len(s)

    def test_cross_sectional_ops(self):
        from analysis_v2.factors.expression.functions import rank, zscore

        s = pd.Series([1, 2, 3, 4, 5], dtype=float)
        r = rank(s)
        assert r.iloc[-1] == 1.0
        assert r.iloc[0] == 0.2
        z = zscore(s)
        assert abs(z.mean()) < 1e-6

    def test_boll_shortcuts(self):
        from analysis_v2.factors.expression.functions import boll_lower, boll_upper

        s = pd.Series(range(30), dtype=float)
        assert boll_upper(s, 10).iloc[-1] >= boll_lower(s, 10).iloc[-1]

    def test_sign_power(self):
        from analysis_v2.factors.expression.functions import sign_power

        s = pd.Series([-4, -1, 0, 1, 4], dtype=float)
        result = sign_power(s, 0.5)
        assert result.iloc[0] == -2.0

    def test_trade_when(self):
        from analysis_v2.factors.expression.functions import trade_when

        cond = pd.Series([True, False, True, False, False])
        alpha = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = trade_when(cond, alpha, 0.0)
        expected = pd.Series([1.0, 1.0, 3.0, 3.0, 3.0])
        pd.testing.assert_series_equal(result, expected)

    def test_ref_diff_reject_negative_n(self):
        """REF/DIFF must reject negative lag parameters."""
        from analysis_v2.factors.expression.functions import REF, DIFF

        s = pd.Series([1.0, 2.0, 3.0])
        with pytest.raises(ValueError, match="REF: n must be >= 0"):
            REF(s, -1)
        with pytest.raises(ValueError, match="DIFF: n must be >= 0"):
            DIFF(s, -1)

    def test_cross_ignores_first_nan(self):
        """CROSS should return False (not NaN) when shift(1) is unavailable."""
        from analysis_v2.factors.expression.functions import CROSS

        x = pd.Series([1.0, 2.0, 3.0, 4.0])
        y = pd.Series([2.0, 2.0, 2.0, 2.0])
        result = CROSS(x, y)
        assert not result.iloc[0]
        assert not result.iloc[1]
        assert result.iloc[2]
        assert not result.iloc[3]
        assert result.isna().sum() == 0

    def test_every_exist_ignore_nan(self):
        """EVERY/EXIST should evaluate over valid values, not bail on any NaN."""
        from analysis_v2.factors.expression.functions import EVERY, EXIST

        cond = pd.Series([True, np.nan, True, True, False, True])
        every = EVERY(cond, 3)
        exist = EXIST(cond, 3)
        # window [True, nan, True] -> valid [True, True] -> all True
        assert every.iloc[2]
        # window [True, nan, True] -> valid contains True -> exists True
        assert exist.iloc[2]
        # window [nan, True, True] -> all True
        assert every.iloc[3]
        # window [True, True, False] -> not all True
        assert not every.iloc[4]
        # window [True, False, True] -> exists True
        assert exist.iloc[5]

    def test_if_nan_condition_propagates_nan(self):
        """IF() 遇到 NaN 条件应输出 NaN，而不是被 np.where 的 truthy 语义
        误判为 True 并静默选中 true_value（回归测试，见 P1）。"""
        from analysis_v2.factors.expression.functions import IF

        cond = pd.Series([True, np.nan, False])
        true_value = pd.Series([1.0, 2.0, 3.0])
        false_value = pd.Series([10.0, 20.0, 30.0])
        result = IF(cond, true_value, false_value)
        assert result.iloc[0] == 1.0
        assert np.isnan(result.iloc[1])
        assert result.iloc[2] == 30.0

    def test_barslast_nan_not_counted_as_event(self):
        """BARSLAST() 遇到 NaN 条件不应计为"事件发生"（回归测试，见 P1）。"""
        from analysis_v2.factors.expression.functions import BARSLAST

        cond = pd.Series([False, np.nan, False, True, False])
        result = BARSLAST(cond)
        # 位置1(NaN)不是事件：距上次 True 的距离仍应是"从未发生"(len(cond))
        assert result.iloc[1] == len(cond)
        # 位置3(True)之后正确重新计数
        assert result.iloc[3] == 0
        assert result.iloc[4] == 1

    def test_ts_corr(self):
        from analysis_v2.factors.expression.functions import ts_corr

        s1 = pd.Series(range(20), dtype=float)
        s2 = pd.Series(range(20, 40), dtype=float)
        c = ts_corr(s1, s2, 5)
        assert not c.iloc[-1:].isna().all()

    def test_new_operators_registered(self):
        required = [
            "DECAY_LINEAR",
            "TS_ZSCORE",
            "SIGN_POWER",
            "RANK",
            "TRADE_WHEN",
            "BOLL_UPPER",
            "ADV",
        ]
        for name in required:
            assert name in EXPRESSION_FUNCS, f"{name} not in EXPRESSION_FUNCS"

    def test_decay_linear_via_formula(self):
        dates = pd.date_range("2026-01-01", periods=30, freq="D")
        df = pd.DataFrame(
            {
                "open": [100.0] * 30,
                "high": [105.0] * 30,
                "low": [95.0] * 30,
                "close": [100.0 + i for i in range(30)],
                "volume": [1_000_000.0] * 30,
            },
            index=dates,
        )
        result = compute_formula("DECAY_LINEAR(CLOSE, 5)", df)
        assert result is not None
        assert not pd.isna(result.iloc[-1])

    def test_special_variables_in_context(self):
        from analysis_v2.factors.expression.evaluator import build_context

        dates = pd.date_range("2026-01-01", periods=10, freq="D")
        df = pd.DataFrame(
            {
                "open": [100.0] * 10,
                "high": [105.0] * 10,
                "low": [95.0] * 10,
                "close": [100.0 + i for i in range(10)],
                "volume": [1_000_000.0] * 10,
                "amount": [100_000_000.0] * 10,
            },
            index=dates,
        )
        ctx = build_context(df)
        assert "vwap" in ctx
        assert "returns" in ctx
        assert len(ctx["returns"]) == 10


class TestPanelOperators:
    """Panel 模式新算子测试。"""

    def test_panel_rank_cross_sectional(self):
        import numpy as np

        from analysis_v2.factors.expression.evaluator import evaluate_panel_expression

        dates = pd.date_range("2026-01-01", periods=5, freq="D")
        symbols = ["A", "B", "C"]
        close_panel = pd.DataFrame(
            np.random.default_rng(42).random((len(dates), len(symbols))),
            index=dates,
            columns=symbols,
        )
        result = evaluate_panel_expression(
            "rank(close)", close_panel, raw_columns={"close": close_panel}
        )
        assert isinstance(result, pd.Series)
        assert not result.isna().all()

    def test_panel_decay_linear(self):
        import numpy as np

        from analysis_v2.factors.expression.evaluator import evaluate_panel_expression

        dates = pd.date_range("2026-01-01", periods=20, freq="D")
        symbols = ["A", "B"]
        close_panel = pd.DataFrame(
            np.arange(len(dates) * len(symbols), dtype=float).reshape(
                len(dates), len(symbols)
            ),
            index=dates,
            columns=symbols,
        )
        result = evaluate_panel_expression(
            "decay_linear(close, 5)",
            close_panel,
            raw_columns={"close": close_panel},
        )
        assert isinstance(result, pd.Series)
        assert not result.isna().all()
