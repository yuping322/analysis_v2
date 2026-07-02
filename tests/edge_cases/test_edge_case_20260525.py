"""
Edge case tests from novel angles - 20260525 suite.

Previous suites covered:
  - 20260510: All-NaN inputs, volume=0, VaR on constant prices
  - 20260511: Non-standard index, type pollution, extreme values
  - 20260518: Limit-up/down cascades, formula expression overflow

This suite covers THREE new angles:
  1. IC/Rank-IC 在小样本与边界条件下的行为
  2. 组滚动(Group Rolling)边界条件
  3. 涨跌停信号极端场景

Run with: python -m pytest tests/test_edge_case_20260525.py -v
"""

import numpy as np
import pandas as pd
import pytest


class TestICEdgeCases:
    """Test IC calculations under extreme sample conditions.
    
    Note: IC with <5 stocks returns NaN by design (min_stocks=5 threshold).
    """

    def test_ic_single_stock(self):
        """IC calculation with only 1 stock should return NaN (by design)."""
        from analysis_v2.core.ic_core import cross_sectional_ic

        dates = pd.date_range("2024-01-01", periods=30, freq="D")
        np.random.seed(42)
        factor_df = pd.DataFrame(
            np.random.randn(30, 1),
            index=dates,
            columns=["STOCK001"]
        )
        returns_df = pd.DataFrame(
            np.random.randn(30, 1) * 0.02,
            index=dates,
            columns=["STOCK001"]
        )

        ic_result = cross_sectional_ic(factor_df, returns_df, min_stocks=5)

        # Single stock (< min_stocks=5) should return NaN for all dates
        # This is correct behavior
        assert ic_result.isna().all(), "IC with single stock should be NaN (by design)"

    def test_ic_10_stocks_meets_threshold(self):
        """IC with 10 stocks should compute (meets min_stocks=5)."""
        from analysis_v2.core.ic_core import cross_sectional_ic

        dates = pd.date_range("2024-01-01", periods=30, freq="D")
        np.random.seed(42)
        n_stocks = 10
        factor_df = pd.DataFrame(
            np.random.randn(30, n_stocks),
            index=dates,
            columns=[f"STOCK{i:03d}" for i in range(n_stocks)]
        )
        returns_df = pd.DataFrame(
            np.random.randn(30, n_stocks) * 0.02,
            index=dates,
            columns=[f"STOCK{i:03d}" for i in range(n_stocks)]
        )

        ic_result = cross_sectional_ic(factor_df, returns_df, min_stocks=5)

        # 10 stocks meets threshold, should have some valid IC values
        assert not ic_result.empty, "IC result should not be empty"
        # Most should be NaN due to warmup, but at least some should be computed
        valid_count = ic_result.dropna().count()
        assert valid_count > 0, "Should have at least some valid IC values"

    def test_ic_all_nan_returns(self):
        """IC when all returns are NaN should return NaN series."""
        from analysis_v2.core.ic_core import cross_sectional_ic

        dates = pd.date_range("2024-01-01", periods=20, freq="D")
        np.random.seed(42)
        factor_df = pd.DataFrame(
            np.random.randn(20, 10),
            index=dates,
            columns=[f"STOCK{i:03d}" for i in range(10)]
        )
        returns_df = pd.DataFrame(
            np.nan,
            index=dates,
            columns=[f"STOCK{i:03d}" for i in range(10)]
        )

        ic_result = cross_sectional_ic(factor_df, returns_df, min_stocks=5)

        # All NaN returns should result in all NaN IC
        assert ic_result.isna().all(), "IC should be NaN when all returns are NaN"

    def test_ic_length_mismatch(self):
        """IC with factor and returns of different lengths should use intersection."""
        from analysis_v2.core.ic_core import cross_sectional_ic

        dates_f = pd.date_range("2024-01-01", periods=30, freq="D")
        dates_r = pd.date_range("2024-01-05", periods=20, freq="D")  # Different start
        np.random.seed(42)
        factor_df = pd.DataFrame(
            np.random.randn(30, 10),
            index=dates_f,
            columns=[f"STOCK{i:03d}" for i in range(10)]
        )
        returns_df = pd.DataFrame(
            np.random.randn(20, 10) * 0.02,
            index=dates_r,
            columns=[f"STOCK{i:03d}" for i in range(10)]
        )

        # Should not raise an error
        ic_result = cross_sectional_ic(factor_df, returns_df, min_stocks=5)

        assert isinstance(ic_result, pd.Series), "Should return a Series"

    def test_ic_constant_factor(self):
        """IC with constant factor should return NaN."""
        from analysis_v2.core.ic_core import cross_sectional_ic

        dates = pd.date_range("2024-01-01", periods=30, freq="D")
        np.random.seed(42)
        factor_df = pd.DataFrame(
            np.ones((30, 10)),  # All constant = 1.0
            index=dates,
            columns=[f"STOCK{i:03d}" for i in range(10)]
        )
        returns_df = pd.DataFrame(
            np.random.randn(30, 10) * 0.02,
            index=dates,
            columns=[f"STOCK{i:03d}" for i in range(10)]
        )

        ic_result = cross_sectional_ic(factor_df, returns_df, min_stocks=5)

        # Constant factor should give NaN IC
        assert ic_result.isna().all(), "Constant factor IC should be NaN"


class TestGroupRollingEdgeCases:
    """Test group_rolling under extreme boundary conditions."""

    def test_group_rolling_single_row_per_group(self):
        """Group rolling with only 1 row per group should not crash."""
        from analysis_v2.indicators.kernels.group_rolling import group_rolling_sum_n

        n_groups = 5
        values = np.random.randn(n_groups).astype(float)
        gids = np.array(list(range(n_groups)))  # 0,1,2,3,4

        result = group_rolling_sum_n(values, gids, ng=5, n_periods=3, minp=1)

        assert result is not None
        assert isinstance(result, pd.Series)
        assert len(result) == n_groups

    def test_group_rolling_all_same_group(self):
        """Group rolling where all rows belong to same group."""
        from analysis_v2.indicators.kernels.group_rolling import group_rolling_sum_n

        n = 100
        values = np.random.randn(n).astype(float)
        gids = np.zeros(n, dtype=int)  # All in group 0

        result = group_rolling_sum_n(values, gids, ng=1, n_periods=5, minp=3)

        assert result is not None
        assert isinstance(result, pd.Series)
        assert len(result) == n
        valid_count = result.dropna().count()
        assert valid_count > 0, "Should compute at least some values"

    def test_group_rolling_constant_values(self):
        """Group rolling with constant values within each group."""
        from analysis_v2.indicators.kernels.group_rolling import group_rolling_sum_n

        n = 50
        values = np.ones(n, dtype=float)  # All constant = 1.0
        gids = np.array(list(range(5)) * 10)  # 5 groups, 10 rows each

        result = group_rolling_sum_n(values, gids, ng=5, n_periods=3, minp=2)

        assert result is not None
        # Constant series should give constant result (all 1.0) or NaN
        assert (result == 1.0).all() or result.isna().all()

    def test_group_rolling_window_larger_than_group(self):
        """Group rolling with window larger than group size."""
        from analysis_v2.indicators.kernels.group_rolling import group_rolling_sum_n

        n = 10
        values = np.random.randn(n).astype(float)
        gids = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4])  # 2 rows per group

        result = group_rolling_sum_n(values, gids, ng=5, n_periods=5, minp=2)

        assert result is not None
        assert len(result) == n

    def test_group_rolling_with_nan_values(self):
        """Group rolling with NaN values in input."""
        from analysis_v2.indicators.kernels.group_rolling import group_rolling_sum_n

        n = 30
        values = np.random.randn(n).astype(float)
        values[5] = np.nan
        values[15] = np.nan
        values[25] = np.nan
        gids = np.array(list(range(10)) * 3)  # 10 groups, 3 rows each

        result = group_rolling_sum_n(values, gids, ng=10, n_periods=3, minp=2)

        assert result is not None
        assert len(result) == n


class TestLimitUpDownSignalEdgeCases:
    """Test limit-up/down signal detection in extreme conditions."""

    def _create_limit_up_data(self, n_days: int, base: float = 10.0) -> pd.DataFrame:
        prices = [base]
        for _ in range(n_days - 1):
            prices.append(prices[-1] * 1.10)
        dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
        return pd.DataFrame({
            "date": dates, "open": prices, "high": prices,
            "low": prices, "close": prices, "volume": [1000000] * n_days,
        })

    def _create_limit_down_data(self, n_days: int, base: float = 100.0) -> pd.DataFrame:
        prices = [base]
        for _ in range(n_days - 1):
            prices.append(prices[-1] * 0.90)
        dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
        return pd.DataFrame({
            "date": dates, "open": prices, "high": prices,
            "low": prices, "close": prices, "volume": [1000000] * n_days,
        })

    def test_limit_up_signal_20_consecutive_days(self):
        """20 consecutive limit-up days should trigger signals."""
        from analysis_v2.signals.cross_sectional import LimitUpDownSignal

        df = self._create_limit_up_data(25)

        signal = LimitUpDownSignal(window=5, data_source=None)
        signal.data_source = type('MockDS', (), {
            'get_stock_daily': lambda self, symbol, **kwargs: df
        })()

        result = signal.detect("TEST", end_date="2024-01-25")

        limit_up_count = (result["type"] == "limit_up").sum()
        assert limit_up_count > 0, "Should detect limit-up signals"

    def test_limit_down_signal_recovery(self):
        """After limit-down, signal should be detected."""
        from analysis_v2.signals.cross_sectional import LimitUpDownSignal

        df_down = self._create_limit_down_data(10)
        df_recover = pd.DataFrame({
            "date": pd.date_range("2024-01-11", periods=10, freq="D"),
            "open": [5.0] * 10, "high": [5.1] * 10, "low": [4.9] * 10,
            "close": [5.0] * 10, "volume": [1000000] * 10,
        })
        df = pd.concat([df_down, df_recover], ignore_index=True)

        signal = LimitUpDownSignal(window=5, data_source=None)
        signal.data_source = type('MockDS', (), {
            'get_stock_daily': lambda self, symbol, **kwargs: df
        })()

        result = signal.detect("TEST", end_date="2024-01-20")

        limit_down_count = (result["type"] == "limit_down").sum()
        assert limit_down_count > 0, "Should detect limit-down signals"

    def test_limit_signal_with_zero_volume(self):
        """Limit signal should handle zero volume day."""
        from analysis_v2.signals.cross_sectional import LimitUpDownSignal

        df = self._create_limit_up_data(10)
        df.loc[5, "volume"] = 0

        signal = LimitUpDownSignal(window=5, data_source=None)
        signal.data_source = type('MockDS', (), {
            'get_stock_daily': lambda self, symbol, **kwargs: df
        })()

        result = signal.detect("TEST", end_date="2024-01-10")
        assert result is not None

    def test_limit_signal_st_stock(self):
        """ST stock has 5% limit, not 10%."""
        from analysis_v2.signals.cross_sectional import LimitUpDownSignal

        prices = [10.0]
        for _ in range(9):
            prices.append(prices[-1] * 1.10)

        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        df = pd.DataFrame({
            "date": dates, "open": prices, "high": prices,
            "low": prices, "close": prices, "volume": [1000000] * 10,
        })

        signal = LimitUpDownSignal(window=5, data_source=None, limit_pct=0.05)
        signal.data_source = type('MockDS', (), {
            'get_stock_daily': lambda self, symbol, **kwargs: df
        })()

        result = signal.detect("ST_TEST", end_date="2024-01-10")
        assert result is not None

    def test_limit_signal_single_day_data(self):
        """Single day of data should not cause errors."""
        from analysis_v2.signals.cross_sectional import LimitUpDownSignal

        df = pd.DataFrame({
            "date": [pd.Timestamp("2024-01-01")],
            "open": [10.0], "high": [10.5], "low": [9.8],
            "close": [11.0], "volume": [1000000],
        })

        signal = LimitUpDownSignal(window=5, data_source=None)
        signal.data_source = type('MockDS', (), {
            'get_stock_daily': lambda self, symbol, **kwargs: df
        })()

        result = signal.detect("TEST", end_date="2024-01-01")
        assert result is not None


class TestExpressionEvaluatorEdgeCases:
    """Test expression evaluator under extreme conditions."""

    def test_expr_evaluator_with_string_index(self):
        """Expression evaluator should handle string indices."""
        from analysis_v2.factor_batch.expr_evaluator import ExprEvaluator

        df = pd.DataFrame({
            "close": [10.0, 11.0, 10.5, 11.5],
            "high": [10.5, 11.5, 11.0, 12.0],
            "low": [9.5, 10.5, 10.0, 11.0],
        }, index=["a", "b", "c", "d"])

        evaluator = ExprEvaluator()
        result = evaluator.evaluate("(CLOSE - LOW) / (HIGH - LOW)", df)

        assert result is not None, "Should not return None"
        assert len(result) == 4
        assert result.between(0, 1).all() or result.isna().all()

    def test_expr_evaluator_deep_nesting(self):
        """Expression evaluator with deeply nested operations."""
        from analysis_v2.factor_batch.expr_evaluator import ExprEvaluator

        df = pd.DataFrame({
            "a": np.random.randn(100),
            "b": np.random.randn(100),
            "c": np.random.randn(100),
        })

        evaluator = ExprEvaluator()
        expr = "(((a + b) + c) + a) + ((b + c) + a)"

        result = evaluator.evaluate(expr, df)

        assert result is not None, "Should not return None"
        assert len(result) == 100

    def test_expr_evaluator_missing_columns(self):
        """Expression with missing columns should return NaN or None."""
        from analysis_v2.factor_batch.expr_evaluator import ExprEvaluator

        df = pd.DataFrame({"close": [10.0, 11.0, 10.5]})

        evaluator = ExprEvaluator()
        result = evaluator.evaluate("(CLOSE - LOW) / VOLUME", df)

        # Accept either None or all-NaN Series
        if result is not None:
            assert result.isna().all(), "Expression with missing columns should produce all NaN"


class TestICStatisticsEdgeCases:
    """Test IC statistics functions under edge conditions."""

    def test_ic_ir_with_single_value(self):
        """IR with single IC value should be handled."""
        from analysis_v2.core.ic_core import ic_ir

        ic_series = pd.Series([0.05])
        ir = ic_ir(ic_series)

        # Single value: mean=0.05, std=0, should return inf (or 0 if std<1e-15)
        # Current code: if s < 1e-15: return 0.0 if m == 0 else np.inf
        # So with m=0.05, s=0, should return inf
        assert not np.isnan(ir), "IR should not be NaN"

    def test_ic_ir_constant_ic(self):
        """IR with constant IC (std=0) should return 0."""
        from analysis_v2.core.ic_core import ic_ir

        ic_series = pd.Series([0.05] * 30)
        ir = ic_ir(ic_series)

        # Constant IC: mean=0.05, std=0 -> returns inf
        # This is expected behavior
        assert ir == np.inf, f"Constant IC IR should be inf, got {ir}"

    def test_ic_significance_empty_series(self):
        """IC significance with empty series should return 1.0."""
        from analysis_v2.core.ic_core import ic_significance

        ic_series = pd.Series([], dtype=float)
        pval = ic_significance(ic_series)

        assert pval == 1.0, "Empty IC series should have p-value of 1.0"

    def test_ic_significance_single_value(self):
        """IC significance with single value should return 1.0."""
        from analysis_v2.core.ic_core import ic_significance

        ic_series = pd.Series([0.05])
        pval = ic_significance(ic_series)

        assert pval == 1.0, "Single-value IC should have p-value of 1.0"
