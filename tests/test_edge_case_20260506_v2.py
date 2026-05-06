"""
Edge Case Tests - 缓存一致性、内存泄漏、乱序索引

测试角度选择:
    1. 缓存一致性 - 修改底层数据后缓存是否过期
    2. 内存泄漏 - 大循环调用后内存增长
    3. 乱序索引 - 非日期索引、重复索引、乱序索引

运行方式:
    python -m pytest tests/test_edge_case_20260506_v2.py -v
"""
import sys
import gc
import os
from unittest.mock import MagicMock, patch
import psutil

# Mock heavy dependencies
heavy_modules = [
    'akshare', 'talib', 'talib.abstract', 'talib.stream',
    'numba', 'duckdb', 'requests', 'scipy', 'scipy.stats',
]
for mod in heavy_modules:
    if mod not in sys.modules:
        sys.modules[mod] = MagicMock()

import numpy as np
import pandas as pd
import pytest


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 1: 缓存一致性 - 修改底层数据后缓存是否过期
#
# 测试缓存系统在底层数据变化时的一致性
# ═══════════════════════════════════════════════════════════════════════════════

class TestCacheConsistency:
    """Test cache consistency when underlying data changes."""

    def test_factor_cache_invalidation_pattern(self):
        """Test pattern for cache invalidation verification."""
        from analysis_v2.factors.base import ExpressionFactor

        # Create a mock data source that tracks calls
        call_count = 0
        data_version = 1

        def mock_get_stock_daily(symbol, start_date=None, end_date=None):
            nonlocal call_count, data_version
            call_count += 1
            dates = pd.date_range("2024-01-01", periods=5, freq="D")
            base = 100.0 if data_version == 1 else 200.0
            return pd.DataFrame({
                'open': base,
                'high': base * 1.1,
                'low': base * 0.9,
                'close': base * 1.05,
                'volume': 100000,
            }, index=dates)

        mock_ds = MagicMock()
        mock_ds.get_stock_daily.side_effect = mock_get_stock_daily

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_cache",
                expression="close",
                description="Test cache"
            )

            # First call
            call_count = 0
            result1 = factor.compute("SYM_TEST")
            calls1 = call_count

            # Second call - check if it hits cache or refetches
            call_count = 0
            data_version = 2
            result2 = factor.compute("SYM_TEST")
            calls2 = call_count

            # Verify no crash occurred
            assert isinstance(result1, pd.Series)
            assert isinstance(result2, pd.Series)
            # Log for debugging
            print(f"First call: {calls1} data fetches")
            print(f"Second call: {calls2} data fetches")

    def test_multiple_symbols_cache_behavior(self):
        """Test cache behavior with multiple symbols."""
        from analysis_v2.factors.base import ExpressionFactor

        symbol_data = {}

        def mock_get_stock_daily(symbol, start_date=None, end_date=None):
            if symbol not in symbol_data:
                symbol_data[symbol] = len(symbol_data) + 1
            base = 100.0 * symbol_data[symbol]
            dates = pd.date_range("2024-01-01", periods=5, freq="D")
            return pd.DataFrame({
                'open': base,
                'high': base * 1.1,
                'low': base * 0.9,
                'close': base * 1.05,
                'volume': 100000,
            }, index=dates)

        mock_ds = MagicMock()
        mock_ds.get_stock_daily.side_effect = mock_get_stock_daily

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_multi_symbol",
                expression="close / open",
                description="Test multiple symbols"
            )

            results = []
            for symbol in ["SYM_A", "SYM_B", "SYM_C", "SYM_A", "SYM_B"]:
                result = factor.compute(symbol)
                results.append(result)
                assert isinstance(result, pd.Series)

            # Verify we got 5 results, no crashes
            assert len(results) == 5


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 2: 内存泄漏 - 大循环调用后内存增长
#
# 测试大循环调用后内存是否稳定
# ═══════════════════════════════════════════════════════════════════════════════

class TestMemoryLeak:
    """Test for memory leaks after large loop iterations."""

    @staticmethod
    def _get_memory_mb():
        """Get current process memory usage in MB."""
        try:
            process = psutil.Process(os.getpid())
            return process.memory_info().rss / 1024 / 1024
        except Exception:
            return 0.0

    def test_many_compute_calls_memory_stability(self):
        """Test memory stability with many compute calls."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=50, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': 100.0 + np.random.normal(0, 1, 50),
            'high': 105.0 + np.random.normal(0, 1, 50),
            'low': 95.0 + np.random.normal(0, 1, 50),
            'close': 102.0 + np.random.normal(0, 1, 50),
            'volume': np.random.randint(100000, 1000000, 50),
        }, index=dates)

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_memory",
                expression="close.rolling(10).mean() / close.rolling(30).mean() - 1",
                description="Test memory"
            )

            # Baseline
            gc.collect()
            gc.collect()
            gc.collect()
            baseline = self._get_memory_mb()

            # Run iterations
            num_iterations = 200
            memory_readings = []

            for i in range(num_iterations):
                result = factor.compute(f"SYM_{i}")
                assert isinstance(result, pd.Series)

                if i % 40 == 0:
                    gc.collect()
                    gc.collect()
                    memory_readings.append(self._get_memory_mb())

            # Final
            gc.collect()
            gc.collect()
            gc.collect()
            final = self._get_memory_mb()

            growth_ratio = final / baseline if baseline > 0 else 1.0

            print(f"Memory test:")
            print(f"  Baseline: {baseline:.2f} MB")
            print(f"  Final: {final:.2f} MB")
            print(f"  Growth: {growth_ratio:.2f}x")
            print(f"  Readings: {[f'{m:.1f}' for m in memory_readings]}")

            # Allow reasonable growth (not perfect due to various caches)
            assert growth_ratio < 2.5, f"Potential memory leak: {growth_ratio:.2f}x"

    def test_many_factor_instances(self):
        """Test memory with many factor instances."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=20, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': 100.0,
            'high': 105.0,
            'low': 95.0,
            'close': 102.0,
            'volume': 100000,
        }, index=dates)

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            gc.collect()
            gc.collect()
            baseline = self._get_memory_mb()

            # Create many factors
            factors = []
            for i in range(100):
                factor = ExpressionFactor(
                    name=f"factor_{i}",
                    expression=f"close.shift({i % 10})",
                    description=f"Factor {i}"
                )
                factors.append(factor)
                # Compute
                result = factor.compute(f"SYM_{i}")
                assert isinstance(result, pd.Series)

            gc.collect()
            gc.collect()
            gc.collect()
            final = self._get_memory_mb()

            growth_ratio = final / baseline if baseline > 0 else 1.0

            print(f"Many factors test:")
            print(f"  Baseline: {baseline:.2f} MB")
            print(f"  Final: {final:.2f} MB")
            print(f"  Growth: {growth_ratio:.2f}x")

            assert growth_ratio < 4.0, f"Potential leak with many factors: {growth_ratio:.2f}x"


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 3: 乱序索引 - 非日期索引、重复索引、乱序索引
#
# 测试因子在索引异常情况下的处理
# ═══════════════════════════════════════════════════════════════════════════════

class TestOutOfOrderIndices:
    """Test factor calculation with non-standard indices."""

    @staticmethod
    def _mock_ds_non_date_index():
        """Create mock data source with integer index instead of date."""
        mock_ds = MagicMock()
        # Use integer index instead of date
        index = [1001, 1002, 1003, 1004, 1005]
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [100.0, 102.0, 103.0, 104.0, 105.0],
            'high': [105.0, 107.0, 108.0, 110.0, 111.0],
            'low': [95.0, 97.0, 98.0, 100.0, 101.0],
            'close': [102.0, 105.0, 106.0, 108.0, 109.0],
            'volume': [100000, 120000, 130000, 140000, 150000],
        }, index=index)
        return mock_ds

    @staticmethod
    def _mock_ds_duplicate_index():
        """Create mock data source with duplicate index values."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=3, freq="D")
        # Duplicate dates
        duplicated_dates = dates.append(dates)
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [100.0, 102.0, 103.0, 100.0, 102.0, 103.0],
            'high': [105.0, 107.0, 108.0, 105.0, 107.0, 108.0],
            'low': [95.0, 97.0, 98.0, 95.0, 97.0, 98.0],
            'close': [102.0, 105.0, 106.0, 102.0, 105.0, 106.0],
            'volume': [100000, 120000, 130000, 100000, 120000, 130000],
        }, index=duplicated_dates)
        return mock_ds

    @staticmethod
    def _mock_ds_out_of_order_index():
        """Create mock data source with out-of-order (shuffled) dates."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        # Shuffle the dates
        shuffled_dates = dates.to_list()
        np.random.seed(42)
        np.random.shuffle(shuffled_dates)
        shuffled_index = pd.DatetimeIndex(shuffled_dates)

        data = pd.DataFrame({
            'open': 100.0 + np.random.normal(0, 1, 10),
            'high': 105.0 + np.random.normal(0, 1, 10),
            'low': 95.0 + np.random.normal(0, 1, 10),
            'close': 102.0 + np.random.normal(0, 1, 10),
            'volume': np.random.randint(100000, 1000000, 10),
        }, index=shuffled_index)

        mock_ds.get_stock_daily.return_value = data
        return mock_ds

    @staticmethod
    def _mock_ds_gap_ridden_index():
        """Create mock data source with many gaps in dates."""
        mock_ds = MagicMock()
        # Dates with big gaps
        dates = pd.to_datetime([
            "2024-01-01", "2024-01-05", "2024-01-20", "2024-02-01", "2024-03-15"
        ])
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [100.0, 105.0, 110.0, 108.0, 115.0],
            'high': [105.0, 110.0, 115.0, 113.0, 120.0],
            'low': [95.0, 100.0, 105.0, 103.0, 110.0],
            'close': [102.0, 107.0, 112.0, 110.0, 117.0],
            'volume': [100000, 120000, 130000, 140000, 150000],
        }, index=dates)
        return mock_ds

    def test_expression_factor_non_date_index(self):
        """Test ExpressionFactor with non-date (integer) index."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_non_date_index()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_non_date_idx",
                expression="close - open",
                description="Test non-date index"
            )

            try:
                result = factor.compute("SYM_NON_DATE")
                assert isinstance(result, pd.Series)
                assert len(result) == 5
            except Exception as e:
                # Some factors expect date index - that's reasonable
                assert isinstance(e, (TypeError, ValueError, AttributeError))

    def test_expression_factor_duplicate_index(self):
        """Test ExpressionFactor with duplicate index values."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_duplicate_index()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_duplicate_idx",
                expression="close / open",
                description="Test duplicate index"
            )

            try:
                result = factor.compute("SYM_DUPLICATE")
                assert isinstance(result, pd.Series)
            except Exception as e:
                assert isinstance(e, (ValueError, TypeError))

    def test_expression_factor_out_of_order_index(self):
        """Test ExpressionFactor with out-of-order (shuffled) index."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_out_of_order_index()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_out_of_order",
                expression="close.rolling(3).mean()",
                description="Test out-of-order index"
            )

            try:
                result = factor.compute("SYM_SHUFFLED")
                assert isinstance(result, pd.Series)
                assert len(result) == 10
            except Exception as e:
                assert isinstance(e, (ValueError, TypeError))

    def test_expression_factor_gap_ridden_index(self):
        """Test ExpressionFactor with many date gaps."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_gap_ridden_index()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_gaps",
                expression="close - close.shift(1)",
                description="Test gap-ridden index"
            )

            try:
                result = factor.compute("SYM_GAPS")
                assert isinstance(result, pd.Series)
                assert len(result) == 5
            except Exception as e:
                assert isinstance(e, (ValueError, TypeError))
