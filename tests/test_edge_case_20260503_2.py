"""
Edge Case Tests - 类型污染、缓存一致性、内存泄漏

测试角度选择:
    1. 类型污染 - 传入字符串而非数字列、混入 boolean 类型
    2. 缓存一致性 - 修改底层数据后缓存是否过期
    3. 内存泄漏 - 大循环调用后内存增长

运行方式:
    python -m pytest tests/test_edge_case_20260503_2.py -v
"""
import sys
import gc
import psutil
from unittest.mock import MagicMock, patch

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
# TEST 1: 类型污染 - 传入字符串而非数字列、混入 boolean 类型
#
# 测试因子在数据类型异常情况下的表现
# ═══════════════════════════════════════════════════════════════════════════════

class TestTypePollution:
    """Test factor calculation with type-polluted data (strings, booleans in numeric columns)."""

    @staticmethod
    def _mock_ds_string_pollution():
        """Create mock data source with string values in numeric columns."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [100.0, 101.0, "invalid", 103.0, 104.0, 105.0, "nan", 107.0, 108.0, 109.0],
            'high': [105.0, 106.0, 107.0, 108.0, 109.0, 110.0, 111.0, 112.0, 113.0, 114.0],
            'low': [95.0, 96.0, 97.0, 98.0, 99.0, 100.0, 101.0, 102.0, 103.0, 104.0],
            'close': [102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0, 109.0, 110.0, 111.0],
            'volume': [100000, 120000, 130000, 140000, 150000, 160000, 170000, 180000, 190000, 200000],
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_boolean_pollution():
        """Create mock data source with boolean values in numeric columns."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [100.0, 101.0, True, 103.0, 104.0, False, 106.0, 107.0, True, 109.0],
            'high': [105.0, 106.0, 107.0, 108.0, 109.0, 110.0, 111.0, 112.0, 113.0, 114.0],
            'low': [95.0, 96.0, 97.0, 98.0, 99.0, 100.0, 101.0, 102.0, 103.0, 104.0],
            'close': [102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0, 109.0, 110.0, 111.0],
            'volume': [100000, 120000, 130000, 140000, 150000, 160000, 170000, 180000, 190000, 200000],
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_mixed_type_pollution():
        """Create mock data source with mixed types in numeric columns."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [100.0, "101.0", 102.0, None, 104.0, pd.NaT, 106.0, 107.0, np.nan, 109.0],
            'high': [105.0, 106.0, 107.0, 108.0, 109.0, 110.0, 111.0, 112.0, 113.0, 114.0],
            'low': [95.0, 96.0, 97.0, 98.0, 99.0, 100.0, 101.0, 102.0, 103.0, 104.0],
            'close': [102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0, 109.0, 110.0, 111.0],
            'volume': [100000, 120000, 130000, 140000, 150000, 160000, 170000, 180000, 190000, 200000],
        }, index=dates)
        return mock_ds

    def test_expression_factor_with_string_pollution(self):
        """Test ExpressionFactor with string values in numeric columns."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_string_pollution()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_string_pollution",
                expression="close - open",
                description="Test factor with string pollution"
            )

            try:
                result = factor.compute("SYM_STRING_POLLUTION")
                assert isinstance(result, pd.Series)
                assert len(result) == 10
                # Should handle the invalid values gracefully (return NaN for affected rows)
            except Exception as e:
                pytest.fail(f"Factor should not crash with string pollution: {e}")

    def test_expression_factor_with_boolean_pollution(self):
        """Test ExpressionFactor with boolean values in numeric columns."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_boolean_pollution()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_boolean_pollution",
                expression="close / open",
                description="Test factor with boolean pollution"
            )

            try:
                result = factor.compute("SYM_BOOLEAN_POLLUTION")
                assert isinstance(result, pd.Series)
                assert len(result) == 10
                # Boolean values (True=1, False=0) might cause issues - check for inf
                valid_result = result.dropna()
                assert not np.any(np.isinf(valid_result))
            except Exception as e:
                pytest.fail(f"Factor should not crash with boolean pollution: {e}")

    def test_expression_factor_with_mixed_type_pollution(self):
        """Test ExpressionFactor with mixed type pollution."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_mixed_type_pollution()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_mixed_type_pollution",
                expression="(close - open) / volume",
                description="Test factor with mixed type pollution"
            )

            try:
                result = factor.compute("SYM_MIXED_TYPE_POLLUTION")
                assert isinstance(result, pd.Series)
                assert len(result) == 10
            except Exception as e:
                pytest.fail(f"Factor should not crash with mixed type pollution: {e}")


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 2: 缓存一致性 - 修改底层数据后缓存是否过期
#
# 测试缓存机制在数据源修改后的一致性
# ═══════════════════════════════════════════════════════════════════════════════

class TestCacheConsistency:
    """Test cache consistency after underlying data modifications."""

    @staticmethod
    def _create_mock_ds_with_updatable_data():
        """Create a mock data source with updatable data."""
        mock_ds = MagicMock()

        # Initial data
        initial_dates = pd.date_range("2024-01-01", periods=5, freq="D")
        initial_data = pd.DataFrame({
            'open': [100.0, 101.0, 102.0, 103.0, 104.0],
            'high': [105.0, 106.0, 107.0, 108.0, 109.0],
            'low': [95.0, 96.0, 97.0, 98.0, 99.0],
            'close': [102.0, 103.0, 104.0, 105.0, 106.0],
            'volume': [100000, 120000, 130000, 140000, 150000],
        }, index=initial_dates)

        mock_ds.data = initial_data.copy()
        mock_ds.get_stock_daily.side_effect = lambda *args, **kwargs: mock_ds.data

        return mock_ds

    def test_cache_consistency_after_data_modification(self):
        """Test that cache invalidates properly when underlying data changes."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._create_mock_ds_with_updatable_data()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_cache_consistency",
                expression="close.mean()",
                description="Test factor cache consistency"
            )

            # First computation
            result1 = factor.compute("SYM_CACHE_TEST")
            mean1 = result1.iloc[-1] if not result1.empty else np.nan

            # Modify the underlying data
            mock_ds.data.loc[:, 'close'] = mock_ds.data['close'] * 2

            # Second computation - should get different result if cache invalidated
            result2 = factor.compute("SYM_CACHE_TEST")
            mean2 = result2.iloc[-1] if not result2.empty else np.nan

            # Check that results are different
            assert not np.isclose(mean1, mean2, rtol=1e-5), (
                f"Cache should invalidate after data modification. "
                f"First mean: {mean1}, Second mean: {mean2}"
            )


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 3: 内存泄漏 - 大循环调用后内存增长
#
# 测试因子计算在大量重复调用后的内存使用
# ═══════════════════════════════════════════════════════════════════════════════

class TestMemoryLeak:
    """Test for memory leaks after repeated factor computations."""

    @staticmethod
    def _get_memory_usage():
        """Get current process memory usage in MB."""
        process = psutil.Process()
        return process.memory_info().rss / (1024 * 1024)  # RSS in MB

    @staticmethod
    def _mock_ds_for_memory_test():
        """Create mock data source for memory test."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': np.random.normal(100, 5, 100),
            'high': np.random.normal(105, 5, 100),
            'low': np.random.normal(95, 5, 100),
            'close': np.random.normal(100, 5, 100),
            'volume': np.random.randint(100000, 1000000, 100),
        }, index=dates)
        return mock_ds

    def test_memory_leak_after_repeated_computations(self):
        """Test memory usage after many repeated factor computations."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_for_memory_test()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_memory_leak",
                expression="close.rolling(window=20).mean() - close.rolling(window=60).mean()",
                description="Test factor for memory leak"
            )

            # Run garbage collector and get initial memory
            gc.collect()
            initial_memory = self._get_memory_usage()

            # Run many computations
            num_iterations = 100
            for i in range(num_iterations):
                _ = factor.compute(f"SYM_MEM_TEST_{i}")
                if i % 20 == 0:
                    gc.collect()

            # Run garbage collector again and get final memory
            gc.collect()
            final_memory = self._get_memory_usage()

            memory_increase = final_memory - initial_memory
            print(f"Memory usage - Initial: {initial_memory:.2f} MB, Final: {final_memory:.2f} MB, Increase: {memory_increase:.2f} MB")

            # Allow some reasonable growth (less than 50 MB)
            assert memory_increase < 50, (
                f"Possible memory leak detected: memory increased by {memory_increase:.2f} MB "
                f"after {num_iterations} iterations"
            )

    def test_memory_leak_with_large_data(self):
        """Test memory usage with large datasets and repeated computations."""
        from analysis_v2.factors.base import ExpressionFactor

        # Create larger dataset
        mock_ds = MagicMock()
        dates = pd.date_range("2020-01-01", periods=1000, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': np.random.normal(100, 5, 1000),
            'high': np.random.normal(105, 5, 1000),
            'low': np.random.normal(95, 5, 1000),
            'close': np.random.normal(100, 5, 1000),
            'volume': np.random.randint(100000, 1000000, 1000),
        }, index=dates)

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_memory_leak_large",
                expression="(close - close.shift(1)) / close.shift(1)",
                description="Test factor with large data"
            )

            # Initial memory
            gc.collect()
            initial_memory = self._get_memory_usage()

            # Run computations
            for i in range(50):
                _ = factor.compute(f"SYM_LARGE_MEM_{i}")

            # Final memory
            gc.collect()
            final_memory = self._get_memory_usage()

            memory_increase = final_memory - initial_memory
            print(f"Large data test - Initial: {initial_memory:.2f} MB, Final: {final_memory:.2f} MB, Increase: {memory_increase:.2f} MB")

            # Allow reasonable growth
            assert memory_increase < 100, (
                f"Possible memory leak with large data: memory increased by {memory_increase:.2f} MB"
            )
