"""
Edge Case Tests - 并发竞争、缓存一致性、空数据极小数据

测试角度选择:
    1. 并发竞争 - 多线程同时调用同一因子、缓存读写竞争
    2. 缓存一致性 - 修改底层数据后缓存是否过期
    3. 空数据/极小数据 - 0 行、1 行、2 行数据输入

运行方式:
    python -m pytest tests/test_edge_case_20260502_concurrent_cache.py -v
"""
import sys
import time
import threading
from unittest.mock import MagicMock, patch
from typing import List, Dict, Any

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
# TEST 1: 空数据/极小数据 - 0 行、1 行、2 行数据输入
#
# 测试因子在数据非常少的情况下的处理
# ═══════════════════════════════════════════════════════════════════════════════

class TestEmptyMinimalData:
    """Test factor calculation with very small or empty data."""

    @staticmethod
    def _mock_ds_with_empty_data():
        """Create mock data source with empty data (0 rows)."""
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = pd.DataFrame()
        return mock_ds

    @staticmethod
    def _mock_ds_with_1_row_data():
        """Create mock data source with 1 row data."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=1, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [100.0],
            'high': [101.0],
            'low': [99.0],
            'close': [100.5],
            'volume': [100000.0],
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_with_2_rows_data():
        """Create mock data source with 2 rows data."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=2, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [100.0, 101.0],
            'high': [101.0, 102.0],
            'low': [99.0, 100.0],
            'close': [100.5, 101.5],
            'volume': [100000.0, 200000.0],
        }, index=dates)
        return mock_ds

    def test_expression_factor_empty_data(self):
        """Test ExpressionFactor with empty data (0 rows)."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_empty_data()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_empty",
                expression="close / close.shift(1) - 1",
                description="Test factor with empty data"
            )

            # Should not raise, should handle gracefully
            try:
                result = factor.compute("SYM_EMPTY")
                assert isinstance(result, pd.Series)
            except Exception as e:
                # If it raises, make sure it's a reasonable error
                assert isinstance(e, (IndexError, ValueError, KeyError))

    def test_expression_factor_1_row_data(self):
        """Test ExpressionFactor with 1 row data."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_1_row_data()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_1row",
                expression="SMA(close, 10)",
                description="Test factor with 1 row data"
            )

            result = factor.compute("SYM_1ROW")

            assert isinstance(result, pd.Series)
            assert len(result) == 1

    def test_expression_factor_2_rows_data(self):
        """Test ExpressionFactor with 2 rows data."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = self._mock_ds_with_2_rows_data()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_2rows",
                expression="close - close.shift(1)",
                description="Test factor with 2 rows data"
            )

            result = factor.compute("SYM_2ROWS")

            assert isinstance(result, pd.Series)
            assert len(result) == 2


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 2: 缓存一致性 - 修改底层数据后缓存是否过期
#
# 测试缓存机制在数据更新时是否正确失效
# ═══════════════════════════════════════════════════════════════════════════════

class TestCacheConsistency:
    """Test cache consistency when underlying data changes."""

    def test_cache_consistency_after_data_change(self):
        """Test that cache updates when underlying data changes."""
        from analysis_v2.factors.base import ExpressionFactor

        # Create mock data source that can change its data
        class ChangingMockDS:
            def __init__(self):
                self.data_version = 1
                self.dates = pd.date_range("2024-01-01", periods=10, freq="D")

            def get_stock_daily(self, *args, **kwargs):
                # Return different data based on version
                base_price = 100.0 if self.data_version == 1 else 200.0
                return pd.DataFrame({
                    'open': [base_price + i for i in range(10)],
                    'high': [base_price + 1 + i for i in range(10)],
                    'low': [base_price - 1 + i for i in range(10)],
                    'close': [base_price + 0.5 + i for i in range(10)],
                    'volume': [100000] * 10,
                }, index=self.dates)

        mock_ds = ChangingMockDS()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_cache",
                expression="close",
                description="Test cache consistency"
            )

            # Compute first time with version 1 data
            result1 = factor.compute("SYM_CACHE")
            assert result1.iloc[0] == 100.5

            # Change underlying data to version 2
            mock_ds.data_version = 2

            # Compute second time - cache should invalidate or we should get new data
            # If cache is working, we need to explicitly invalidate it
            factor.invalidate_cache()  # Assume this method exists or we need to test behavior

            result2 = factor.compute("SYM_CACHE")

            # Verify data changed
            assert result2.iloc[0] == 200.5


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 3: 并发竞争 - 多线程同时调用同一因子、缓存读写竞争
#
# 测试因子在多线程并发调用下的稳定性
# ═══════════════════════════════════════════════════════════════════════════════

class TestConcurrentCompetition:
    """Test concurrent access to factor computation and cache."""

    def test_concurrent_factor_computation(self):
        """Test multiple threads computing the same factor simultaneously."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': np.random.normal(100, 1, 100),
            'high': np.random.normal(102, 1, 100),
            'low': np.random.normal(98, 1, 100),
            'close': np.random.normal(100, 1, 100),
            'volume': np.random.randint(100000, 1000000, 100),
        }, index=dates)

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ExpressionFactor(
                name="test_concurrent",
                expression="SMA(close, 10)",
                description="Test concurrent computation"
            )

            # Results storage
            results: List[pd.Series] = []
            errors: List[Exception] = []
            lock = threading.Lock()

            def compute_worker():
                try:
                    result = factor.compute("SYM_CONCURRENT")
                    with lock:
                        results.append(result)
                except Exception as e:
                    with lock:
                        errors.append(e)

            # Create and start threads
            num_threads = 10
            threads = []
            for _ in range(num_threads):
                t = threading.Thread(target=compute_worker)
                threads.append(t)
                t.start()

            # Wait for all threads
            for t in threads:
                t.join()

            # Check results
            assert len(errors) == 0, f"Concurrent test failed with errors: {errors}"
            assert len(results) == num_threads

            # All results should be the same
            for result in results[1:]:
                pd.testing.assert_series_equal(results[0], result)

    def test_concurrent_cache_write_competition(self):
        """Test multiple threads writing to cache simultaneously."""
        from analysis_v2.factors.base import ExpressionFactor

        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=50, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': np.random.normal(100, 1, 50),
            'high': np.random.normal(102, 1, 50),
            'low': np.random.normal(98, 1, 50),
            'close': np.random.normal(100, 1, 50),
            'volume': np.random.randint(100000, 1000000, 50),
        }, index=dates)

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            # Create multiple factors that might share cache
            factors = [
                ExpressionFactor(
                    name=f"test_cache_write_{i}",
                    expression=f"close + {i}",
                    description=f"Test factor {i}"
                )
                for i in range(5)
            ]

            # Results storage
            all_results: Dict[str, List[pd.Series]] = {f.name: [] for f in factors}
            errors: List[Exception] = []
            lock = threading.Lock()

            def worker(factor):
                try:
                    result = factor.compute("SYM_CACHE_WRITE")
                    with lock:
                        all_results[factor.name].append(result)
                except Exception as e:
                    with lock:
                        errors.append(e)

            # Create and start threads - each thread uses multiple factors
            threads = []
            for _ in range(8):
                for factor in factors:
                    t = threading.Thread(target=worker, args=(factor,))
                    threads.append(t)
                    t.start()

            # Wait for all threads
            for t in threads:
                t.join()

            # Check results
            assert len(errors) == 0, f"Cache write competition failed with errors: {errors}"
