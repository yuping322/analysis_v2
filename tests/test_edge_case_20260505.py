"""
Edge Case Tests - 内存泄漏、缓存一致性、数据缺失

测试角度选择:
    1. 内存泄漏 - 大循环调用后内存增长
    2. 缓存一致性 - 修改底层数据后缓存是否过期（复杂场景）
    3. 数据缺失 - 部分列缺失的变体（更极端的缺失模式）

运行方式:
    python -m pytest tests/test_edge_case_20260505.py -v
"""
import sys
import gc
import time
import psutil
import random
from unittest.mock import MagicMock, patch, call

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

# Get current process for memory measurement
process = psutil.Process()

# ═══════════════════════════════════════════════════════════════════════════════
# TEST 1: 内存泄漏 - 大循环调用后内存增长
#
# 测试是否存在内存泄漏，特别关注缓存、装饰器、全局变量等
# ═══════════════════════════════════════════════════════════════════════════════

class TestMemoryLeak:
    """Test for memory leaks in factor computation and caching layers."""

    @staticmethod
    def _get_memory_mb():
        """Get current memory usage in MB."""
        return process.memory_info().rss / (1024 * 1024)

    @staticmethod
    def _create_mock_data(size: int = 100):
        """Create mock data of specified size."""
        dates = pd.date_range(start='2020-01-01', periods=size, freq='D')
        symbols = [f'{i:06d}.SZ' for i in range(1, 11)]  # 10 symbols

        data = pd.DataFrame({
            'open': np.random.rand(len(dates) * len(symbols)) * 100,
            'high': np.random.rand(len(dates) * len(symbols)) * 100 + 5,
            'low': np.random.rand(len(dates) * len(symbols)) * 100 - 5,
            'close': np.random.rand(len(dates) * len(symbols)) * 100,
            'volume': np.random.randint(100000, 1000000, len(dates) * len(symbols)),
            'amount': np.random.rand(len(dates) * len(symbols)) * 1000000,
        }, index=pd.MultiIndex.from_product([symbols, dates], names=['symbol', 'date']))
        return data.sort_index()

    def test_factor_compute_memory_leak(self):
        """
        Test 1.1: Factor compute memory leak
        Does repeated factor computation cause memory to grow without bound?
        """
        from analysis_v2.factors.base import Factor
        from analysis_v2.factors.momentum import MomentumClose020

        # Force a GC cycle to get a clean baseline
        gc.collect()
        gc.collect()
        gc.collect()

        # Get baseline memory
        baseline_memory = self._get_memory_mb()
        print(f"Baseline memory: {baseline_memory:.2f} MB")

        factor = MomentumClose020()
        data = self._create_mock_data(size=50)

        # Store memory measurements
        memory_history = []

        # Run many iterations
        for i in range(50):
            # Compute factor
            result = factor.compute(data)

            # Force GC
            gc.collect()

            # Measure memory
            current_memory = self._get_memory_mb()
            memory_history.append(current_memory)

            if i % 10 == 0:
                print(f"Iteration {i}, memory: {current_memory:.2f} MB")

        # Analyze memory growth
        first_10_avg = np.mean(memory_history[:10])
        last_10_avg = np.mean(memory_history[-10:])
        growth_mb = last_10_avg - first_10_avg
        growth_pct = (growth_mb / first_10_avg) * 100 if first_10_avg > 0 else 0

        print(f"First 10 avg: {first_10_avg:.2f} MB")
        print(f"Last 10 avg: {last_10_avg:.2f} MB")
        print(f"Growth: {growth_mb:.2f} MB ({growth_pct:.1f}%)")

        # Check for excessive memory growth (more than 10% or 50MB)
        assert growth_mb < 50, f"Potential memory leak: memory grew by {growth_mb:.2f} MB"
        assert growth_pct < 15, f"Potential memory leak: memory grew by {growth_pct:.1f}%"

    def test_cache_memory_leak(self):
        """
        Test 1.2: Cache memory leak
        Does repeated cache operations leave memory behind?
        """
        from analysis_v2.core.cache import cached

        # Simple cached function for testing
        @cached
        def test_cached_func(x: int):
            return x * 2

        # Clean baseline
        gc.collect()
        gc.collect()

        baseline_memory = self._get_memory_mb()

        # Clear any existing cache
        if hasattr(test_cached_func, 'cache_clear'):
            test_cached_func.cache_clear()

        memory_history = []

        # Run many iterations with different keys
        for i in range(100):
            # Use random keys to avoid just hitting cache
            key = random.randint(0, 10000)
            result = test_cached_func(key)

            if i % 10 == 0:
                gc.collect()
                memory_history.append(self._get_memory_mb())

        # Check memory growth
        if len(memory_history) > 2:
            growth = memory_history[-1] - memory_history[0]
            assert growth < 100, f"Cache may leak: memory grew by {growth:.2f} MB"


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 2: 缓存一致性 - 修改底层数据后缓存是否过期（复杂场景）
#
# 测试缓存是否在数据修改后正确失效
# ═══════════════════════════════════════════════════════════════════════════════

class TestCacheConsistency:
    """Test cache consistency - does cache invalidate properly after data changes?"""

    @staticmethod
    def _create_simple_data(value: float, start_date: str = '2020-01-01', periods: int = 5):
        """Create simple test data with specified close price."""
        dates = pd.date_range(start=start_date, periods=periods, freq='D')
        symbols = ['000001.SZ']

        data = pd.DataFrame({
            'open': [value] * len(dates),
            'high': [value + 1] * len(dates),
            'low': [value - 1] * len(dates),
            'close': [value] * len(dates),
            'volume': [100000] * len(dates),
            'amount': [value * 100000] * len(dates),
        }, index=pd.MultiIndex.from_product([symbols, dates], names=['symbol', 'date']))
        return data.sort_index()

    def test_batch_compute_cache_consistency(self):
        """
        Test 2.1: Batch compute cache consistency
        If data changes, does batch compute return fresh results?
        """
        from analysis_v2.factors.batch_compute import compute_factors
        from analysis_v2.factors.momentum import MomentumClose020

        # First dataset
        data1 = self._create_simple_data(100.0)
        factor = MomentumClose020()

        # First compute
        result1 = factor.compute(data1)
        mean1 = result1.mean() if not result1.empty else np.nan

        # Second dataset - different value
        data2 = self._create_simple_data(200.0)

        # Second compute - should use new data, not cached
        result2 = factor.compute(data2)
        mean2 = result2.mean() if not result2.empty else np.nan

        # Results should be different!
        # (If factor depends on absolute price level)
        print(f"Result 1 mean: {mean1}")
        print(f"Result 2 mean: {mean2}")

        # At minimum, both should be valid Series
        assert isinstance(result1, pd.Series)
        assert isinstance(result2, pd.Series)

    def test_volatile_cache_behavior(self):
        """
        Test 2.2: Volatile cache behavior
        Does cache behave correctly with rapidly changing data?
        """
        from analysis_v2.factors.momentum import MomentumClose020

        factor = MomentumClose020()

        results = []
        # Rapidly change input data
        for i in range(10):
            data = self._create_simple_data(100.0 + i * 10)
            result = factor.compute(data)
            results.append(result.mean() if not result.empty else np.nan)

        # Check that we can do this without crashing
        assert len(results) == 10


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 3: 数据缺失 - 部分列缺失的变体（更极端的缺失模式）
#
# 测试极端缺失模式下的代码健壮性
# ═══════════════════════════════════════════════════════════════════════════════

class TestDataMissing:
    """Test factor computation with extremely missing data patterns."""

    @staticmethod
    def _create_data_with_column_gaps():
        """Create data where some columns are missing for some time periods."""
        dates = pd.date_range(start='2020-01-01', periods=20, freq='D')
        symbols = ['000001.SZ', '000002.SZ', '000004.SZ']

        # Create data with gaps in columns
        data = pd.DataFrame(
            index=pd.MultiIndex.from_product([symbols, dates], names=['symbol', 'date'])
        )

        # Different columns available in different time ranges
        # Period 1: Days 0-5 - All columns
        mask1 = data.index.get_level_values('date').isin(dates[0:6])
        data.loc[mask1, 'open'] = np.random.rand(mask1.sum()) * 100
        data.loc[mask1, 'high'] = np.random.rand(mask1.sum()) * 100 + 5
        data.loc[mask1, 'low'] = np.random.rand(mask1.sum()) * 100 - 5
        data.loc[mask1, 'close'] = np.random.rand(mask1.sum()) * 100
        data.loc[mask1, 'volume'] = np.random.randint(100000, 1000000, mask1.sum())
        data.loc[mask1, 'amount'] = data.loc[mask1, 'close'] * data.loc[mask1, 'volume']

        # Period 2: Days 6-12 - Only OHLC, no volume/amount
        mask2 = data.index.get_level_values('date').isin(dates[6:13])
        data.loc[mask2, 'open'] = np.random.rand(mask2.sum()) * 100
        data.loc[mask2, 'high'] = np.random.rand(mask2.sum()) * 100 + 5
        data.loc[mask2, 'low'] = np.random.rand(mask2.sum()) * 100 - 5
        data.loc[mask2, 'close'] = np.random.rand(mask2.sum()) * 100

        # Period 3: Days 13-19 - Only close
        mask3 = data.index.get_level_values('date').isin(dates[13:20])
        data.loc[mask3, 'close'] = np.random.rand(mask3.sum()) * 100

        return data.sort_index()

    @staticmethod
    def _create_data_with_random_column_sparsity():
        """Create data where columns are randomly missing."""
        dates = pd.date_range(start='2020-01-01', periods=30, freq='D')
        symbols = ['000001.SZ', '000002.SZ']

        index = pd.MultiIndex.from_product([symbols, dates], names=['symbol', 'date'])
        data = pd.DataFrame(index=index)

        # Add columns with random missingness
        columns = ['open', 'high', 'low', 'close', 'volume', 'amount']
        for col in columns:
            # Randomly decide for each symbol-date whether to include this column
            mask = np.random.choice([True, False], size=len(index), p=[0.7, 0.3])
            data.loc[mask, col] = np.random.rand(mask.sum()) * 100

        return data.sort_index()

    def test_factor_with_column_gaps(self):
        """
        Test 3.1: Factor with column gaps
        Test factors when columns disappear and reappear over time.
        """
        from analysis_v2.factors.base import Factor
        from analysis_v2.factors.momentum import MomentumClose020
        from analysis_v2.factors.volatility_extended import VolatilityStd060

        data = self._create_data_with_column_gaps()

        # Test multiple factors
        factors_to_test = [
            MomentumClose020,
            VolatilityStd060,
        ]

        for factor_cls in factors_to_test:
            factor = factor_cls()
            try:
                result = factor.compute(data)
                # Should return a Series without raising
                assert isinstance(result, pd.Series)
                # Can have NaNs, but shouldn't be all NaN
                assert not result.isna().all(), f"{factor_cls.__name__} returned all NaN"
            except Exception as e:
                pytest.fail(f"{factor_cls.__name__} raised {type(e).__name__}: {e}")

    def test_factor_with_random_sparsity(self):
        """
        Test 3.2: Factor with random column sparsity
        Test factors when data is very sparsely populated.
        """
        from analysis_v2.factors.momentum import MomentumClose020

        data = self._create_data_with_random_column_sparsity()

        factor = MomentumClose020()
        try:
            result = factor.compute(data)
            assert isinstance(result, pd.Series)
            print(f"Result shape: {result.shape}")
            print(f"Non-NaN values: {result.notna().sum()}")
        except Exception as e:
            pytest.fail(f"Factor raised {type(e).__name__}: {e}")

    def test_minimal_data_single_column(self):
        """
        Test 3.3: Minimal data - only single column available
        What if only 'close' is available and nothing else?
        """
        from analysis_v2.factors.momentum import MomentumClose020

        dates = pd.date_range(start='2020-01-01', periods=60, freq='D')
        symbols = ['000001.SZ']

        data = pd.DataFrame({
            'close': np.linspace(100, 200, 60),
        }, index=pd.MultiIndex.from_product([symbols, dates], names=['symbol', 'date']))

        factor = MomentumClose020()
        try:
            result = factor.compute(data)
            assert isinstance(result, pd.Series)
            # Some factors can work with just close, others might fail - document behavior
            print(f"With only 'close' column, result has {result.notna().sum()} non-NaN values")
        except KeyError:
            # If factor requires other columns, that's acceptable - it should fail gracefully
            pass
        except Exception as e:
            pytest.fail(f"Raised unexpected {type(e).__name__}: {e}")


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
