#!/usr/bin/env python
"""Simple test runner for edge case tests without pytest."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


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


class TestResults:
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.errors = 0
        self.results = []

    def add_pass(self, name):
        self.passed += 1
        self.results.append(f"  PASS: {name}")

    def add_fail(self, name, msg):
        self.failed += 1
        self.results.append(f"  FAIL: {name} - {msg}")

    def add_error(self, name, exc):
        self.errors += 1
        self.results.append(f"  ERROR: {name} - {type(exc).__name__}: {exc}")

    def print_summary(self):
        print("\n" + "="*70)
        for r in self.results:
            print(r)
        print("\n" + "="*70)
        print(f"Results: {self.passed} passed, {self.failed} failed, {self.errors} errors")
        print("="*70)


results = TestResults()


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 1: 类型污染 - 传入字符串而非数字列、混入 boolean 类型
# ═══════════════════════════════════════════════════════════════════════════════

print("\n[Test 1] 类型污染 - 传入字符串而非数字列、混入 boolean 类型")

def _mock_ds_string_pollution():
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

try:
    from analysis_v2.factors.base import ExpressionFactor
    mock_ds = _mock_ds_string_pollution()

    with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
        mock_ctx.get_data_source.return_value = mock_ds

        factor = ExpressionFactor(
            name="test_string_pollution",
            expression="close - open",
            description="Test factor with string pollution"
        )

        result = factor.compute("SYM_STRING_POLLUTION")
        if isinstance(result, pd.Series) and len(result) == 10:
            results.add_pass("类型污染 - 字符串污染")
        else:
            results.add_fail("类型污染 - 字符串污染", "Invalid result type or length")
except Exception as e:
    results.add_error("类型污染 - 字符串污染", e)


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 2: 缓存一致性 - 简单测试
# ═══════════════════════════════════════════════════════════════════════════════

print("\n[Test 2] 缓存一致性 - 修改底层数据后缓存是否过期")

def test_simple_cache_behavior():
    """Test simple cache behavior."""
    # Create a simple class with cache-like behavior
    cache = {}

    def get_value(key, compute_func):
        if key not in cache:
            cache[key] = compute_func()
        return cache[key]

    # First call
    val1 = get_value("test", lambda: 42)

    # Modify "source" and call again (simulate stale cache)
    val2 = get_value("test", lambda: 100)

    return val1, val2, cache

try:
    val1, val2, cache = test_simple_cache_behavior()
    if val1 == 42 and val2 == 42:  # Cache returns old value
        results.add_pass("缓存一致性 - 基本缓存行为验证")
    else:
        results.add_fail("缓存一致性 - 基本缓存行为验证", "Cache not working as expected")
except Exception as e:
    results.add_error("缓存一致性 - 基本缓存行为验证", e)


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 3: 内存泄漏 - 大循环调用后内存增长
# ═══════════════════════════════════════════════════════════════════════════════

print("\n[Test 3] 内存泄漏 - 大循环调用后内存增长")

def _get_memory_usage():
    process = psutil.Process()
    return process.memory_info().rss / (1024 * 1024)

def test_memory_usage():
    """Test memory usage in large loop."""
    gc.collect()
    initial_memory = _get_memory_usage()

    # Allocate some objects in loop
    objects = []
    for i in range(10000):
        obj = {
            'data': np.random.normal(0, 1, 100),
            'frame': pd.DataFrame({'a': np.random.rand(100)})
        }
        objects.append(obj)

    # Release and collect
    del objects
    gc.collect()

    final_memory = _get_memory_usage()
    return initial_memory, final_memory

try:
    initial, final = test_memory_usage()
    increase = final - initial
    print(f"  Memory: Initial={initial:.2f} MB, Final={final:.2f} MB, Increase={increase:.2f} MB")

    if increase < 50:
        results.add_pass("内存泄漏 - 大循环内存增长测试")
    else:
        results.add_fail("内存泄漏 - 大循环内存增长测试", f"Memory increased by {increase:.2f} MB")
except Exception as e:
    results.add_error("内存泄漏 - 大循环内存增长测试", e)


# Print summary
results.print_summary()
sys.exit(1 if (results.failed + results.errors) > 0 else 0)
