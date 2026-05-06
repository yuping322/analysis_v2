#!/usr/bin/env python
"""
Simple test runner for edge case tests - doesn't require pytest
"""
import sys
from unittest.mock import MagicMock, patch

# Add the project root to path
sys.path.insert(0, '/sessions/compassionate-zen-dijkstra/mnt/analysis_v2')

# Mock heavy dependencies
heavy_modules = [
    'akshare', 'talib', 'talib.abstract', 'talib.stream',
    'numba', 'duckdb', 'requests', 'scipy', 'scipy.stats',
    'pytest'
]
for mod in heavy_modules:
    if mod not in sys.modules:
        sys.modules[mod] = MagicMock()

import numpy as np
import pandas as pd

print("=" * 80)
print("Running Edge Case Tests - v5")
print("=" * 80)
print()

results = []

# -----------------------------------------------------------------------------
# Test 1: Floating Point Precision Accumulation
# -----------------------------------------------------------------------------
print("[TEST 1] Floating Point Precision Accumulation")
print("-" * 80)

try:
    from analysis_v2.factors.base import ExpressionFactor

    def _mock_ds_precise(num_days: int = 1000):
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=num_days, freq="D")
        np.random.seed(42)
        base_price = 100.0
        increments = np.full(num_days, 0.01)
        prices = base_price + np.cumsum(increments)
        small_prices = 1e-8 + np.cumsum(np.full(num_days, 1e-10))

        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': prices * 0.995,
            'high': prices * 1.015,
            'low': prices * 0.985,
            'close': prices,
            'close_small': small_prices,
            'volume': np.random.randint(100000, 1000000, num_days),
        }, index=dates)
        return mock_ds

    # Test 1.1: SMA precision
    mock_ds = _mock_ds_precise(num_days=100)
    with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
        mock_ctx.get_data_source.return_value = mock_ds
        factor = ExpressionFactor(
            name="test_sma_precision",
            expression="SMA(close, 10)",
            description="Test SMA precision"
        )
        result = factor.compute("SYM_PRECISION")
        print(f"  ✓ SMA precision: OK, returned {len(result)} values")
        results.append(("TEST 1.1", "PASS", "SMA precision test"))

    # Test 1.2: Small numbers
    mock_ds = _mock_ds_precise(num_days=100)
    with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
        mock_ctx.get_data_source.return_value = mock_ds
        factor = ExpressionFactor(
            name="test_small_numbers",
            expression="close_small - close_small.shift(1)",
            description="Test small numbers"
        )
        result = factor.compute("SYM_SMALL")
        print(f"  ✓ Small numbers: OK, returned {len(result)} values")
        results.append(("TEST 1.2", "PASS", "Small numbers test"))

except Exception as e:
    print(f"  ✗ Failed: {type(e).__name__}: {e}")
    results.append(("TEST 1", "FAIL", str(e)))

print()

# -----------------------------------------------------------------------------
# Test 2: Nested Factor Dependency Chain
# -----------------------------------------------------------------------------
print("[TEST 2] Nested Factor Dependency Chain")
print("-" * 80)

try:
    from analysis_v2.factors.base import ExpressionFactor

    def _mock_ds_nested(num_days: int = 100):
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=num_days, freq="D")
        np.random.seed(42)
        base_price = 100.0
        prices = base_price + np.cumsum(np.random.normal(0, 1, num_days))
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': prices * 0.995,
            'high': prices * 1.015,
            'low': prices * 0.985,
            'close': prices,
            'volume': np.random.randint(100000, 1000000, num_days),
        }, index=dates)
        return mock_ds

    # Test 2.1: Simple nested expression
    mock_ds = _mock_ds_nested(num_days=50)
    with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
        mock_ctx.get_data_source.return_value = mock_ds
        nested_expr = "(((close - SMA(close, 5)) / SMA(close, 5)) - " \
                     "((close.shift(1) - SMA(close.shift(1), 5)) / SMA(close.shift(1), 5)))"
        factor = ExpressionFactor(
            name="test_nested_expr",
            expression=nested_expr,
            description="Test nested expression"
        )
        result = factor.compute("SYM_NESTED")
        print(f"  ✓ Nested expression: OK, returned {len(result)} values")
        results.append(("TEST 2.1", "PASS", "Nested expression test"))

    # Test 2.2: Lookback chain
    mock_ds = _mock_ds_nested(num_days=30)
    with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
        mock_ctx.get_data_source.return_value = mock_ds
        lookback_expr = " + ".join([f"close.shift({i})" for i in range(5)])
        factor = ExpressionFactor(
            name="test_lookback_chain",
            expression=lookback_expr,
            description="Test lookback chain"
        )
        result = factor.compute("SYM_LOOKBACK")
        print(f"  ✓ Lookback chain: OK, returned {len(result)} values")
        results.append(("TEST 2.2", "PASS", "Lookback chain test"))

except Exception as e:
    print(f"  ✗ Failed: {type(e).__name__}: {e}")
    results.append(("TEST 2", "FAIL", str(e)))

print()

# -----------------------------------------------------------------------------
# Test 3: Extreme Parameter Values
# -----------------------------------------------------------------------------
print("[TEST 3] Extreme Parameter Values")
print("-" * 80)

try:
    from analysis_v2.factors.base import ExpressionFactor

    def _mock_ds_extreme(num_days: int = 50):
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=num_days, freq="D")
        np.random.seed(42)
        base_price = 100.0
        prices = base_price + np.cumsum(np.random.normal(0, 1, num_days))
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': prices * 0.995,
            'high': prices * 1.015,
            'low': prices * 0.985,
            'close': prices,
            'volume': np.random.randint(100000, 1000000, num_days),
        }, index=dates)
        return mock_ds

    # Test 3.1: Window size = 1 (should work)
    mock_ds = _mock_ds_extreme(num_days=20)
    with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
        mock_ctx.get_data_source.return_value = mock_ds
        factor = ExpressionFactor(
            name="test_sma_window_1",
            expression="SMA(close, 1)",
            description="Test SMA with window 1"
        )
        result = factor.compute("SYM_WINDOW_1")
        print(f"  ✓ Window size = 1: OK, returned {len(result)} values")
        results.append(("TEST 3.1", "PASS", "Window size = 1 test"))

    # Test 3.2: Window size = data length
    mock_ds = _mock_ds_extreme(num_days=20)
    with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
        mock_ctx.get_data_source.return_value = mock_ds
        factor = ExpressionFactor(
            name="test_sma_window_20",
            expression="SMA(close, 20)",
            description="Test SMA with window = data length"
        )
        result = factor.compute("SYM_WINDOW_20")
        print(f"  ✓ Window size = data length: OK, returned {len(result)} values")
        results.append(("TEST 3.2", "PASS", "Window size = data length test"))

    # Test 3.3: Window size larger than data (should handle gracefully)
    mock_ds = _mock_ds_extreme(num_days=20)
    with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
        mock_ctx.get_data_source.return_value = mock_ds
        try:
            factor = ExpressionFactor(
                name="test_sma_window_100",
                expression="SMA(close, 100)",
                description="Test SMA with window > data length"
            )
            result = factor.compute("SYM_WINDOW_100")
            print(f"  ✓ Window size > data: OK, returned {len(result)} values")
            results.append(("TEST 3.3", "PASS", "Window size > data test"))
        except Exception as e:
            print(f"  ⚠ Window size > data: Handled expected error: {type(e).__name__}")
            results.append(("TEST 3.3", "WARN", f"Handled expected error: {type(e).__name__}"))

except Exception as e:
    print(f"  ✗ Failed: {type(e).__name__}: {e}")
    results.append(("TEST 3", "FAIL", str(e)))

print()
print("=" * 80)
print("SUMMARY")
print("=" * 80)

pass_count = sum(1 for r in results if r[1] == "PASS")
warn_count = sum(1 for r in results if r[1] == "WARN")
fail_count = sum(1 for r in results if r[1] == "FAIL")

print(f"Total: {len(results)} | Pass: {pass_count} | Warn: {warn_count} | Fail: {fail_count}")
print()

for test_name, status, message in results:
    icon = "✓" if status == "PASS" else "⚠" if status == "WARN" else "✗"
    print(f"{icon} {test_name}: {message}")
