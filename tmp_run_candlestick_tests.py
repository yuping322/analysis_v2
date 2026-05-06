#!/usr/bin/env python3
"""
直接运行蜡烛图信号刁钻测试的脚本
"""
import sys
import traceback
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

# Import our target modules
from analysis_v2.signals.candlestick import DojiSignal, HammerSignal


def run_test(name, test_func):
    """Run a single test and report result."""
    print(f"\n{'='*60}")
    print(f"TEST: {name}")
    print(f"{'='*60}")
    try:
        test_func()
        print("✅ PASSED")
        return True
    except Exception as e:
        print(f"❌ FAILED: {type(e).__name__}: {e}")
        traceback.print_exc()
        return False


def _mock_ds_all_prices_equal():
    """Create mock data source where OHLC are all equal for every day."""
    mock_ds = MagicMock()
    dates = pd.date_range("2024-01-01", periods=20, freq="D")
    mock_ds.get_stock_daily.return_value = pd.DataFrame({
        'open': [100.0] * 20,
        'high': [100.0] * 20,
        'low': [100.0] * 20,
        'close': [100.0] * 20,
        'volume': [100000] * 20,
    }, index=dates)
    return mock_ds


def _mock_ds_some_zero_amplitude():
    """Create mock data source with some days having zero amplitude."""
    mock_ds = MagicMock()
    dates = pd.date_range("2024-01-01", periods=20, freq="D")
    opens = [100.0 + i for i in range(20)]
    highs = [105.0 + i for i in range(20)]
    lows = [95.0 + i for i in range(20)]
    closes = [102.0 + i for i in range(20)]
    for i in range(5, 11):
        opens[i] = 100.0
        highs[i] = 100.0
        lows[i] = 100.0
        closes[i] = 100.0
    mock_ds.get_stock_daily.return_value = pd.DataFrame({
        'open': opens,
        'high': highs,
        'low': lows,
        'close': closes,
        'volume': [100000] * 20,
    }, index=dates)
    return mock_ds


def _mock_ds_tiny_prices():
    """Create mock data source with very small prices (~1e-308)."""
    mock_ds = MagicMock()
    dates = pd.date_range("2024-01-01", periods=20, freq="D")
    rng = np.random.RandomState(42)
    base_price = 1e-308
    mock_ds.get_stock_daily.return_value = pd.DataFrame({
        'open': base_price * (1 + rng.normal(0, 0.01, 20)),
        'high': base_price * (1.01 + rng.normal(0, 0.01, 20)),
        'low': base_price * (0.99 + rng.normal(0, 0.01, 20)),
        'close': base_price * (1 + rng.normal(0, 0.01, 20)),
        'volume': rng.randint(100000, 1000000, 20),
    }, index=dates)
    return mock_ds


def _mock_ds_missing_high_midway():
    """Create mock data source where 'high' column disappears after day 10."""
    mock_ds = MagicMock()
    dates = pd.date_range("2024-01-01", periods=20, freq="D")
    rng = np.random.RandomState(42)

    df = pd.DataFrame({
        'open': 100.0 + rng.normal(0, 1, 20),
        'high': 105.0 + rng.normal(0, 1, 20),
        'low': 95.0 + rng.normal(0, 1, 20),
        'close': 102.0 + rng.normal(0, 1, 20),
        'volume': rng.randint(100000, 1000000, 20),
    }, index=dates)

    df_part1 = df.iloc[:10].copy()
    df_part2 = df.iloc[10:].drop('high', axis=1).copy()
    df_result = pd.concat([df_part1, df_part2], axis=0)

    mock_ds.get_stock_daily.return_value = df_result
    return mock_ds


def test_doji_signal_zero_amplitude():
    """Test DojiSignal when amplitude is zero."""
    mock_ds = _mock_ds_all_prices_equal()
    signal = DojiSignal(data_source=mock_ds)
    result = signal.detect("SYM_ZERO_AMP")
    assert isinstance(result, pd.DataFrame)
    print(f"Result shape: {result.shape}")


def test_doji_signal_some_zero_amplitude():
    """Test DojiSignal when some days have zero amplitude."""
    mock_ds = _mock_ds_some_zero_amplitude()
    signal = DojiSignal(data_source=mock_ds)
    result = signal.detect("SYM_SOME_ZERO_AMP")
    assert isinstance(result, pd.DataFrame)
    print(f"Result shape: {result.shape}")


def test_hammer_signal_zero_amplitude():
    """Test HammerSignal when amplitude is zero."""
    mock_ds = _mock_ds_all_prices_equal()
    signal = HammerSignal(data_source=mock_ds)
    result = signal.detect("SYM_HAMMER_ZERO_AMP")
    assert isinstance(result, pd.DataFrame)
    print(f"Result shape: {result.shape}")


def test_doji_signal_tiny_prices():
    """Test DojiSignal with very small prices."""
    mock_ds = _mock_ds_tiny_prices()
    signal = DojiSignal(data_source=mock_ds)
    result = signal.detect("SYM_TINY_PRICES")
    assert isinstance(result, pd.DataFrame)
    print(f"Result shape: {result.shape}")
    if not result.empty:
        assert not np.any(np.isinf(result['strength']))
        assert not np.any(np.isnan(result['strength']))


def test_hammer_signal_tiny_prices():
    """Test HammerSignal with very small prices."""
    mock_ds = _mock_ds_tiny_prices()
    signal = HammerSignal(data_source=mock_ds)
    result = signal.detect("SYM_HAMMER_TINY")
    assert isinstance(result, pd.DataFrame)
    print(f"Result shape: {result.shape}")


def test_doji_signal_missing_high_midway():
    """Test DojiSignal when 'high' goes missing midway."""
    mock_ds = _mock_ds_missing_high_midway()
    signal = DojiSignal(data_source=mock_ds)
    try:
        result = signal.detect("SYM_MISSING_HIGH")
        assert isinstance(result, pd.DataFrame)
        print(f"Result shape: {result.shape}")
    except KeyError as e:
        print(f"Got expected KeyError: {e}")
        # This is acceptable - current code checks upfront


def main():
    """Run all tests."""
    print("="*60)
    print("CANDLESTICK EDGE CASE TESTS")
    print("="*60)

    tests = [
        ("DojiSignal zero amplitude", test_doji_signal_zero_amplitude),
        ("DojiSignal some zero amplitude", test_doji_signal_some_zero_amplitude),
        ("HammerSignal zero amplitude", test_hammer_signal_zero_amplitude),
        ("DojiSignal tiny prices", test_doji_signal_tiny_prices),
        ("HammerSignal tiny prices", test_hammer_signal_tiny_prices),
        ("DojiSignal missing high midway", test_doji_signal_missing_high_midway),
    ]

    results = []
    for name, func in tests:
        results.append(run_test(name, func))

    print("\n" + "="*60)
    print(f"Summary: {sum(results)}/{len(results)} tests passed")
    print("="*60)

    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
