#!/usr/bin/env python3
"""Run division-by-zero edge case tests without pytest framework."""
from __future__ import annotations

import sys
import os
import traceback
import time
import types
import importlib.util

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ==============================================================================
# Setup: Patch imports so modules can load without akshare
# ==============================================================================

class FakeAkshare:
    def __getattr__(self, name):
        return FakeAkshare()
    def __call__(self, *args, **kwargs):
        return pd.DataFrame()

sys.modules['akshare'] = FakeAkshare()

# Create minimal package structure
def make_package(name, path):
    mod = types.ModuleType(name)
    mod.__path__ = [os.path.abspath(path)]
    mod.__file__ = os.path.abspath(path) + '/__init__.py'
    sys.modules[name] = mod
    return mod

# analysis_v2
av2 = make_package('analysis_v2', 'analysis_v2')

# analysis_v2.data
data_pkg = make_package('analysis_v2.data', 'analysis_v2/data')

# Mock get_ohlcv - returns empty DataFrame by default
class MockDataStore:
    def __init__(self):
        self._return_value = None

    def set_return(self, df):
        self._return_value = df

    def get_ohlcv(self, symbol, end_date=None, count=None, **kwargs):
        if self._return_value is not None:
            return self._return_value
        return pd.DataFrame()

    def reset(self):
        self._return_value = None

mock_store = MockDataStore()

def mock_get_ohlcv(symbol, end_date=None, count=None, **kwargs):
    return mock_store.get_ohlcv(symbol, end_date, count, **kwargs)

fetcher_mod = types.ModuleType('analysis_v2.data.fetcher')
fetcher_mod.get_ohlcv = mock_get_ohlcv
sys.modules['analysis_v2.data.fetcher'] = fetcher_mod

# analysis_v2.data.akshare_adapter
akshare_adapter = types.ModuleType('analysis_v2.data.akshare_adapter')
class FakeDataSource:
    def get_ohlcv(self, *args, **kwargs):
        return pd.DataFrame()
akshare_adapter.AKShareDataSource = FakeDataSource
sys.modules['analysis_v2.data.akshare_adapter'] = akshare_adapter

# analysis_v2.risk
risk_pkg = make_package('analysis_v2.risk', 'analysis_v2/risk')

# analysis_v2.signals
signals_pkg = make_package('analysis_v2.signals', 'analysis_v2/signals')

# analysis_v2.indicators
indicators_pkg = make_package('analysis_v2.indicators', 'analysis_v2/indicators')

# analysis_v2.core
core_pkg = make_package('analysis_v2.core', 'analysis_v2/core')

# ==============================================================================
# Load modules
# ==============================================================================

def load_module(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod

# Load drawdown
drawdown_mod = load_module('analysis_v2.risk.drawdown',
                           'analysis_v2/risk/drawdown.py')

# Load indicators (needed by signals)
indicators_mod = load_module('analysis_v2.indicators.indicators',
                              'analysis_v2/indicators/indicators.py')

# Load indicators __init__ that re-exports
def load_indicators_init():
    """Load the indicators __init__ that re-exports functions."""
    import importlib
    # We need to load the __init__.py which imports from indicators.py
    init_path = 'analysis_v2/indicators/__init__.py'
    spec = importlib.util.spec_from_file_location('analysis_v2.indicators', init_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules['analysis_v2.indicators'] = mod
    spec.loader.exec_module(mod)
    return mod

indicators_pkg = load_indicators_init()

# Load signals base
signals_base = load_module('analysis_v2.signals.base',
                           'analysis_v2/signals/base.py')

# Load individual signal modules
breakthrough_mod = load_module('analysis_v2.signals.breakthrough',
                                'analysis_v2/signals/breakthrough.py')
divergence_mod = load_module('analysis_v2.signals.divergence',
                              'analysis_v2/signals/divergence.py')
patterns_mod = load_module('analysis_v2.signals.patterns',
                            'analysis_v2/signals/patterns.py')
regime_mod = load_module('analysis_v2.signals.regime',
                          'analysis_v2/signals/regime.py')


# ==============================================================================
# Test helpers
# ==============================================================================

def make_ohlcv(n, zero_volume=False, zero_amplitude=False):
    """Create OHLCV DataFrame."""
    if n == 0:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    np.random.seed(42)
    close = np.cumprod(1 + np.random.randn(n) * 0.02) * 10.0
    if zero_amplitude:
        open_vals = [10.0] * n
        high_vals = [10.0] * n
        low_vals = [10.0] * n
        close_vals = [10.0] * n
    else:
        open_vals = close * 0.99
        high_vals = close * 1.01
        low_vals = close * 0.98
        close_vals = close
    vol = [0.0] * n if zero_volume else (np.abs(np.random.randn(n)) * 1e6 + 1e4)
    return pd.DataFrame({
        "open": open_vals, "high": high_vals,
        "low": low_vals, "close": close_vals,
        "volume": vol,
    }, index=dates)


# ==============================================================================
# Test runner
# ==============================================================================

class TestResult:
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.errors = 0
        self.details = []

    def add_pass(self, name):
        self.passed += 1
        self.details.append(("PASS", name))

    def add_fail(self, name, msg):
        self.failed += 1
        self.details.append(("FAIL", name, msg))

    def add_error(self, name, msg):
        self.errors += 1
        self.details.append(("ERROR", name, msg))

    def summary(self):
        total = self.passed + self.failed + self.errors
        lines = []
        lines.append(f"\n{'='*70}")
        lines.append(f"Results: {self.passed}/{total} passed, {self.failed} failed, {self.errors} errors")
        lines.append(f"{'='*70}\n")
        for entry in self.details:
            if entry[0] == "PASS":
                lines.append(f"  PASS  {entry[1]}")
            elif entry[0] == "FAIL":
                lines.append(f"  FAIL  {entry[1]}")
                if len(entry) > 2:
                    for line in entry[2].split('\n'):
                        lines.append(f"        {line}")
            else:
                lines.append(f"  ERROR {entry[1]}")
                if len(entry) > 2:
                    for line in entry[2].split('\n'):
                        lines.append(f"        {line}")
        lines.append("")
        return '\n'.join(lines)


results = TestResult()
start_time = time.time()


def run_test(name, test_fn):
    """Run a single test."""
    mock_store.reset()
    try:
        test_fn()
        results.add_pass(name)
    except AssertionError as e:
        results.add_fail(name, str(e))
    except Exception as e:
        tb = traceback.format_exc()
        results.add_error(name, tb)


# ==============================================================================
# TEST 1: Division by Zero Scenarios
# ==============================================================================

def t1_volume_breakout_zero_volume():
    """VolumeBreakoutSignal with zero avg_volume should gracefully skip (no crash).

    The detect() method checks:
        if pd.isna(avg_volume.iloc[i]) or avg_volume.iloc[i] == 0:
            continue
    So zero volume rows are skipped. The test verifies this protection works.
    """
    from analysis_v2.signals.breakthrough import VolumeBreakoutSignal
    mock_store.set_return(make_ohlcv(30, zero_volume=True))
    signal = VolumeBreakoutSignal(window=20, multiplier=2.0)
    result = signal.detect("SYM001")
    # With all zero volume, no signals should fire (all skipped)
    assert isinstance(result, pd.DataFrame)
    assert result.empty, f"Expected empty result for zero volume, got {len(result)} rows"


def t1_gap_up_zero_prev_high():
    """GapUpSignal: gap_pct calculation with near-zero prev_high should not crash."""
    from analysis_v2.signals.patterns import GapUpSignal
    dates = pd.date_range("2024-01-01", periods=5, freq="D")
    df = pd.DataFrame({
        "open": [0.01]*5, "high": [0.01]*5, "low": [0.01]*5,
        "close": [0.01]*5, "volume": [1000.0]*5,
    }, index=dates)
    mock_store.set_return(df)
    signal = GapUpSignal()
    result = signal.detect("SYM001")
    assert isinstance(result, pd.DataFrame)


def t1_three_rising_zero_amplitude():
    """ThreeRisingCandlesSignal with zero amplitude should not crash."""
    from analysis_v2.signals.patterns import ThreeRisingCandlesSignal
    mock_store.set_return(make_ohlcv(30, zero_amplitude=True))
    signal = ThreeRisingCandlesSignal()
    result = signal.detect("SYM001")
    assert isinstance(result, pd.DataFrame)


def t1_regime_vol_zero_long_vol():
    """RegimeVolatilitySignal with zero volatility should return empty."""
    from analysis_v2.signals.regime import RegimeVolatilitySignal
    mock_store.set_return(make_ohlcv(60, zero_amplitude=True))
    signal = RegimeVolatilitySignal(short_window=20, long_window=60)
    result = signal.detect("SYM001")
    assert isinstance(result, pd.DataFrame)


def t1_drawdown_zero_prices():
    """compute_drawdown with zero prices should produce all NaN."""
    dates = pd.date_range("2024-01-01", periods=30, freq="D")
    prices = pd.Series([0.0]*30, index=dates)
    drawdown = drawdown_mod.compute_drawdown(prices)
    assert drawdown.isna().all(), f"Expected all NaN, got {drawdown.values[:5]}"


def t1_drawdown_negative_prices():
    """compute_drawdown with negative prices should exceed 100%."""
    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    prices = pd.Series([100, 90, 80, 70, 60, 50, -10, -50, -30, -20], index=dates)
    drawdown = drawdown_mod.compute_drawdown(prices)
    assert (drawdown > 1.0).any(), "Drawdown should exceed 100% for negative prices"


def t1_max_drawdown_minimal_empty():
    """compute_max_drawdown with empty series should raise ValueError."""
    prices = pd.Series([], dtype=float)
    try:
        drawdown_mod.compute_max_drawdown(prices)
        raise AssertionError("Should have raised ValueError")
    except (ValueError, IndexError):
        pass  # Expected


def t1_max_drawdown_single():
    """compute_max_drawdown with single price should return 0."""
    prices = pd.Series([100.0], index=pd.DatetimeIndex(["2024-01-01"]))
    result = drawdown_mod.compute_max_drawdown(prices)
    assert result["max_drawdown"] == 0.0


def t1_max_drawdown_two_identical():
    """compute_max_drawdown with two identical prices."""
    prices = pd.Series([100.0, 100.0], index=pd.date_range("2024-01-01", periods=2, freq="D"))
    result = drawdown_mod.compute_max_drawdown(prices)
    assert result["max_drawdown"] == 0.0


def t1_max_drawdown_integer_index():
    """BUG: compute_max_drawdown with integer index crashes on .days attribute.

    The code does:
        recovery_days = (recovery_idx.index[0] - end_idx).days
    With integer index, subtraction produces numpy.int64, which has no .days
    attribute. This is a real bug that would crash in production if the
    price series has a non-datetime index.
    """
    prices = pd.Series([100.0, 80.0, 90.0, 110.0, 95.0])
    try:
        result = drawdown_mod.compute_max_drawdown(prices)
        # If no crash, verify the result is valid
        assert "max_drawdown" in result
        assert result["max_drawdown"] > 0
    except AttributeError as e:
        if "days" in str(e):
            raise AssertionError(
                f"BUG: compute_max_drawdown crashes with integer index: {e}"
            )
        raise


# ==============================================================================
# TEST 2: Empty and Minimal Data
# ==============================================================================

def t2_volume_breakout_empty():
    """VolumeBreakoutSignal on empty data should return empty DataFrame."""
    from analysis_v2.signals.breakthrough import VolumeBreakoutSignal
    mock_store.set_return(pd.DataFrame())
    signal = VolumeBreakoutSignal(window=20)
    result = signal.detect("SYM001")
    assert result.empty


def t2_breakout_less_than_window():
    """BreakoutSignal with fewer rows than window should return empty."""
    from analysis_v2.signals.breakthrough import BreakoutSignal
    mock_store.set_return(make_ohlcv(5))
    signal = BreakoutSignal(window=20)
    result = signal.detect("SYM001")
    assert result.empty


def t2_bollinger_exactly_window():
    """BollingerBreakoutSignal with exactly window rows should not crash."""
    from analysis_v2.signals.breakthrough import BollingerBreakoutSignal
    mock_store.set_return(make_ohlcv(20))
    signal = BollingerBreakoutSignal(window=20)
    result = signal.detect("SYM001")
    assert isinstance(result, pd.DataFrame)
    assert result.empty


def t2_find_extrema_less_than_window():
    """_find_local_extrema with n < window should return all False."""
    from analysis_v2.signals.divergence import _find_local_extrema
    s = pd.Series([10.0, 11.0, 10.5])
    high, low = _find_local_extrema(s, window=5)
    assert not high.any(), f"Expected all False for highs, got {high.values}"
    assert not low.any(), f"Expected all False for lows, got {low.values}"


def t2_rsi_divergence_single_point():
    """RSIDivergenceSignal with 1 data point should return empty."""
    from analysis_v2.signals.divergence import RSIDivergenceSignal
    mock_store.set_return(make_ohlcv(1))
    signal = RSIDivergenceSignal(window=14, lookback=30)
    result = signal.detect("SYM001")
    assert isinstance(result, pd.DataFrame)
    assert result.empty


def t2_macd_divergence_two_points():
    """MACDDivergenceSignal with 2 data points should return empty."""
    from analysis_v2.signals.divergence import MACDDivergenceSignal
    mock_store.set_return(make_ohlcv(2))
    signal = MACDDivergenceSignal(lookback=30)
    result = signal.detect("SYM001")
    assert isinstance(result, pd.DataFrame)
    assert result.empty


def t2_golden_cross_minimum():
    """GoldenCrossSignal with slow+1 data points."""
    from analysis_v2.signals.patterns import GoldenCrossSignal
    mock_store.set_return(make_ohlcv(21))
    signal = GoldenCrossSignal(fast=5, slow=20)
    result = signal.detect("SYM001")
    assert isinstance(result, pd.DataFrame)


def t2_drawdown_one_row():
    """compute_drawdown with single price point."""
    prices = pd.Series([100.0], index=pd.DatetimeIndex(["2024-01-01"]))
    result = drawdown_mod.compute_drawdown(prices)
    assert len(result) == 1
    assert result.iloc[0] == 0.0


def t2_recovery_time_one_row():
    """compute_recovery_time with single price point."""
    prices = pd.Series([100.0], index=pd.DatetimeIndex(["2024-01-01"]))
    result = drawdown_mod.compute_recovery_time(prices)
    assert result["in_drawdown"] == False  # noqa: E712 (numpy bool)
    assert result["current_recovery_days"] == 0


# ==============================================================================
# TEST 3: Missing Columns
# ==============================================================================

def t3_volume_breakout_missing_volume():
    """BUG: VolumeBreakoutSignal crashes with KeyError if volume is missing.

    The detect() method accesses df['volume'] without checking
    if the column exists. No input validation.
    """
    from analysis_v2.signals.breakthrough import VolumeBreakoutSignal
    mock_store.set_return(make_ohlcv(30).drop(columns=["volume"]))
    signal = VolumeBreakoutSignal(window=20)
    try:
        signal.detect("SYM001")
        raise AssertionError("Expected KeyError for missing 'volume' column")
    except KeyError:
        pass  # Bug confirmed: no input validation for required columns


def t3_breakout_missing_high_low():
    """BUG: BreakoutSignal crashes if high/low columns are missing."""
    from analysis_v2.signals.breakthrough import BreakoutSignal
    mock_store.set_return(make_ohlcv(30).drop(columns=["high", "low"]))
    signal = BreakoutSignal(window=20)
    try:
        signal.detect("SYM001")
        raise AssertionError("Expected KeyError for missing high/low columns")
    except KeyError:
        pass  # Bug confirmed


def t3_gap_up_missing_low():
    """BUG: GapUpSignal crashes if low column is missing."""
    from analysis_v2.signals.patterns import GapUpSignal
    mock_store.set_return(make_ohlcv(30).drop(columns=["low"]))
    signal = GapUpSignal()
    try:
        signal.detect("SYM001")
        raise AssertionError("Expected KeyError for missing 'low'")
    except KeyError:
        pass  # Bug confirmed


def t3_bollinger_close_only():
    """BollingerBreakoutSignal should work with close-only data."""
    from analysis_v2.signals.breakthrough import BollingerBreakoutSignal
    mock_store.set_return(make_ohlcv(30)[["close"]])
    signal = BollingerBreakoutSignal(window=20)
    result = signal.detect("SYM001")
    assert isinstance(result, pd.DataFrame)


def t3_three_rising_missing_volume():
    """ThreeRisingCandlesSignal should work without volume column."""
    from analysis_v2.signals.patterns import ThreeRisingCandlesSignal
    mock_store.set_return(make_ohlcv(30).drop(columns=["volume"]))
    signal = ThreeRisingCandlesSignal()
    result = signal.detect("SYM001")
    assert isinstance(result, pd.DataFrame)


def t3_regime_vol_missing_volume():
    """RegimeVolatilitySignal should work without volume column."""
    from analysis_v2.signals.regime import RegimeVolatilitySignal
    mock_store.set_return(make_ohlcv(60).drop(columns=["volume"]))
    signal = RegimeVolatilitySignal(short_window=20, long_window=60)
    result = signal.detect("SYM001")
    assert isinstance(result, pd.DataFrame)


def t3_drawdown_close_only():
    """compute_drawdown should work with plain Series."""
    dates = pd.date_range("2024-01-01", periods=30, freq="D")
    np.random.seed(42)
    prices = pd.Series(np.cumprod(1 + np.random.randn(30) * 0.02) * 10.0, index=dates)
    result = drawdown_mod.compute_drawdown(prices)
    assert len(result) == 30
    assert (result >= 0).all()
    assert result.iloc[0] == 0.0


def t3_monitor_drawdown_empty():
    """monitor_drawdown with empty data should return NaN values."""
    from analysis_v2.risk.drawdown import monitor_drawdown
    mock_store.set_return(pd.DataFrame())
    result = monitor_drawdown("SYM001", threshold=0.1)
    assert result["symbol"] == "SYM001"
    assert np.isnan(result["current_drawdown"])
    assert np.isnan(result["max_drawdown"])
    assert result["exceeds_threshold"] is False


# ==============================================================================
# Batch: All signals on empty data
# ==============================================================================

def t_batch_all_signals_empty():
    """All signal classes should return empty DataFrame on empty input."""
    signal_classes = [
        ("VolumeBreakoutSignal", breakthrough_mod, {"window": 20}),
        ("BreakoutSignal", breakthrough_mod, {"window": 20}),
        ("HighLowSignal", breakthrough_mod, {"window": 20}),
        ("GoldenCrossSignal", patterns_mod, {"fast": 5, "slow": 20}),
        ("DeathCrossSignal", patterns_mod, {"fast": 5, "slow": 20}),
        ("GapUpSignal", patterns_mod, {}),
        ("GapDownSignal", patterns_mod, {}),
        ("ThreeRisingCandlesSignal", patterns_mod, {}),
        ("ThreeFallingCandlesSignal", patterns_mod, {}),
    ]
    mock_store.set_return(pd.DataFrame())
    for name, mod, kwargs in signal_classes:
        signal_cls = getattr(mod, name)
        signal = signal_cls(**kwargs)
        result = signal.detect("SYM001")
        assert result.empty, f"{name} should return empty on empty input"


# ==============================================================================
# Run all tests
# ==============================================================================

print("=" * 70)
print("Edge Case Tests: Division by Zero, Empty Data, Missing Columns")
print("=" * 70)

# Test 1: Division by Zero
print("\n--- Test 1: Division by Zero Scenarios ---")
run_test("t1_volume_breakout_zero_volume", t1_volume_breakout_zero_volume)
run_test("t1_gap_up_zero_prev_high", t1_gap_up_zero_prev_high)
run_test("t1_three_rising_zero_amplitude", t1_three_rising_zero_amplitude)
run_test("t1_regime_vol_zero_long_vol", t1_regime_vol_zero_long_vol)
run_test("t1_drawdown_zero_prices", t1_drawdown_zero_prices)
run_test("t1_drawdown_negative_prices", t1_drawdown_negative_prices)
run_test("t1_max_drawdown_minimal_empty", t1_max_drawdown_minimal_empty)
run_test("t1_max_drawdown_single", t1_max_drawdown_single)
run_test("t1_max_drawdown_two_identical", t1_max_drawdown_two_identical)
run_test("t1_max_drawdown_integer_index", t1_max_drawdown_integer_index)

# Test 2: Empty and Minimal Data
print("\n--- Test 2: Empty and Minimal Data ---")
run_test("t2_volume_breakout_empty", t2_volume_breakout_empty)
run_test("t2_breakout_less_than_window", t2_breakout_less_than_window)
run_test("t2_bollinger_exactly_window", t2_bollinger_exactly_window)
run_test("t2_find_extrema_less_than_window", t2_find_extrema_less_than_window)
run_test("t2_rsi_divergence_single_point", t2_rsi_divergence_single_point)
run_test("t2_macd_divergence_two_points", t2_macd_divergence_two_points)
run_test("t2_golden_cross_minimum", t2_golden_cross_minimum)
run_test("t2_drawdown_one_row", t2_drawdown_one_row)
run_test("t2_recovery_time_one_row", t2_recovery_time_one_row)

# Test 3: Missing Columns
print("\n--- Test 3: Missing Columns ---")
run_test("t3_volume_breakout_missing_volume", t3_volume_breakout_missing_volume)
run_test("t3_breakout_missing_high_low", t3_breakout_missing_high_low)
run_test("t3_gap_up_missing_low", t3_gap_up_missing_low)
run_test("t3_bollinger_close_only", t3_bollinger_close_only)
run_test("t3_three_rising_missing_volume", t3_three_rising_missing_volume)
run_test("t3_regime_vol_missing_volume", t3_regime_vol_missing_volume)
run_test("t3_drawdown_close_only", t3_drawdown_close_only)
run_test("t3_monitor_drawdown_empty", t3_monitor_drawdown_empty)

# Batch
print("\n--- Batch: All signals on empty data ---")
run_test("t_batch_all_signals_empty", t_batch_all_signals_empty)

elapsed = time.time() - start_time
print(f"\nElapsed: {elapsed:.2f}s")
print(results.summary())
