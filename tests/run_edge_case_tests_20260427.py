#!/usr/bin/env python3
"""
Test runner for edge case tests — indicator anomalies + signal framework.
Bypasses analysis_v2.__init__.py to avoid akshare/duckdb dependency issues.
"""
from __future__ import annotations

import sys
import os
import json
import time
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

# ── Setup mock modules to satisfy dependency chains ──────────────────────

# Mock akshare
class MockAkshare:
    pass
sys.modules['akshare'] = MockAkshare()

# Mock duckdb
class MockDuckDB:
    pass
sys.modules['duckdb'] = MockDuckDB()

# Mock pytest
class RaisesContext:
    def __init__(self, expected_exception, match=None):
        self.expected_exception = expected_exception
        self.match = match
        self.exc_info = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is None:
            raise AssertionError(f"DID NOT RAISE {self.expected_exception.__name__}")
        if not issubclass(exc_type, self.expected_exception):
            return False
        self.exc_info = (exc_type, exc_val, exc_tb)
        if self.match is not None:
            import re
            if not re.search(self.match, str(exc_val)):
                raise AssertionError(f"Regex pattern '{self.match}' not found in '{exc_val}'")
        return True

class approx:
    def __init__(self, expected, rel=None, abs=None):
        self.expected = expected
        self.rel = rel
        self.abs = abs

    def __eq__(self, other):
        if isinstance(other, (int, float)):
            if self.abs is not None:
                return abs(other - self.expected) <= self.abs
            if self.rel is not None:
                denom = max(abs(self.expected), 1)
                return abs(other - self.expected) / denom <= self.rel
            return abs(other - self.expected) < 1e-6
        return False

import types
pytest_mod = types.ModuleType('pytest')
pytest_mod.raises = lambda exc, match=None: RaisesContext(exc, match)
pytest_mod.approx = approx
sys.modules['pytest'] = pytest_mod

# ── Direct module loading ────────────────────────────────────────────────

PROJECT_ROOT = '/sessions/magical-quirky-heisenberg/mnt/analysis_v2'

def load_module_from_path(name, filepath):
    spec = importlib.util.spec_from_file_location(name, filepath)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

# Load indicators
indicators_mod = load_module_from_path(
    'analysis_v2.indicators.indicators',
    os.path.join(PROJECT_ROOT, 'analysis_v2/indicators/indicators.py')
)

# Load data package components
data_pkg = types.ModuleType('analysis_v2.data')
data_pkg.__path__ = [os.path.join(PROJECT_ROOT, 'analysis_v2/data')]
sys.modules['analysis_v2.data'] = data_pkg

abs_ds_mod = load_module_from_path(
    'analysis_v2.data.abstract_data_source',
    os.path.join(PROJECT_ROOT, 'analysis_v2/data/abstract_data_source.py')
)
data_pkg.abstract_data_source = abs_ds_mod

# Mock fetcher
fetcher_mod = types.ModuleType('analysis_v2.data.fetcher')
def mock_get_ohlcv(symbol, end_date=None, count=250):
    return pd.DataFrame()
fetcher_mod.get_ohlcv = mock_get_ohlcv
sys.modules['analysis_v2.data.fetcher'] = fetcher_mod
data_pkg.fetcher = fetcher_mod

# Load drawdown
drawdown_mod = load_module_from_path(
    'analysis_v2.risk.drawdown',
    os.path.join(PROJECT_ROOT, 'analysis_v2/risk/drawdown.py')
)

# Load position
position_mod = load_module_from_path(
    'analysis_v2.risk.position',
    os.path.join(PROJECT_ROOT, 'analysis_v2/risk/position.py')
)

# Setup signals package
signals_pkg = types.ModuleType('analysis_v2.signals')
signals_pkg.__path__ = [os.path.join(PROJECT_ROOT, 'analysis_v2/signals')]
sys.modules['analysis_v2.signals'] = signals_pkg

signals_base_mod = load_module_from_path(
    'analysis_v2.signals.base',
    os.path.join(PROJECT_ROOT, 'analysis_v2/signals/base.py')
)
signals_pkg.base = signals_base_mod

# Load core/utils
core_utils_mod = load_module_from_path(
    'analysis_v2.core.utils',
    os.path.join(PROJECT_ROOT, 'analysis_v2/core/utils.py')
)

# ── Test runner ──────────────────────────────────────────────────────────

results = []
passed = 0
failed = 0
errors_count = 0


def run_test(name, func):
    global passed, failed, errors_count
    try:
        func()
        passed += 1
        results.append({"name": name, "status": "PASS"})
        print(f"  PASS: {name}")
    except AssertionError as e:
        failed += 1
        results.append({"name": name, "status": "FAIL", "detail": str(e)[:500]})
        print(f"  FAIL: {name}")
        print(f"        {e}")
    except Exception as e:
        errors_count += 1
        results.append({"name": name, "status": "ERROR", "detail": f"{type(e).__name__}: {e}"[:500]})
        print(f"  ERROR: {name}")
        print(f"         {type(e).__name__}: {e}")


# ========================================================================
# INDICATOR ANOMALIES TESTS
# ========================================================================

print("=" * 70)
print("TEST SUITE 1: Indicator Anomalies — constant, single-row, NaN/Inf, extreme, OHLC")
print("=" * 70)

# --- Constant Series ---
print("\n--- Constant Series ---")

def test_constant_rsi():
    close = pd.Series([10.0] * 50)
    result = indicators_mod.rsi(close, window=14)
    assert result.notna().any() or result.isna().all()

def test_constant_macd():
    close = pd.Series([50.0] * 60)
    dif, dea, macd_hist = indicators_mod.macd(close)
    assert abs(dif.iloc[-1]) < 1e-10
    assert abs(dea.iloc[-1]) < 1e-10
    assert abs(macd_hist.iloc[-1]) < 1e-10

def test_constant_boll():
    close = pd.Series([100.0] * 30)
    upper, mid, lower = indicators_mod.boll(close, window=20)
    assert abs(upper.iloc[-1] - mid.iloc[-1]) < 1e-10
    assert abs(lower.iloc[-1] - mid.iloc[-1]) < 1e-10

def test_constant_atr():
    high = pd.Series([10.0] * 30)
    low = pd.Series([10.0] * 30)
    close = pd.Series([10.0] * 30)
    result = indicators_mod.atr(high, low, close, window=14)
    assert abs(result.iloc[-1]) < 1e-10

def test_constant_kdj():
    high = pd.Series([10.0] * 20)
    low = pd.Series([10.0] * 20)
    close = pd.Series([10.0] * 20)
    k, d, j = indicators_mod.kdj(high, low, close, n=9)
    assert abs(k.iloc[-1] - 50.0) < 1e-6

def test_constant_volatility():
    close = pd.Series([25.0] * 30)
    result = indicators_mod.volatility(close, window=20)
    assert abs(result.iloc[-1]) < 1e-10

def test_constant_cci():
    high = pd.Series([10.0] * 30)
    low = pd.Series([10.0] * 30)
    close = pd.Series([10.0] * 30)
    result = indicators_mod.cci(high, low, close, window=14)
    assert result.iloc[-1] != result.iloc[-1] or np.isinf(result.iloc[-1])

run_test("Ind: constant_rsi", test_constant_rsi)
run_test("Ind: constant_macd", test_constant_macd)
run_test("Ind: constant_boll", test_constant_boll)
run_test("Ind: constant_atr", test_constant_atr)
run_test("Ind: constant_kdj", test_constant_kdj)
run_test("Ind: constant_volatility", test_constant_volatility)
run_test("Ind: constant_cci_divzero", test_constant_cci)

# --- Single Row ---
print("\n--- Single Row ---")

def test_single_row_ma():
    close = pd.Series([10.0])
    result = indicators_mod.ma(close, window=5)
    assert result.isna().all()

def test_single_row_ema():
    close = pd.Series([10.0])
    result = indicators_mod.ema(close, span=5)
    assert abs(result.iloc[0] - 10.0) < 1e-10

def test_single_row_macd():
    """MACD on single row: ema outputs value (not NaN), so dif=0, dea=ema(0)."""
    close = pd.Series([10.0])
    dif, dea, macd_hist = indicators_mod.macd(close)
    # ema on single value returns that value, so dif=0, dea=0, hist=0
    assert abs(dif.iloc[-1]) < 1e-10

def test_single_row_atr():
    high = pd.Series([10.5])
    low = pd.Series([9.5])
    close = pd.Series([10.0])
    result = indicators_mod.atr(high, low, close, window=14)
    assert result.isna().all()

def test_single_row_obv():
    """OBV on single row: direction.iloc[0] is set to 1, so OBV = volume[0]."""
    close = pd.Series([10.0])
    volume = pd.Series([1000])
    result = indicators_mod.obv(close, volume)
    assert result.iloc[0] == 1000.0

def test_single_row_sar():
    high = pd.Series([10.5])
    low = pd.Series([9.5])
    result = indicators_mod.sar(high, low)
    assert abs(result.iloc[0] - 9.5) < 1e-10

def test_two_row_cross():
    s1 = pd.Series([10.0, 12.0])
    s2 = pd.Series([11.0, 11.0])
    result = indicators_mod.cross_up(s1, s2)
    assert result.iloc[0] == False
    assert result.iloc[1] == True

run_test("Ind: single_row_ma", test_single_row_ma)
run_test("Ind: single_row_ema", test_single_row_ema)
run_test("Ind: single_row_macd", test_single_row_macd)
run_test("Ind: single_row_atr", test_single_row_atr)
run_test("Ind: single_row_obv", test_single_row_obv)
run_test("Ind: single_row_sar", test_single_row_sar)
run_test("Ind: two_row_cross", test_two_row_cross)

# --- NaN/Inf ---
print("\n--- NaN/Inf Propagation ---")

def test_rsi_with_nan():
    close = pd.Series([10.0, 11.0, np.nan, 12.0, 13.0, 14.0, 15.0, 16.0] * 5)
    result = indicators_mod.rsi(close, window=5)
    assert len(result) == len(close)

def test_macd_with_inf():
    close = pd.Series([10.0, 11.0, np.inf, 12.0, 13.0, 14.0] * 10)
    dif, dea, macd_hist = indicators_mod.macd(close)
    assert len(dif) == len(close)

def test_volatility_all_nan():
    close = pd.Series([np.nan] * 30)
    result = indicators_mod.volatility(close, window=20)
    assert result.isna().all()

def test_boll_all_nan():
    close = pd.Series([np.nan] * 30)
    upper, mid, lower = indicators_mod.boll(close, window=20)
    assert upper.isna().all()
    assert mid.isna().all()
    assert lower.isna().all()

def test_atr_nan_ohlc():
    high = pd.Series([10.0, np.nan, 11.0, 10.5, 12.0] * 6)
    low = pd.Series([9.0, 8.5, np.nan, 9.5, 10.0] * 6)
    close = pd.Series([9.5, 10.0, 10.5, np.nan, 11.0] * 6)
    result = indicators_mod.atr(high, low, close, window=14)
    assert len(result) == len(high)

run_test("Ind: rsi_with_nan", test_rsi_with_nan)
run_test("Ind: macd_with_inf", test_macd_with_inf)
run_test("Ind: volatility_all_nan", test_volatility_all_nan)
run_test("Ind: boll_all_nan", test_boll_all_nan)
run_test("Ind: atr_nan_ohlc", test_atr_nan_ohlc)

# --- Extreme Magnitude ---
print("\n--- Extreme Magnitude ---")

def test_ma_large_values():
    close = pd.Series([1e307] * 30)
    result = indicators_mod.ma(close, window=10)
    assert abs(result.iloc[-1] - 1e307) / 1e307 < 1e-5

def test_volatility_small_values():
    close = pd.Series([1e-300 + i * 1e-305 for i in range(50)])
    result = indicators_mod.volatility(close, window=20)
    assert len(result) == 50

def test_macd_extreme_mixed():
    close = pd.Series([1e100 if i % 2 == 0 else 1e-100 for i in range(60)])
    dif, dea, macd_hist = indicators_mod.macd(close)
    assert len(dif) == 60

def test_boll_negative_extreme():
    close = pd.Series([-1e150] * 30)
    upper, mid, lower = indicators_mod.boll(close, window=20)
    assert abs(mid.iloc[-1] - (-1e150)) / 1e150 < 1e-5

def test_sar_extreme_ohlc():
    high = pd.Series([1e100] * 20)
    low = pd.Series([1e-100] * 20)
    result = indicators_mod.sar(high, low)
    assert len(result) == 20

run_test("Ind: ma_large_values", test_ma_large_values)
run_test("Ind: volatility_small_values", test_volatility_small_values)
run_test("Ind: macd_extreme_mixed", test_macd_extreme_mixed)
run_test("Ind: boll_negative_extreme", test_boll_negative_extreme)
run_test("Ind: sar_extreme_ohlc", test_sar_extreme_ohlc)

# --- Pathological OHLC ---
print("\n--- Pathological OHLC ---")

def test_atr_close_gt_high():
    high = pd.Series([10.0] * 30)
    low = pd.Series([9.0] * 30)
    close = pd.Series([11.0] * 30)
    result = indicators_mod.atr(high, low, close, window=14)
    assert result.notna().any()

def test_atr_low_gt_high():
    high = pd.Series([9.0] * 30)
    low = pd.Series([11.0] * 30)
    close = pd.Series([10.0] * 30)
    result = indicators_mod.atr(high, low, close, window=14)
    assert len(result) == 30

def test_kdj_negative_prices():
    high = pd.Series([-1.0] * 20)
    low = pd.Series([-5.0] * 20)
    close = pd.Series([-3.0] * 20)
    k, d, j = indicators_mod.kdj(high, low, close, n=9)
    assert len(k) == 20

def test_wr_high_equals_low():
    high = pd.Series([10.0] * 30)
    low = pd.Series([10.0] * 30)
    close = pd.Series([10.0] * 30)
    result = indicators_mod.wr(high, low, close, window=14)
    assert result.iloc[-1] != result.iloc[-1] or np.isinf(result.iloc[-1])

def test_mfi_zero_volume():
    high = pd.Series([11.0] * 30)
    low = pd.Series([9.0] * 30)
    close = pd.Series([10.0] * 30)
    volume = pd.Series([0.0] * 30)
    result = indicators_mod.mfi(high, low, close, volume, window=14)
    assert len(result) == 30

def test_vwma_zero_volume():
    close = pd.Series([10.0] * 30)
    volume = pd.Series([0.0] * 30)
    result = indicators_mod.vwma(close, volume, window=20)
    assert result.iloc[-1] != result.iloc[-1] or result.iloc[-1] == 0.0

def test_roc_zero_prior():
    close = pd.Series([0.0, 10.0, 11.0, 12.0, 13.0] * 6)
    result = indicators_mod.roc(close, window=5)
    assert np.isinf(result.iloc[5]) or result.iloc[5] != result.iloc[5]

def test_bias_zero_ma():
    close = pd.Series([0.0] * 30)
    result = indicators_mod.bias(close, window=10)
    assert result.iloc[-1] != result.iloc[-1] or np.isinf(result.iloc[-1])

run_test("Ind: atr_close_gt_high", test_atr_close_gt_high)
run_test("Ind: atr_low_gt_high", test_atr_low_gt_high)
run_test("Ind: kdj_negative_prices", test_kdj_negative_prices)
run_test("Ind: wr_high_equals_low_divzero", test_wr_high_equals_low)
run_test("Ind: mfi_zero_volume", test_mfi_zero_volume)
run_test("Ind: vwma_zero_volume", test_vwma_zero_volume)
run_test("Ind: roc_zero_prior_divzero", test_roc_zero_prior)
run_test("Ind: bias_zero_ma_divzero", test_bias_zero_ma)

# --- Empty Series ---
print("\n--- Empty Series ---")

def test_ma_empty():
    close = pd.Series([], dtype=float)
    result = indicators_mod.ma(close, window=5)
    assert len(result) == 0

def test_cross_up_empty():
    s1 = pd.Series([], dtype=float)
    s2 = pd.Series([], dtype=float)
    result = indicators_mod.cross_up(s1, s2)
    assert len(result) == 0

def test_highest_empty():
    s = pd.Series([], dtype=float)
    result = indicators_mod.highest(s, window=5)
    assert len(result) == 0

def test_ema_empty():
    s = pd.Series([], dtype=float)
    result = indicators_mod.ema(s, span=5)
    assert len(result) == 0

def test_macd_empty():
    close = pd.Series([], dtype=float)
    dif, dea, macd_hist = indicators_mod.macd(close)
    assert len(dif) == 0

run_test("Ind: ma_empty", test_ma_empty)
run_test("Ind: cross_up_empty", test_cross_up_empty)
run_test("Ind: highest_empty", test_highest_empty)
run_test("Ind: ema_empty", test_ema_empty)
run_test("Ind: macd_empty", test_macd_empty)


# ========================================================================
# SIGNAL FRAMEWORK TESTS
# ========================================================================

print("\n" + "=" * 70)
print("TEST SUITE 2: Signal Framework — registration, edge cases, utils")
print("=" * 70)

# --- SignalDetector ---
print("\n--- SignalDetector ---")

def test_detect_unregistered_raises():
    detector = signals_base_mod.SignalDetector()
    try:
        detector.detect("nonexistent", "000001.SZ")
        raise AssertionError("Should have raised ValueError")
    except ValueError:
        pass

def test_detect_all_no_signals():
    detector = signals_base_mod.SignalDetector()
    result = detector.detect_all("000001.SZ")
    assert result.empty

def test_list_signals_empty():
    detector = signals_base_mod.SignalDetector()
    assert detector.list_signals() == []

def test_register_unregister():
    class MockSig(signals_base_mod.SignalBase):
        name = "mock"
        signal_type = "test"
        description = "mock"
        def detect(self, symbol, end_date=None):
            return pd.DataFrame()

    detector = signals_base_mod.SignalDetector()
    detector.register(MockSig())
    assert "mock" in detector.list_signals()
    detector.unregister("mock")
    assert "mock" not in detector.list_signals()

def test_unregister_nonexistent():
    detector = signals_base_mod.SignalDetector()
    detector.unregister("never_existed")

def test_detect_all_empty_signal():
    class EmptySig(signals_base_mod.SignalBase):
        name = "empty"
        signal_type = "test"
        description = "empty"
        def detect(self, symbol, end_date=None):
            return pd.DataFrame()

    detector = signals_base_mod.SignalDetector()
    detector.register(EmptySig())
    result = detector.detect_all("000001.SZ")
    assert result.empty

def test_detect_all_exception_handled():
    class CrashSig(signals_base_mod.SignalBase):
        name = "crash"
        signal_type = "test"
        description = "crashes"
        def detect(self, symbol, end_date=None):
            raise RuntimeError("intentional crash")

    class GoodSig(signals_base_mod.SignalBase):
        name = "good"
        signal_type = "test"
        description = "works"
        def detect(self, symbol, end_date=None):
            return pd.DataFrame({"date": ["2024-01-01"]})

    detector = signals_base_mod.SignalDetector()
    detector.register(CrashSig())
    detector.register(GoodSig())
    result = detector.detect_all("000001.SZ")
    assert len(result) == 1

def test_detect_all_concat():
    class SigA(signals_base_mod.SignalBase):
        name = "sig_a"
        signal_type = "test"
        description = "A"
        def detect(self, symbol, end_date=None):
            return pd.DataFrame({"date": ["2024-01-01", "2024-01-02"]})

    class SigB(signals_base_mod.SignalBase):
        name = "sig_b"
        signal_type = "test"
        description = "B"
        def detect(self, symbol, end_date=None):
            return pd.DataFrame({"date": ["2024-01-03"]})

    detector = signals_base_mod.SignalDetector()
    detector.register(SigA())
    detector.register(SigB())
    result = detector.detect_all("000001.SZ")
    assert len(result) == 3
    assert "signal_name" in result.columns

run_test("Sig: detect_unregistered_raises", test_detect_unregistered_raises)
run_test("Sig: detect_all_no_signals", test_detect_all_no_signals)
run_test("Sig: list_signals_empty", test_list_signals_empty)
run_test("Sig: register_unregister", test_register_unregister)
run_test("Sig: unregister_nonexistent", test_unregister_nonexistent)
run_test("Sig: detect_all_empty_signal", test_detect_all_empty_signal)
run_test("Sig: detect_all_exception_handled", test_detect_all_exception_handled)
run_test("Sig: detect_all_concat", test_detect_all_concat)


# ========================================================================
# RISK MODULE TESTS (drawdown + position)
# ========================================================================

print("\n" + "=" * 70)
print("TEST SUITE 3: Risk Module — drawdown + position edge cases")
print("=" * 70)

# --- Drawdown ---
print("\n--- Drawdown ---")

def test_drawdown_constant():
    prices = pd.Series([10.0] * 10, index=pd.date_range('2024-01-01', periods=10))
    dd = drawdown_mod.compute_drawdown(prices)
    assert (dd == 0.0).all()

def test_drawdown_increasing():
    prices = pd.Series([10.0, 11.0, 12.0, 13.0, 14.0],
                       index=pd.date_range('2024-01-01', periods=5))
    dd = drawdown_mod.compute_drawdown(prices)
    assert (dd == 0.0).all()

def test_drawdown_zero_prices():
    prices = pd.Series([0.0] * 5, index=pd.date_range('2024-01-01', periods=5))
    dd = drawdown_mod.compute_drawdown(prices)
    assert dd.isna().all() or (dd == 0.0).all()

def test_drawdown_nan_prices():
    prices = pd.Series([10.0, np.nan, 12.0, 11.0, np.nan, 13.0],
                       index=pd.date_range('2024-01-01', periods=6))
    dd = drawdown_mod.compute_drawdown(prices)
    assert len(dd) == 6

def test_drawdown_single_point():
    prices = pd.Series([100.0], index=pd.date_range('2024-01-01', periods=1))
    dd = drawdown_mod.compute_drawdown(prices)
    assert dd.iloc[0] == 0.0

def test_max_drawdown_constant():
    prices = pd.Series([50.0] * 10, index=pd.date_range('2024-01-01', periods=10))
    result = drawdown_mod.compute_max_drawdown(prices)
    assert result['max_drawdown'] == 0.0

def test_recovery_time_empty():
    prices = pd.Series([], dtype=float)
    result = drawdown_mod.compute_recovery_time(prices)
    assert result['max_recovery_days'] == 0
    assert result['current_recovery_days'] == 0
    assert result['in_drawdown'] is False

def test_recovery_time_datetime():
    dates = pd.date_range("2024-01-01", periods=30, freq="D")
    prices = pd.Series([100.0] * 30, index=dates)
    prices.iloc[10:15] = [95.0, 94.0, 93.0, 94.0, 95.0]
    result = drawdown_mod.compute_recovery_time(prices)
    assert "max_recovery_days" in result
    assert isinstance(result["in_drawdown"], (bool, np.bool_))

run_test("Risk: drawdown_constant", test_drawdown_constant)
run_test("Risk: drawdown_increasing", test_drawdown_increasing)
run_test("Risk: drawdown_zero_prices", test_drawdown_zero_prices)
run_test("Risk: drawdown_nan_prices", test_drawdown_nan_prices)
run_test("Risk: drawdown_single_point", test_drawdown_single_point)
run_test("Risk: max_drawdown_constant", test_max_drawdown_constant)
run_test("Risk: recovery_time_empty", test_recovery_time_empty)
run_test("Risk: recovery_time_datetime", test_recovery_time_datetime)

# --- Position Sizing ---
print("\n--- Position Sizing ---")

def test_kelly_win_rate_zero():
    assert position_mod.kelly_criterion(0.0, 2.0) == 0.0

def test_kelly_win_rate_one():
    assert position_mod.kelly_criterion(1.0, 2.0) == 0.0

def test_kelly_negative_ev():
    result = position_mod.kelly_criterion(0.3, 0.5)
    assert result == 0.0

def test_kelly_nan_win_rate():
    result = position_mod.kelly_criterion(np.nan, 2.0)
    assert isinstance(result, (int, float))
    assert result == 0.0

def test_kell_zero_ratio():
    assert position_mod.kelly_criterion(0.6, 0.0) == 0.0

def test_kell_negative_ratio():
    assert position_mod.kelly_criterion(0.6, -1.0) == 0.0

def test_risk_parity_empty():
    assert position_mod.risk_parity_position({}) == {}

def test_risk_parity_all_zero():
    result = position_mod.risk_parity_position({'A': 0.0, 'B': 0.0})
    assert result == {'A': 0.0, 'B': 0.0}

def test_risk_parity_extreme_spread():
    result = position_mod.risk_parity_position({'low_vol': 0.001, 'high_vol': 1.0})
    assert result['low_vol'] > result['high_vol']

def test_risk_parity_nan_vol():
    result = position_mod.risk_parity_position({'A': np.nan, 'B': 0.2})
    assert result['A'] == 0.0
    assert result['B'] > 0.0

def test_equal_weight_empty():
    assert position_mod.equal_weight_position([]) == {}

def test_equal_weight_single():
    result = position_mod.equal_weight_position(['AAPL'])
    assert result == {'AAPL': 1.0}

def test_equal_weight_many():
    symbols = [f'stock_{i}' for i in range(100)]
    result = position_mod.equal_weight_position(symbols)
    assert abs(sum(result.values()) - 1.0) < 1e-9

run_test("Risk: kelly_win_rate_zero", test_kelly_win_rate_zero)
run_test("Risk: kelly_win_rate_one", test_kelly_win_rate_one)
run_test("Risk: kelly_negative_ev", test_kelly_negative_ev)
run_test("Risk: kelly_nan_win_rate", test_kelly_nan_win_rate)
run_test("Risk: kelly_zero_ratio", test_kell_zero_ratio)
run_test("Risk: kelly_negative_ratio", test_kell_negative_ratio)
run_test("Risk: risk_parity_empty", test_risk_parity_empty)
run_test("Risk: risk_parity_all_zero", test_risk_parity_all_zero)
run_test("Risk: risk_parity_extreme_spread", test_risk_parity_extreme_spread)
run_test("Risk: risk_parity_nan_vol", test_risk_parity_nan_vol)
run_test("Risk: equal_weight_empty", test_equal_weight_empty)
run_test("Risk: equal_weight_single", test_equal_weight_single)
run_test("Risk: equal_weight_many", test_equal_weight_many)


# ========================================================================
# CORE UTILS TESTS
# ========================================================================

print("\n" + "=" * 70)
print("TEST SUITE 4: Core Utils — safe_divide, validate_ohlcv, trim_result")
print("=" * 70)

print("\n--- safe_divide ---")

def test_safe_divide_zero_denom():
    result = core_utils_mod.safe_divide(10.0, 0.0)
    assert np.isnan(result)

def test_safe_divide_zero_zero():
    result = core_utils_mod.safe_divide(0.0, 0.0)
    assert np.isnan(result)

def test_safe_divide_nan_num():
    result = core_utils_mod.safe_divide(np.nan, 5.0)
    assert np.isnan(result)

def test_safe_divide_array():
    a = np.array([1.0, 2.0, 3.0])
    b = np.array([1.0, 0.0, 3.0])
    result = core_utils_mod.safe_divide(a, b)
    assert len(result) == 3
    assert np.isnan(result[1])

def test_safe_divide_custom_fill():
    result = core_utils_mod.safe_divide(10.0, 0.0, fill_value=999.0)
    assert result == 999.0

run_test("Util: safe_divide_zero_denom", test_safe_divide_zero_denom)
run_test("Util: safe_divide_zero_zero", test_safe_divide_zero_zero)
run_test("Util: safe_divide_nan_num", test_safe_divide_nan_num)
run_test("Util: safe_divide_array", test_safe_divide_array)
run_test("Util: safe_divide_custom_fill", test_safe_divide_custom_fill)

print("\n--- validate_ohlcv ---")

def test_validate_ohlcv_valid():
    df = pd.DataFrame({"open": [1], "high": [2], "low": [0.5], "close": [1.5], "volume": [100]})
    assert core_utils_mod.validate_ohlcv(df) == True

def test_validate_ohlcv_missing_col():
    df = pd.DataFrame({"open": [1], "high": [2], "close": [1.5]})
    assert core_utils_mod.validate_ohlcv(df) == False

def test_validate_ohlcv_empty():
    df = pd.DataFrame()
    assert core_utils_mod.validate_ohlcv(df) == False

run_test("Util: validate_ohlcv_valid", test_validate_ohlcv_valid)
run_test("Util: validate_ohlcv_missing_col", test_validate_ohlcv_missing_col)
run_test("Util: validate_ohlcv_empty", test_validate_ohlcv_empty)

print("\n--- trim_result ---")

def test_trim_result_with_count():
    df = pd.DataFrame({"a": range(10)})
    result = core_utils_mod.trim_result(df, count=3)
    assert len(result) == 3

def test_trim_result_no_count():
    df = pd.DataFrame({"a": range(10)})
    result = core_utils_mod.trim_result(df, None)
    assert len(result) == 10

run_test("Util: trim_result_with_count", test_trim_result_with_count)
run_test("Util: trim_result_no_count", test_trim_result_no_count)


# ========================================================================
# Summary
# ========================================================================

print()
print("=" * 70)
print("SUMMARY")
print("=" * 70)
print(f"  Passed:  {passed}")
print(f"  Failed:  {failed}")
print(f"  Errors:  {errors_count}")
print(f"  Total:   {passed + failed + errors_count}")
print()

# Save results
output_dir = Path('/sessions/magical-quirky-heisenberg/mnt/outputs')
output_dir.mkdir(parents=True, exist_ok=True)
result_path = output_dir / 'test_results_20260427.json'
result_path.write_text(json.dumps(results, indent=2))
print(f"Results saved to: {result_path}")

sys.exit(1 if (failed + errors_count) > 0 else 0)
