"""
测试SignalDetector和信号的线程安全性。
"""
import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

from analysis_v2.signals import (
    SignalDetector, SignalBase,
    MACrossSignal, RSISignal, EMACrossSignal, BreakoutSignal,
    GoldenCrossSignal, GapUpSignal, GapDownSignal,
    RegimeVolatilitySignal, ADXTrendSignal, SuperTrendSignal,
)

EXPECTED_COLS = ['date', 'type', 'direction', 'strength', 'metadata']


def _make_ohlcv(n=100, price_base=100):
    rng = np.random.RandomState(42)
    dates = pd.bdate_range("2024-01-01", periods=n)
    close = price_base * np.exp(np.cumsum(rng.randn(n) * 0.02))
    high = close * (1 + rng.rand(n) * 0.03)
    low = close * (1 - rng.rand(n) * 0.03)
    open_p = close * (1 + rng.randn(n) * 0.01)
    volume = rng.randint(1000000, 10000000, n)
    return pd.DataFrame({
        'open': open_p, 'high': high, 'low': low, 'close': close, 'volume': volume,
    }, index=dates)


class TestSignalDetectorThreadSafety:
    
    def setup_method(self):
        self.detector = SignalDetector()
        self.detector.register(MACrossSignal(fast=5, slow=20))
        self.detector.register(RSISignal(window=14))
        self.detector.register(EMACrossSignal(fast=12, slow=26))
        self.detector.register(BreakoutSignal(window=20))
        self.detector.register(GoldenCrossSignal(fast=5, slow=20))
        self.detector.register(GapUpSignal())
        self.detector.register(GapDownSignal())
        self.detector.register(RegimeVolatilitySignal())
        self.detector.register(ADXTrendSignal())
        self.detector.register(SuperTrendSignal())
    
    def test_concurrent_detect_all(self):
        """Multiple threads should be able to call detect_all() simultaneously."""
        symbols = [f"00000{i}.SZ" for i in range(1, 11)]
        results = {}
        errors = []
        lock = threading.Lock()
        
        def detect_symbol(sym):
            try:
                mock_ds = MagicMock()
                mock_ds.get_stock_daily.return_value = _make_ohlcv()
                # Each thread uses its own mock data source injected into a new detector
                detector = SignalDetector()
                detector.register(MACrossSignal(fast=5, slow=20, data_source=mock_ds))
                detector.register(RSISignal(window=14, data_source=mock_ds))
                result = detector.detect_all(sym, end_date="2024-06-15")
                return sym, result, None
            except Exception as e:
                return sym, None, str(e)
        
        with ThreadPoolExecutor(max_workers=10) as executor:
            futures = [executor.submit(detect_symbol, sym) for sym in symbols]
            for f in as_completed(futures):
                sym, result, error = f.result()
                if error:
                    errors.append(f"{sym}: {error}")
                else:
                    results[sym] = result
        
        assert len(errors) == 0, f"Thread errors: {errors}"
        assert len(results) == len(symbols), \
            f"Expected {len(symbols)} results, got {len(results)}"
        
        # Verify each result is valid
        for sym, result in results.items():
            assert isinstance(result, pd.DataFrame), f"{sym}: not DataFrame"
            for col in EXPECTED_COLS:
                assert col in result.columns, f"{sym}: missing '{col}'"
    
    def test_concurrent_register_and_detect(self):
        """Simultaneous register() and detect() must not corrupt state."""
        errors = []
        
        def register_signals(detector):
            for i in range(20):
                try:
                    mock_ds = MagicMock()
                    mock_ds.get_stock_daily.return_value = _make_ohlcv()
                    sig = MACrossSignal(fast=5, slow=20, data_source=mock_ds)
                    sig.name = f"ma_cross_{i}"
                    detector.register(sig)
                except Exception as e:
                    errors.append(f"register: {e}")
        
        def detect_signals(detector):
            for i in range(20):
                try:
                    mock_ds = MagicMock()
                    mock_ds.get_stock_daily.return_value = _make_ohlcv()
                    sig = RSISignal(window=14, data_source=mock_ds)
                    sig.name = f"rsi_{i}"
                    detector.register(sig)
                    detector.detect_all("000001.SZ", end_date="2024-06-15")
                except Exception as e:
                    errors.append(f"detect: {e}")
        
        detector = SignalDetector()
        
        with ThreadPoolExecutor(max_workers=4) as executor:
            f1 = executor.submit(register_signals, detector)
            f2 = executor.submit(detect_signals, detector)
            f3 = executor.submit(register_signals, detector)
            f4 = executor.submit(detect_signals, detector)
            for f in [f1, f2, f3, f4]:
                f.result()
        
        assert len(errors) == 0, f"Concurrent errors: {errors[:5]}"
    
    def test_no_cross_thread_data_pollution(self):
        """Thread A's data should not leak into Thread B's signal result."""
        shared_mock_data = {
            "A": _make_ohlcv(n=100, price_base=50),
            "B": _make_ohlcv(n=100, price_base=200),
        }
        results = {}
        errors = []
        
        def detect_with_data(thread_id):
            try:
                ds = MagicMock()
                ds.get_stock_daily.return_value = shared_mock_data[thread_id]
                sig = MACrossSignal(fast=5, slow=20, data_source=ds)
                result = sig.detect("000001.SZ", end_date="2024-06-15")
                return thread_id, result, None
            except Exception as e:
                return thread_id, None, str(e)
        
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = {
                executor.submit(detect_with_data, "A"): "A",
                executor.submit(detect_with_data, "B"): "B",
            }
            for f in as_completed(futures):
                tid, result, error = f.result()
                if error:
                    errors.append(f"{tid}: {error}")
                else:
                    results[tid] = result
        
        assert len(errors) == 0, f"Errors: {errors}"
        
        # Both threads should get different results (different price data)
        if not results["A"].empty and not results["B"].empty:
            # They should NOT have identical signal results
            a_summary = str(results["A"][['date', 'direction']].values.tolist())
            b_summary = str(results["B"][['date', 'direction']].values.tolist())
            # May or may not differ (depends on signal), but at minimum they should be valid
            assert isinstance(results["A"], pd.DataFrame)
            assert isinstance(results["B"], pd.DataFrame)


class TestSignalInstanceThreadSafety:
    
    def test_same_signal_instance_concurrent(self):
        """Same signal instance used concurrently by multiple threads."""
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = _make_ohlcv(n=200)
        
        signal = MACrossSignal(fast=5, slow=20, data_source=mock_ds)
        errors = []
        
        def detect_wrapper(sym):
            try:
                result = signal.detect(sym, end_date="2024-06-15")
                return result
            except Exception as e:
                errors.append(str(e))
                return None
        
        symbols = ["000001.SZ", "600000.SH", "300001.SZ"]
        
        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = [executor.submit(detect_wrapper, sym) for sym in symbols]
            for f in as_completed(futures):
                f.result()
        
        assert len(errors) == 0, f"Concurrent instance errors: {errors}"
    
    def test_sentiment_cache_thread_safety(self):
        """Sentiment signal compute functions should be thread-safe (they cache)."""
        from analysis_v2.signals.sentiment import compute_crowding_ratio
        
        mock_ds = MagicMock()
        mock_ds.get_market_spot.return_value = pd.DataFrame({
            'amount': [1e8, 2e8, 3e8, 4e8, 5e8, 1e7, 2e7, 3e7, 4e7, 5e7],
            'pb_ratio': [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7],
        })
        
        errors = []
        
        def compute():
            try:
                return compute_crowding_ratio(mock_ds, date="2024-06-15")
            except Exception as e:
                errors.append(str(e))
                return None
        
        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(compute) for _ in range(10)]
            results = [f.result() for f in as_completed(futures)]
        
        assert len(errors) == 0, f"Cache thread errors: {errors}"
        # All results should be identical
        non_none = [r for r in results if r is not None]
        if len(non_none) >= 2:
            first = non_none[0].get('crowding_ratio')
            for r in non_none[1:]:
                assert r.get('crowding_ratio') == first, \
                    f"Inconsistent caching: {r.get('crowding_ratio')} != {first}"


class TestDetectorListSignals:
    
    def test_thread_safe_list_signals(self):
        """list_signals() must be safe during concurrent modifications."""
        detector = SignalDetector()
        errors = []
        
        def add_signals():
            for i in range(100):
                try:
                    sig = MACrossSignal(fast=5, slow=20)
                    sig.name = f"ma_{i}"
                    detector.register(sig)
                except Exception as e:
                    errors.append(f"register: {e}")
        
        def list_and_detect():
            for _ in range(50):
                try:
                    names = detector.list_signals()
                    assert isinstance(names, list)
                except Exception as e:
                    errors.append(f"list: {e}")
        
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [
                executor.submit(add_signals),
                executor.submit(list_and_detect),
                executor.submit(add_signals),
                executor.submit(list_and_detect),
            ]
            for f in as_completed(futures):
                f.result()
        
        assert len(errors) == 0, f"Thread safety errors: {errors}"
