"""
Edge case tests for signal detection framework and core utilities.
Tests empty registrations, unknown signals, mock data source failures.

Run with:
    python -m pytest tests/test_edge_case_signal_framework_20260427.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from analysis_v2.signals.base import SignalBase, SignalDetector
from analysis_v2.core.utils import safe_divide, validate_ohlcv, trim_result


# ==============================================================================
# Test 1: SignalDetector with edge case registrations
# ==============================================================================

class TestSignalDetectorEdgeCases:
    """Verify SignalDetector behavior with unusual registration patterns."""

    def test_detect_unregistered_signal_raises_error(self):
        detector = SignalDetector()
        with pytest.raises(ValueError, match="Unknown signal"):
            detector.detect("nonexistent_signal", "000001.SZ")

    def test_detect_all_with_no_signals(self):
        detector = SignalDetector()
        result = detector.detect_all("000001.SZ")
        assert result.empty

    def test_list_signals_empty(self):
        detector = SignalDetector()
        assert detector.list_signals() == []

    def test_register_and_unregister(self):
        class MockSignal(SignalBase):
            name = "mock"
            signal_type = "test"
            description = "mock"
            def detect(self, symbol, end_date=None):
                return pd.DataFrame()

        detector = SignalDetector()
        detector.register(MockSignal())
        assert "mock" in detector.list_signals()
        detector.unregister("mock")
        assert "mock" not in detector.list_signals()

    def test_unregister_nonexistent_signal(self):
        detector = SignalDetector()
        detector.unregister("never_existed")

    def test_detect_all_with_one_empty_signal(self):
        class EmptySignal(SignalBase):
            name = "empty"
            signal_type = "test"
            description = "empty"
            def detect(self, symbol, end_date=None):
                return pd.DataFrame()

        detector = SignalDetector()
        detector.register(EmptySignal())
        result = detector.detect_all("000001.SZ")
        assert result.empty

    def test_detect_all_with_exception_in_signal(self):
        class CrashSignal(SignalBase):
            name = "crash"
            signal_type = "test"
            description = "crashes"
            def detect(self, symbol, end_date=None):
                raise RuntimeError("intentional crash")

        class GoodSignal(SignalBase):
            name = "good"
            signal_type = "test"
            description = "works"
            def detect(self, symbol, end_date=None):
                return pd.DataFrame({"date": ["2024-01-01"]})

        detector = SignalDetector()
        detector.register(CrashSignal())
        detector.register(GoodSignal())
        result = detector.detect_all("000001.SZ")
        assert len(result) == 1

    def test_detect_all_with_multiple_signals_concat(self):
        class SignalA(SignalBase):
            name = "sig_a"
            signal_type = "test"
            description = "A"
            def detect(self, symbol, end_date=None):
                return pd.DataFrame({"date": ["2024-01-01", "2024-01-02"]})

        class SignalB(SignalBase):
            name = "sig_b"
            signal_type = "test"
            description = "B"
            def detect(self, symbol, end_date=None):
                return pd.DataFrame({"date": ["2024-01-03"]})

        detector = SignalDetector()
        detector.register(SignalA())
        detector.register(SignalB())
        result = detector.detect_all("000001.SZ")
        assert len(result) == 3
        assert "signal_name" in result.columns


# ==============================================================================
# Test 2: safe_divide edge cases
# ==============================================================================

class TestSafeDivideEdgeCases:
    """Verify safe_divide behavior with pathological inputs."""

    def test_safe_divide_zero_denominator(self):
        result = safe_divide(10.0, 0.0)
        assert np.isnan(result)

    def test_safe_divide_zero_numerator_zero_denominator(self):
        result = safe_divide(0.0, 0.0)
        assert np.isnan(result)

    def test_safe_divide_nan_numerator(self):
        result = safe_divide(np.nan, 5.0)
        assert np.isnan(result)

    def test_safe_divide_array_inputs(self):
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([1.0, 0.0, 3.0])
        result = safe_divide(a, b)
        assert len(result) == 3
        assert np.isnan(result[1])

    def test_safe_divide_custom_fill_value(self):
        result = safe_divide(10.0, 0.0, fill_value=999.0)
        assert result == 999.0


# ==============================================================================
# Test 3: validate_ohlcv edge cases
# ==============================================================================

class TestValidateOhlcvEdgeCases:
    """Verify validate_ohlcv behavior."""

    def test_validate_ohlcv_valid(self):
        df = pd.DataFrame({"open": [1], "high": [2], "low": [0.5], "close": [1.5], "volume": [100]})
        assert validate_ohlcv(df) is True

    def test_validate_ohlcv_missing_column(self):
        df = pd.DataFrame({"open": [1], "high": [2], "close": [1.5]})
        assert validate_ohlcv(df) is False

    def test_validate_ohlcv_empty_dataframe(self):
        df = pd.DataFrame()
        assert validate_ohlcv(df) is False


# ==============================================================================
# Test 4: trim_result edge cases
# ==============================================================================

class TestTrimResultEdgeCases:
    """Verify trim_result behavior."""

    def test_trim_result_with_count(self):
        df = pd.DataFrame({"a": range(10)})
        result = trim_result(df, count=3)
        assert len(result) == 3

    def test_trim_result_no_count(self):
        df = pd.DataFrame({"a": range(10)})
        result = trim_result(df, None)
        assert len(result) == 10
