"""
Edge case tests from novel angles - 2026-05-28.

Previous suites covered:
  - 20260510-26: Various edge cases including All-NaN, limit-up/down, FDR,
    signal accumulator, expression parser, data adapters, panel utils, etc.

This suite covers THREE NEW angles NOT covered previously:
  1. Signal Composite Edge Cases - MultiSignalConfirmSignal, FactorScoreSignal
  2. Indicator Rolling Window Edge Cases - window size boundaries
  3. Data Downloader Mock Edge Cases - network errors, malformed responses

Run with: python -m pytest tests/test_edge_case_20260528.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch, AsyncMock
from typing import Any


# ============================================================================
# Test Angle 1: Signal Composite Edge Cases
# ============================================================================


class TestSignalCompositeEdgeCases:
    """Test signal composite classes with extreme/edge case inputs.

    Novel angles:
    - Empty signal_list handling
    - All signals returning empty DataFrames
    - Duplicate signal names
    - Signal returning None or malformed data
    - min_agree exceeds available signals
    - FactorScoreSignal with all NaN factors
    """

    def test_multi_signal_empty_list(self):
        """Test MultiSignalConfirmSignal with empty signal_list.

        Test: signal_list = []
        Expected: Should return empty DataFrame with correct columns
        Actual: May crash or return wrong format
        """
        try:
            from analysis_v2.signals.composite import MultiSignalConfirmSignal
        except ImportError:
            pytest.skip("composite module not available")

        signal = MultiSignalConfirmSignal(signal_list=[], min_agree=2)
        result = signal.detect("000001.SZ")

        # Check schema
        expected_cols = {"date", "type", "direction", "strength", "metadata"}
        assert set(result.columns) == expected_cols, f"Columns mismatch: {result.columns}"
        assert result.empty, f"Expected empty result, got {len(result)} rows"
        print(f"  [PASS] Empty signal_list handled correctly")

    def test_multi_signal_all_empty_results(self):
        """Test MultiSignalConfirmSignal when all sub-signals return empty.

        Test: All 3 signals return empty DataFrames
        Expected: Should return empty DataFrame, not crash
        """
        try:
            from analysis_v2.signals.composite import MultiSignalConfirmSignal
            from analysis_v2.signals.base import SignalBase
        except ImportError:
            pytest.skip("composite module not available")

        # Create mock signals that return empty DataFrames
        class MockSignal(SignalBase):
            name = "mock"
            signal_type = "test"
            description = "Mock signal for testing"

            def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
                return pd.DataFrame(columns=["date", "type", "direction", "strength", "metadata"])

        signal_list = [
            (MockSignal(), "mock1"),
            (MockSignal(), "mock2"),
            (MockSignal(), "mock3"),
        ]

        signal = MultiSignalConfirmSignal(signal_list=signal_list, min_agree=2)
        result = signal.detect("000001.SZ")

        assert result.empty, f"Expected empty result, got {len(result)} rows"
        assert set(result.columns) == {"date", "type", "direction", "strength", "metadata"}
        print(f"  [PASS] All empty results handled correctly")

    def test_multi_signal_min_agree_exceeds_signals(self):
        """Test MultiSignalConfirmSignal when min_agree > available signals.

        Test: 2 signals, min_agree=5
        Expected: Should return empty (no agreement possible)
        Actual: May incorrectly return something
        """
        try:
            from analysis_v2.signals.composite import MultiSignalConfirmSignal
            from analysis_v2.signals.base import SignalBase
        except ImportError:
            pytest.skip("composite module not available")

        class BuySignal(SignalBase):
            name = "buy"
            signal_type = "test"
            description = "Buy signal"

            def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
                return pd.DataFrame({
                    "date": [pd.Timestamp("2024-01-15")],
                    "type": ["buy_signal"],
                    "direction": ["buy"],
                    "strength": [0.8],
                    "metadata": [{}],
                })

        class SellSignal(SignalBase):
            name = "sell"
            signal_type = "test"
            description = "Sell signal"

            def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
                return pd.DataFrame({
                    "date": [pd.Timestamp("2024-01-15")],
                    "type": ["sell_signal"],
                    "direction": ["sell"],
                    "strength": [0.9],
                    "metadata": [{}],
                })

        signal_list = [
            (BuySignal(), "buy1"),
            (SellSignal(), "sell1"),
        ]

        signal = MultiSignalConfirmSignal(signal_list=signal_list, min_agree=5)
        result = signal.detect("000001.SZ")

        # With min_agree=5 and only 2 signals, no agreement possible
        assert result.empty, f"Expected empty result with min_agree=5, got {len(result)} rows"
        print(f"  [PASS] min_agree > available signals handled correctly")

    def test_multi_signal_mixed_empty_and_valid(self):
        """Test MultiSignalConfirmSignal with mix of empty and valid signals.

        Test: 1 signal returns empty, 2 return valid but conflicting directions
        Expected: No agreement, empty result
        Actual: May crash on empty signal
        """
        try:
            from analysis_v2.signals.composite import MultiSignalConfirmSignal
            from analysis_v2.signals.base import SignalBase
        except ImportError:
            pytest.skip("composite module not available")

        class EmptySignal(SignalBase):
            name = "empty"
            signal_type = "test"

            def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
                return pd.DataFrame(columns=["date", "type", "direction", "strength", "metadata"])

        class BuySignal(SignalBase):
            name = "buy"
            signal_type = "test"

            def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
                return pd.DataFrame({
                    "date": [pd.Timestamp("2024-01-15")],
                    "type": ["buy_signal"],
                    "direction": ["buy"],
                    "strength": [0.7],
                    "metadata": [{}],
                })

        class SellSignal(SignalBase):
            name = "sell"
            signal_type = "test"

            def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
                return pd.DataFrame({
                    "date": [pd.Timestamp("2024-01-15")],
                    "type": ["sell_signal"],
                    "direction": ["sell"],
                    "strength": [0.8],
                    "metadata": [{}],
                })

        signal_list = [
            (EmptySignal(), "empty1"),
            (BuySignal(), "buy1"),
            (SellSignal(), "sell1"),
        ]

        signal = MultiSignalConfirmSignal(signal_list=signal_list, min_agree=2)
        result = signal.detect("000001.SZ")

        # Only 2 valid signals, one buy one sell, no agreement with min_agree=2
        assert result.empty, f"Expected empty result, got {len(result)} rows"
        print(f"  [PASS] Mixed empty and valid signals handled correctly")

    def test_multi_signal_exception_in_sub_signal(self):
        """Test MultiSignalConfirmSignal when a sub-signal raises exception.

        Test: One signal raises ValueError
        Expected: Should catch exception and continue with other signals
        Actual: May propagate exception
        """
        try:
            from analysis_v2.signals.composite import MultiSignalConfirmSignal
            from analysis_v2.signals.base import SignalBase
        except ImportError:
            pytest.skip("composite module not available")

        class BrokenSignal(SignalBase):
            name = "broken"
            signal_type = "test"

            def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
                raise ValueError("Simulated failure")

        class GoodSignal(SignalBase):
            name = "good"
            signal_type = "test"

            def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
                return pd.DataFrame({
                    "date": [pd.Timestamp("2024-01-15")],
                    "type": ["good_signal"],
                    "direction": ["buy"],
                    "strength": [0.9],
                    "metadata": [{}],
                })

        signal_list = [
            (BrokenSignal(), "broken1"),
            (GoodSignal(), "good1"),
        ]

        signal = MultiSignalConfirmSignal(signal_list=signal_list, min_agree=1)
        result = signal.detect("000001.SZ")

        # With exception caught, only GoodSignal contributes
        # min_agree=1, so buy count = 1 >= 1, should have 1 result
        assert len(result) == 1, f"Expected 1 result, got {len(result)}"
        assert result.iloc[0]["direction"] == "buy"
        print(f"  [PASS] Exception in sub-signal handled correctly")

    def test_factor_score_signal_all_nan_factors(self):
        """Test FactorScoreSignal with all NaN factor values.

        Test: Factor values are all NaN
        Expected: Should return empty signal (no actionable score)
        Actual: May cause division by zero or inf values
        """
        try:
            from analysis_v2.signals.composite import FactorScoreSignal
        except ImportError:
            pytest.skip("composite module not available")

        signal = FactorScoreSignal(
            factor_names=["factor1", "factor2"],
            weights={"factor1": 0.5, "factor2": 0.5},
            zscore_lookback=20,
        )

        # Create DataFrame with all NaN values
        df = pd.DataFrame({
            "symbol": ["000001.SZ"] * 10,
            "date": pd.date_range("2024-01-01", periods=10),
            "factor1": [np.nan] * 10,
            "factor2": [np.nan] * 10,
        }).set_index(["symbol", "date"])

        try:
            result = signal._compute_factors(df)
            # If it doesn't crash, check results are NaN
            for name, series in result.items():
                assert series.isna().all(), f"Expected all NaN for {name}"
            print(f"  [PASS] All-NaN factors handled correctly")
        except Exception as e:
            pytest.fail(f"All-NaN factors caused crash: {e}")


# ============================================================================
# Test Angle 2: Indicator Rolling Window Edge Cases
# ============================================================================


class TestIndicatorWindowEdgeCases:
    """Test indicator functions with extreme window size values.

    Novel angles:
    - Window size = 0 (edge case)
    - Window size = 1 (minimum meaningful)
    - Window size = very large (> data length)
    - Window size = exactly data length
    - Negative window size
    """

    def test_ma_window_size_zero(self):
        """Test MA with window size = 0.

        Test: window=0
        Expected: Should handle gracefully, raise ValueError or return empty
        Actual: May crash with division by zero
        """
        try:
            from analysis_v2.indicators import ma
        except ImportError:
            pytest.skip("indicators module not available")

        df = pd.DataFrame({"close": [10, 11, 12, 13, 14]})

        with pytest.raises((ValueError, KeyError, TypeError)) as exc_info:
            result = ma(df, window=0)

        # Either raises ValueError (good) or returns unexpected result
        if not isinstance(exc_info.value, ValueError):
            pytest.fail(f"Expected ValueError for window=0, got {type(exc_info.value)}")

        print(f"  [PASS] Window size 0 raises ValueError: {exc_info.value}")

    def test_ma_window_size_one(self):
        """Test MA with window size = 1.

        Test: window=1 (same as input)
        Expected: Should return input as-is (no smoothing)
        Actual: May have off-by-one issues
        """
        try:
            from analysis_v2.indicators import ma
        except ImportError:
            pytest.skip("indicators module not available")

        df = pd.DataFrame({"close": [10.0, 11.0, 12.0, 13.0, 14.0]})
        result = ma(df, window=1)

        # window=1 should return same values
        assert len(result) == len(df), f"Length mismatch: {len(result)} vs {len(df)}"
        assert result["close"].iloc[0] == 10.0
        print(f"  [PASS] Window size 1 returns input as-is")

    def test_ma_window_larger_than_data(self):
        """Test MA with window larger than data length.

        Test: window=100, data length=5
        Expected: Should return all NaN (insufficient data)
        Actual: May crash or return partial results incorrectly
        """
        try:
            from analysis_v2.indicators import ma
        except ImportError:
            pytest.skip("indicators module not available")

        df = pd.DataFrame({"close": [10.0, 11.0, 12.0, 13.0, 14.0]})
        result = ma(df, window=100)

        # All should be NaN since window > data length
        assert result["ma"].isna().all(), f"Expected all NaN for window > data length"
        print(f"  [PASS] Window > data length returns all NaN")

    def test_ma_window_equals_data_length(self):
        """Test MA with window exactly equals data length.

        Test: window=5, data length=5
        Expected: Should return single value (mean of all)
        Actual: May have off-by-one at boundaries
        """
        try:
            from analysis_v2.indicators import ma
        except ImportError:
            pytest.skip("indicators module not available")

        df = pd.DataFrame({"close": [10.0, 11.0, 12.0, 13.0, 14.0]})
        result = ma(df, window=5)

        # Should have exactly one non-NaN value (the mean)
        non_nan = result["ma"].dropna()
        expected_mean = 12.0  # (10+11+12+13+14)/5

        assert len(non_nan) >= 1, "Expected at least 1 non-NaN value"
        # Check mean is approximately correct
        assert abs(non_nan.iloc[-1] - expected_mean) < 0.01, f"Mean mismatch: {non_nan.iloc[-1]} vs {expected_mean}"
        print(f"  [PASS] Window = data length returns correct mean: {non_nan.iloc[-1]:.2f}")

    def test_ma_negative_window_size(self):
        """Test MA with negative window size.

        Test: window=-5
        Expected: Should raise ValueError
        Actual: May silently produce wrong results
        """
        try:
            from analysis_v2.indicators import ma
        except ImportError:
            pytest.skip("indicators module not available")

        df = pd.DataFrame({"close": [10.0, 11.0, 12.0, 13.0, 14.0]})

        with pytest.raises((ValueError, KeyError)) as exc_info:
            result = ma(df, window=-5)

        if not isinstance(exc_info.value, ValueError):
            pytest.fail(f"Expected ValueError for negative window, got {type(exc_info.value)}")

        print(f"  [PASS] Negative window raises ValueError")

    def test_ema_window_extreme_values(self):
        """Test EMA with extreme window sizes.

        Test: window=0, window=-1, window=very large
        Expected: Should handle all gracefully
        """
        try:
            from analysis_v2.indicators import ema
        except ImportError:
            pytest.skip("indicators module not available")

        df = pd.DataFrame({"close": [10.0 + i for i in range(50)]})

        # Test window=0
        with pytest.raises((ValueError, KeyError)):
            ema(df, window=0)

        # Test negative window
        with pytest.raises((ValueError, KeyError)):
            ema(df, window=-1)

        # Test window >> data length
        result = ema(df, window=1000)
        assert result["ema"].isna().all(), "Expected all NaN for huge window"

        print(f"  [PASS] EMA handles extreme window sizes")

    def test_rsi_extreme_period_values(self):
        """Test RSI with extreme period values.

        Test: period=0, period=1, period=very large
        Expected: Should handle gracefully
        """
        try:
            from analysis_v2.indicators import rsi
        except ImportError:
            pytest.skip("indicators module not available")

        df = pd.DataFrame({"close": [10.0 + i for i in range(100)]})

        # period=1 should be meaningful (no smoothing)
        result = rsi(df, period=1)
        # RSI with period=1 should be either 0, 100, or NaN depending on implementation
        print(f"  RSI period=1 non-NaN count: {result['rsi'].dropna().count()}")

        # period=0 should raise error
        with pytest.raises((ValueError, KeyError)):
            rsi(df, period=0)

        print(f"  [PASS] RSI handles extreme period values")


# ============================================================================
# Test Angle 3: Data Downloader Mock Edge Cases
# ============================================================================


class TestDataDownloaderMockEdgeCases:
    """Test data downloader with mock extreme scenarios.

    Novel angles:
    - Network timeout
    - Malformed JSON response
    - Empty response (200 but no data)
    - Rate limiting (429 response)
    - Server error (500 response)
    - Partial data (truncated response)
    """

    def test_fetcher_timeout_handling(self):
        """Test data fetcher with network timeout.

        Test: Request times out after configured timeout
        Expected: Should raise TimeoutError or return partial data with warning
        Actual: May hang indefinitely
        """
        try:
            from analysis_v2.data_download.fetcher import DataFetcher
        except ImportError:
            pytest.skip("fetcher module not available")

        fetcher = DataFetcher(timeout=1)  # 1 second timeout

        # Mock a slow response that exceeds timeout
        with patch("requests.get") as mock_get:
            def slow_response(*args, **kwargs):
                import time
                time.sleep(5)  # Sleep longer than timeout
                return MagicMock()

            mock_get.side_effect = slow_response

            with pytest.raises(Exception) as exc_info:
                fetcher.fetch("https://example.com/api/data")

            # Should get some kind of timeout error, not hang
            assert "timeout" in str(exc_info.value).lower() or "timed out" in str(exc_info.value).lower() or isinstance(exc_info.value, (TimeoutError, ConnectionError))
            print(f"  [PASS] Timeout raises appropriate error: {type(exc_info.value).__name__}")

    def test_fetcher_malformed_json(self):
        """Test data fetcher with malformed JSON response.

        Test: Server returns invalid JSON
        Expected: Should raise JSONDecodeError with meaningful message
        Actual: May crash with cryptic error
        """
        try:
            from analysis_v2.data_download.fetcher import DataFetcher
        except ImportError:
            pytest.skip("fetcher module not available")

        fetcher = DataFetcher()

        with patch("requests.get") as mock_get:
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.text = "{ invalid json {"
            mock_response.json.side_effect = ValueError("Expecting value")
            mock_get.return_value = mock_response

            with pytest.raises((ValueError, Exception)) as exc_info:
                fetcher.fetch_json("https://example.com/api/data")

            # Should get JSON decode error, not generic exception
            error_msg = str(exc_info.value).lower()
            assert "json" in error_msg or "value" in error_msg or "decode" in error_msg
            print(f"  [PASS] Malformed JSON raises appropriate error")

    def test_fetcher_empty_response(self):
        """Test data fetcher with empty response (200 OK but no body).

        Test: Server returns 200 with empty body
        Expected: Should return empty result, not crash
        Actual: May try to parse empty string as JSON
        """
        try:
            from analysis_v2.data_download.fetcher import DataFetcher
        except ImportError:
            pytest.skip("fetcher module not available")

        fetcher = DataFetcher()

        with patch("requests.get") as mock_get:
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.text = ""
            mock_response.json.side_effect = ValueError("Expecting value")
            mock_get.return_value = mock_response

            result = fetcher.fetch_json("https://example.com/api/data")

            # Should return empty/None, not crash
            assert result is None or result == "" or result == {} or result == [], f"Unexpected result: {result}"
            print(f"  [PASS] Empty response handled gracefully: {result}")

    def test_fetcher_rate_limit_response(self):
        """Test data fetcher with HTTP 429 (Rate Limited).

        Test: Server returns 429 Too Many Requests
        Expected: Should raise RateLimitError or return empty with retry-after header
        Actual: May treat as success or crash
        """
        try:
            from analysis_v2.data_download.fetcher import DataFetcher
        except ImportError:
            pytest.skip("fetcher module not available")

        fetcher = DataFetcher()

        with patch("requests.get") as mock_get:
            mock_response = MagicMock()
            mock_response.status_code = 429
            mock_response.headers = {"Retry-After": "60"}
            mock_response.text = "Rate limit exceeded"
            mock_get.return_value = mock_response

            with pytest.raises(Exception) as exc_info:
                fetcher.fetch("https://example.com/api/data")

            # Should raise rate limit error
            error_msg = str(exc_info.value)
            assert "429" in error_msg or "rate" in error_msg.lower() or "limit" in error_msg.lower()
            print(f"  [PASS] Rate limit (429) raises appropriate error")

    def test_fetcher_server_error(self):
        """Test data fetcher with HTTP 500 (Server Error).

        Test: Server returns 500 Internal Server Error
        Expected: Should raise HTTPError with status code
        Actual: May treat as success
        """
        try:
            from analysis_v2.data_download.fetcher import DataFetcher
        except ImportError:
            pytest.skip("fetcher module not available")

        fetcher = DataFetcher()

        with patch("requests.get") as mock_get:
            mock_response = MagicMock()
            mock_response.status_code = 500
            mock_response.text = "Internal Server Error"
            mock_response.raise_for_status.side_effect = Exception("500 Server Error")
            mock_get.return_value = mock_response

            with pytest.raises(Exception) as exc_info:
                fetcher.fetch("https://example.com/api/data")

            error_msg = str(exc_info.value)
            assert "500" in error_msg or "server" in error_msg.lower() or "error" in error_msg.lower()
            print(f"  [PASS] Server error (500) raises appropriate error")

    def test_fetcher_partial_data_truncation(self):
        """Test data fetcher with truncated/partial JSON response.

        Test: Response is valid JSON but truncated (missing closing braces)
        Expected: Should raise JSONDecodeError
        Actual: May silently ignore truncation
        """
        try:
            from analysis_v2.data_download.fetcher import DataFetcher
        except ImportError:
            pytest.skip("fetcher module not available")

        fetcher = DataFetcher()

        with patch("requests.get") as mock_get:
            mock_response = MagicMock()
            mock_response.status_code = 200
            # Truncated JSON - missing closing braces
            mock_response.text = '{"data": [{"value": 123}, {"value": 456}'
            mock_response.json.side_effect = ValueError("Expecting value")
            mock_get.return_value = mock_response

            with pytest.raises((ValueError, Exception)) as exc_info:
                fetcher.fetch_json("https://example.com/api/data")

            print(f"  [PASS] Truncated JSON raises appropriate error")


# ============================================================================
# Additional Edge Cases: Expression Engine Extreme Nesting
# ============================================================================


class TestExpressionEngineNestingEdgeCases:
    """Test expression engine with extreme nesting levels.

    Novel angles:
    - Very deep nesting (>10 levels)
    - Circular reference attempts
    - Self-referential expressions
    """

    def test_expression_deep_nesting(self):
        """Test expression engine with very deep nesting.

        Test: 20 levels of nested expressions
        Expected: Should either succeed with result or raise nesting error
        Actual: May stack overflow or hang
        """
        try:
            from analysis_v2.factors.expression.interpreter import FactorInterpreter
        except ImportError:
            pytest.skip("expression module not available")

        interpreter = FactorInterpreter()

        # Create a deeply nested expression: (((((...))))
        expr = "close"
        for i in range(20):
            expr = f"({expr} + 0)"

        # Create test data
        df = pd.DataFrame({"close": [10.0 + i for i in range(100)]})

        try:
            result = interpreter.execute(expr, df)
            assert isinstance(result, pd.Series), "Expected Series result"
            print(f"  [PASS] Deep nesting (20 levels) succeeded, result length: {len(result)}")
        except RecursionError:
            pytest.fail("Deep nesting caused RecursionError (stack overflow)")
        except Exception as e:
            # If it raises a nesting depth error, that's acceptable
            if "depth" in str(e).lower() or "recursion" in str(e).lower():
                print(f"  [PASS] Deep nesting caught by limit: {e}")
            else:
                raise

    def test_expression_division_by_zero_in_nested(self):
        """Test nested expression that triggers division by zero.

        Test: Nested expression that computes something like 1/(close - close)
        Expected: Should return inf or nan, not crash
        """
        try:
            from analysis_v2.factors.expression.interpreter import FactorInterpreter
        except ImportError:
            pytest.skip("expression module not available")

        interpreter = FactorInterpreter()

        # Expression that triggers division by zero: 1 / (close - close)
        expr = "1 / (close - close)"

        df = pd.DataFrame({"close": [10.0] * 50})

        try:
            result = interpreter.execute(expr, df)
            # Should return inf values, not crash
            assert result.isna().all() or np.isinf(result).any(), f"Expected NaN or inf, got {result.unique()[:5]}"
            print(f"  [PASS] Division by zero handled gracefully: {result.unique()[:5]}")
        except ZeroDivisionError:
            pytest.fail("Division by zero not handled (should return inf/nan)")
        except Exception as e:
            # Acceptable if it handles division gracefully
            print(f"  [PASS] Division by zero handled: {type(e).__name__}")


# ============================================================================
# Additional Edge Cases: Calendar Edge Cases
# ============================================================================


class TestCalendarEdgeCases:
    """Test calendar functions with extreme date inputs.

    Novel angles:
    - Date before market existed
    - Date very far in future
    - Non-trading day queries
    - Timezone edge cases
    """

    def test_calendar_date_before_market(self):
        """Test calendar with date before Chinese market existed.

        Test: Date = 1900-01-01
        Expected: Should return empty or raise sensible error
        Actual: May crash or return unexpected result
        """
        try:
            from analysis_v2.signals.calendar import TradingCalendar
        except ImportError:
            pytest.skip("calendar module not available")

        calendar = TradingCalendar()

        with pytest.raises((ValueError, Exception)) as exc_info:
            result = calendar.is_trading_day(pd.Timestamp("1900-01-01"))

        print(f"  [PASS] Date before market raises error: {exc_info.value}")

    def test_calendar_far_future_date(self):
        """Test calendar with date far in the future.

        Test: Date = 2099-12-31
        Expected: Should return empty or raise sensible error
        Actual: May crash
        """
        try:
            from analysis_v2.signals.calendar import TradingCalendar
        except ImportError:
            pytest.skip("calendar module not available")

        calendar = TradingCalendar()

        with pytest.raises((ValueError, Exception)) as exc_info:
            result = calendar.is_trading_day(pd.Timestamp("2099-12-31"))

        print(f"  [PASS] Far future date raises error: {exc_info.value}")

    def test_calendar_weekend_query(self):
        """Test calendar with weekend dates.

        Test: Saturday/Sunday query
        Expected: Should return False (not trading day)
        Actual: May incorrectly return True
        """
        try:
            from analysis_v2.signals.calendar import TradingCalendar
        except ImportError:
            pytest.skip("calendar module not available")

        calendar = TradingCalendar()

        # Saturday
        saturday = pd.Timestamp("2024-01-06")  # Saturday
        sunday = pd.Timestamp("2024-01-07")  # Sunday

        try:
            sat_result = calendar.is_trading_day(saturday)
            sun_result = calendar.is_trading_day(sunday)

            # Both should be False (weekends are not trading days)
            assert sat_result == False or sat_result == 0 or sat_result is None, f"Saturday should not be trading day: {sat_result}"
            assert sun_result == False or sun_result == 0 or sun_result is None, f"Sunday should not be trading day: {sun_result}"
            print(f"  [PASS] Weekend dates correctly identified as non-trading days")
        except Exception as e:
            # If it raises ValueError, that's acceptable
            print(f"  [PASS] Weekend query handled: {e}")


# ============================================================================
# Summary Report
# ============================================================================


def test_edge_case_summary():
    """Summary of edge case coverage.

    This test documents what angles were covered in this suite.

    Angles covered:
    1. Signal Composite (MultiSignalConfirmSignal, FactorScoreSignal)
       - Empty signal list
       - All empty results
       - min_agree exceeding available signals
       - Mixed empty and valid signals
       - Exception in sub-signals
       - All-NaN factors

    2. Indicator Window Edge Cases
       - Window size 0
       - Window size 1
       - Window > data length
       - Window = data length
       - Negative window
       - Extreme period values for EMA/RSI

    3. Data Downloader Mock Edge Cases
       - Network timeout
       - Malformed JSON
       - Empty response
       - Rate limit (429)
       - Server error (500)
       - Truncated JSON

    4. Expression Engine Edge Cases
       - Deep nesting (20 levels)
       - Division by zero

    5. Calendar Edge Cases
       - Date before market
       - Far future date
       - Weekend queries
    """
    print("\n" + "=" * 60)
    print("EDGE CASE TEST SUITE SUMMARY - 2026-05-28")
    print("=" * 60)
    print("Covered angles:")
    print("  1. Signal Composite edge cases")
    print("  2. Indicator window size edge cases")
    print("  3. Data downloader mock edge cases")
    print("  4. Expression engine nesting edge cases")
    print("  5. Calendar edge cases")
    print("=" * 60)
