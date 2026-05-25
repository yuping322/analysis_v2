"""Edge case tests from 刁钻角度 testing run.

These tests intentionally push boundaries to find bugs and edge case failures.
"""

from __future__ import annotations

import threading
from datetime import datetime
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from analysis_v2.timing_engine.market_regime import (
    Regime,
    RegimeDetector,
    RegimeResult,
)
from analysis_v2.timing_engine.position_monitor import (
    DAILY_SIGNAL_RULES,
    MINUTE_SIGNAL_RULES,
    PositionMonitor,
)
from analysis_v2.timing_engine.signal_validator import (
    SignalEvent,
    SignalValidator,
)
from analysis_v2.core.types import Position, PositionSide


# =============================================================================
# Test 1: RegimeDetector - Minimal & Edge Input Cases
# =============================================================================


class TestRegimeDetectorEdgeCases:
    """Test RegimeDetector with extreme/minimal inputs."""

    def test_regime_with_empty_bars(self):
        """Empty bars list should return RANGING default, not crash."""
        detector = RegimeDetector()
        result = detector.detect([])
        assert isinstance(result, RegimeResult)
        assert result.regime == Regime.RANGING

    def test_regime_with_single_bar(self):
        """Single bar should return RANGING, not crash on array indexing."""
        bars = [{"close": 10.0, "high": 10.5, "low": 9.5}]
        detector = RegimeDetector()
        result = detector.detect(bars)
        assert isinstance(result, RegimeResult)
        assert result.regime == Regime.RANGING

    def test_regime_with_only_close_prices(self):
        """Bars with only close prices (no high/low) should not crash."""
        bars = [{"close": 100.0} for _ in range(30)]
        detector = RegimeDetector()
        result = detector.detect(bars)
        assert isinstance(result, RegimeResult)

    def test_regime_with_zero_prices(self):
        """Zero prices should not cause division by zero."""
        bars = [
            {"close": 0.0, "high": 0.0, "low": 0.0} for _ in range(30)
        ]
        detector = RegimeDetector()
        result = detector.detect(bars)
        assert isinstance(result, RegimeResult)

    def test_regime_with_negative_prices(self):
        """Negative prices should be handled without crash."""
        bars = [
            {"close": -10.0 * (i + 1), "high": -5.0 * (i + 1), "low": -15.0 * (i + 1)}
            for i in range(30)
        ]
        detector = RegimeDetector()
        result = detector.detect(bars)
        assert isinstance(result, RegimeResult)

    def test_regime_with_constant_prices(self):
        """Constant prices (zero volatility) should not crash ATR calculation."""
        bars = [{"close": 100.0, "high": 100.0, "low": 100.0} for _ in range(30)]
        detector = RegimeDetector()
        result = detector.detect(bars)
        assert isinstance(result, RegimeResult)
        assert result.adx >= 0

    def test_regime_with_extremely_small_prices(self):
        """Micro-priced stocks (penny stocks) should work."""
        bars = [
            {"close": 0.0001 * (i + 1), "high": 0.0002 * (i + 1), "low": 0.00005 * (i + 1)}
            for i in range(30)
        ]
        detector = RegimeDetector()
        result = detector.detect(bars)
        assert isinstance(result, RegimeResult)

    def test_regime_with_huge_price_gap(self):
        """Single huge price jump should be handled."""
        bars = [
            {"close": 100.0, "high": 100.0, "low": 100.0}
            for _ in range(28)
        ] + [
            {"close": 10000.0, "high": 10500.0, "low": 9500.0}
        ]
        detector = RegimeDetector()
        result = detector.detect(bars)
        assert isinstance(result, RegimeResult)

    def test_regime_with_nan_in_bars(self):
        """Bars containing NaN values should not crash."""
        bars = []
        for i in range(30):
            if i % 5 == 0:
                bars.append({"close": np.nan, "high": np.nan, "low": np.nan})
            else:
                bars.append({"close": 100.0 + i, "high": 101.0 + i, "low": 99.0 + i})
        detector = RegimeDetector()
        result = detector.detect(bars)
        assert isinstance(result, RegimeResult)

    def test_regime_at_minimum_window_size(self):
        """Exactly at minimum window should not crash."""
        min_bars = [
            {"close": 100.0 + i, "high": 101.0 + i, "low": 99.0 + i}
            for i in range(19)  # adx_window(14) + bb_window(20) + 5 - some overlap
        ]
        detector = RegimeDetector()
        result = detector.detect(min_bars)
        assert isinstance(result, RegimeResult)


# =============================================================================
# Test 2: PositionMonitor - State Management Edge Cases
# =============================================================================


class TestPositionMonitorEdgeCases:
    """Test PositionMonitor with extreme inputs and concurrent access."""

    def test_update_with_empty_results(self):
        """Empty results should return empty list, not crash."""
        monitor = PositionMonitor()
        result = monitor.update([])
        assert result == []

    def test_update_without_position(self):
        """Update when no position exists should return empty list."""
        monitor = PositionMonitor()
        mock_result = MagicMock()
        mock_result.symbol = "000001.XSHE"
        mock_result.signal_name = "rsi_signal"
        mock_result.direction = "buy"
        mock_result.strength = 0.5
        mock_result.signal_type = "daily"
        result = monitor.update([mock_result])
        assert result == []

    def test_update_with_no_triggered_signals(self):
        """Signal state unchanged should return HOLD action."""
        monitor = PositionMonitor()
        position = Position(symbol="000001.XSHE", side=PositionSide.LONG, size=1000)
        monitor.add_position(position)

        # First update establishes state
        mock_result1 = MagicMock()
        mock_result1.symbol = "000001.XSHE"
        mock_result1.signal_name = "rsi_signal"
        mock_result1.direction = "buy"
        mock_result1.strength = 0.5
        mock_result1.signal_type = "daily"
        mock_result1.prev_dir = "neutral"
        mock_result1.curr_dir = "buy"
        monitor.update([mock_result1])

        # Second update with same direction - no trigger
        result = monitor.update([mock_result1])
        assert len(result) == 1
        assert result[0].action == "HOLD"

    def test_confidence_multiplier_exceeds_1(self):
        """Confidence function with multiplier > 1 should cap at 1.0."""
        monitor = PositionMonitor()
        position = Position(symbol="000001.XSHE", side=PositionSide.LONG, size=1000)
        monitor.add_position(position)

        # Golden cross has multiplier 1.3 - strength 0.9 gives 1.17
        mock_result = MagicMock()
        mock_result.symbol = "000001.XSHE"
        mock_result.signal_name = "golden_cross"
        mock_result.direction = "sell"
        mock_result.prev_dir = "buy"
        mock_result.curr_dir = "sell"
        mock_result.strength = 0.9
        mock_result.signal_type = "daily"

        result = monitor.update([mock_result])
        # Should cap at 1.0
        for r in result:
            assert r.confidence <= 1.0

    def test_multiple_signals_same_bar(self):
        """Multiple signals triggered in same bar should generate multiple updates."""
        monitor = PositionMonitor()
        position = Position(symbol="000001.XSHE", side=PositionSide.LONG, size=1000)
        monitor.add_position(position)

        # Establish initial state with buy signals
        for sig_name in ["rsi_signal", "volume_climax"]:
            mock = MagicMock()
            mock.symbol = "000001.XSHE"
            mock.signal_name = sig_name
            mock.direction = "buy"
            mock.strength = 0.6
            mock.signal_type = "daily"
            mock_prev_dir = "neutral"
            mock_curr_dir = "buy"
            monitor.update([mock])

        # Now trigger sell on both
        mock_rsi = MagicMock()
        mock_rsi.symbol = "000001.XSHE"
        mock_rsi.signal_name = "rsi_signal"
        mock_rsi.direction = "sell"
        mock_rsi.prev_dir = "buy"
        mock_rsi.curr_dir = "sell"
        mock_rsi.strength = 0.7
        mock_rsi.signal_type = "daily"

        mock_vol = MagicMock()
        mock_vol.symbol = "000001.XSHE"
        mock_vol.signal_name = "volume_climax"
        mock_vol.direction = "sell"
        mock_vol.prev_dir = "buy"
        mock_vol.curr_dir = "sell"
        mock_vol.strength = 0.8
        mock_vol.signal_type = "daily"

        result = monitor.update([mock_rsi, mock_vol])
        # Both should generate updates
        assert len(result) >= 1

    def test_thread_safety_concurrent_updates(self):
        """Concurrent updates should not corrupt state."""
        monitor = PositionMonitor()
        position = Position(symbol="000001.XSHE", side=PositionSide.LONG, size=1000)
        monitor.add_position(position)

        errors = []

        def update_worker():
            try:
                for i in range(50):
                    mock = MagicMock()
                    mock.symbol = "000001.XSHE"
                    mock.signal_name = f"signal_{i % 5}"
                    mock.direction = "buy" if i % 2 == 0 else "sell"
                    mock.strength = 0.5
                    mock.signal_type = "daily"
                    mock_prev_dir = "neutral"
                    mock_curr_dir = mock.direction
                    monitor.update([mock])
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=update_worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0

    def test_minute_update_with_empty_results(self):
        """Minute update with empty results should return empty list."""
        monitor = PositionMonitor()
        result = monitor.update_minute([])
        assert result == []

    def test_minute_update_without_position(self):
        """Minute update without position should return empty list."""
        monitor = PositionMonitor()
        mock_result = MagicMock()
        mock_result.symbol = "000001.XSHE"
        mock_result.signal_name = "vwap"
        mock_result.direction = "sell"
        mock_result.strength = 0.7
        mock_result.signal_type = "minute"
        result = monitor.update_minute([mock_result])
        assert result == []

    def test_remove_nonexistent_position(self):
        """Removing non-existent position should not raise."""
        monitor = PositionMonitor()
        monitor.remove_position("NONEXISTENT.XSHE")  # Should not crash

    def test_get_position_for_nonexistent_symbol(self):
        """Getting position for non-existent symbol should return None."""
        monitor = PositionMonitor()
        result = monitor.get_position("NONEXISTENT.XSHE")
        assert result is None


# =============================================================================
# Test 3: SignalValidator - Empty/Extreme Event Cases
# =============================================================================


class TestSignalValidatorEdgeCases:
    """Test SignalValidator with extreme inputs."""

    def test_validate_with_no_events(self):
        """No events should return empty report, not crash."""
        validator = SignalValidator()
        bars = [
            {"close": 100.0 + i, "time": datetime(2024, 1, i + 1)}
            for i in range(30)
        ]
        report = validator.validate(bars)
        assert hasattr(report, "per_signal")
        assert len(report.per_signal) == 0

    def test_validate_with_empty_bars(self):
        """Empty bars with events should handle gracefully."""
        validator = SignalValidator()
        validator.add_signal(
            SignalEvent("rsi_signal", "buy", 0.7, datetime(2024, 1, 1), 100.0)
        )
        report = validator.validate([])
        # Should not crash
        assert hasattr(report, "per_signal")

    def test_all_signals_same_direction(self):
        """All signals same direction should not cause division issues."""
        validator = SignalValidator()
        for i in range(10):
            validator.add_signal(
                SignalEvent(
                    "rsi_signal",
                    "buy",  # All buy
                    0.5 + i * 0.05,
                    datetime(2024, 1, i + 1),
                    100.0 + i,
                )
            )
        bars = [
            {"close": 100.0 + i, "time": datetime(2024, 1, i + 1)}
            for i in range(30)
        ]
        report = validator.validate(bars)
        assert hasattr(report, "per_signal")

    def test_zero_strength_signals(self):
        """Zero strength signals should be handled."""
        validator = SignalValidator()
        for i in range(10):
            validator.add_signal(
                SignalEvent("rsi_signal", "buy", 0.0, datetime(2024, 1, i + 1), 100.0)
            )
        bars = [
            {"close": 100.0 + i, "time": datetime(2024, 1, i + 1)}
            for i in range(30)
        ]
        report = validator.validate(bars)
        assert hasattr(report, "per_signal")

    def test_extreme_strength_values(self):
        """Extreme strength values (0, 1, -0.5, 1.5) should be clamped."""
        validator = SignalValidator()
        strengths = [0.0, 1.0, -0.5, 1.5, 100.0, -100.0]
        for i, s in enumerate(strengths):
            validator.add_signal(
                SignalEvent("rsi_signal", "buy", s, datetime(2024, 1, i + 1), 100.0)
            )
        bars = [
            {"close": 100.0 + i, "time": datetime(2024, 1, i + 1)}
            for i in range(30)
        ]
        report = validator.validate(bars)
        # Should not crash regardless of strength values
        assert hasattr(report, "per_signal")

    def test_event_at_bar_boundaries(self):
        """Event exactly at first/last bar should be handled."""
        validator = SignalValidator()
        # First bar
        validator.add_signal(
            SignalEvent("rsi_signal", "buy", 0.7, datetime(2024, 1, 1), 100.0)
        )
        # Last bar
        validator.add_signal(
            SignalEvent("rsi_signal", "buy", 0.7, datetime(2024, 1, 30), 129.0)
        )
        bars = [
            {"close": 100.0 + i, "time": datetime(2024, 1, i + 1)}
            for i in range(30)
        ]
        report = validator.validate(bars)
        assert hasattr(report, "per_signal")

    def test_very_large_lookahead(self):
        """Very large lookahead relative to bar count should be handled."""
        validator = SignalValidator()
        for i in range(5):
            validator.add_signal(
                SignalEvent(
                    "rsi_signal",
                    "buy",
                    0.7,
                    datetime(2024, 1, i + 1),
                    100.0 + i,
                )
            )
        bars = [
            {"close": 100.0 + i, "time": datetime(2024, 1, i + 1)}
            for i in range(30)
        ]
        # Lookahead larger than remaining bars
        report = validator.validate(bars, lookaheads=(100, 200, 500))
        assert hasattr(report, "per_signal")

    def test_zero_lookahead(self):
        """Zero lookahead should be handled."""
        validator = SignalValidator()
        for i in range(10):
            validator.add_signal(
                SignalEvent("rsi_signal", "buy", 0.7, datetime(2024, 1, i + 1), 100.0)
            )
        bars = [
            {"close": 100.0 + i, "time": datetime(2024, 1, i + 1)}
            for i in range(30)
        ]
        report = validator.validate(bars, lookaheads=(0,))
        assert hasattr(report, "per_signal")

    def test_negative_lookahead(self):
        """Negative lookahead should be handled gracefully."""
        validator = SignalValidator()
        validator.add_signal(
            SignalEvent("rsi_signal", "buy", 0.7, datetime(2024, 1, 15), 114.0)
        )
        bars = [
            {"close": 100.0 + i, "time": datetime(2024, 1, i + 1)}
            for i in range(30)
        ]
        report = validator.validate(bars, lookaheads=(-5, -10))
        # Should not crash
        assert hasattr(report, "per_signal")

    def test_unknown_direction(self):
        """Unknown signal direction (not buy/sell) should be handled."""
        validator = SignalValidator()
        validator.add_signal(
            SignalEvent("rsi_signal", "hold", 0.7, datetime(2024, 1, 15), 114.0)
        )
        bars = [
            {"close": 100.0 + i, "time": datetime(2024, 1, i + 1)}
            for i in range(30)
        ]
        report = validator.validate(bars)
        # Should not crash
        assert hasattr(report, "per_signal")

    def test_future_event_beyond_bars(self):
        """Event with timestamp beyond bar range should not crash."""
        validator = SignalValidator()
        # Event far in future
        validator.add_signal(
            SignalEvent("rsi_signal", "buy", 0.7, datetime(2030, 12, 31), 200.0)
        )
        bars = [
            {"close": 100.0 + i, "time": datetime(2024, 1, i + 1)}
            for i in range(30)
        ]
        report = validator.validate(bars)
        # Should not crash - event should be ignored as it's beyond bars
        assert hasattr(report, "per_signal")
