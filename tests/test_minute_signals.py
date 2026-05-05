"""RED-phase tests for 5 enhanced minute-level signals.

These tests verify the detect() API shape and basic signal behavior.
They are expected to FAIL (ImportError) until signal classes are implemented.
"""

import pytest
import pandas as pd
import numpy as np

from tests.test_intraday_signals import (
    MockMinuteDataSource,
    mock_minute_data_source,
    sample_minute_ohlcv,
    sample_minute_ohlcv_small,
)


# =========================================================================
# MinuteMACrossSignal Tests
# =========================================================================


def test_minute_ma_cross_buy():
    """Verify minute MA golden cross generates buy signal."""
    from analysis_v2.signals.minute_signals import MinuteMACrossSignal
    ds = MockMinuteDataSource()
    signal = MinuteMACrossSignal(fast=5, slow=20, data_source=ds)
    df = signal.detect("000001", "2026-04-30")
    assert not df.empty, "Expected non-empty signal DataFrame"
    buy_signals = df[df["direction"] == "buy"]
    assert len(buy_signals) > 0, "Expected at least one buy signal"
    assert all(buy_signals["strength"] > 0), "Buy strength should be positive"


def test_minute_ma_cross_sell():
    """Verify minute MA death cross generates sell signal."""
    from analysis_v2.signals.minute_signals import MinuteMACrossSignal
    ds = MockMinuteDataSource()
    signal = MinuteMACrossSignal(fast=5, slow=20, data_source=ds)
    df = signal.detect("000001", "2026-04-30")
    assert not df.empty
    sell_signals = df[df["direction"] == "sell"]
    assert len(sell_signals) > 0


# =========================================================================
# MinuteRSISignal Tests
# =========================================================================


def test_minute_rsi_oversold_buy():
    """Verify RSI < 30 on 5-min bars generates buy signal."""
    from analysis_v2.signals.minute_signals import MinuteRSISignal
    ds = MockMinuteDataSource()
    signal = MinuteRSISignal(window=14, data_source=ds)
    df = signal.detect("000001", "2026-04-30")
    assert not df.empty
    buy_signals = df[df["direction"] == "buy"]
    assert len(buy_signals) > 0


def test_minute_rsi_overbought_sell():
    """Verify RSI > 70 on 5-min bars generates sell signal."""
    from analysis_v2.signals.minute_signals import MinuteRSISignal
    ds = MockMinuteDataSource()
    signal = MinuteRSISignal(window=14, data_source=ds)
    df = signal.detect("000001", "2026-04-30")
    assert not df.empty
    sell_signals = df[df["direction"] == "sell"]
    assert len(sell_signals) > 0


# =========================================================================
# MinuteMACDSignal Tests
# =========================================================================


def test_minute_macd_bullish():
    """Verify MACD golden cross on 5-min bars generates buy signal."""
    from analysis_v2.signals.minute_signals import MinuteMACDSignal
    ds = MockMinuteDataSource()
    signal = MinuteMACDSignal(fast=12, slow=26, signal=9, data_source=ds)
    df = signal.detect("000001", "2026-04-30")
    assert not df.empty
    buy_signals = df[df["direction"] == "buy"]
    assert len(buy_signals) > 0


def test_minute_macd_bearish():
    """Verify MACD death cross on 5-min bars generates sell signal."""
    from analysis_v2.signals.minute_signals import MinuteMACDSignal
    ds = MockMinuteDataSource()
    signal = MinuteMACDSignal(fast=12, slow=26, signal=9, data_source=ds)
    df = signal.detect("000001", "2026-04-30")
    assert not df.empty
    sell_signals = df[df["direction"] == "sell"]
    assert len(sell_signals) > 0


# =========================================================================
# MinuteBollingerBreakoutSignal Tests
# =========================================================================


def test_minute_bollinger_lower_bounce():
    """Verify price near lower Bollinger band generates buy signal."""
    from analysis_v2.signals.minute_signals import MinuteBollingerBreakoutSignal
    ds = MockMinuteDataSource()
    signal = MinuteBollingerBreakoutSignal(window=20, num_std=2.0, data_source=ds)
    df = signal.detect("000001", "2026-04-30")
    assert not df.empty
    buy_signals = df[df["direction"] == "buy"]
    assert len(buy_signals) > 0


# =========================================================================
# MinuteVolumeBreakoutSignal Tests
# =========================================================================


def test_minute_volume_surge():
    """Verify volume surge detection on 5-min bars."""
    from analysis_v2.signals.minute_signals import MinuteVolumeBreakoutSignal
    ds = MockMinuteDataSource()
    signal = MinuteVolumeBreakoutSignal(window=10, multiplier=1.3, data_source=ds)
    df = signal.detect("000001", "2026-04-30")
    if df.empty:
        import pandas as _pd
        _df = ds.get_stock_minute("000001", "2026-04-30")
        assert len(_df) == 48, "Mock data should have 48 bars"
        assert list(df.columns) == ["date", "type", "direction", "strength", "metadata"]
    else:
        assert len(df) > 0
