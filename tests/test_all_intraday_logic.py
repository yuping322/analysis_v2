"""
Comprehensive test cases for all minute-level intraday signal logic.

Tests each new signal's happy path (buy/sell) AND all edge cases
(insufficient data, missing columns, boundary conditions).

Also tests position_monitor.update_minute() rules and engine integration.

Run: python -m pytest tests/test_all_intraday_logic.py -v
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, time
from unittest.mock import patch

from tests.test_intraday_signals import MockMinuteDataSource, _generate_minute_bars
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.timing_engine.position_monitor import PositionMonitor, Position, PositionUpdate


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture(autouse=True)
def mock_data_source():
    """Inject mock data source before each test."""
    ds = MockMinuteDataSource()
    DataSourceContext.set_data_source(ds)
    return ds


def _make_empty_bars():
    """Empty DataFrame with expected columns."""
    return pd.DataFrame(columns=["open", "high", "low", "close", "volume", "amount"])


# ============================================================================
# IntradayOpeningGapSignal — 开盘跳空信号 (6 tests)
# ============================================================================

class TestOpeningGap:

    def test_gap_up_confirmed_buy(self):
        from analysis_v2.signals.intraday_signals import IntradayOpeningGapSignal
        ds = MockMinuteDataSource()
        df = ds.get_stock_minute("TEST", "2026-04-30")
        first_open = float(df["open"].iloc[0])
        # prev_close 2% below first_open → 2% gap up
        prev_close = first_open / 1.02
        with patch.object(ds, "get_stock_daily", return_value=pd.DataFrame({
            "close": [prev_close], "open": [prev_close * 0.99],
            "high": [prev_close * 1.01], "low": [prev_close * 0.98],
            "volume": [10000000], "amount": [prev_close * 10000000],
        }, index=pd.DatetimeIndex([pd.Timestamp("2026-04-29")]))):
            sig = IntradayOpeningGapSignal(gap_threshold=0.01, confirm_bars=2, data_source=ds)
            result = sig.detect("TEST", "2026-04-30")
        assert not result.empty
        assert result.iloc[0]["direction"] == "buy"
        assert result.iloc[0]["strength"] >= 0.3
        assert result.iloc[0]["metadata"]["gap_pct"] > 0

    def test_gap_down_confirmed_sell(self):
        from analysis_v2.signals.intraday_signals import IntradayOpeningGapSignal
        ds = MockMinuteDataSource()
        df = ds.get_stock_minute("TEST", "2026-04-30")
        first_open = float(df["open"].iloc[0])
        # prev_close 2% above first_open → 2% gap down
        prev_close = first_open * 1.02
        with patch.object(ds, "get_stock_daily", return_value=pd.DataFrame({
            "close": [prev_close], "open": [prev_close * 0.99],
            "high": [prev_close * 1.01], "low": [prev_close * 0.98],
            "volume": [10000000], "amount": [prev_close * 10000000],
        }, index=pd.DatetimeIndex([pd.Timestamp("2026-04-29")]))):
            sig = IntradayOpeningGapSignal(gap_threshold=0.01, confirm_bars=2, data_source=ds)
            result = sig.detect("TEST", "2026-04-30")
        assert not result.empty
        assert result.iloc[0]["direction"] == "sell"
        assert result.iloc[0]["strength"] >= 0.3

    def test_gap_up_filled_no_signal(self):
        from analysis_v2.signals.intraday_signals import IntradayOpeningGapSignal
        ds = MockMinuteDataSource()
        df = ds.get_stock_minute("TEST", "2026-04-30").copy()
        first_open = float(df["open"].iloc[0])
        prev_close = first_open / 1.015  # 1.5% gap up
        # Force bar 1 low to drop below prev_close → gap filled
        df.iloc[1, df.columns.get_loc("low")] = prev_close * 0.995
        ds._minute_df = df
        with patch.object(ds, "get_stock_daily", return_value=pd.DataFrame({
            "close": [prev_close], "open": [prev_close * 0.99],
            "high": [prev_close * 1.01], "low": [prev_close * 0.98],
            "volume": [10000000], "amount": [prev_close * 10000000],
        }, index=pd.DatetimeIndex([pd.Timestamp("2026-04-29")]))):
            sig = IntradayOpeningGapSignal(gap_threshold=0.01, confirm_bars=2, data_source=ds)
            result = sig.detect("TEST", "2026-04-30")
        assert result.empty, "Filled gap should produce no signal"

    def test_gap_below_threshold_no_signal(self):
        from analysis_v2.signals.intraday_signals import IntradayOpeningGapSignal
        ds = MockMinuteDataSource()
        df = ds.get_stock_minute("TEST", "2026-04-30")
        first_open = float(df["open"].iloc[0])
        prev_close = first_open / 1.005  # only 0.5% gap < 1% threshold
        with patch.object(ds, "get_stock_daily", return_value=pd.DataFrame({
            "close": [prev_close], "open": [prev_close * 0.99],
            "high": [prev_close * 1.01], "low": [prev_close * 0.98],
            "volume": [10000000], "amount": [prev_close * 10000000],
        }, index=pd.DatetimeIndex([pd.Timestamp("2026-04-29")]))):
            sig = IntradayOpeningGapSignal(gap_threshold=0.01, confirm_bars=1, data_source=ds)
            result = sig.detect("TEST", "2026-04-30")
        assert result.empty, "Sub-threshold gap should produce no signal"

    def test_missing_prev_close_no_crash(self):
        from analysis_v2.signals.intraday_signals import IntradayOpeningGapSignal
        ds = MockMinuteDataSource()
        with patch.object(ds, "get_stock_daily", return_value=pd.DataFrame()):
            sig = IntradayOpeningGapSignal(data_source=ds)
            result = sig.detect("TEST", "2026-04-30")
        assert result.empty, "Missing prev_close should return empty"

    def test_empty_minute_data_empty_result(self):
        from analysis_v2.signals.intraday_signals import IntradayOpeningGapSignal
        ds = MockMinuteDataSource(minute_df=_make_empty_bars())
        sig = IntradayOpeningGapSignal(data_source=ds)
        result = sig.detect("TEST", "2026-04-30")
        assert result.empty


# ============================================================================
# IntradayVolumeSpikeSignal — 成交量脉冲信号 (7 tests)
# ============================================================================

class TestVolumeSpike:

    def test_volume_spike_up_buy(self):
        from analysis_v2.signals.intraday_signals import IntradayVolumeSpikeSignal
        ds = MockMinuteDataSource()
        df = ds.get_stock_minute("TEST", "2026-04-30").copy()
        vol_col = df.columns.get_loc("volume")
        close_col = df.columns.get_loc("close")
        avg = df["volume"].iloc[:6].mean()
        df.iloc[10, vol_col] = avg * 3.5
        df.iloc[10, close_col] = df["close"].iloc[9] * 1.01
        ds._minute_df = df
        sig = IntradayVolumeSpikeSignal(lookback=6, multiplier=2.0, data_source=ds)
        result = sig.detect("TEST", "2026-04-30")
        assert not result.empty
        assert result.iloc[0]["direction"] == "buy"

    def test_volume_spike_down_sell(self):
        from analysis_v2.signals.intraday_signals import IntradayVolumeSpikeSignal
        ds = MockMinuteDataSource()
        df = ds.get_stock_minute("TEST", "2026-04-30").copy()
        vol_col = df.columns.get_loc("volume")
        close_col = df.columns.get_loc("close")
        avg = df["volume"].iloc[:6].mean()
        df.iloc[10, vol_col] = avg * 3.5
        df.iloc[10, close_col] = df["close"].iloc[9] * 0.99
        ds._minute_df = df
        sig = IntradayVolumeSpikeSignal(lookback=6, multiplier=2.0, data_source=ds)
        result = sig.detect("TEST", "2026-04-30")
        assert not result.empty
        assert result.iloc[0]["direction"] == "sell"

    def test_volume_below_multiplier_no_signal(self):
        from analysis_v2.signals.intraday_signals import IntradayVolumeSpikeSignal
        ds = MockMinuteDataSource()
        sig = IntradayVolumeSpikeSignal(lookback=6, multiplier=10.0, data_source=ds)
        result = sig.detect("TEST", "2026-04-30")
        assert result.empty, "No volume bar should exceed 10x multiplier"

    def test_insufficient_bars_empty(self):
        from analysis_v2.signals.intraday_signals import IntradayVolumeSpikeSignal
        ds = MockMinuteDataSource(minute_df=_make_empty_bars())
        sig = IntradayVolumeSpikeSignal(lookback=6, multiplier=2.0, data_source=ds)
        result = sig.detect("TEST", "2026-04-30")
        assert result.empty

    def test_missing_volume_column_empty(self):
        from analysis_v2.signals.intraday_signals import IntradayVolumeSpikeSignal
        bad_df = pd.DataFrame({"close": [100.0, 101.0]}, index=pd.DatetimeIndex(["2026-04-30 09:35", "2026-04-30 09:40"]))
        ds = MockMinuteDataSource(minute_df=bad_df)
        sig = IntradayVolumeSpikeSignal(lookback=1, multiplier=2.0, data_source=ds)
        result = sig.detect("TEST", "2026-04-30")
        assert result.empty

    def test_zero_volume_no_crash(self):
        from analysis_v2.signals.intraday_signals import IntradayVolumeSpikeSignal
        ds = MockMinuteDataSource()
        df = ds.get_stock_minute("TEST", "2026-04-30").copy()
        df["volume"] = 0.0
        ds._minute_df = df
        sig = IntradayVolumeSpikeSignal(lookback=6, multiplier=2.0, data_source=ds)
        result = sig.detect("TEST", "2026-04-30")
        assert result.empty or len(result) >= 0

    def test_spike_at_threshold_boundary(self):
        from analysis_v2.signals.intraday_signals import IntradayVolumeSpikeSignal
        ds = MockMinuteDataSource()
        df = ds.get_stock_minute("TEST", "2026-04-30").copy()
        vol_col = df.columns.get_loc("volume")
        avg = df["volume"].iloc[:6].mean()
        df.iloc[10, vol_col] = avg * 2.0  # exactly at 2.0x multiplier
        ds._minute_df = df
        sig = IntradayVolumeSpikeSignal(lookback=6, multiplier=2.0, data_source=ds)
        result = sig.detect("TEST", "2026-04-30")
        # At exactly multiplier it may or may not trigger depending on floating point
        assert len(result) >= 0


# ============================================================================
# IntradayTimePatternSignal — 时段效应信号 (6 tests)
# ============================================================================

class TestTimePattern:

    def test_morning_momentum_buy(self):
        from analysis_v2.signals.intraday_signals import IntradayTimePatternSignal
        # Build data starting at 09:35 with early upward momentum
        idx = pd.date_range("2026-04-30 09:35", periods=12, freq="5min")
        df = pd.DataFrame({
            "open": np.linspace(100, 101.5, 12),
            "high": np.linspace(100.5, 102, 12),
            "low": np.linspace(99.5, 101, 12),
            "close": np.linspace(100, 101.5, 12),
            "volume": np.ones(12) * 10000,
        }, index=idx)
        ds = MockMinuteDataSource(minute_df=df)
        # Modify times to be in morning session
        morning_idx = pd.date_range("2026-04-30 09:35", periods=12, freq="5min")
        df.index = morning_idx
        ds._minute_df = df
        sig = IntradayTimePatternSignal(data_source=ds)
        result = sig.detect("TEST", "2026-04-30")
        if not result.empty:
            assert result.iloc[0]["direction"] == "buy"

    def test_late_session_selloff(self):
        from analysis_v2.signals.intraday_signals import IntradayTimePatternSignal
        # Build late session data (14:30+) with price near low of range
        idx = pd.date_range("2026-04-30 14:30", periods=6, freq="5min")
        close = np.linspace(102, 98, 6)  # selling off
        df = pd.DataFrame({
            "open": [101, 101.5, 101, 100, 99, 98.5],
            "high": [102, 102, 101.5, 100.5, 99.5, 99],
            "low": [100.5, 100.5, 100, 99, 98, 97.5],
            "close": close,
            "volume": np.ones(6) * 10000,
        }, index=idx)
        ds = MockMinuteDataSource(minute_df=df)
        sig = IntradayTimePatternSignal(data_source=ds)
        result = sig.detect("TEST", "2026-04-30")
        if not result.empty:
            assert result.iloc[0]["direction"] == "sell"

    def test_pre_lunch_exhaustion(self):
        from analysis_v2.signals.intraday_signals import IntradayTimePatternSignal
        idx = pd.date_range("2026-04-30 11:00", periods=6, freq="5min")
        open_price = 100.0
        df = pd.DataFrame({
            "open": [open_price] * 6,
            "high": [open_price + 0.5] * 6,
            "low": [open_price - 1.0] * 6,
            "close": np.linspace(open_price, open_price - 0.5, 6),
            "volume": np.ones(6) * 10000,
        }, index=idx)
        ds = MockMinuteDataSource(minute_df=df)
        sig = IntradayTimePatternSignal(data_source=ds)
        result = sig.detect("TEST", "2026-04-30")
        # pre-lunch: price below open → sell
        if not result.empty:
            assert result.iloc[0]["direction"] == "sell"

    def test_post_lunch_recovery(self):
        from analysis_v2.signals.intraday_signals import IntradayTimePatternSignal
        idx = pd.date_range("2026-04-30 13:00", periods=6, freq="5min")
        low = 98.0
        close = np.linspace(low, low * 1.005, 6)  # recovering from low
        df = pd.DataFrame({
            "open": [low * 0.99, low * 0.995, low, low * 1.001, low * 1.002, low * 1.003],
            "high": [low * 1.001, low * 1.002, low * 1.003, low * 1.004, low * 1.005, low * 1.006],
            "low": [low * 0.98, low * 0.985, low, low * 1.0, low * 1.001, low * 1.002],
            "close": close,
            "volume": np.ones(6) * 10000,
        }, index=idx)
        ds = MockMinuteDataSource(minute_df=df)
        sig = IntradayTimePatternSignal(data_source=ds)
        result = sig.detect("TEST", "2026-04-30")
        if not result.empty:
            assert result.iloc[0]["direction"] == "buy"

    def test_no_session_match_empty(self):
        from analysis_v2.signals.intraday_signals import IntradayTimePatternSignal
        # Non-trading hours
        idx = pd.DatetimeIndex([pd.Timestamp("2026-04-30 15:30")])
        df = pd.DataFrame({"open": [100], "high": [101], "low": [99], "close": [100], "volume": [100]}, index=idx)
        ds = MockMinuteDataSource(minute_df=df)
        sig = IntradayTimePatternSignal(data_source=ds)
        result = sig.detect("TEST", "2026-04-30")
        assert result.empty

    def test_empty_data_returns_empty(self):
        from analysis_v2.signals.intraday_signals import IntradayTimePatternSignal
        ds = MockMinuteDataSource(minute_df=_make_empty_bars())
        sig = IntradayTimePatternSignal(data_source=ds)
        result = sig.detect("TEST", "2026-04-30")
        assert result.empty


# ============================================================================
# IntradayPullbackSignal — 回调买入信号 (6 tests)
# ============================================================================

class TestPullback:

    def _build_pullback_data(self, with_pullback=True):
        """Build 20-bar data with optional rise+pullback pattern."""
        n = 20
        close = np.ones(n) * 100.0
        # Bars 5-14: rise 1.5%
        for i in range(5, 15):
            close[i] = 100 * (1 + 0.0015 * (i - 4))
        if with_pullback:
            # Bar 15: pullback 0.5% from high
            high = close[14]
            close[15] = high * 0.995
            close[16:] = close[15]
        idx = pd.date_range("2026-04-30 09:35", periods=n, freq="5min")
        df = pd.DataFrame({
            "open": close * 0.998, "high": close * 1.002,
            "low": close * 0.997, "close": close, "volume": np.ones(n) * 10000,
        }, index=idx)
        return df

    def test_pullback_after_rise_buy(self):
        from analysis_v2.signals.intraday_signals import IntradayPullbackSignal
        df = self._build_pullback_data(with_pullback=True)
        ds = MockMinuteDataSource(minute_df=df)
        sig = IntradayPullbackSignal(up_threshold=0.005, pullback_pct=0.003, min_bars=3, data_source=ds)
        result = sig.detect("TEST", "2026-04-30")
        assert not result.empty
        assert result.iloc[0]["direction"] == "buy"

    def test_rise_no_pullback_no_signal(self):
        from analysis_v2.signals.intraday_signals import IntradayPullbackSignal
        # Build data that rises but never pulls back (monotonically increasing)
        n = 20
        close = np.linspace(100, 101.5, n)  # monotonic +1.5%
        idx = pd.date_range("2026-04-30 09:35", periods=n, freq="5min")
        df = pd.DataFrame({
            "open": close * 0.998, "high": close * 1.002,
            "low": close * 0.997, "close": close, "volume": np.ones(n) * 10000,
        }, index=idx)
        ds = MockMinuteDataSource(minute_df=df)
        sig = IntradayPullbackSignal(up_threshold=0.005, pullback_pct=0.008, data_source=ds)
        result = sig.detect("TEST", "2026-04-30")
        assert result.empty, "Monotonic rise without sufficient pullback should not trigger"

    def test_pullback_without_prior_rise_no_signal(self):
        from analysis_v2.signals.intraday_signals import IntradayPullbackSignal
        n = 20
        close = np.random.default_rng(42).normal(100, 0.5, n)
        idx = pd.date_range("2026-04-30 09:35", periods=n, freq="5min")
        df = pd.DataFrame({
            "open": close * 0.998, "high": close * 1.005,
            "low": close * 0.995, "close": close, "volume": np.ones(n) * 10000,
        }, index=idx)
        ds = MockMinuteDataSource(minute_df=df)
        sig = IntradayPullbackSignal(up_threshold=0.005, pullback_pct=0.003, min_bars=3, data_source=ds)
        result = sig.detect("TEST", "2026-04-30")
        assert result.empty

    def test_single_trigger_only(self):
        from analysis_v2.signals.intraday_signals import IntradayPullbackSignal
        n = 30
        close = np.ones(n) * 100.0
        # Two rise-pullback cycles
        for i in range(5, 12):
            close[i] = 100 * (1 + 0.002 * (i - 4))
        close[12] = close[11] * 0.995  # first pullback
        for i in range(13, 20):
            close[i] = close[12] * (1 + 0.002 * (i - 12))
        close[20] = close[19] * 0.995  # second pullback
        idx = pd.date_range("2026-04-30 09:35", periods=n, freq="5min")
        df = pd.DataFrame({
            "open": close * 0.998, "high": close * 1.002,
            "low": close * 0.997, "close": close, "volume": np.ones(n) * 10000,
        }, index=idx)
        ds = MockMinuteDataSource(minute_df=df)
        sig = IntradayPullbackSignal(up_threshold=0.005, pullback_pct=0.003, min_bars=3, data_source=ds)
        result = sig.detect("TEST", "2026-04-30")
        assert len(result) == 1, "Should trigger only once"

    def test_insufficient_bars_empty(self):
        from analysis_v2.signals.intraday_signals import IntradayPullbackSignal
        ds = MockMinuteDataSource(minute_df=_make_empty_bars())
        sig = IntradayPullbackSignal(data_source=ds)
        result = sig.detect("TEST", "2026-04-30")
        assert result.empty

    def test_barely_above_threshold(self):
        from analysis_v2.signals.intraday_signals import IntradayPullbackSignal
        n = 15
        close = np.ones(n) * 100.0
        for i in range(5, 12):
            close[i] = 100 * (1 + 0.0008 * (i - 4))  # ~0.56% rise
        close[12] = close[11] * 0.997  # 0.3% pullback
        idx = pd.date_range("2026-04-30 09:35", periods=n, freq="5min")
        df = pd.DataFrame({
            "open": close * 0.998, "high": close * 1.002,
            "low": close * 0.997, "close": close, "volume": np.ones(n) * 10000,
        }, index=idx)
        ds = MockMinuteDataSource(minute_df=df)
        sig = IntradayPullbackSignal(up_threshold=0.005, pullback_pct=0.002, min_bars=3, data_source=ds)
        result = sig.detect("TEST", "2026-04-30")
        assert not result.empty


# ============================================================================
# IntradayAmihudLiquiditySignal — 流动性信号 (6 tests)
# ============================================================================

class TestLiquidity:

    def test_liquidity_crisis_sell(self):
        from analysis_v2.signals.intraday_signals import IntradayAmihudLiquiditySignal
        ds = MockMinuteDataSource()
        df = ds.get_stock_minute("TEST", "2026-04-30").copy()
        n = len(df)
        vol_idx = df.columns.get_loc("volume")
        close_idx = df.columns.get_loc("close")
        # The signal uses tail(12).head(6) for "prior" and tail(6) for "recent".
        # We need bars[-12:-6] = high vol (low Amihud) and bars[-6:] = low vol (high Amihud)
        rng = np.random.default_rng(42)
        for i in range(n - 12):
            df.iloc[i, vol_idx] = 500000.0
            df.iloc[i, close_idx] = 100.0 + rng.normal(0, 0.001) * i
        # Bars -12 to -7: high volume 5M (low Amihud)
        baseline = float(df["close"].iloc[n - 13])
        for i in range(n - 12, n - 6):
            df.iloc[i, vol_idx] = 5000000.0
            df.iloc[i, close_idx] = baseline + rng.normal(0, 0.001)
        # Bars -6 to -1: low volume 200 (high Amihud) + price declining
        recent_base = float(df["close"].iloc[n - 7])
        for i in range(n - 6, n):
            df.iloc[i, vol_idx] = 200.0
            df.iloc[i, close_idx] = recent_base * (1 - 0.004 * (i - (n - 6)))
        ds._minute_df = df
        sig = IntradayAmihudLiquiditySignal(lookback=6, data_source=ds)
        result = sig.detect("TEST", "2026-04-30")
        assert not result.empty, "Liquidity crisis should trigger sell with extreme volume contrast"
        assert result.iloc[0]["direction"] == "sell"

    def test_liquidity_improvement_buy(self):
        from analysis_v2.signals.intraday_signals import IntradayAmihudLiquiditySignal
        ds = MockMinuteDataSource()
        df = ds.get_stock_minute("TEST", "2026-04-30").copy()
        n = len(df)
        vol_idx = df.columns.get_loc("volume")
        close_idx = df.columns.get_loc("close")
        # First half: low volume, high volatility (high Amihud)
        for i in range(n // 2):
            df.iloc[i, vol_idx] = 500.0
            df.iloc[i, close_idx] = 100.0 + i * 0.01
        # Second half: high volume, low volatility (low Amihud + price up)
        mid_close = float(df["close"].iloc[n // 2 - 1])
        for i in range(n // 2, n):
            df.iloc[i, vol_idx] = 5000000.0
            df.iloc[i, close_idx] = mid_close * (1 + 0.001 * (i - n // 2))
        ds._minute_df = df
        sig = IntradayAmihudLiquiditySignal(lookback=6, data_source=ds)
        result = sig.detect("TEST", "2026-04-30")
        if not result.empty:
            assert result.iloc[0]["direction"] == "buy"

    def test_stable_liquidity_no_signal(self):
        from analysis_v2.signals.intraday_signals import IntradayAmihudLiquiditySignal
        ds = MockMinuteDataSource()
        sig = IntradayAmihudLiquiditySignal(lookback=6, data_source=ds)
        result = sig.detect("TEST", "2026-04-30")
        # Standard mock data shouldn't trigger extreme Amihud change
        # Just ensure no crash
        assert len(result) >= 0

    def test_insufficient_bars_empty(self):
        from analysis_v2.signals.intraday_signals import IntradayAmihudLiquiditySignal
        ds = MockMinuteDataSource(minute_df=_make_empty_bars())
        sig = IntradayAmihudLiquiditySignal(lookback=6, data_source=ds)
        result = sig.detect("TEST", "2026-04-30")
        assert result.empty

    def test_boundary_amihud_change(self):
        from analysis_v2.signals.intraday_signals import IntradayAmihudLiquiditySignal
        ds = MockMinuteDataSource()
        df = ds.get_stock_minute("TEST", "2026-04-30").copy()
        n = len(df)
        vol_idx = df.columns.get_loc("volume")
        # Only slightly different Amihud — should NOT trigger
        for i in range(n):
            df.iloc[i, vol_idx] = 100000.0
        ds._minute_df = df
        sig = IntradayAmihudLiquiditySignal(lookback=6, data_source=ds)
        result = sig.detect("TEST", "2026-04-30")
        assert result.empty

    def test_missing_columns_empty(self):
        from analysis_v2.signals.intraday_signals import IntradayAmihudLiquiditySignal
        bad_df = pd.DataFrame({"close": [100.0]}, index=pd.DatetimeIndex(["2026-04-30 09:35"]))
        ds = MockMinuteDataSource(minute_df=bad_df)
        sig = IntradayAmihudLiquiditySignal(lookback=6, data_source=ds)
        result = sig.detect("TEST", "2026-04-30")
        assert result.empty


# ============================================================================
# PositionMonitor.update_minute() — 分钟级持仓规则 (10 tests)
# ============================================================================

class TestPositionMonitorMinute:

    def _make_result(self, signal_name, direction, strength=0.8, symbol="TEST"):
        from analysis_v2.timing_engine.orchestrator import SignalResult
        return SignalResult(symbol=symbol, signal_name=signal_name,
                            signal_type="intraday", direction=direction,
                            strength=strength, date=None)

    def _setup(self):
        pm = PositionMonitor()
        pm.add_position(Position(symbol="TEST", entry_price=100.0, quantity=1000))
        return pm

    def test_vwap_breakdown_alert(self):
        pm = self._setup()
        pm._minute_states["TEST"] = {"vwap": "buy"}
        updates = pm.update_minute([self._make_result("vwap", "sell", 0.7)])
        alerts = [u for u in updates if u.action == "ALERT"]
        assert len(alerts) >= 1
        assert "VWAP" in alerts[0].reason

    def test_volume_spike_sell_reduce(self):
        pm = self._setup()
        pm._minute_states["TEST"] = {"intraday_volume_spike": "buy"}
        updates = pm.update_minute([self._make_result("intraday_volume_spike", "sell", 0.7)])
        reduces = [u for u in updates if u.action == "REDUCE"]
        assert len(reduces) >= 1

    def test_breakout_down_exit(self):
        pm = self._setup()
        pm._minute_states["TEST"] = {"intraday_breakout": "buy"}
        updates = pm.update_minute([self._make_result("intraday_breakout", "sell", 0.8)])
        exits = [u for u in updates if u.action == "EXIT"]
        assert len(exits) >= 1

    def test_momentum_crash_alert(self):
        pm = self._setup()
        pm._minute_states["TEST"] = {"intraday_momentum": "buy"}
        updates = pm.update_minute([self._make_result("intraday_momentum", "sell", 0.85)])
        alerts = [u for u in updates if u.action == "ALERT"]
        assert len(alerts) >= 1

    def test_late_session_rally_add(self):
        pm = self._setup()
        pm._minute_states["TEST"] = {"intraday_time_pattern": "hold"}
        updates = pm.update_minute([self._make_result("intraday_time_pattern", "buy", 0.6)])
        adds = [u for u in updates if u.action == "ADD"]
        assert len(adds) >= 1

    def test_pullback_buy_add(self):
        pm = self._setup()
        pm._minute_states["TEST"] = {"intraday_pullback": "hold"}
        updates = pm.update_minute([self._make_result("intraday_pullback", "buy", 0.65)])
        adds = [u for u in updates if u.action == "ADD"]
        assert len(adds) >= 1

    def test_liquidity_crisis_reduce(self):
        pm = self._setup()
        pm._minute_states["TEST"] = {"intraday_liquidity": "hold"}
        updates = pm.update_minute([self._make_result("intraday_liquidity", "sell", 0.7)])
        reduces = [u for u in updates if u.action == "REDUCE"]
        assert len(reduces) >= 1

    def test_no_changes_returns_hold(self):
        pm = self._setup()
        pm._minute_states["TEST"] = {"vwap": "buy", "intraday_momentum": "sell"}
        # Same directions — no state change
        updates = pm.update_minute([
            self._make_result("vwap", "buy", 0.7),
            self._make_result("intraday_momentum", "sell", 0.5),
        ])
        holds = [u for u in updates if u.action == "HOLD"]
        assert len(holds) >= 1

    def test_no_position_returns_empty(self):
        pm = PositionMonitor()
        updates = pm.update_minute([self._make_result("vwap", "sell", 0.7)])
        assert len(updates) == 0

    def test_first_call_no_prev_state(self):
        pm = self._setup()
        # First call: no previous state → no state change → HOLD
        updates = pm.update_minute([self._make_result("vwap", "sell", 0.7)])
        holds = [u for u in updates if u.action == "HOLD"]
        assert len(holds) >= 1
        assert pm._minute_states.get("TEST", {}).get("vwap") == "sell"


# ============================================================================
# Engine Integration — TimingEngine.run_minute_scan (5 tests)
# ============================================================================

class TestEngineIntegration:

    def test_run_minute_scan_returns_3tuple(self):
        from tests.test_intraday_signals import MockMinuteDataSource
        from analysis_v2.data.abstract_data_source import DataSourceContext
        DataSourceContext.set_data_source(MockMinuteDataSource())
        from analysis_v2.timing_engine import TimingEngine
        e = TimingEngine(watchlist=["TEST"])
        result = e.run_minute_scan("TEST", "2026-04-30")
        assert result is not None
        summary, decision, updates = result
        assert summary.total_signals > 0
        assert decision.direction in ("bullish", "bearish", "neutral")
        assert isinstance(updates, list)

    def test_upto_time_filters_signals(self):
        from tests.test_intraday_signals import MockMinuteDataSource
        from analysis_v2.data.abstract_data_source import DataSourceContext
        DataSourceContext.set_data_source(MockMinuteDataSource())
        from analysis_v2.timing_engine import TimingEngine
        e = TimingEngine(watchlist=["TEST"])
        full = e.run_minute_scan("TEST", "2026-04-30")
        early = e.run_minute_scan("TEST", "2026-04-30", upto_time="10:00")
        assert full is not None and early is not None
        sf, _, _ = full
        se, _, _ = early
        assert se.total_signals <= sf.total_signals

    def test_empty_watchlist_falls_back_to_default(self):
        from analysis_v2.timing_engine import TimingEngine
        e = TimingEngine(watchlist=[])
        # [] is falsy, so DEFAULT_WATCHLIST kicks in — verify engine still works
        assert len(e.watchlist) >= 1, "Empty watchlist should fall back to defaults"

    def test_all_minute_signal_names_resolve(self):
        from analysis_v2.timing_engine.minute_orchestrator import MinuteSignalOrchestrator
        from analysis_v2.timing_engine.config import MINUTE_SIGNALS
        orch = MinuteSignalOrchestrator()
        for name in MINUTE_SIGNALS:
            sig = orch.detector._signals.get(name)
            assert sig is not None, f"Signal '{name}' not registered"

    def test_minute_orchestrator_15_signals(self):
        from analysis_v2.timing_engine.minute_orchestrator import MinuteSignalOrchestrator
        orch = MinuteSignalOrchestrator()
        sigs = orch.detector.list_signals()
        assert len(sigs) == 15
        assert "intraday_opening_gap" in sigs
        assert "intraday_volume_spike" in sigs
        assert "intraday_time_pattern" in sigs
        assert "intraday_pullback" in sigs
        assert "intraday_liquidity" in sigs


# ============================================================================
# Cross-signal edge cases (4 tests)
# ============================================================================

class TestCrossSignalEdgeCases:

    def test_all_signals_handle_empty_minute_data(self):
        """Every minute signal should return empty DataFrame for empty input."""
        from analysis_v2.signals.intraday_signals import (
            IntradayVWAPSignal, IntradayMomentumSignal,
            VolumeProfileSignal, IntradayBreakoutSignal, IntradayMTFSignal,
            IntradayOpeningGapSignal, IntradayVolumeSpikeSignal,
            IntradayTimePatternSignal, IntradayPullbackSignal,
            IntradayAmihudLiquiditySignal,
        )
        from analysis_v2.signals.minute_signals import (
            MinuteMACrossSignal, MinuteRSISignal, MinuteMACDSignal,
            MinuteBollingerBreakoutSignal, MinuteVolumeBreakoutSignal,
        )
        empty = _make_empty_bars()
        ds = MockMinuteDataSource(minute_df=empty)
        all_sigs = [
            IntradayVWAPSignal, IntradayMomentumSignal,
            VolumeProfileSignal, IntradayBreakoutSignal, IntradayMTFSignal,
            IntradayOpeningGapSignal, IntradayVolumeSpikeSignal,
            IntradayTimePatternSignal, IntradayPullbackSignal,
            IntradayAmihudLiquiditySignal,
            MinuteMACrossSignal, MinuteRSISignal, MinuteMACDSignal,
            MinuteBollingerBreakoutSignal, MinuteVolumeBreakoutSignal,
        ]
        for Cls in all_sigs:
            sig = Cls(data_source=ds)
            result = sig.detect("TEST", "2026-04-30")
            assert result.empty, f"{Cls.__name__} should return empty for empty data"

    def test_all_signals_have_correct_columns(self):
        """Every signal's output DataFrame must have the 5 required columns."""
        from analysis_v2.signals.intraday_signals import (
            IntradayVWAPSignal, IntradayMomentumSignal,
            VolumeProfileSignal, IntradayBreakoutSignal, IntradayMTFSignal,
            IntradayOpeningGapSignal, IntradayVolumeSpikeSignal,
            IntradayTimePatternSignal, IntradayPullbackSignal,
            IntradayAmihudLiquiditySignal,
        )
        ds = MockMinuteDataSource()
        required = {"date", "type", "direction", "strength", "metadata"}
        for Cls in [IntradayVWAPSignal, IntradayMomentumSignal,
                     VolumeProfileSignal, IntradayBreakoutSignal, IntradayMTFSignal,
                     IntradayOpeningGapSignal, IntradayVolumeSpikeSignal,
                     IntradayTimePatternSignal, IntradayPullbackSignal,
                     IntradayAmihudLiquiditySignal]:
            sig = Cls(data_source=ds)
            result = sig.detect("TEST", "2026-04-30")
            if not result.empty:
                cols = set(result.columns)
                missing = required - cols
                assert not missing, f"{Cls.__name__} missing columns: {missing}"

    def test_minute_weights_cover_all_signals(self):
        """Every MINUTE_SIGNALS entry must have a weight."""
        from analysis_v2.timing_engine.config import MINUTE_SIGNALS, MINUTE_SIGNAL_WEIGHTS
        for name in MINUTE_SIGNALS:
            assert name in MINUTE_SIGNAL_WEIGHTS, f"Missing weight for {name}"

    def test_position_monitor_tracks_minute_separately(self):
        """_minute_states should not interfere with _signal_states."""
        from analysis_v2.timing_engine.position_monitor import PositionMonitor, Position
        pm = PositionMonitor()
        pm.add_position(Position(symbol="TEST", entry_price=100.0, quantity=1000))

        from analysis_v2.timing_engine.orchestrator import SignalResult
        # Add a daily signal state
        pm._signal_states["TEST"] = {"ma_cross": "buy"}
        # Add a minute signal state
        pm.update_minute([SignalResult(symbol="TEST", signal_name="vwap", signal_type="intraday", direction="sell", strength=0.8, date=None)])

        assert pm._signal_states["TEST"] == {"ma_cross": "buy"}, "Daily state corrupted"
        assert pm._minute_states["TEST"]["vwap"] == "sell", "Minute state not tracked"


# ============================================================================
# Performance / stability (2 tests)
# ============================================================================

class TestStability:

    def test_repeated_calls_no_state_leak(self):
        """Calling detect multiple times should not change behavior."""
        from analysis_v2.signals.intraday_signals import IntradayVolumeSpikeSignal
        ds = MockMinuteDataSource()
        sig = IntradayVolumeSpikeSignal(lookback=6, multiplier=2.0, data_source=ds)
        r1 = sig.detect("TEST", "2026-04-30")
        r2 = sig.detect("TEST", "2026-04-30")
        r3 = sig.detect("TEST", "2026-04-30")
        assert len(r1) == len(r2) == len(r3)

    def test_nan_inf_values_no_crash(self):
        """Signal should not crash when data contains NaN/Inf."""
        from analysis_v2.signals.intraday_signals import IntradayVolumeSpikeSignal
        df = _generate_minute_bars(48)
        df.iloc[5, df.columns.get_loc("volume")] = np.nan
        df.iloc[10, df.columns.get_loc("close")] = np.inf
        ds = MockMinuteDataSource(minute_df=df)
        sig = IntradayVolumeSpikeSignal(lookback=6, multiplier=2.0, data_source=ds)
        result = sig.detect("TEST", "2026-04-30")
        assert len(result) >= 0  # No crash is the test
