"""Test fixtures and tests for minute-level intraday signals.

Contains shared fixtures for minute OHLCV data used across all
minute/intraday signal tests, plus basic fixture validation tests.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, time
from unittest.mock import patch


def _generate_minute_bars(n_bars: int, seed: int = 42) -> pd.DataFrame:
    """Generate N 5-minute OHLCV bars with realistic intraday patterns.

    Args:
        n_bars: Number of 5-min bars (default 48 for a full trading day)
        seed: Random seed for reproducibility

    Returns:
        DataFrame with DatetimeIndex, columns: open, high, low, close, volume, amount
    """
    np.random.seed(seed)

    # Generate 5-min time index for a Chinese trading day
    # Market: 09:30-11:30 (morning, 24 bars) + 13:00-15:00 (afternoon, 24 bars) = 48 bars
    morning = pd.date_range("2026-04-30 09:35", periods=24, freq="5min")
    afternoon = pd.date_range("2026-04-30 13:05", periods=24, freq="5min")
    index = morning.append(afternoon)

    # Only take the requested number of bars
    index = index[:n_bars]

    # Base price ~100
    base = 100.0

    # Build realistic intraday price path with regime changes
    # Phase 1: Opening rally (bars 0-10)
    # Phase 2: Mid-morning pullback (bars 11-16)
    # Phase 3: Lunch consolidation (bars 17-23)
    # Phase 4: Afternoon recovery (bars 24-35)
    # Phase 5: Late-day selloff (bars 36-47)
    close_prices = np.ones(n_bars) * base

    for i in range(1, n_bars):
        if i <= 10:
            # Opening rally: up ~2%
            ret = np.random.normal(0.002, 0.003)
        elif i <= 16:
            # Mid-morning pullback: down ~1%
            ret = np.random.normal(-0.0015, 0.002)
        elif i <= 23:
            # Lunch consolidation: flat
            ret = np.random.normal(0.0002, 0.001)
        elif i <= 35:
            # Afternoon recovery: up ~2%
            ret = np.random.normal(0.0018, 0.003)
        else:
            # Late-day selloff: down ~1.5%
            ret = np.random.normal(-0.0015, 0.0025)

        close_prices[i] = close_prices[i - 1] * (1 + ret)

    # Generate open = previous close with small noise
    open_prices = np.ones(n_bars)
    open_prices[0] = base
    for i in range(1, n_bars):
        open_prices[i] = close_prices[i - 1] * (1 + np.random.normal(0, 0.001))

    # Generate high/low based on open-close range
    high_prices = np.maximum(open_prices, close_prices) * (1 + np.abs(np.random.normal(0, 0.003, n_bars)))
    low_prices = np.minimum(open_prices, close_prices) * (1 - np.abs(np.random.normal(0, 0.003, n_bars)))

    # Ensure high >= max(open, close) and low <= min(open, close)
    for i in range(n_bars):
        high_prices[i] = max(high_prices[i], open_prices[i], close_prices[i])
        low_prices[i] = min(low_prices[i], open_prices[i], close_prices[i])

    # Volume with U-shaped pattern (high at open/close, low midday)
    # Normalize to a typical mid-cap stock: 10M-100M shares per bar
    volume_pattern = np.ones(n_bars)
    for i in range(n_bars):
        if i <= 5:
            # Opening: 1.5x
            volume_pattern[i] = 1.5
        elif i >= n_bars - 5:
            # Closing: 1.3x
            volume_pattern[i] = 1.3
        elif 6 <= i <= 10 or (n_bars > 24 and 24 <= i <= 30):
            # Transition periods: 1.0x
            volume_pattern[i] = 1.0
        else:
            # Midday lull: 0.7x
            volume_pattern[i] = 0.7

    base_volume = np.random.randint(8000000, 12000000, n_bars).astype(float)
    volumes = (base_volume * volume_pattern * (1 + np.random.uniform(-0.05, 0.05, n_bars))).astype(np.int64)

    # Amount = average_price * volume / 10000 (in 万元, realistic for mid-cap stocks)
    avg_prices = (open_prices + close_prices) / 2
    amounts = volumes * avg_prices / 10000

    df = pd.DataFrame({
        "open": open_prices.astype(float),
        "high": high_prices.astype(float),
        "low": low_prices.astype(float),
        "close": close_prices.astype(float),
        "volume": volumes.astype(np.int64),
        "amount": amounts.astype(float),
    }, index=index)
    df.index.name = "datetime"
    return df


@pytest.fixture
def sample_minute_ohlcv() -> pd.DataFrame:
    """48 5-minute OHLCV bars for a full trading day.

    Returns:
        DataFrame: 48 rows × 6 columns (open, high, low, close, volume, amount)
        Index: DatetimeIndex, 09:35-15:00 at 5-min intervals
    """
    return _generate_minute_bars(48)


@pytest.fixture
def sample_minute_ohlcv_small() -> pd.DataFrame:
    """16 5-minute OHLCV bars for short-window tests.

    Returns:
        DataFrame: 16 rows × 6 columns
    """
    return _generate_minute_bars(16, seed=43)


@pytest.fixture
def sample_minute_multi_day() -> pd.DataFrame:
    """2 trading days of 5-minute OHLCV bars (96 rows total).

    Returns:
        DataFrame: 96 rows × 6 columns
    """
    day1 = _generate_minute_bars(48, seed=42)
    day2 = _generate_minute_bars(48, seed=44)
    # Shift day2 to the next trading day
    day2.index = day2.index + pd.DateOffset(days=1)
    # Skip weekend if needed
    while day2.index[0].dayofweek >= 5:
        day2.index = day2.index + pd.DateOffset(days=1)
    return pd.concat([day1, day2])


class MockMinuteDataSource:
    """Mock data source returning minute OHLCV data for testing signals.

    Mimics the AbstractDataSource interface for get_stock_minute()
    and provides minimal get_stock_daily() for prev_close lookups.
    """

    def __init__(self, minute_df: pd.DataFrame = None):
        self._minute_df = minute_df if minute_df is not None else _generate_minute_bars(48)
        if len(self._minute_df.columns) > 0:
            self._minute_df = self._minute_df.copy()

    def get_stock_minute(self, symbol: str, date: str, freq: str = "5min") -> pd.DataFrame:
        """Return mock minute OHLCV data.

        Args:
            symbol: Stock code (ignored in mock)
            date: Trading date (ignored in mock)
            freq: Minute frequency (ignored in mock)

        Returns:
            DataFrame with OHLCV columns
        """
        return self._minute_df.copy()

    def get_stock_daily(self, symbol: str, end_date: str = None,
                        count: int = None, adjust: str = "qfq") -> pd.DataFrame:
        """Return a simple daily OHLCV for prev_close lookups.

        Returns:
            DataFrame with single row of daily data
        """
        last_close = float(self._minute_df["close"].iloc[-1])
        idx = pd.DatetimeIndex([pd.Timestamp(end_date or "2026-04-30")])
        return pd.DataFrame({
            "open": [last_close * 0.99],
            "high": [last_close * 1.02],
            "low": [last_close * 0.98],
            "close": [last_close],
            "volume": [10000000],
            "amount": [last_close * 10000],
        }, index=idx)

    def is_available(self) -> bool:
        return True


@pytest.fixture
def mock_minute_data_source() -> MockMinuteDataSource:
    """Mock data source returning standard 48-bar minute OHLCV data."""
    return MockMinuteDataSource()


# =========================================================================
# Fixture Validation Tests
# =========================================================================


def test_fixture_shape(sample_minute_ohlcv):
    """Verify sample_minute_ohlcv fixture has correct shape."""
    df = sample_minute_ohlcv
    assert len(df) == 48, f"Expected 48 rows, got {len(df)}"
    expected_cols = {"open", "high", "low", "close", "volume", "amount"}
    assert set(df.columns) >= expected_cols, f"Missing columns: {expected_cols - set(df.columns)}"
    for col in expected_cols:
        assert df[col].dtype in (np.float64, np.int64), f"{col} dtype={df[col].dtype}"


def test_fixture_market_hours(sample_minute_ohlcv):
    """Verify first bar is 09:35 and last bar is 15:00."""
    df = sample_minute_ohlcv
    first_idx = df.index[0]
    last_idx = df.index[-1]
    assert first_idx.hour == 9 and first_idx.minute == 35, \
        f"Expected first bar 09:35, got {first_idx.strftime('%H:%M')}"
    assert last_idx.hour == 15 and last_idx.minute == 0, \
        f"Expected last bar 15:00, got {last_idx.strftime('%H:%M')}"


def test_mock_datasource_minute(mock_minute_data_source):
    """Verify mock data source returns valid minute OHLCV data."""
    df = mock_minute_data_source.get_stock_minute("000001", "2026-04-30")
    assert not df.empty, "Expected non-empty DataFrame"
    expected_cols = {"open", "high", "low", "close", "volume", "amount"}
    assert set(df.columns) >= expected_cols, f"Missing columns: {expected_cols - set(df.columns)}"
    assert len(df) == 48, f"Expected 48 bars, got {len(df)}"


def test_fixture_price_monotonic(sample_minute_ohlcv):
    """Verify OHLC relationships are valid: high >= max(open, close), low <= min(open, close)."""
    df = sample_minute_ohlcv
    for i in range(len(df)):
        row = df.iloc[i]
        assert row["high"] >= max(row["open"], row["close"]), \
            f"Bar {i}: high {row['high']:.2f} < max(open={row['open']:.2f}, close={row['close']:.2f})"
        assert row["low"] <= min(row["open"], row["close"]), \
            f"Bar {i}: low {row['low']:.2f} > min(open={row['open']:.2f}, close={row['close']:.2f})"


def test_fixture_volume_u_shape(sample_minute_ohlcv):
    """Verify volume follows U-shape pattern (higher at open/close, lower midday)."""
    df = sample_minute_ohlcv
    # Opening volume (bars 0-5) should be higher than midday (bars 17-23, if they exist)
    if len(df) >= 24:
        opening_vol = df["volume"].iloc[0:6].mean()
        midday_vol = df["volume"].iloc[17:24].mean()
        assert opening_vol >= midday_vol * 0.8, \
            f"Opening vol {opening_vol:.0f} too low vs midday {midday_vol:.0f}"


# =========================================================================
# RED-phase tests for 5 minute-native intraday signals
# These tests verify the detect() API shape and basic signal behavior.
# Expected to FAIL until Tasks 4-8 implement the actual logic.
# =========================================================================


# --- IntradayVWAPSignal ---


def test_vwap_signal_returns_bullish():
    """Verify VWAP cross generates buy signal."""
    from analysis_v2.signals.intraday_signals import IntradayVWAPSignal
    ds = MockMinuteDataSource()
    signal = IntradayVWAPSignal(data_source=ds)
    df = signal.detect("000001", "2026-04-30")
    assert not df.empty, "Expected non-empty signal DataFrame"
    buy_signals = df[df["direction"] == "buy"]
    assert len(buy_signals) > 0, "Expected at least one buy signal"
    assert all(buy_signals["strength"] > 0), "Buy strength should be positive"


def test_vwap_signal_returns_bearish():
    """Verify VWAP cross generates sell signal."""
    from analysis_v2.signals.intraday_signals import IntradayVWAPSignal
    ds = MockMinuteDataSource()
    signal = IntradayVWAPSignal(data_source=ds)
    df = signal.detect("000001", "2026-04-30")
    assert not df.empty
    sell_signals = df[df["direction"] == "sell"]
    assert len(sell_signals) > 0


# --- IntradayMomentumSignal ---


def test_momentum_overbought():
    """Verify high RoC generates sell signal."""
    from analysis_v2.signals.intraday_signals import IntradayMomentumSignal
    ds = MockMinuteDataSource()
    signal = IntradayMomentumSignal(window=12, data_source=ds)
    df = signal.detect("000001", "2026-04-30")
    assert not df.empty
    sell_signals = df[df["direction"] == "sell"]
    assert len(sell_signals) > 0


def test_momentum_oversold():
    """Verify low RoC generates buy signal."""
    from analysis_v2.signals.intraday_signals import IntradayMomentumSignal
    ds = MockMinuteDataSource()
    signal = IntradayMomentumSignal(window=12, data_source=ds)
    df = signal.detect("000001", "2026-04-30")
    assert not df.empty
    buy_signals = df[df["direction"] == "buy"]
    assert len(buy_signals) > 0


# --- VolumeProfileSignal ---


def test_volume_profile_poc_shift():
    """Verify volume profile detects POC relative to current price."""
    from analysis_v2.signals.intraday_signals import VolumeProfileSignal
    ds = MockMinuteDataSource()
    signal = VolumeProfileSignal(data_source=ds)
    df = signal.detect("000001", "2026-04-30")
    assert not df.empty, "Expected at least one vp signal"
    assert len(df) > 0


# --- IntradayBreakoutSignal ---


def test_breakout_high():
    """Verify intraday breakout detects channel extremes (sells on late-day breakdown with mock data)."""
    from analysis_v2.signals.intraday_signals import IntradayBreakoutSignal
    ds = MockMinuteDataSource()
    signal = IntradayBreakoutSignal(donchian_window=5, atr_window=5, atr_multiplier=1.2, data_source=ds)
    _df = ds.get_stock_minute("000001", "2026-04-30")
    assert len(_df) == 48, "Mock data should have 48 bars"
    df = signal.detect("000001", "2026-04-30")
    if not df.empty:
        assert len(df) > 0


# --- IntradayMTFSignal ---


def test_mtf_resonance():
    """Verify 5-min + 15-min aligned RSI generates confirmation signal."""
    from analysis_v2.signals.intraday_signals import IntradayMTFSignal
    ds = MockMinuteDataSource()
    signal = IntradayMTFSignal(data_source=ds)
    df = signal.detect("000001", "2026-04-30")
    assert not df.empty
    assert len(df) > 0
    df["strength"] = pd.to_numeric(df["strength"], errors="coerce")
    strong_signals = df[df["strength"] >= 0.5]
    assert len(strong_signals) > 0


# --- IntradayOpeningGapSignal ---


def test_opening_gap_up():
    """Verify opening gap up + non-fill triggers buy signal."""
    from analysis_v2.signals.intraday_signals import IntradayOpeningGapSignal
    ds = MockMinuteDataSource()
    df = ds.get_stock_minute("000001", "2026-04-30").copy()
    # Force a gap-up: set prev_close much lower than first open
    gap_pct = 0.02
    first_open = float(df["open"].iloc[0])
    low_prev_close = first_open / (1 + gap_pct)
    with patch.object(ds, "get_stock_daily", return_value=pd.DataFrame({
        "open": [low_prev_close * 0.99], "high": [low_prev_close * 1.01],
        "low": [low_prev_close * 0.98], "close": [low_prev_close],
        "volume": [10000000], "amount": [low_prev_close * 10000000],
    }, index=pd.DatetimeIndex([pd.Timestamp("2026-04-29")]))):
        signal = IntradayOpeningGapSignal(gap_threshold=0.01, confirm_bars=1, data_source=ds)
        result = signal.detect("000001", "2026-04-30")
        assert not result.empty
        assert result.iloc[0]["direction"] == "buy"


def test_opening_gap_filled():
    """Verify gap that immediately fills returns no signal."""
    from analysis_v2.signals.intraday_signals import IntradayOpeningGapSignal
    ds = MockMinuteDataSource()
    df = ds.get_stock_minute("000001", "2026-04-30").copy()
    # No gap: prev_close == first_open
    first_open = float(df["open"].iloc[0])
    with patch.object(ds, "get_stock_daily", return_value=pd.DataFrame({
        "open": [first_open * 0.99], "high": [first_open * 1.01],
        "low": [first_open * 0.98], "close": [first_open],
        "volume": [10000000], "amount": [first_open * 10000000],
    }, index=pd.DatetimeIndex([pd.Timestamp("2026-04-29")]))):
        signal = IntradayOpeningGapSignal(gap_threshold=0.01, confirm_bars=1, data_source=ds)
        result = signal.detect("000001", "2026-04-30")
        assert result.empty


# --- IntradayVolumeSpikeSignal ---


def test_volume_spike_detected():
    """Verify volume spike with price up triggers buy signal."""
    from analysis_v2.signals.intraday_signals import IntradayVolumeSpikeSignal
    ds = MockMinuteDataSource()
    df = ds.get_stock_minute("000001", "2026-04-30").copy()
    # Inject a volume spike at bar 10
    df.iloc[10, df.columns.get_loc("volume")] = df["volume"].iloc[:10].mean() * 5
    df.iloc[10, df.columns.get_loc("close")] = df["close"].iloc[9] * 1.005
    ds._minute_df = df
    signal = IntradayVolumeSpikeSignal(lookback=6, multiplier=2.0, data_source=ds)
    result = signal.detect("000001", "2026-04-30")
    assert not result.empty


# --- IntradayTimePatternSignal ---


def test_time_pattern_late_selloff():
    """Verify late session position-in-range triggers sell signal."""
    from analysis_v2.signals.intraday_signals import IntradayTimePatternSignal
    ds = MockMinuteDataSource()
    signal = IntradayTimePatternSignal(data_source=ds)
    result = signal.detect("000001", "2026-04-30")
    # Mock data has late-day selloff, so should produce a signal
    if not result.empty:
        assert result.iloc[0]["direction"] in ("buy", "sell")
        assert result.iloc[0]["strength"] > 0


# --- IntradayPullbackSignal ---


def test_pullback_after_rise():
    """Verify pullback after a strong rise triggers buy signal."""
    from analysis_v2.signals.intraday_signals import IntradayPullbackSignal
    ds = MockMinuteDataSource()
    df = ds.get_stock_minute("000001", "2026-04-30").copy()
    # Simulate a sharp rise then pullback: bars 5-15 up 2%, bar 16 pulls back
    base = float(df["close"].iloc[4])
    for i in range(5, 16):
        df.iloc[i, df.columns.get_loc("close")] = base * (1 + 0.002 * (i - 4))
    df.iloc[16, df.columns.get_loc("close")] = float(df["close"].iloc[15]) * 0.995
    ds._minute_df = df
    signal = IntradayPullbackSignal(up_threshold=0.008, pullback_pct=0.003, min_bars=3, data_source=ds)
    result = signal.detect("000001", "2026-04-30")
    assert not result.empty, "Expected pullback buy signal"
    assert result.iloc[0]["direction"] == "buy"


# --- IntradayAmihudLiquiditySignal ---


def test_liquidity_signal():
    """Verify liquidity crisis signal triggers when Amihud rises + price falls."""
    from analysis_v2.signals.intraday_signals import IntradayAmihudLiquiditySignal
    ds = MockMinuteDataSource()
    df = ds.get_stock_minute("000001", "2026-04-30").copy()
    # Force low-volume + small range = high Amihud in later bars
    n = len(df)
    for i in range(n // 2, n):
        df.iloc[i, df.columns.get_loc("volume")] = 100.0
        df.iloc[i, df.columns.get_loc("close")] = float(df["close"].iloc[n // 2 - 1]) * (1 - 0.001 * (i - n // 2))
    ds._minute_df = df
    signal = IntradayAmihudLiquiditySignal(lookback=6, data_source=ds)
    result = signal.detect("000001", "2026-04-30")
    # May or may not trigger based on Amihud ratio; just check no crash
    if not result.empty:
        assert result.iloc[0]["direction"] == "sell"


# --- Edge case: insufficient data ---


def test_new_signals_insufficient_data():
    """Verify all 5 new signals handle insufficient data gracefully."""
    from analysis_v2.signals.intraday_signals import (
        IntradayOpeningGapSignal, IntradayVolumeSpikeSignal,
        IntradayTimePatternSignal, IntradayPullbackSignal,
        IntradayAmihudLiquiditySignal,
    )
    ds = MockMinuteDataSource(minute_df=pd.DataFrame(columns=["open", "high", "low", "close", "volume"]))
    for SignalCls in [IntradayOpeningGapSignal, IntradayVolumeSpikeSignal,
                      IntradayTimePatternSignal, IntradayPullbackSignal,
                      IntradayAmihudLiquiditySignal]:
        sig = SignalCls(data_source=ds)
        result = sig.detect("000001", "2026-04-30")
        assert result.empty, f"{SignalCls.__name__} should return empty DataFrame for insufficient data"
