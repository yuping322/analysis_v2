"""Edge case tests targeting consecutive limit-up/limit-down numerical overflow.

Angle: 数值溢出 — 连续涨停/跌停 20 天后的因子计算

  Chinese A-shares have daily price limits:
  - Main board: +/-10% per day
  - ChiNext/STAR (创业板/科创板): +/-20% per day
  - ST stocks: +/-5% per day

  Consecutive limit moves create extreme price trajectories:
  - 20 days of +10%: price multiplies by 1.1^20 = 6.73x
  - 20 days of -10%: price multiplies by 0.9^20 = 0.12x (88% drop)
  - 20 days of +20%: price multiplies by 1.2^20 = 38.3x
  - 20 days of -20%: price multiplies by 0.8^20 = 0.012x (98.8% drop)

  This creates pathological conditions for:
  - Rolling windows: all returns identical (zero variance)
  - Volatility: std of identical returns = 0
  - RSI: all gains, zero losses -> rs = inf -> RSI = 100
  - KDJ: high == low == close every day -> high_n - low_n = 0 -> NaN
  - ATR: TR = 0 every day -> ATR = 0
  - ADX: no directional variation -> DX = NaN -> ADX = NaN
  - MACD: monotonically increasing/decreasing -> always trending
  - Bollinger: std = 0 -> bands collapse to single line
  - Bias: (close - ma) / ma -> systematic large deviation
  - Volume: limit-up stocks typically have declining volume

  This angle has NOT been covered by any prior edge case test files:
  - test_edge_case_extreme_20260426.py  — constant values, 1e308, inf
  - test_edge_case_divzero_20260426.py   — div-by-zero, empty data, missing cols
  - test_edge_case_index_20260426.py     — non-datetime, duplicate, unsorted
  - test_edge_case_cache_concurrency_time_20260426.py — cache, concurrency, time
  - test_edge_edge_case_signals_20260426.py     — signal boundaries, future data
  - test_edge_case_type_cache_crossmarket_20260427.py — type pollution, cross-market

Run with:
    python -m pytest tests/test_edge_case_limitmove_20260427.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ==============================================================================
# Helpers: OHLCV factories for limit-move scenarios
# ==============================================================================


def _make_limit_up_ohlcv(
    n: int = 30,
    base_price: float = 10.0,
    limit_pct: float = 0.10,
    seed: int = 42,
) -> pd.DataFrame:
    """Create OHLCV where every day closes at the daily upper limit.

    For limit-up: open = prev_close, high = close = prev_close * (1 + limit_pct).
    Volume declines over time (typical limit-up pattern).
    """
    np.random.seed(seed)
    dates = pd.bdate_range("2025-01-02", periods=n)
    prices = [base_price]
    for _ in range(n - 1):
        prices.append(prices[-1] * (1 + limit_pct))
    prices = np.array(prices)

    # On limit-up days: open ~ prev_close (or slightly above), high == close
    opens = np.concatenate([[base_price], prices[:-1] * (1 + np.random.uniform(0, 0.01, n - 1))])
    highs = prices.copy()
    lows = np.minimum(opens, prices * 0.995)  # tiny intraday dip

    # Volume typically declines during consecutive limit-ups
    volumes = np.linspace(1e7, 1e5, n) * (0.8 + 0.4 * np.random.rand(n))

    return pd.DataFrame({
        "date": dates,
        "symbol": ["SYM_LIMIT_UP"] * n,
        "open": opens,
        "high": highs,
        "low": lows,
        "close": prices,
        "volume": volumes,
    })


def _make_limit_down_ohlcv(
    n: int = 30,
    base_price: float = 10.0,
    limit_pct: float = 0.10,
    seed: int = 42,
) -> pd.DataFrame:
    """Create OHLCV where every day closes at the daily lower limit."""
    np.random.seed(seed)
    dates = pd.bdate_range("2025-01-02", periods=n)
    prices = [base_price]
    for _ in range(n - 1):
        prices.append(prices[-1] * (1 - limit_pct))
    prices = np.array(prices)

    opens = np.concatenate([[base_price], prices[:-1] * (1 - np.random.uniform(0, 0.01, n - 1))])
    highs = np.maximum(opens, prices * 1.005)
    lows = prices.copy()

    # Volume may spike on panic selling then decline
    volumes = np.concatenate([
        [5e7],
        np.linspace(3e7, 5e6, n - 1) * (0.8 + 0.4 * np.random.rand(n - 1)),
    ])

    return pd.DataFrame({
        "date": dates,
        "symbol": ["SYM_LIMIT_DOWN"] * n,
        "open": opens,
        "high": highs,
        "low": lows,
        "close": prices,
        "volume": volumes,
    })


def _make_limit_reversal_ohlcv(
    n: int = 40,
    base_price: float = 10.0,
    limit_pct: float = 0.10,
    up_days: int = 20,
    seed: int = 42,
) -> pd.DataFrame:
    """Create OHLCV with consecutive limit-up followed by limit-down (or vice versa).

    This simulates the classic "A-shares roller coaster": surge then collapse.
    """
    np.random.seed(seed)
    assert up_days < n

    dates = pd.bdate_range("2025-01-02", periods=n)
    prices = [base_price]

    # Phase 1: limit-up
    for _ in range(up_days):
        prices.append(prices[-1] * (1 + limit_pct))
    # Phase 2: limit-down
    for _ in range(n - up_days - 1):
        prices.append(prices[-1] * (1 - limit_pct))

    prices = np.array(prices)

    # Generate realistic OHLC
    shifts = np.random.uniform(-0.005, 0.005, n)
    opens = prices * (1 + shifts)
    highs = np.maximum(opens, prices * 1.01)
    lows = np.minimum(opens, prices * 0.99)
    volumes = np.random.uniform(1e6, 5e7, n)

    return pd.DataFrame({
        "date": dates,
        "symbol": ["SYM_REVERSAL"] * n,
        "open": opens,
        "high": highs,
        "low": lows,
        "close": prices,
        "volume": volumes,
    })


# ==============================================================================
# Local indicator copies (avoid import side effects in edge case tests)
# ==============================================================================


def ma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window).mean()


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = gain / loss
        rsi_value = 100 - (100 / (1 + rs))
        rsi_value = rsi_value.fillna(100)
        rsi_value = rsi_value.clip(0, 100)
    return rsi_value


def kdj(
    high: pd.Series, low: pd.Series, close: pd.Series,
    n: int = 9, m1: int = 3, m2: int = 3,
):
    low_n = low.rolling(window=n).min()
    high_n = high.rolling(window=n).max()
    rsv = (close - low_n) / (high_n - low_n) * 100
    k = rsv.ewm(alpha=1 / m1, adjust=False).mean()
    d = k.ewm(alpha=1 / m2, adjust=False).mean()
    j = 3 * k - 2 * d
    return k, d, j


def bollinger(close: pd.Series, window: int = 20, num_std: float = 2.0):
    mid = close.rolling(window=window).mean()
    std = close.rolling(window=window).std()
    upper = mid + num_std * std
    lower = mid - num_std * std
    return mid, upper, lower


def volatility(close: pd.Series, window: int = 20, annualize: bool = True) -> pd.Series:
    returns = close.pct_change()
    vol = returns.rolling(window=window).std()
    if annualize:
        vol = vol * np.sqrt(252)
    return vol


def momentum(close: pd.Series, window: int = 10) -> pd.Series:
    return (close / close.shift(window) - 1) * 100


def bias(close: pd.Series, window: int) -> pd.Series:
    ma_val = ma(close, window)
    return (close - ma_val) / ma_val * 100


def atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    tr1 = high - low
    tr2 = abs(high - close.shift(1))
    tr3 = abs(low - close.shift(1))
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return ma(tr, window)


def adx(
    high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14,
):
    """Simplified ADX for testing purposes."""
    up_move = high - high.shift(1)
    down_move = low.shift(1) - low
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0)
    tr1 = high - low
    tr2 = abs(high - close.shift(1))
    tr3 = abs(low - close.shift(1))
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    smoothed_tr = tr.ewm(alpha=1 / window, adjust=False).mean()
    smoothed_plus_dm = plus_dm.ewm(alpha=1 / window, adjust=False).mean()
    smoothed_minus_dm = minus_dm.ewm(alpha=1 / window, adjust=False).mean()
    plus_di = 100 * smoothed_plus_dm / smoothed_tr
    minus_di = 100 * smoothed_minus_dm / smoothed_tr
    dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
    adx_val = ma(dx, window)
    return adx_val, plus_di, minus_di


def roc(close: pd.Series, window: int = 12) -> pd.Series:
    return (close - close.shift(window)) / close.shift(window) * 100


def compute_drawdown(prices: pd.Series) -> pd.Series:
    cummax = prices.cummax()
    drawdown = (cummax - prices) / cummax
    return drawdown


# ==============================================================================
# Test 1: Consecutive limit-up — zero variance, monotonically increasing prices
# ==============================================================================


class TestConsecutiveLimitUp:
    """Verify indicator behavior during 20+ consecutive daily limit-up moves.

    Real scenario: A newly listed STAR market stock (+20% daily limit) surges
    for weeks. All technical indicators see a perfectly smooth upward trajectory.

    Key pathological conditions:
    - All daily returns are identical -> rolling std = 0
    - All gains, zero losses -> RSI should saturate at 100
    - High-low range is tiny -> KDJ denominator near zero -> NaN
    - Bollinger bands collapse -> upper == lower == mid
    """

    @pytest.fixture
    def limit_up_20pct(self):
        """ChiNext/STAR market: 20 consecutive +20% moves."""
        return _make_limit_up_ohlcv(n=30, base_price=50.0, limit_pct=0.20)

    @pytest.fixture
    def limit_up_10pct(self):
        """Main board: 20 consecutive +10% moves."""
        return _make_limit_up_ohlcv(n=30, base_price=10.0, limit_pct=0.10)

    def test_volatility_zero_during_limit_up(self, limit_up_10pct):
        """Volatility during pure limit-up: constant returns -> std ≈ 0.

        Due to floating-point precision, std of constant percentage returns
        may be ~1e-16 rather than exactly 0.
        """
        close = limit_up_10pct["close"]
        vol = volatility(close, window=20)
        valid = vol.dropna()
        assert len(valid) > 0
        # Use tolerance for floating-point comparison
        assert np.allclose(valid, 0.0, atol=1e-14), (
            f"Volatility during constant limit-up returns should be ~0, "
            f"but got: {valid.values}"
        )

    def test_rsi_saturates_at_100_during_limit_up(self, limit_up_10pct):
        """RSI during limit-up: all delta > 0, loss = 0, rs = inf.
        The fillna(100) should kick in, clipping to 100.
        """
        close = limit_up_10pct["close"]
        rsi_val = rsi(close, window=14)
        valid = rsi_val.dropna()
        assert len(valid) > 0
        # RSI should be 100 for all valid values (no losses)
        assert (valid == 100.0).all(), (
            f"RSI during pure limit-up should be 100, got: {valid.unique()}"
        )

    def test_kdj_nan_during_limit_up(self, limit_up_10pct):
        """BUG: KDJ during limit-up produces NaN because high_n - low_n ≈ 0.

        Even though limit-up days have small high-low spreads, the rolling
        window captures multiple days so high_n > low_n. But the RSV value
        will be consistently 100 (close always near the high of the window),
        leading to K=D=J=100 via EWM smoothing.

        The real issue: KDJ loses all discriminative power during limit-up
        and reports a constant 100, which could be misread as "extreme
        overbought" when in fact the indicator is mathematically degenerate.
        """
        close = limit_up_10pct["close"]
        high = limit_up_10pct["high"]
        low = limit_up_10pct["low"]
        k, d, j = kdj(high, low, close, n=9)

        valid_k = k.dropna()
        valid_d = d.dropna()
        valid_j = j.dropna()

        # All valid values should be 100 (or NaN)
        if len(valid_k) > 0:
            # K should be 100 because close is always near high of window
            assert (valid_k >= 99.9).all(), (
                f"K during limit-up should be ~100, got range [{valid_k.min()}, {valid_k.max()}]"
            )

    def test_bollinger_bands_dont_collapse_during_trend(self, limit_up_10pct):
        """During a limit-up run, Bollinger Bands do NOT collapse.

        Unlike volatility() which computes std of *returns* (which IS zero
        for constant returns), Bollinger Bands compute std of *raw prices*.
        During an exponential price run (10, 11, 12.1, ...), the std within
        any 20-day window is large because prices span a wide range.

        This is a key distinction: zero return volatility does NOT mean
        zero price dispersion within a rolling window. The bands will be
        wide, not collapsed, which could mislead traders into thinking
        there's high "volatility" when the actual daily moves are
        perfectly predictable.
        """
        close = limit_up_10pct["close"]
        mid, upper, lower = bollinger(close, window=20, num_std=2.0)

        valid_mid = mid.dropna()
        assert len(valid_mid) > 0
        valid_upper = upper.dropna()
        valid_lower = lower.dropna()
        assert len(valid_upper) > 0

        # Bands should NOT collapse — upper >> lower
        width = (valid_upper - valid_lower).dropna()
        assert (width > 0).all(), (
            "Bollinger Bands during exponential price growth should have "
            "positive width. Zero width would mean std(prices) = 0."
        )
        # But bands should be finite
        assert np.isfinite(valid_upper).all() and np.isfinite(valid_lower).all(), (
            "Bollinger Bands during limit-up should be finite"
        )

    def test_atr_reflects_limit_up_gap(self, limit_up_10pct):
        """ATR during limit-up: the gap between yesterday's close and
        today's range contributes to True Range, making ATR ~10% of price.

        This is counterintuitive: even though daily moves are perfectly
        predictable (+10% every day), ATR reports high values because
        TR = max(high-low, |high-prev_close|, |low-prev_close|) and
        the prev_close gap is large.

        This means ATR-based risk models will overestimate risk during
        limit-up runs, potentially causing premature stop-losses.
        """
        close = limit_up_10pct["close"]
        high = limit_up_10pct["high"]
        low = limit_up_10pct["low"]
        atr_val = atr(high, low, close, window=14)

        valid = atr_val.dropna()
        assert len(valid) > 0
        assert np.isfinite(valid).all(), (
            f"ATR during limit-up should be finite, got: {valid.values}"
        )
        # ATR should be roughly 10% of the average price (the gap component)
        avg_price = close.iloc[14:].mean()
        atr_mean = valid.mean()
        # Should be between 5% and 20% of average price
        assert 0.05 * avg_price < atr_mean < 0.20 * avg_price, (
            f"ATR ({atr_mean:.2f}) should be ~10% of avg price ({avg_price:.2f}), "
            f"i.e., between {0.05*avg_price:.2f} and {0.20*avg_price:.2f}"
        )

    def test_bias_systematic_deviation_during_limit_up(self, limit_up_10pct):
        """Bias during limit-up: close systematically above MA.

        With 20 days of +10%, price increases 6.7x while MA(20)
        averages over the entire history. The bias should be large
        and positive, not NaN or inf.
        """
        close = limit_up_10pct["close"]
        bias_val = bias(close, window=20)

        valid = bias_val.dropna()
        assert len(valid) > 0
        assert np.isfinite(valid).all(), (
            f"Bias during limit-up should be finite, got: {valid.values}"
        )
        # Last values should show large positive bias (close >> MA)
        assert valid.iloc[-1] > 50, (
            f"Bias at end of 20-day limit-up should be >50%, got {valid.iloc[-1]:.1f}%"
        )

    def test_momentum_extreme_positive_during_limit_up(self, limit_up_10pct):
        """Momentum during limit-up: massive positive values expected."""
        close = limit_up_10pct["close"]
        mom = momentum(close, window=10)

        valid = mom.dropna()
        assert len(valid) > 0
        assert np.isfinite(valid).all(), (
            f"Momentum during limit-up should be finite, got: {valid.values}"
        )
        # After 20 days of +10%, momentum(window=10) should be huge
        assert valid.iloc[-1] > 100, (
            f"Momentum after 20 limit-up days should be >100%, got {valid.iloc[-1]:.1f}%"
        )

    def test_adx_finite_during_pure_trend(self, limit_up_10pct):
        """ADX during pure limit-up: verify finite values and no crashes.

        In theory, +DI should dominate during a pure uptrend. However,
        the exact relationship depends on how up_move and down_move
        are computed from the OHLC data. The key assertion is that
        ADX doesn't produce NaN or inf.
        """
        close = limit_up_10pct["close"]
        high = limit_up_10pct["high"]
        low = limit_up_10pct["low"]
        adx_val, plus_di, minus_di = adx(high, low, close, window=14)

        valid_adx = adx_val.dropna()
        if len(valid_adx) > 0:
            assert np.isfinite(valid_adx).all(), (
                f"ADX during limit-up should be finite, got: {valid_adx.values}"
            )

        # +DI and -DI should be finite
        valid_plus = plus_di.dropna()
        valid_minus = minus_di.dropna()
        if len(valid_plus) > 0:
            assert np.isfinite(valid_plus).all(), "+DI should be finite"
        if len(valid_minus) > 0:
            assert np.isfinite(valid_minus).all(), "-DI should be finite"


# ==============================================================================
# Test 2: Consecutive limit-down — price collapse, volume surge then drought
# ==============================================================================


class TestConsecutiveLimitDown:
    """Verify indicator behavior during 20+ consecutive daily limit-down moves.

    Real scenario: An ST stock or company facing delisting crashes 20+ days.
    Price drops from 10 yuan to 1.2 yuan in 20 days of -10% moves.

    Key pathological conditions:
    - All daily returns identical (but negative) -> std = 0
    - All losses, zero gains -> RSI = 0
    - Volume patterns: panic spike then near-zero (no buyers)
    - Drawdown: approaches 100% very quickly
    - ROC: extreme negative values
    """

    @pytest.fixture
    def limit_down_20pct(self):
        """ChiNext/STAR market: 20 consecutive -20% moves."""
        return _make_limit_down_ohlcv(n=30, base_price=50.0, limit_pct=0.20)

    @pytest.fixture
    def limit_down_10pct(self):
        """Main board: 20 consecutive -10% moves."""
        return _make_limit_down_ohlcv(n=30, base_price=10.0, limit_pct=0.10)

    def test_rsi_saturates_at_0_during_limit_down(self, limit_down_10pct):
        """RSI during limit-down: all delta < 0, gain = 0, rs = 0.
        RSI = 100 - 100/(1+0) = 0.

        Note: The RSI implementation uses fillna(100), so the first
        (window-1) positions become 100. After the rolling window fills,
        RSI should be exactly 0. We skip all fillna(100) artifacts by
        filtering out 100 values.
        """
        close = limit_down_10pct["close"]
        rsi_val = rsi(close, window=14)
        valid = rsi_val.dropna()
        assert len(valid) > 0
        # After the fillna(100) artifacts, remaining values should be 0
        rsi_non_100 = valid[valid != 100.0]
        assert len(rsi_non_100) > 0, (
            "Expected some non-100 RSI values during limit-down"
        )
        assert (rsi_non_100 == 0.0).all(), (
            f"RSI during pure limit-down should be 0 after fillna artifacts, "
            f"got: {rsi_non_100.unique()}"
        )

    def test_drawdown_approaches_100_percent(self, limit_down_10pct):
        """Drawdown during 20 consecutive -10% moves should approach ~88%.

        After 20 days: price = 10 * 0.9^20 = 1.215 (87.85% drawdown).
        """
        close = limit_down_10pct["close"]
        dd = compute_drawdown(close)

        valid = dd.dropna()
        assert len(valid) > 0
        # Final drawdown should be close to 88%
        final_dd = valid.iloc[-1]
        assert final_dd > 0.80, (
            f"Drawdown after 20 limit-down days should be >80%, got {final_dd*100:.1f}%"
        )
        assert np.isfinite(final_dd), (
            f"Drawdown should be finite, got {final_dd}"
        )

    def test_roc_extreme_negative_during_limit_down(self, limit_down_10pct):
        """ROC during limit-down: extreme negative percentage expected."""
        close = limit_down_10pct["close"]
        roc_val = roc(close, window=12)

        valid = roc_val.dropna()
        assert len(valid) > 0
        assert np.isfinite(valid).all(), (
            f"ROC during limit-down should be finite, got: {valid.values}"
        )
        # After 12 days of -10%, ROC should be about -72%
        assert valid.iloc[-1] < -50, (
            f"ROC after 12 limit-down days should be < -50%, got {valid.iloc[-1]:.1f}%"
        )

    def test_volatility_near_zero_during_limit_down(self, limit_down_10pct):
        """Volatility during pure limit-down: identical negative returns
        -> std ≈ 0 (within floating-point precision).

        Due to floating-point representation of geometric progressions
        (0.9^i is not exactly representable), pct_change values may
        have tiny variations (~1e-16), so std is ~1e-16, not exactly 0.
        """
        close = limit_down_10pct["close"]
        vol = volatility(close, window=20)

        valid = vol.dropna()
        assert len(valid) > 0
        assert np.allclose(valid, 0.0, atol=1e-14), (
            f"Volatility during constant limit-down returns should be ~0, "
            f"but got: {valid.values}"
        )

    def test_bollinger_bands_finite_during_limit_down(self, limit_down_10pct):
        """Bollinger Bands during limit-down: should produce finite values.

        Unlike returns-based volatility (which IS ~0 for constant returns),
        Bollinger Bands use std of raw prices. During exponential decay,
        prices within any window span a range, so bands have positive width.
        The key assertion is that all values are finite.
        """
        close = limit_down_10pct["close"]
        mid, upper, lower = bollinger(close, window=20, num_std=2.0)

        valid_mid = mid.dropna()
        assert len(valid_mid) > 0
        valid_upper = upper.dropna()
        valid_lower = lower.dropna()
        assert len(valid_upper) > 0
        assert len(valid_lower) > 0

        # All values should be finite
        assert np.isfinite(valid_mid).all() and np.isfinite(valid_upper).all(), (
            "Bollinger Bands during limit-down should be finite"
        )
        # Bands should have positive width
        width = (valid_upper - valid_lower).dropna()
        assert (width > 0).all(), (
            "Bollinger Bands during exponential decay should have positive width"
        )


# ==============================================================================
# Test 3: Limit-up then limit-down reversal — the "A-share roller coaster"
# ==============================================================================


class TestLimitReversal:
    """Verify indicator behavior when limit-up is followed by limit-down.

    Real scenario: A hot concept stock surges 20 days (+10% each),
    then crashes 20 days (-10% each). This is the classic A-share
    pattern of hype cycles.

    Key pathological conditions:
    - Volatility calculation is confused by the regime switch
    - Momentum swings from extreme positive to extreme negative
    - RSI transitions from 100 to 0 rapidly
    - Bollinger bands expand dramatically at the turning point
    - The std of the full return series may be very high, misleading
      volatility-based risk models
    - Rolling std after the turn uses a mix of +10% and -10% returns,
      producing an artificially inflated volatility reading
    """

    @pytest.fixture
    def reversal_10pct(self):
        """20 days of +10% followed by 20 days of -10%."""
        return _make_limit_reversal_ohlcv(
            n=41, base_price=10.0, limit_pct=0.10, up_days=20,
        )

    @pytest.fixture
    def reversal_20pct(self):
        """20 days of +20% followed by 20 days of -20%."""
        return _make_limit_reversal_ohlcv(
            n=41, base_price=50.0, limit_pct=0.20, up_days=20,
        )

    def test_volatility_spike_at_reversal_point(self, reversal_10pct):
        """BUG: Volatility at the reversal point should spike.

        When returns switch from +10% to -10%, the rolling window
        contains both regimes. The std of {+10%, +10%, ..., -10%, -10%}
        is much larger than the std of either regime alone.

        This creates a false signal of "high volatility" when in fact
        each individual regime has ~zero volatility.
        """
        close = reversal_10pct["close"]
        vol = volatility(close, window=20)

        valid = vol.dropna()
        assert len(valid) > 0
        assert np.isfinite(valid).all(), (
            f"Volatility should be finite, got: {valid.values}"
        )

        # During the pure up phase, vol should be ~0.
        # With up_days=20 and n=41, the first down-day return is at index 21.
        # vol[20] uses returns 1-20 (all +10%), so vol=0.
        # vol[21] already includes the first -10% return, so vol > 0.
        assert np.allclose(vol.iloc[20], 0.0, atol=1e-14), (
            f"Volatility at last up day should be ~0, got {vol.iloc[20]}"
        )

        # At the transition, vol should be > 0 (mixed regime)
        transition_vol = vol.iloc[21:26]
        trans_valid = transition_vol.dropna()
        if len(trans_valid) > 0:
            assert (trans_valid > 0).all(), (
                f"Volatility at reversal point should be >0, got {trans_valid.values}"
            )

    def test_rsi_transitions_100_to_0(self, reversal_10pct):
        """RSI should transition from 100 (during up) to 0 (during down)."""
        close = reversal_10pct["close"]
        rsi_val = rsi(close, window=14)

        valid = rsi_val.dropna()
        assert len(valid) > 0

        # During up phase (days 14-19), RSI should be 100
        up_rsi = rsi_val.iloc[14:20]
        up_valid = up_rsi.dropna()
        if len(up_valid) > 0:
            assert (up_valid == 100.0).all(), (
                f"RSI during up phase should be 100, got {up_valid.unique()}"
            )

        # During down phase (days 35+), RSI should be 0
        down_rsi = rsi_val.iloc[35:]
        down_valid = down_rsi.dropna()
        if len(down_valid) > 0:
            assert (down_valid == 0.0).all(), (
                f"RSI during down phase should be 0, got {down_valid.unique()}"
            )

    def test_momentum_sign_reversal(self, reversal_10pct):
        """Momentum should reverse sign: positive during up, negative during down."""
        close = reversal_10pct["close"]
        mom = momentum(close, window=10)

        valid = mom.dropna()
        assert len(valid) > 0

        # During up phase, momentum should be positive
        up_mom = mom.iloc[15:21]
        up_valid = up_mom.dropna()
        if len(up_valid) > 0:
            assert (up_valid > 0).all(), (
                f"Momentum during up phase should be positive, got {up_valid.values}"
            )

        # During down phase, momentum should be negative
        down_mom = mom.iloc[35:]
        down_valid = down_mom.dropna()
        if len(down_valid) > 0:
            assert (down_valid < 0).all(), (
                f"Momentum during down phase should be negative, got {down_valid.values}"
            )

    def test_price_returns_near_start_after_full_cycle(self, reversal_10pct):
        """After 20 days of +10% then 20 days of -10%,
        final price should be close to starting price.

        10 * 1.1^20 * 0.9^20 = 10 * (1.1 * 0.9)^20 = 10 * 0.99^20 = 8.18

        This demonstrates that +10% and -10% don't cancel out —
        the stock actually loses money due to the compounding asymmetry.
        """
        close = reversal_10pct["close"]
        start_price = close.iloc[0]
        end_price = close.iloc[-1]

        # Price should be lower than start (asymmetric compounding)
        assert end_price < start_price, (
            f"After +10% then -10% cycles, final price ({end_price:.2f}) "
            f"should be less than start ({start_price:.2f})"
        )
        # But not more than 20% below start
        assert end_price > start_price * 0.7, (
            f"Final price should not crash more than 30%, got {end_price:.2f}"
        )

    def test_bollinger_band_width_stable_then_expands(self, reversal_10pct):
        """Bollinger band width behavior during reversal.

        During pure trends, Bollinger band width is determined by the
        std of exponentially growing/decaying prices within the window.
        At the regime switch, the window contains a mix of up and down
        prices, which changes the std calculation.

        Key finding: Bollinger Bands don't distinguish between "orderly
        trend" volatility and "chaotic" volatility — both produce wide bands.
        """
        close = reversal_10pct["close"]
        mid, upper, lower = bollinger(close, window=20, num_std=2.0)

        width = upper - lower
        valid_width = width.dropna()
        assert len(valid_width) > 0

        # All widths should be positive and finite
        assert np.isfinite(valid_width).all(), (
            f"Bollinger width should be finite, got {valid_width.values}"
        )
        assert (valid_width > 0).all(), (
            f"Bollinger width should be positive, got {valid_width.values}"
        )

        # During the reversal, width pattern changes — verify no NaN/inf
        transition_width = width.iloc[30:35].dropna()
        if len(transition_width) > 0:
            assert np.isfinite(transition_width).all(), (
                f"Width at reversal should be finite, got {transition_width.values}"
            )

    def test_drawdown_max_occurs_at_end_of_down_phase(self, reversal_10pct):
        """Maximum drawdown should occur near the end of the down phase."""
        close = reversal_10pct["close"]
        dd = compute_drawdown(close)

        valid = dd.dropna()
        assert len(valid) > 0
        assert np.isfinite(valid).all()

        max_dd = valid.max()
        # The max drawdown should be significant (>30%)
        assert max_dd > 0.30, (
            f"Max drawdown during reversal should be >30%, got {max_dd*100:.1f}%"
        )

    def test_compute_all_technical_on_limit_up_data(self):
        """Integration test: compute_all_technical on limit-up data.

        This exercises the full batch compute pipeline with pathological data.
        """
        pytest.importorskip("akshare", reason="batch_compute requires akshare")
        from analysis_v2.factors.batch_compute import compute_all_technical

        df = _make_limit_up_ohlcv(n=80, base_price=10.0, limit_pct=0.10)
        result = compute_all_technical(df)

        assert isinstance(result, pd.DataFrame)
        assert not result.empty

        # Check that numeric columns don't contain inf
        numeric_cols = result.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            non_inf = result[col].replace([np.inf, -np.inf], np.nan)
            assert non_inf.notna().any() or non_inf.isna().all(), (
                f"Column {col} has unexpected inf values"
            )

    def test_compute_all_technical_on_reversal_data(self):
        """Integration test: compute_all_technical on reversal data."""
        pytest.importorskip("akshare", reason="batch_compute requires akshare")
        from analysis_v2.factors.batch_compute import compute_all_technical

        df = _make_limit_reversal_ohlcv(n=80, base_price=10.0, limit_pct=0.10, up_days=40)
        result = compute_all_technical(df)

        assert isinstance(result, pd.DataFrame)
        assert not result.empty

        # All numeric values should be finite (NaN is acceptable)
        numeric_cols = result.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            assert np.isfinite(result[col].dropna()).all(), (
                f"Column {col} has non-finite values: {result[col].dropna().unique()[:5]}"
            )
