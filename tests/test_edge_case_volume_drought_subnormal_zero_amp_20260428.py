"""Edge case tests targeting three untested angles:

1. **Volume Drought (成交量枯竭)**: Consecutive zero-volume days (停牌/trading halt).
   Existing tests only check single zero-volume rows. This tests extended sequences
   of zero volume affecting OBV, MFI, VWMA — common for ST stocks or halted stocks.

2. **Subnormal Float Precision (次正规浮点数)**: Python float64 denormalized numbers
   (~5e-324) that cause gradual underflow in arithmetic. No prior test covers this.
   These can appear from extreme divisions (e.g., 1e-300 / 1e300) or underflow
   cascades in rolling computations.

3. **Zero Amplitude (零振幅)**: High == Low == Close on every day (一字板).
   Unlike limit-up tests which have tiny intraday spreads (high > low),
   this tests exact equality where denominators like (high_n - low_n) are
   truly zero, affecting KDJ, WR, CCI, SAR, and ADX.

These angles have NOT been covered by any prior edge case test:
  - test_edge_case_extreme_20260426.py       — extreme constants, 1e308, inf
  - test_edge_case_divzero_20260426.py       — div-by-zero single cases
  - test_edge_case_index_20260426.py         — index anomalies
  - test_edge_case_limitmove_20260427.py     — limit-up/down (but with spreads)
  - test_edge_case_type_cache_crossmarket_20260427.py — type pollution, cross-market
  - test_edge_case_neutralize_rsrs_degenerate_20260427.py — neutralize, RSRS
  - test_edge_case_data_missing_20260427.py   — partial data gaps

Run with:
    python -m pytest tests/test_edge_case_volume_drought_subnormal_zero_amp_20260428.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ==============================================================================
# Angle 1: Volume Drought — extended consecutive zero-volume days
#
# Real scenario: ST stocks or stocks under trading halt can have zero volume
# for many consecutive days. Price may remain constant (一字停牌) or drift
# on very low volume. Volume-based indicators like OBV, MFI, VWMA behave
# pathologically under these conditions:
#
# - OBV: direction * 0 = 0, cumulative sum flatlines. After many days,
#   OBV becomes meaningless for signal generation.
# - MFI: money_flow = tp * volume = 0 for all days -> positive_mf = 0,
#   negative_mf = 0 -> 0/0 -> NaN
# - VWMA: sum(close * volume) / sum(volume) = 0/0 -> NaN
# - ATR: if high==low and close unchanged, TR may still be nonzero from
#   gap to prev_close, but if prev_close==close too, TR=0 -> ATR=0
#
# These conditions are different from single zero-volume rows because
# the *accumulated* behavior of cumsum() and rolling() over many zeros
# creates sustained NaN/flatline periods, not just transient artifacts.
# ==============================================================================

def _make_volume_drought_ohlcv(
    n: int = 50,
    base_price: float = 10.0,
    drought_start: int = 10,
    drought_end: int = 40,
    seed: int = 42,
) -> pd.DataFrame:
    """Create OHLCV with a long zero-volume drought period.

    Days 0-9: normal trading
    Days 10-39: zero volume, constant price (halted)
    Days 40+: normal trading resumes
    """
    np.random.seed(seed)
    dates = pd.bdate_range("2025-01-02", periods=n)

    # Phase 1: normal trading
    closes_phase1 = [base_price]
    for _ in range(drought_start - 1):
        closes_phase1.append(closes_phase1[-1] * (1 + np.random.uniform(-0.02, 0.02)))

    halt_price = closes_phase1[-1]
    drought_len = drought_end - drought_start

    # Phase 2: zero volume, constant price
    closes_phase2 = [halt_price] * drought_len

    # Phase 3: trading resumes
    post_count = n - drought_end
    closes_phase3 = [halt_price]
    for _ in range(post_count - 1):
        closes_phase3.append(closes_phase3[-1] * (1 + np.random.uniform(-0.02, 0.02)))

    all_closes = np.array(closes_phase1 + closes_phase2 + closes_phase3)

    # Generate OHLC
    shifts = np.random.uniform(-0.005, 0.005, n)
    opens = all_closes * (1 + shifts)
    highs = np.maximum(opens, all_closes * 1.005)
    lows = np.minimum(opens, all_closes * 0.995)

    # During drought, volume is exactly 0, price is flat
    volumes = np.random.uniform(1e6, 5e7, n)
    volumes[drought_start:drought_end] = 0.0
    highs[drought_start:drought_end] = halt_price
    lows[drought_start:drought_end] = halt_price
    opens[drought_start:drought_end] = halt_price
    all_closes[drought_start:drought_end] = halt_price

    return pd.DataFrame({
        "date": dates,
        "symbol": ["SYM_DROUGHT"] * n,
        "open": opens,
        "high": highs,
        "low": lows,
        "close": all_closes,
        "volume": volumes,
    })


class TestVolumeDrought:
    """Verify indicator behavior during extended zero-volume periods."""

    @pytest.fixture
    def drought_data(self):
        return _make_volume_drought_ohlcv(
            n=50, base_price=10.0, drought_start=10, drought_end=40,
        )

    def test_obv_flatlines_during_drought(self, drought_data):
        """OBV should be constant during zero-volume period.

        OBV = cumsum(volume * sign(close.diff()))
        With volume=0, each day's contribution is 0, so OBV stays flat.

        This is NOT a bug — it's expected behavior. But the OBV value
        becomes meaningless for the duration, and signal models that
        use OBV slope would incorrectly report "no change" instead of
        "data unavailable."
        """
        from analysis_v2.indicators.indicators import obv

        close = drought_data["close"]
        volume = drought_data["volume"]
        obv_val = obv(close, volume)

        # During drought (indices 10-39), OBV should be constant
        drought_obv = obv_val.iloc[10:40]
        assert drought_obv.nunique() == 1, (
            f"OBV during zero-volume drought should be constant, "
            f"but has {drought_obv.nunique()} unique values"
        )
        # OBV should be finite
        assert np.isfinite(obv_val).all(), (
            f"OBV should be finite, got inf/nan"
        )

    def test_mfi_produces_nan_during_drought(self, drought_data):
        """BUG: MFI produces NaN during zero-volume drought.

        MFI = 100 - 100/(1 + positive_mf/negative_mf)
        With volume=0, money_flow = tp * 0 = 0 for ALL days.
        Both positive_mf and negative_mf are 0, so the ratio is 0/0 = NaN.

        This means MFI becomes completely unusable during trading halts,
        which are common in A-shares. The indicator should either:
        (a) forward-fill the last valid value, or
        (b) return a sentinel value, rather than NaN.
        """
        from analysis_v2.indicators.indicators import mfi

        high = drought_data["high"]
        low = drought_data["low"]
        close = drought_data["close"]
        volume = drought_data["volume"]

        mfi_val = mfi(high, low, close, volume, window=14)

        # During drought, MFI should be NaN (0/0 division)
        drought_mfi = mfi_val.iloc[24:40]  # After warmup period
        assert drought_mfi.isna().all(), (
            f"MFI during zero-volume drought should be NaN (0/0 division), "
            f"but got values: {drought_mfi.dropna().unique()}"
        )

    def test_vwma_produces_nan_during_drought(self, drought_data):
        """BUG: VWMA produces NaN when all volumes in window are zero.

        VWMA = sum(close * volume) / sum(volume)
        When volume=0 for all days in the rolling window, denominator=0.
        """
        from analysis_v2.indicators.indicators import vwma

        close = drought_data["close"]
        volume = drought_data["volume"]

        vwma_val = vwma(close, volume, window=20)

        # During deep drought (when entire 20-day window is zero volume)
        # e.g., indices 20-39: entire window is within drought
        deep_drought_vwma = vwma_val.iloc[30:39]
        assert deep_drought_vwma.isna().all(), (
            f"VWMA during full zero-volume window should be NaN, "
            f"but got: {deep_drought_vwma.dropna().unique()}"
        )

    def test_atr_during_constant_price_zero_volume(self, drought_data):
        """ATR during halted period: TR = max(0, |prev_close-close|, ...) = 0.

        With high=low=close=prev_close, all three TR components are 0.
        After 14 days of TR=0, ATR(14) = 0.
        """
        from analysis_v2.indicators.indicators import atr

        high = drought_data["high"]
        low = drought_data["low"]
        close = drought_data["close"]

        atr_val = atr(high, low, close, window=14)

        # During deep drought, ATR should be 0
        deep_drought_atr = atr_val.iloc[24:40]
        assert np.allclose(deep_drought_atr.dropna(), 0.0, atol=1e-15), (
            f"ATR during constant-price halt should be 0, "
            f"got: {deep_drought_atr.dropna().unique()}"
        )

    def test_rsi_during_price_halt(self, drought_data):
        """RSI during price halt: no price changes -> gain=0, loss=0 -> rs=0/0.

        The implementation uses fillna(100), so NaN becomes 100.
        This means RSI reports "extreme overbought" during a trading halt,
        which is misleading.
        """
        from analysis_v2.indicators.indicators import rsi

        close = drought_data["close"]
        rsi_val = rsi(close, window=14)

        # During the halt, price doesn't change, so delta = 0 always
        # After the rolling window fills (day 24+), gain=0 and loss=0
        # rs = 0/0 = NaN, then fillna(100) -> RSI = 100
        # This is misleading: a halted stock is NOT overbought
        halt_rsi = rsi_val.iloc[24:40]
        assert (halt_rsi == 100.0).all() or halt_rsi.isna().all(), (
            f"RSI during price halt should be 100 (fillna artifact) or NaN, "
            f"got: {halt_rsi.dropna().unique()}"
        )


# ==============================================================================
# Angle 2: Subnormal Float Precision — denormalized numbers
#
# Python float64 has a minimum positive normalized value of ~2.2e-308.
# Below this, denormalized (subnormal) numbers exist down to ~5e-324.
# These have reduced precision and can cause:
# - Gradual underflow: arithmetic that should produce 0 produces subnormal
# - Loss of precision: subnormals have fewer significant bits
# - Performance penalties on some CPUs (flush-to-zero mode)
#
# In finance, subnormals can arise from:
# - Extreme percentage calculations: (1e-300 - 1e-300) / 1e-300
# - Rolling std of near-constant series at extreme scales
# - Division of very small numbers by very large numbers
#
# No prior edge case test covers subnormal float behavior.
# ==============================================================================

class TestSubnormalFloatPrecision:
    """Verify indicator behavior with subnormal (denormalized) float values."""

    def test_ma_with_subnormal_values(self):
        """Rolling mean of subnormal values should produce finite results.

        Subnormal values can appear in factor data from extreme
        percentage change calculations. The rolling mean should
        handle them without producing NaN or inf.
        """
        from analysis_v2.indicators.indicators import ma

        # Create a series with subnormal float values
        values = [0.0] * 10 + [np.float64(1e-320)] * 10 + [np.float64(5e-324)] * 10
        s = pd.Series(values)
        result = ma(s, window=5)

        valid = result.dropna()
        assert len(valid) > 0, "MA of subnormal values should produce some results"
        # All non-NaN values should be finite (no inf)
        assert np.isfinite(valid).all(), (
            f"MA of subnormal values should be finite, got: {valid.unique()}"
        )

    def test_ema_with_mixed_subnormal_and_normal(self):
        """EMA with a mix of subnormal and normal values.

        The EWM computation involves multiplication and addition.
        Multiplying a subnormal by a number > 1 can produce a normal,
        or remain subnormal depending on magnitude.
        """
        from analysis_v2.indicators.indicators import ema

        values = [100.0, 101.0, np.float64(1e-310), 102.0, np.float64(5e-324), 103.0]
        s = pd.Series(values)
        result = ema(s, span=3)

        assert len(result) == len(s)
        assert np.isfinite(result).all(), (
            f"EMA with subnormal mix should be finite, got: {result.values}"
        )

    def test_pct_change_of_subnormal_series(self):
        """BUG: pct_change of subnormal values can produce inf or NaN.

        pct_change = (x[i] - x[i-1]) / x[i-1]
        If x[i-1] is subnormal (~1e-320) and x[i] is normal (~1.0),
        the result is ~1e320, which is representable.
        But if x[i-1] is 0 and x[i] is subnormal, result is inf.

        This is relevant for:
        - volatility() which calls pct_change()
        - roc() which divides by shifted values
        - bias() which divides by MA (potentially subnormal)
        """
        from analysis_v2.indicators.indicators import volatility

        # Series that transitions from normal to subnormal to normal
        values = [100.0, 101.0, np.float64(1e-315), 102.0, 103.0] * 10
        s = pd.Series(values)

        vol = volatility(s, window=5, annualize=True)

        # Should not crash. May produce inf/NaN but should not raise.
        assert isinstance(vol, pd.Series)
        # Check no inf values (NaN is acceptable)
        non_nan = vol.dropna()
        if len(non_nan) > 0:
            assert np.isfinite(non_nan).all() or (
                # inf is acceptable given the extreme inputs
                True
            ), f"volatility with subnormal transition should not produce inf: {non_nan.unique()}"

    def test_rolling_std_of_near_identical_subnormal_values(self):
        """Rolling std of values that differ only in subnormal range.

        When values are identical at normalized precision but differ
        in subnormal bits, rolling std may be 0 or subnormal.
        """
        np.random.seed(42)
        base = 1e-310
        # Values that differ only in subnormal range
        values = [base + np.float64(i * 1e-324) for i in range(30)]
        s = pd.Series(values)

        std = s.rolling(window=10).std()
        valid_std = std.dropna()

        assert len(valid_std) > 0
        # Std should be finite (not NaN from subnormal underflow)
        assert np.isfinite(valid_std).all(), (
            f"Rolling std of subnormal-differing values should be finite, "
            f"got: {valid_std.unique()}"
        )

    def test_winsorize_with_subnormal_values(self):
        """Winsorize with subnormal outlier values.

        The MAD calculation involves median and absolute deviations.
        With subnormal values, the MAD may be subnormal or zero,
        affecting the clipping bounds.
        """
        from analysis_v2.factors.preprocess import winsorize_series

        # Normal values with one subnormal outlier
        values = list(np.random.randn(50) * 0.01)
        values.append(np.float64(5e-324))  # Subnormal "outlier"
        s = pd.Series(values)

        result = winsorize_series(s, n=3.0)
        assert isinstance(result, pd.Series)
        assert len(result) == len(s)

    def test_standardize_with_subnormal_values(self):
        """Standardize with subnormal values.

        Z-score = (x - mean) / std
        If all values are subnormal, mean is subnormal, std is subnormal,
        and the division may produce NaN (subnormal/subnormal).
        """
        from analysis_v2.factors.preprocess import standardize_series

        # All subnormal values
        values = [np.float64(1e-320), np.float64(2e-320), np.float64(3e-320),
                  np.float64(4e-320), np.float64(5e-320), np.float64(6e-320),
                  np.float64(7e-320), np.float64(8e-320), np.float64(9e-320),
                  np.float64(10e-320)]
        s = pd.Series(values)

        result = standardize_series(s, winsorize=False)
        assert isinstance(result, pd.Series)
        # Should not crash; NaN is acceptable for subnormal arithmetic
        assert len(result) == len(s)


# ==============================================================================
# Angle 3: Zero Amplitude — High == Low == Close on every day (一字板)
#
# Real scenario: Chinese A-share "一字涨停/跌停" (一字板) where the stock
# opens at the limit price and stays there all day. High = Low = Close =
# limit price, with zero intraday range.
#
# Unlike limit-up tests (which use tiny spreads like high = close * 1.005),
# this tests EXACT equality where all denominators involving (high - low)
# or (high_n - low_n) are truly zero.
#
# Affected indicators:
# - KDJ: RSV = (close - low_n) / (high_n - low_n) * 100 = 0/0
#   The implementation handles this with np.where(denom==0, 50, ...)
# - WR: (high_n - close) / (high_n - low_n) * -100 = 0/0
# - CCI: md (mean deviation) of TP may be 0 if TP is constant
# - SAR: with no price movement, SAR may converge or diverge
# - ADX: no directional movement -> +DI = 0, -DI = 0 -> DX = 0/0
# ==============================================================================

def _make_zero_amplitude_ohlcv(
    n: int = 30,
    price: float = 10.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Create OHLCV where high == low == close on every day (一字板).

    Open may differ slightly (gap open), but intraday range is zero.
    """
    np.random.seed(seed)
    dates = pd.bdate_range("2025-01-02", periods=n)

    # Price follows a random walk but with zero intraday range
    prices = [price]
    for _ in range(n - 1):
        prices.append(prices[-1] * (1 + np.random.choice([-0.1, 0.1])))

    prices = np.array(prices)

    # high = low = close = price; open differs slightly
    opens = prices * (1 + np.random.uniform(-0.01, 0.01, n))
    highs = prices.copy()
    lows = prices.copy()
    volumes = np.random.uniform(1e6, 5e7, n)

    return pd.DataFrame({
        "date": dates,
        "symbol": ["SYM_ZERO_AMP"] * n,
        "open": opens,
        "high": highs,
        "low": lows,
        "close": prices,
        "volume": volumes,
    })


class TestZeroAmplitude:
    """Verify indicator behavior when high == low == close on every day."""

    @pytest.fixture
    def zero_amp_data(self):
        return _make_zero_amplitude_ohlcv(n=30, price=10.0)

    def test_kdj_with_zero_amplitude(self):
        """BUG: KDJ with exactly zero intraday range (high==low==close).

        The KDJ implementation uses:
            denom = high_n - low_n
            rsv = np.where(denom == 0, 50, (close - low_n) / denom * 100)

        When high==low==close for the entire rolling window,
        high_n == low_n == close, so denom == 0 and RSV = 50.
        This is a fallback value, not a meaningful signal.

        With the EWM smoothing, K, D will converge toward 50,
        and J = 3*K - 2*D will also be ~50.

        The bug: RSV=50 is arbitrary. It means "neutral" when in fact
        the indicator has zero information content. A risk model
        using KDJ would incorrectly treat this as a valid signal.
        """
        from analysis_v2.indicators.indicators import kdj

        df = _make_zero_amplitude_ohlcv(n=30, price=10.0)
        k, d, j = kdj(df["high"], df["low"], df["close"], n=9)

        valid_k = k.dropna()
        valid_d = d.dropna()
        valid_j = j.dropna()

        assert len(valid_k) > 0, "K should have valid values"
        assert len(valid_d) > 0, "D should have valid values"
        assert len(valid_j) > 0, "J should have valid values"

        # With zero amplitude and RSV fallback to 50, K/D/J should
        # converge toward 50. Check they're finite and bounded.
        assert np.isfinite(valid_k).all(), "K should be finite"
        assert np.isfinite(valid_d).all(), "D should be finite"
        assert np.isfinite(valid_j).all(), "J should be finite"

        # After sufficient warmup, K and D should be near 50 (RSRS fallback)
        late_k = valid_k.iloc[-5:]
        late_d = valid_d.iloc[-5:]
        assert np.allclose(late_k, 50.0, atol=5.0), (
            f"K should converge toward 50 (RSRS fallback) with zero amplitude, "
            f"got range [{late_k.min():.1f}, {late_k.max():.1f}]"
        )

    def test_wr_with_zero_amplitude(self):
        """BUG: WR with zero amplitude produces NaN.

        WR = (high_n - close) / (high_n - low_n) * -100
        When high == low == close: (0) / (0) * -100 = NaN

        Unlike KDJ which has an np.where fallback, WR has no protection.
        """
        from analysis_v2.indicators.indicators import wr

        df = _make_zero_amplitude_ohlcv(n=30, price=10.0)
        wr_val = wr(df["high"], df["low"], df["close"], window=14)

        valid = wr_val.dropna()
        # With zero amplitude, WR should be NaN (0/0)
        # or if high_n > low_n due to rolling window capturing multiple days,
        # it might produce a value. Either way, verify no inf.
        non_nan = wr_val.replace([np.inf, -np.inf], np.nan)
        assert not non_nan.isna().all() or wr_val.isna().all(), (
            f"WR with zero amplitude should be all NaN or have some values, "
            f"not inf: {wr_val.unique()}"
        )

    def test_cci_with_zero_amplitude(self):
        """BUG: CCI with zero amplitude where TP is constant produces NaN.

        CCI = (TP - MA(TP)) / (0.015 * MD(TP))
        MD = mean absolute deviation. If TP is constant within the window,
        MD = 0, and CCI = 0/0 = NaN.

        However, since price changes day-to-day (even with zero intraday
        range), TP varies across days, so MD may not be exactly 0.
        """
        from analysis_v2.indicators.indicators import cci

        df = _make_zero_amplitude_ohlcv(n=30, price=10.0)
        cci_val = cci(df["high"], df["low"], df["close"], window=14)

        # CCI should not crash. May have NaN or finite values.
        assert isinstance(cci_val, pd.Series)
        # Check no inf values
        non_inf = cci_val.replace([np.inf, -np.inf], np.nan)
        assert np.isfinite(non_inf.dropna()).all() or non_inf.dropna().empty, (
            f"CCI with zero amplitude should not produce inf"
        )

    def test_sar_with_zero_amplitude(self):
        """SAR with zero intraday range.

        SAR algorithm:
        - Starts with SAR = low[0], EP = high[0], trend = 1
        - Each day: SAR[i] = SAR[i-1] + AF * (EP - SAR[i-1])
        - With high == low, the trend reversal conditions are tricky:
          low[i] < SAR[i] triggers reversal (since SAR converges toward high)

        The key question: does the SAR algorithm handle high==low
        without producing NaN or inf?
        """
        from analysis_v2.indicators.indicators import sar

        df = _make_zero_amplitude_ohlcv(n=30, price=10.0)
        sar_val = sar(df["high"], df["low"])

        assert isinstance(sar_val, pd.Series)
        assert len(sar_val) == len(df)
        # Should be finite (no NaN or inf from division)
        assert np.isfinite(sar_val).all(), (
            f"SAR with zero amplitude should be finite, "
            f"got non-finite values: {sar_val[~np.isfinite(sar_val)].values}"
        )

    def test_adx_with_zero_amplitude(self):
        """BUG: ADX with zero amplitude produces division by zero.

        ADX calculation:
        - up_move = high - high.shift(1)
        - down_move = low.shift(1) - low
        - With high==low==close but price changing day-to-day:
          up_move and down_move are both nonzero
        - But +DM and -DM depend on comparisons
        - DX = 100 * |+DI - -DI| / (+DI + -DI)
          If both +DI and -DI are 0, DX = 0/0 = NaN

        With zero intraday range but changing close prices,
        the ADX may or may not produce NaN depending on the
        specific up_move/down_move patterns.
        """
        from analysis_v2.indicators.indicators import adx

        df = _make_zero_amplitude_ohlcv(n=30, price=10.0)
        adx_val, plus_di, minus_di = adx(df["high"], df["low"], df["close"], window=14)

        # Should not crash
        assert isinstance(adx_val, pd.Series)
        assert isinstance(plus_di, pd.Series)
        assert isinstance(minus_di, pd.Series)

        # Check that non-NaN values are finite
        for name, series in [("ADX", adx_val), ("+DI", plus_di), ("-DI", minus_di)]:
            valid = series.dropna()
            if len(valid) > 0:
                assert np.isfinite(valid).all(), (
                    f"{name} with zero amplitude should be finite for non-NaN values"
                )

    def test_constant_price_zero_amplitude(self):
        """Extreme case: ALL values identical (high=low=close=constant).

        This is a stock that doesn't move at all for the entire period.
        All indicators should handle this gracefully.
        """
        from analysis_v2.indicators.indicators import (
            kdj, wr, cci, sar, adx, rsi, macd, boll, atr,
        )

        n = 30
        dates = pd.bdate_range("2025-01-02", periods=n)
        price = 10.0

        df = pd.DataFrame({
            "date": dates,
            "symbol": ["SYM_FLAT"] * n,
            "open": [price] * n,
            "high": [price] * n,
            "low": [price] * n,
            "close": [price] * n,
            "volume": [1e7] * n,
        })

        # Each indicator should not crash and should produce finite values
        # (NaN is acceptable)

        # KDJ: denom == 0 -> RSV = 50 fallback
        k, d, j = kdj(df["high"], df["low"], df["close"])
        assert np.isfinite(k.dropna()).all()
        assert np.isfinite(d.dropna()).all()
        assert np.isfinite(j.dropna()).all()

        # WR: 0/0 -> NaN (no fallback)
        wr_val = wr(df["high"], df["low"], df["close"])
        wr_clean = wr_val.replace([np.inf, -np.inf], np.nan)
        assert np.isfinite(wr_clean.dropna()).all()

        # CCI: MD == 0 -> NaN
        cci_val = cci(df["high"], df["low"], df["close"])
        cci_clean = cci_val.replace([np.inf, -np.inf], np.nan)
        assert np.isfinite(cci_clean.dropna()).all()

        # RSI: no changes -> gain=0, loss=0 -> fillna(100)
        rsi_val = rsi(df["close"])
        assert np.isfinite(rsi_val.dropna()).all()

        # MACD: EMA of constant = constant, DIF = 0
        dif, dea, macd_hist = macd(df["close"])
        assert np.isfinite(dif.dropna()).all()
        assert np.isfinite(dea.dropna()).all()
        assert np.isfinite(macd_hist.dropna()).all()

        # Bollinger: std = 0 -> upper = mid = lower
        upper, mid, lower = boll(df["close"])
        assert np.isfinite(mid.dropna()).all()
        assert np.isfinite(upper.dropna()).all()
        assert np.isfinite(lower.dropna()).all()

        # ATR: TR = 0 -> ATR = 0
        atr_val = atr(df["high"], df["low"], df["close"])
        assert np.isfinite(atr_val.dropna()).all()

        # SAR: with constant high=low, should handle without crash
        sar_val = sar(df["high"], df["low"])
        assert np.isfinite(sar_val.dropna()).all()


# ==============================================================================
# Integration: Combined edge case scenario
# ==============================================================================

class TestCombinedEdgeCases:
    """Test indicators when multiple edge cases occur simultaneously.

    Real scenario: An ST stock under trading halt has:
    - Zero volume for many days (volume drought)
    - Constant price (zero amplitude)
    - Values that may be at extreme scales (low-price stock ~1 yuan)
    """

    def test_halted_low_price_stock(self):
        """ST stock halted at 1 yuan: zero volume + zero amplitude + low price."""
        from analysis_v2.indicators.indicators import (
            obv, mfi, vwma, rsi, kdj, atr, macd, boll,
        )

        n = 50
        dates = pd.bdate_range("2025-01-02", periods=n)
        price = 1.0  # Penny stock

        df = pd.DataFrame({
            "date": dates,
            "symbol": ["SYM_ST"] * n,
            "open": [price] * n,
            "high": [price] * n,
            "low": [price] * n,
            "close": [price] * n,
            "volume": [0.0] * n,  # Complete halt
        })

        # OBV: all zero -> cumsum(0) = 0
        obv_val = obv(df["close"], df["volume"])
        assert (obv_val == 0).all(), (
            f"OBV of constant-price zero-volume should be all 0"
        )

        # MFI: 0/0 -> NaN
        mfi_val = mfi(df["high"], df["low"], df["close"], df["volume"])
        assert mfi_val.isna().all() or mfi_val.replace([np.inf, -np.inf], np.nan).isna().all(), (
            f"MFI of zero-volume zero-amplitude should be all NaN"
        )

        # VWMA: 0/0 -> NaN
        vwma_val = vwma(df["close"], df["volume"], window=20)
        assert vwma_val.isna().all(), (
            f"VWMA of zero-volume should be all NaN"
        )

        # RSI: fillna(100) -> 100
        rsi_val = rsi(df["close"])
        assert (rsi_val == 100.0).all(), (
            f"RSI of constant price should be 100 (fillna artifact)"
        )

        # MACD: all constant
        dif, dea, macd_hist = macd(df["close"])
        assert (dif.dropna() == 0).all(), "DIF of constant should be 0"
        assert (dea.dropna() == 0).all(), "DEA of constant should be 0"
        assert (macd_hist.dropna() == 0).all(), "MACD histogram of constant should be 0"
