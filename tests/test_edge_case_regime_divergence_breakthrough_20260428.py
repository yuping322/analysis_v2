"""Edge case tests targeting regime signals, divergence detection, and breakthrough signals
under pathological input patterns.

Angle selection rationale (randomly chosen from pool):
  Previously covered angles across test_edge_case_*.py:
  - 空数据/极小数据  (test_edge_case_20260426, test_edge_case_divzero_20260426)
  - 极端数值       (test_edge_case_extreme_20260426, test_numerical_stability_20260427*)
  - 索引异常       (test_edge_case_index_20260426, test_edge_case_pipeline_20260427)
  - 并发竞争       (test_edge_case_cache_concurrency_time_20260426)
  - 类型污染       (test_edge_case_type_pollution_cache_extreme_20260428)
  - 除零场景       (test_edge_case_divzero_20260426, test_edge_case_volume_drought*)
  - 数值溢出       (test_edge_case_extreme_values_20260428)
  - 缓存一致性     (test_edge_case_20260426, test_edge_case_type_*)
  - 数据缺失       (test_edge_case_data_missing_20260427)
  - 时间边界       (test_edge_case_risk_boundary_20260427)

  Chosen angle: 数值溢出 + 极端模式 + 信号系统薄弱环节
  Focus on three signal modules with known weak points:
  1. signals/regime.py - RegimeVolatilitySignal with zero-amplitude daily returns
  2. signals/divergence.py - _find_local_extrema with NaN-heavy series + look-ahead
  3. signals/breakthrough.py - BollingerBreakoutSignal with constant prices
"""

import sys
from unittest.mock import MagicMock

# Mock scipy before any analysis_v2 import
if "scipy" not in sys.modules:
    sys.modules["scipy"] = MagicMock()
    sys.modules["scipy.stats"] = MagicMock()

import numpy as np
import pandas as pd
import pytest


# ── helpers ────────────────────────────────────────────────────────────────

def _make_ohlcv(n=60, price=10.0, volume=1e6, include_nan=False, constant=False):
    """Build a fake OHLCV DataFrame with DatetimeIndex."""
    dates = pd.bdate_range("2026-01-01", periods=n)
    rng = np.random.RandomState(42)

    if constant:
        close = np.full(n, price, dtype=float)
        high = np.full(n, price, dtype=float)
        low = np.full(n, price, dtype=float)
        ohlc_open = np.full(n, price, dtype=float)
    else:
        returns = rng.normal(0, 0.01, n)
        close = price * (1 + np.cumsum(returns))
        close[0] = price
        high = close * (1 + np.abs(rng.normal(0, 0.005, n)))
        low = close * (1 - np.abs(rng.normal(0, 0.005, n)))
        ohlc_open = close * (1 + rng.normal(0, 0.002, n))

    if include_nan:
        close[5:15] = np.nan
        high[5:15] = np.nan
        low[5:15] = np.nan

    df = pd.DataFrame({
        "open": ohlc_open,
        "high": high,
        "low": low,
        "close": close,
        "volume": [volume] * n,
    }, index=dates)
    df.index.name = "date"
    return df


class _FakeDataSource:
    """Mock data source returning controlled data."""

    def __init__(self, df: pd.DataFrame):
        self._df = df

    def get_stock_daily(self, symbol, end_date=None, count=None, adjust=None):
        df = self._df.copy()
        if count:
            return df.tail(count)
        return df


# ── Test 1: RegimeVolatilitySignal with zero-amplitude returns ──────────────

class TestRegimeVolatilityZeroAmplitude:
    """RegimeVolatilitySignal: when all daily returns are exactly 0,
    the vol_ratio computation (short_vol / long_vol) should not crash
    and should not produce non-NaN signals from degenerate data.

    Bug vector: pct_change(fill_method=None) on constant prices -> all 0.0,
    then rolling std -> 0.0, then 0.0 / 0.0 -> NaN.  The signal loop
    checks pd.isna(vol_ratio.iloc[i]), which handles NaN, but the strength
    formula ((vol_ratio - threshold) / (threshold - 1)) may produce inf
    if vol_ratio is somehow non-NaN due to floating-point quirks.
    """

    def test_regime_vol_constant_prices_no_crash_no_signal(self):
        """Constant prices should produce zero signals, not crash or emit spurious signals."""
        from analysis_v2.signals.regime import RegimeVolatilitySignal

        df = _make_ohlcv(n=100, price=10.0, constant=True)
        ds = _FakeDataSource(df)

        sig = RegimeVolatilitySignal(
            short_window=10, long_window=30, threshold=1.2, data_source=ds
        )
        result = sig.detect("000001.SZ")

        # Should not crash
        assert result is not None
        # Constant data should produce no signals (vol is 0, vol_ratio is NaN)
        assert len(result) == 0, (
            f"Expected 0 signals for constant prices, got {len(result)}: {result}"
        )

    def test_regime_vol_near_zero_amplitude_strength_bounded(self):
        """Near-zero amplitude (tiny returns) should produce bounded strength values, not inf."""
        from analysis_v2.signals.regime import RegimeVolatilitySignal

        df = _make_ohlcv(n=100, price=1e-10, constant=False)
        # Make returns tiny by making prices almost identical
        df["close"] = df["close"] * 1e-15
        df["high"] = df["close"] * 1.000001
        df["low"] = df["close"] * 0.999999
        ds = _FakeDataSource(df)

        sig = RegimeVolatilitySignal(
            short_window=10, long_window=30, threshold=1.2, data_source=ds
        )
        result = sig.detect("000001.SZ")

        if len(result) > 0:
            strengths = result["strength"].dropna()
            assert (strengths <= 1.0).all(), (
                f"Strength should be bounded by 1.0, got max {strengths.max()}"
            )
            assert np.isfinite(strengths).all(), (
                f"Strength contains inf/nan: {strengths}"
            )


# ── Test 2: _find_local_extrema with NaN-heavy series ──────────────────────

class TestFindLocalExtremaNaNHeavy:
    """_find_local_extrema in divergence.py: with a series dominated by NaN values,
    the rolling max/min comparisons should not crash and should not produce
    spurious extrema.

    Bug vector: series == rolling_max on a NaN-heavy series can produce True
    for NaN positions (NaN == NaN is False in IEEE, but pandas may differ
    depending on version), leading to false-positive extrema detection.
    Additionally, the function looks at shift(-1) which is a look-ahead
    vulnerability - NaN islands at the end of the series should not cause
    index errors.
    """

    def test_extrema_nan_dominant_series_no_spurious_high(self):
        """Series with >50% NaN should not produce any local high extrema."""
        from analysis_v2.signals.divergence import _find_local_extrema

        rng = np.random.RandomState(42)
        n = 100
        values = rng.randn(n)
        # Replace 70% with NaN
        nan_mask = rng.random(n) < 0.7
        values[nan_mask] = np.nan

        series = pd.Series(values, index=pd.bdate_range("2026-01-01", periods=n))
        local_high, local_low = _find_local_extrema(series, window=5)

        # Neither high nor low extrema should have any True in NaN-dominant regions
        # The valid (non-NaN) values might legitimately be extrema, but the count
        # should be small relative to the data size
        total_extrema = local_high.sum() + local_low.sum()
        assert total_extrema <= n * 0.1, (
            f"Too many extrema ({total_extrema}) in NaN-dominant series "
            f"(expected <= {n * 0.1}). This may indicate NaN == NaN bug."
        )

    def test_extrema_all_nan_returns_false_series(self):
        """All-NaN series should return all-False extrema, not crash."""
        from analysis_v2.signals.divergence import _find_local_extrema

        n = 50
        series = pd.Series([np.nan] * n, index=pd.bdate_range("2026-01-01", periods=n))
        local_high, local_low = _find_local_extrema(series, window=5)

        assert (local_high == False).all(), (
            f"All-NaN series should produce all-False local_high, got: {local_high.sum()} True values"
        )
        assert (local_low == False).all(), (
            f"All-NaN series should produce all-False local_low, got: {local_low.sum()} True values"
        )

    def test_extrema_with_nan_island_at_end_no_index_error(self):
        """NaN island at the very end should not cause out-of-bounds access."""
        from analysis_v2.signals.divergence import _find_local_extrema

        rng = np.random.RandomState(42)
        n = 40
        values = rng.randn(n)
        # Last 15 values are NaN
        values[25:] = np.nan

        series = pd.Series(values, index=pd.bdate_range("2026-01-01", periods=n))
        # Should not raise
        local_high, local_low = _find_local_extrema(series, window=5)

        # The last `window` entries should be explicitly set to False
        assert not local_high.iloc[-5:].any(), (
            "Last window entries should be False (lookahead guard)"
        )
        assert not local_low.iloc[-5:].any(), (
            "Last window entries should be False (lookahead guard)"
        )


# ── Test 3: BollingerBreakoutSignal with constant/degenerate data ───────────

class TestBollingerBreakoutDegenerateData:
    """BollingerBreakoutSignal: with constant close prices, boll() should
    return upper == mid == lower (all equal), and the breakout detection
    should not crash or produce false signals.

    Bug vector: std of constant series = 0, so upper = mid = lower.
    close > upper should never be True for constant data. But if close
    has tiny floating-point differences from upper due to dtype casting,
    a false breakout could be triggered.
    Also: strength = (close - upper) / upper - if upper is 0 (constant
    price = 0), this divides by zero.
    """

    def test_boll_breakout_constant_price_no_false_breakout(self):
        """Constant prices should produce no breakout signals."""
        from analysis_v2.signals.breakthrough import BollingerBreakoutSignal

        df = _make_ohlcv(n=50, price=10.0, constant=True)
        ds = _FakeDataSource(df)

        sig = BollingerBreakoutSignal(window=20, num_std=2.0, data_source=ds)
        result = sig.detect("000001.SZ")

        assert result is not None
        assert len(result) == 0, (
            f"Constant prices should produce no breakout signals, "
            f"got {len(result)}: {result}"
        )

    def test_boll_breakout_zero_price_strength_not_nan(self):
        """When price = 0, upper = 0, strength = (close - upper) / upper
        should not produce NaN or inf."""
        from analysis_v2.signals.breakthrough import BollingerBreakoutSignal

        df = _make_ohlcv(n=50, price=0.0, constant=True)
        ds = _FakeDataSource(df)

        sig = BollingerBreakoutSignal(window=20, num_std=2.0, data_source=ds)

        # Should not crash or raise ZeroDivisionError
        result = sig.detect("000001.SZ")

        if len(result) > 0 and "strength" in result.columns:
            strengths = result["strength"].dropna()
            if len(strengths) > 0:
                assert np.isfinite(strengths).all(), (
                    f"Strength contains inf/nan: {strengths}"
                )

    def test_boll_breakout_inf_prices_stability(self):
        """Prices containing inf should not crash the signal detection."""
        from analysis_v2.signals.breakthrough import BollingerBreakoutSignal

        dates = pd.bdate_range("2026-01-01", periods=50)
        rng = np.random.RandomState(42)
        close = 10.0 + np.cumsum(rng.normal(0, 0.1, 50))
        close[10] = np.inf
        close[20] = -np.inf

        df = pd.DataFrame({
            "open": close.copy(),
            "high": close.copy() + 0.1,
            "low": close.copy() - 0.1,
            "close": close,
            "volume": [1e6] * 50,
        }, index=dates)

        ds = _FakeDataSource(df)

        sig = BollingerBreakoutSignal(window=20, num_std=2.0, data_source=ds)

        # Should not crash
        result = sig.detect("000001.SZ")
        assert result is not None
        if len(result) > 0 and "strength" in result.columns:
            strengths = result["strength"].dropna()
            if len(strengths) > 0:
                assert (strengths <= 1.0).all() or np.isinf(strengths).any() is False, (
                    f"Strength values should be bounded or finite, got {strengths}"
                )
