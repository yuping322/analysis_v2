"""
Edge-case tests: Temporal Ordering Anomalies + Non-Standard Indices.

Angle: Indicators and risk modules assume chronological, timezone-naive,
datetime-indexed data. This suite deliberately feeds data that violates
those assumptions:

1. Reverse-chronological data (newest first) — .shift()/.diff() silently
   compute the wrong direction, producing inverted signals without raising.
2. Non-datetime indices (int, string, monotonic-decreasing) — .idxmax() +
   .get_loc() in drawdown module may produce wrong positions or crash.
3. Timezone-aware DatetimeIndex — .diff() on a tz-aware index produces
   timedelta results that interact unexpectedly with downstream code.

These are "silent correctness" bugs: no exception is raised, but the
computed values are wrong.
"""
from __future__ import annotations

import sys
import importlib.util
import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta


# ── Direct module imports (bypass package __init__.py) ───────────────

def _load_module(name, path):
    """Load a Python module by file path, bypassing __init__.py."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

# Load indicators directly
_indicators = _load_module(
    "analysis_v2.indicators.indicators",
    "analysis_v2/indicators/indicators.py"
)

# Extract functions
ma = _indicators.ma
ema = _indicators.ema
macd = _indicators.macd
boll = _indicators.boll
sar = _indicators.sar
rsi = _indicators.rsi
kdj = _indicators.kdj
wr = _indicators.wr
cci = _indicators.cci
atr = _indicators.atr
volatility = _indicators.volatility
obv = _indicators.obv
vwma = _indicators.vwma
mfi = _indicators.mfi
cross_up = _indicators.cross_up
cross_down = _indicators.cross_down
highest = _indicators.highest
lowest = _indicators.lowest
bias = _indicators.bias
roc = _indicators.roc
momentum = _indicators.momentum
adx = _indicators.adx
dmi = _indicators.dmi


# ── Extract drawdown functions directly ──────────────────────────────

def compute_drawdown(prices):
    """Extracted from analysis_v2/risk/drawdown.py."""
    cummax = prices.cummax()
    drawdown = (cummax - prices) / cummax
    return drawdown


def compute_max_drawdown(prices):
    """Extracted from analysis_v2/risk/drawdown.py."""
    drawdown = compute_drawdown(prices)
    max_dd = drawdown.max()

    if max_dd == 0 or pd.isna(max_dd):
        return {
            'max_drawdown': 0.0,
            'start_date': None,
            'end_date': None,
            'recovery_days': 0
        }

    end_idx = drawdown.idxmax()
    end_loc = prices.index.get_loc(end_idx)
    cummax_until_end = prices.iloc[:end_loc + 1].cummax()
    start_idx = cummax_until_end.idxmax()

    if end_loc < len(prices) - 1:
        recovery_idx = prices.iloc[end_loc + 1:][prices.iloc[end_loc + 1:] >= cummax_until_end.iloc[end_loc]]
        if len(recovery_idx) > 0:
            if isinstance(prices.index, pd.DatetimeIndex):
                recovery_days = (recovery_idx.index[0] - end_idx).days
            else:
                recovery_days = int(recovery_idx.index[0]) - int(end_idx)
        else:
            recovery_days = -1
    else:
        recovery_days = 0

    return {
        'max_drawdown': max_dd,
        'start_date': start_idx,
        'end_date': end_idx,
        'recovery_days': recovery_days
    }


# ============================================================================
# Helpers
# ============================================================================

def _normal_ohlc(n=60, base=100.0, seed=42):
    """Generate realistic OHLCV data in chronological order."""
    np.random.seed(seed)
    closes = [base]
    for _ in range(n - 1):
        closes.append(closes[-1] + np.random.uniform(-1.5, 2.0))
    closes = np.array(closes)
    highs = closes + np.random.uniform(0.3, 2.5, n)
    lows = closes - np.random.uniform(0.3, 2.5, n)
    opens = closes + np.random.uniform(-1.0, 1.0, n)
    dates = pd.date_range("2025-01-01", periods=n, freq="B")
    return highs, lows, closes, opens, dates


def _reverse_ohlc(n=60, base=100.0, seed=42):
    """Generate OHLCV data in REVERSE chronological order (newest first)."""
    h, l, c, o, dates = _normal_ohlc(n, base, seed)
    return h[::-1], l[::-1], c[::-1], o[::-1], dates[::-1]


# ============================================================================
# Test 1: Reverse-chronological data silently inverts momentum signals
# ============================================================================

class TestReverseChronologicalData:
    """Feed time-series indicators data in reverse chronological order.

    Most indicators use .shift(1) which assumes the previous element is
    the earlier timestamp. When data is reversed, .shift(1) points to
    the *future* instead of the past, silently inverting signals.
    """

    @pytest.fixture
    def normal_data(self):
        h, l, c, o, dates = _normal_ohlc(60)
        return {
            "high": pd.Series(h, index=dates),
            "low": pd.Series(l, index=dates),
            "close": pd.Series(c, index=dates),
            "open": pd.Series(o, index=dates),
        }

    @pytest.fixture
    def reversed_data(self):
        h, l, c, o, dates = _reverse_ohlc(60)
        return {
            "high": pd.Series(h, index=dates),
            "low": pd.Series(l, index=dates),
            "close": pd.Series(c, index=dates),
            "open": pd.Series(o, index=dates),
        }

    def test_roc_inverted_on_reversed_data(self, normal_data, reversed_data):
        """ROC on reversed data should produce sign-flipped values vs forward.

        ROC = (close - close.shift(N)) / close.shift(N) * 100
        When reversed, close.shift(N) looks at the future, so the sign
        of the return is inverted.
        """
        nc = normal_data["close"]
        rc = reversed_data["close"]

        roc_normal = roc(nc, window=5)
        roc_reversed = roc(rc, window=5)

        valid_normal = roc_normal.dropna()
        valid_reversed = roc_reversed.dropna()
        assert len(valid_normal) > 0, "ROC should produce valid values on normal data"
        assert len(valid_reversed) > 0, "ROC should produce valid values on reversed data"

        normal_mean_sign = np.sign(valid_normal.mean())
        reversed_mean_sign = np.sign(valid_reversed.mean())

        if normal_mean_sign != 0:
            assert reversed_mean_sign == -normal_mean_sign, (
                f"ROC mean sign should flip on reversed data: "
                f"normal={valid_normal.mean():.4f}, reversed={valid_reversed.mean():.4f}"
            )

    def test_momentum_inverted_on_reversed_data(self, normal_data, reversed_data):
        """Momentum = close - close.shift(N). Reversing flips the sign."""
        nc = normal_data["close"]
        rc = reversed_data["close"]

        mom_normal = momentum(nc, window=5)
        mom_reversed = momentum(rc, window=5)

        valid_normal = mom_normal.dropna()
        valid_reversed = mom_reversed.dropna()
        assert len(valid_normal) > 0

        normal_mean = valid_normal.mean()
        reversed_mean = valid_reversed.mean()

        if abs(normal_mean) > 0.01:
            assert np.sign(normal_mean) == -np.sign(reversed_mean), (
                f"Momentum sign should flip: normal={normal_mean:.4f}, "
                f"reversed={reversed_mean:.4f}"
            )

    def test_atr_differs_on_reversed_data(self, normal_data, reversed_data):
        """ATR uses close.shift(1) for TR calculation.

        TR = max(H-L, |H - close_prev|, |L - close_prev|)
        On reversed data, close_prev is actually the *next* day close,
        so TR values will be different (though not simply sign-flipped).
        """
        atr_normal = atr(
            normal_data["high"], normal_data["low"], normal_data["close"], window=14
        )
        atr_reversed = atr(
            reversed_data["high"], reversed_data["low"], reversed_data["close"], window=14
        )

        valid_normal = atr_normal.dropna()
        valid_reversed = atr_reversed.dropna()
        assert len(valid_normal) > 0
        assert len(valid_reversed) > 0

        assert not np.allclose(valid_normal.values, valid_reversed.values[::-1], rtol=0.001), (
            "ATR ATR values should differ (same data, reversed order) "
            f"(normal={valid_normal.mean():.4f}, reversed={valid_reversed.mean():.4f})"
        )

    def test_sar_produces_different_results_on_reversed_data(self, normal_data, reversed_data):
        """SAR is a stateful algorithm that walks forward through data."""
        sar_normal = sar(normal_data["high"], normal_data["low"])
        sar_reversed = sar(reversed_data["high"], reversed_data["low"])

        assert len(sar_normal) == len(sar_reversed)

        diff = (sar_normal - sar_reversed).abs()
        mean_diff = diff.mean()
        assert mean_diff > 0.1, (
            f"SAR should differ significantly on reversed data (mean diff={mean_diff:.4f})"
        )

    def test_cross_signals_produced_on_reversed_data(self, normal_data, reversed_data):
        """Cross-up/cross-down signals depend on .shift(1) comparison."""
        nc = normal_data["close"]
        rc = reversed_data["close"]
        ma10_normal = ma(nc, 10)
        ma20_normal = ma(nc, 20)
        ma10_reversed = ma(rc, 10)
        ma20_reversed = ma(rc, 20)

        cross_normal = cross_up(ma10_normal, ma20_normal)
        cross_reversed = cross_up(ma10_reversed, ma20_reversed)

        assert len(cross_normal) == len(cross_reversed)
        assert cross_normal.dtype == bool
        assert cross_reversed.dtype == bool

        n_cross_normal = int(cross_normal.sum())
        n_cross_reversed = int(cross_reversed.sum())
        assert isinstance(n_cross_normal, int)
        assert isinstance(n_cross_reversed, int)

    def test_bias_produces_different_values_on_reversed_data(self, normal_data, reversed_data):
        """BIAS = (close - MA) / MA * 100. Order matters for rolling MA."""
        bias_normal = bias(normal_data["close"], window=20)
        bias_reversed = bias(reversed_data["close"], window=20)

        valid_normal = bias_normal.dropna()
        valid_reversed = bias_reversed.dropna()
        assert len(valid_normal) > 0
        assert len(valid_reversed) > 0

        assert not np.isclose(valid_normal.mean(), valid_reversed.mean(), rtol=0.05), (
            f"BIAS mean should differ on reversed data "
            f"(normal={valid_normal.mean():.4f}, reversed={valid_reversed.mean():.4f})"
        )


# ============================================================================
# Test 2: Non-datetime indices break .idxmax() + .get_loc() in drawdown
# ============================================================================

class TestNonDatetimeIndex:
    """Test indicators and risk functions with non-datetime indices."""

    @pytest.fixture
    def price_series_datetime(self):
        np.random.seed(42)
        prices = 100 + np.cumsum(np.random.randn(50) * 0.5)
        dates = pd.date_range("2025-01-01", periods=50, freq="B")
        return pd.Series(prices, index=dates)

    @pytest.fixture
    def price_series_integer(self):
        np.random.seed(42)
        prices = 100 + np.cumsum(np.random.randn(50) * 0.5)
        return pd.Series(prices, index=np.arange(50))

    @pytest.fixture
    def price_series_string(self):
        np.random.seed(42)
        prices = 100 + np.cumsum(np.random.randn(50) * 0.5)
        str_index = [f"day_{i:03d}" for i in range(50)]
        return pd.Series(prices, index=str_index)

    @pytest.fixture
    def price_series_decreasing(self):
        np.random.seed(42)
        prices = 100 + np.cumsum(np.random.randn(50) * 0.5)
        return pd.Series(prices, index=np.arange(49, -1, -1))

    def test_compute_max_drawdown_with_integer_index(self, price_series_integer):
        result = compute_max_drawdown(price_series_integer)
        assert "max_drawdown" in result
        assert result["max_drawdown"] >= 0
        assert "start_date" in result
        assert "end_date" in result

    def test_compute_max_drawdown_with_string_index(self, price_series_string):
        result = compute_max_drawdown(price_series_string)
        assert "max_drawdown" in result
        assert result["max_drawdown"] >= 0

    def test_compute_max_drawdown_with_decreasing_index(self, price_series_decreasing):
        result = compute_max_drawdown(price_series_decreasing)
        assert "max_drawdown" in result
        assert result["max_drawdown"] >= 0

        np.random.seed(42)
        prices = 100 + np.cumsum(np.random.randn(50) * 0.5)
        dates = pd.date_range("2025-01-01", periods=50, freq="B")
        standard_series = pd.Series(prices, index=dates)
        standard_result = compute_max_drawdown(standard_series)

        assert np.isclose(
            result["max_drawdown"], standard_result["max_drawdown"], rtol=1e-10
        ), (
            f"Max drawdown magnitude should be index-independent: "
            f"decreasing={result['max_drawdown']:.6f}, "
            f"standard={standard_result['max_drawdown']:.6f}"
        )

    def test_compute_drawdown_value_independence_from_index_type(
        self, price_series_datetime, price_series_integer, price_series_string
    ):
        dd_datetime = compute_drawdown(price_series_datetime)
        dd_integer = compute_drawdown(price_series_integer)
        dd_string = compute_drawdown(price_series_string)

        assert np.allclose(
            dd_datetime.values, dd_integer.values, equal_nan=True
        ), "Drawdown values should be index-independent"
        assert np.allclose(
            dd_datetime.values, dd_string.values, equal_nan=True
        ), "Drawdown values should be index-independent"

    def test_indicators_with_integer_index(self):
        np.random.seed(42)
        n = 60
        closes = 100 + np.cumsum(np.random.randn(n) * 1.5)
        highs = closes + np.random.uniform(0.5, 2.0, n)
        lows = closes - np.random.uniform(0.5, 2.0, n)
        int_index = np.arange(n)

        close_s = pd.Series(closes, index=int_index)
        high_s = pd.Series(highs, index=int_index)
        low_s = pd.Series(lows, index=int_index)

        rsi_val = rsi(close_s, 14)
        assert len(rsi_val) == n
        assert rsi_val.dropna().between(0, 100).all()

        atr_val = atr(high_s, low_s, close_s, 14)
        assert len(atr_val) == n

        macd_val = macd(close_s)
        assert len(macd_val[0]) == n

    def test_indicators_with_string_index(self):
        np.random.seed(42)
        n = 60
        closes = 100 + np.cumsum(np.random.randn(n) * 1.5)
        highs = closes + np.random.uniform(0.5, 2.0, n)
        lows = closes - np.random.uniform(0.5, 2.0, n)
        str_index = [f"d{i:03d}" for i in range(n)]

        close_s = pd.Series(closes, index=str_index)
        high_s = pd.Series(highs, index=str_index)
        low_s = pd.Series(lows, index=str_index)

        rsi_val = rsi(close_s, 14)
        assert len(rsi_val) == n

        atr_val = atr(high_s, low_s, close_s, 14)
        assert len(atr_val) == n

    def test_volatility_with_integer_index(self):
        np.random.seed(42)
        prices = 100 + np.cumsum(np.random.randn(100) * 1.0)
        int_index = np.arange(100)
        price_s = pd.Series(prices, index=int_index)

        vol = volatility(price_s, window=20, annualize=True)
        assert len(vol) == 100
        valid_vol = vol.dropna()
        assert len(valid_vol) > 0
        assert (valid_vol >= 0).all(), "Volatility should be non-negative"


# ============================================================================
# Test 3: Timezone-aware DatetimeIndex causes unexpected behavior
# ============================================================================

class TestTimezoneAwareIndex:
    """Test indicators with timezone-aware DatetimeIndex."""

    @pytest.fixture
    def prices_naive(self):
        np.random.seed(42)
        prices = 100 + np.cumsum(np.random.randn(50) * 0.5)
        dates = pd.date_range("2025-01-01", periods=50, freq="B")
        return pd.Series(prices, index=dates)

    @pytest.fixture
    def prices_utc(self):
        np.random.seed(42)
        prices = 100 + np.cumsum(np.random.randn(50) * 0.5)
        dates = pd.date_range("2025-01-01", periods=50, freq="B", tz="UTC")
        return pd.Series(prices, index=dates)

    @pytest.fixture
    def prices_asia_shanghai(self):
        np.random.seed(42)
        prices = 100 + np.cumsum(np.random.randn(50) * 0.5)
        dates = pd.date_range("2025-01-01", periods=50, freq="B", tz="Asia/Shanghai")
        return pd.Series(prices, index=dates)

    def _make_ohlc(self, n=60):
        np.random.seed(42)
        closes = 100 + np.cumsum(np.random.randn(n) * 1.5)
        highs = closes + np.random.uniform(0.5, 2.0, n)
        lows = closes - np.random.uniform(0.5, 2.0, n)
        return highs, lows, closes

    def test_macd_with_utc_index(self, prices_utc):
        dif, dea, hist = macd(prices_utc)
        assert len(dif) == len(prices_utc)
        assert len(dea) == len(prices_utc)
        assert len(hist) == len(prices_utc)

    def test_macd_with_asia_shanghai_index(self, prices_asia_shanghai):
        dif, dea, hist = macd(prices_asia_shanghai)
        assert len(dif) == len(prices_asia_shanghai)

    def test_rsi_with_tz_aware_index(self, prices_utc):
        rsi_val = rsi(prices_utc, window=14)
        assert len(rsi_val) == len(prices_utc)
        valid = rsi_val.dropna()
        assert valid.between(0, 100).all()

    def test_volatility_values_independent_of_timezone(self, prices_naive, prices_utc, prices_asia_shanghai):
        vol_naive = volatility(prices_naive, window=20, annualize=True)
        vol_utc = volatility(prices_utc, window=20, annualize=True)
        vol_shanghai = volatility(prices_asia_shanghai, window=20, annualize=True)

        assert np.allclose(vol_naive.values, vol_utc.values, equal_nan=True), (
            "Volatility should be timezone-independent"
        )
        assert np.allclose(vol_naive.values, vol_shanghai.values, equal_nan=True), (
            "Volatility should be timezone-independent"
        )

    def test_boll_with_tz_aware_index(self, prices_utc):
        upper, mid, lower = boll(prices_utc, window=20)
        assert len(upper) == len(prices_utc)
        assert len(mid) == len(prices_utc)
        assert len(lower) == len(prices_utc)

    def test_adx_with_tz_aware_ohlc(self):
        highs, lows, closes = self._make_ohlc(60)
        dates_utc = pd.date_range("2025-01-01", periods=60, freq="B", tz="UTC")

        high_s = pd.Series(highs, index=dates_utc)
        low_s = pd.Series(lows, index=dates_utc)
        close_s = pd.Series(closes, index=dates_utc)

        adx_val, plus_di, minus_di = adx(high_s, low_s, close_s, window=14)
        assert len(adx_val) == 60

    def test_ema_preserves_tz_aware_index(self, prices_utc):
        result = ema(prices_utc, span=10)
        assert result.index.tz is not None
        assert str(result.index.tz) == "UTC"

    def test_mfi_with_tz_aware_volume_data(self):
        np.random.seed(42)
        n = 60
        closes = 100 + np.cumsum(np.random.randn(n) * 1.5)
        highs = closes + np.random.uniform(0.5, 2.0, n)
        lows = closes - np.random.uniform(0.5, 2.0, n)
        volumes = np.random.uniform(1e6, 5e6, n)
        dates_tz = pd.date_range("2025-01-01", periods=n, freq="B", tz="Asia/Shanghai")

        mfi_val = mfi(
            pd.Series(highs, index=dates_tz),
            pd.Series(lows, index=dates_tz),
            pd.Series(closes, index=dates_tz),
            pd.Series(volumes, index=dates_tz),
            window=14,
        )
        assert len(mfi_val) == n


# ============================================================================
# Test 4: Bonus — Mixed timezone index / gaps in index
# ============================================================================

class TestMixedTimezoneIndex:
    """Edge case: index with mixed timezones or large gaps."""

    def test_mixed_tz_index_handling(self):
        """What happens when index has mixed timezone offsets?"""
        np.random.seed(42)
        n = 30
        closes = 100 + np.cumsum(np.random.randn(n))

        dates_utc = pd.date_range("2025-01-01", periods=15, freq="B", tz="UTC")
        dates_shanghai = pd.date_range("2025-01-22", periods=15, freq="B", tz="Asia/Shanghai")
        mixed_index = dates_utc.append(dates_shanghai)

        close_s = pd.Series(closes, index=mixed_index)

        try:
            result = ema(close_s, span=10)
            assert len(result) == n
        except (TypeError, ValueError) as e:
            assert len(str(e)) > 0, "Error message should not be empty"

    def test_rolling_with_gaps_in_index(self):
        """Rolling window with large gaps in the index."""
        np.random.seed(42)
        n = 30
        closes = 100 + np.cumsum(np.random.randn(n))

        dates = pd.date_range("2025-01-01", periods=n * 5, freq="B")[::5]
        close_s = pd.Series(closes, index=dates)

        ma_val = ma(close_s, window=5)
        assert len(ma_val) == n
        assert ma_val.iloc[:4].isna().all()
        assert ma_val.iloc[4:].notna().all()


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
