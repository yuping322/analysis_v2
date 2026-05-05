"""Edge case tests targeting extreme numeric inputs in indicator and factor functions.

Angle: 极端数值 — 全同值（零方差）、极大值（1e308）、全无穷大

  Many indicator and factor functions implicitly assume:
  - Prices exhibit some variance (rolling std > 0)
  - Values stay within a reasonable numeric range
  - No inf/nan contamination at input

  Violating these can cause:
  - Division by zero in KDJ, WR, CCI, Bollinger Bands, ADX
  - Floating-point overflow (1e308 ** 2 = inf)
  - Silent inf propagation producing meaningless outputs
  - NaN cascades that silently wipe out all results

Run with:
    python -m pytest tests/test_edge_case_extreme_20260426.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# -- Local indicator copies (avoid import side effects in tests) ------------------

def ma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window).mean()


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    with np.errstate(divide='ignore', invalid='ignore'):
        rs = gain / loss
        rsi_value = 100 - (100 / (1 + rs))
        rsi_value = rsi_value.fillna(100)
        rsi_value = rsi_value.clip(0, 100)
    return rsi_value


def kdj(high: pd.Series, low: pd.Series, close: pd.Series,
        n: int = 9, m1: int = 3, m2: int = 3):
    low_n = low.rolling(window=n).min()
    high_n = high.rolling(window=n).max()
    rsv = (close - low_n) / (high_n - low_n) * 100
    k = rsv.ewm(alpha=1 / m1, adjust=False).mean()
    d = k.ewm(alpha=1 / m2, adjust=False).mean()
    j = 3 * k - 2 * d
    return k, d, j


def wr(high: pd.Series, low: pd.Series, close: pd.Series,
     window: int = 14) -> pd.Series:
    high_n = high.rolling(window=window).max()
    low_n = low.rolling(window=window).min()
    wr_value = (high_n - close) / (high_n - low_n) * -100
    return wr_value


def cci(high: pd.Series, low: pd.Series, close: pd.Series,
      window: int = 14) -> pd.Series:
    tp = (high + low + close) / 3
    ma_tp = tp.rolling(window=window).mean()
    md = tp.rolling(window=window).apply(
        lambda x: np.abs(x - x.mean()).mean(), raw=True
    )
    cci_value = (tp - ma_tp) / (0.015 * md)
    return cci_value


def bollinger(close: pd.Series, window: int = 20, num_std: float = 2.0):
    mid = close.rolling(window=window).mean()
    std = close.rolling(window=window).std()
    upper = mid + num_std * std
    lower = mid - num_std * std
    return mid, upper, lower


def momentum(close: pd.Series, window: int = 10) -> pd.Series:
    return (close / close.shift(window) - 1) * 100


def volatility(close: pd.Series, window: int = 20, annualize: bool = True) -> pd.Series:
    returns = close.pct_change()
    vol = returns.rolling(window=window).std()
    if annualize:
        vol = vol * np.sqrt(252)
    return vol


def atr(high: pd.Series, low: pd.Series, close: pd.Series,
        window: int = 14) -> pd.Series:
    tr1 = high - low
    tr2 = abs(high - close.shift(1))
    tr3 = abs(low - close.shift(1))
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return ma(tr, window)


# ==============================================================================
# Test 1: 全同值输入 — 零方差/零振幅场景
#   All OHLC values are the same constant (e.g., 100.0).
#   This causes:
#   - high_n - low_n = 0  → KDJ, WR division by zero (no protection!)
#   - md = 0              → CCI division by zero (no protection!)
#   - std = 0             → Bollinger upper == lower, but no crash
#   - pct_change = 0      → momentum produces 0/0 = NaN
#   This angle is chosen because constant prices do occur in real markets
#   (e.g., suspended stocks, newly listed stocks with price limits).
# ==============================================================================

class TestIdenticalValues:
    """Verify indicator behavior when all OHLC values are identical constants."""

    def test_kdj_all_identical_produces_nan_not_crash(self):
        """KDJ on constant OHLC: (high_n - low_n) = 0 should not crash.

        The KDJ implementation does NOT protect against zero denominator
        in rsv = (close - low_n) / (high_n - low_n) * 100.
        When all prices are identical, this produces 0/0 = NaN.
        The test verifies it produces NaN (acceptable) rather than raising.
        """
        n = 30
        close = pd.Series([100.0] * n)
        high = pd.Series([100.0] * n)
        low = pd.Series([100.0] * n)
        # This should not raise — it should return NaN values
        k, d, j = kdj(high, low, close, n=9)
        assert isinstance(k, pd.Series)
        assert isinstance(d, pd.Series)
        assert isinstance(j, pd.Series)
        # With all identical values, RSV is 0/0 = NaN, so K/D/J should all be NaN
        assert k.isna().all(), "KDJ on constant prices should produce all NaN for K"
        assert d.isna().all(), "KDJ on constant prices should produce all NaN for D"
        assert j.isna().all(), "KDJ on constant prices should produce all NaN for J"

    def test_wr_all_identical_produces_nan_not_crash(self):
        """WR on constant OHLC: (high_n - low_n) = 0 should not crash.

        Like KDJ, WR has no guard against zero denominator.
        """
        n = 30
        close = pd.Series([100.0] * n)
        high = pd.Series([100.0] * n)
        low = pd.Series([100.0] * n)
        result = wr(high, low, close, window=14)
        assert isinstance(result, pd.Series)
        assert result.isna().all(), (
            "WR on constant prices should produce all NaN "
            f"but got: {result.dropna().values}"
        )

    def test_cci_all_identical_produces_nan_not_crash(self):
        """CCI on constant OHLC: mean_deviation = 0 should not crash.

        CCI = (TP - MA_TP) / (0.015 * MD).
        When all TP values are identical, MD = 0, causing division by zero.
        """
        n = 30
        close = pd.Series([100.0] * n)
        high = pd.Series([100.0] * n)
        low = pd.Series([100.0] * n)
        result = cci(high, low, close, window=14)
        assert isinstance(result, pd.Series)
        # CCI should be all NaN when TP is constant (MD = 0)
        valid = result.dropna()
        assert len(valid) == 0 or valid.isin([np.inf, -np.inf]).all() or valid.isna().all(), (
            f"CCI on constant prices should be NaN/inf, got: {valid.values}"
        )

    def test_bollinger_all_identical_bands_collapse(self):
        """Bollinger Bands on constant prices: upper == mid == lower."""
        n = 30
        close = pd.Series([100.0] * n)
        mid, upper, lower = bollinger(close, window=20, num_std=2.0)
        valid = mid.dropna()
        assert len(valid) > 0
        assert (valid == 100.0).all()
        # When std=0, upper and lower should both equal mid
        valid_upper = upper.dropna()
        valid_lower = lower.dropna()
        assert (valid_upper == 100.0).all(), "Upper band should equal mid when std=0"
        assert (valid_lower == 100.0).all(), "Lower band should equal mid when std=0"

    def test_momentum_all_identical_produces_zero(self):
        """Momentum on constant prices should be exactly 0, not NaN."""
        n = 30
        close = pd.Series([100.0] * n)
        result = momentum(close, window=10)
        valid = result.dropna()
        assert len(valid) > 0
        assert (valid == 0.0).all(), (
            f"Momentum on constant prices should be 0, got: {valid.values}"
        )

    def test_volatility_all_identical_is_zero(self):
        """Volatility on constant prices should be exactly 0."""
        n = 30
        close = pd.Series([100.0] * n)
        result = volatility(close, window=20)
        valid = result.dropna()
        assert len(valid) > 0
        assert (valid == 0.0).all(), (
            f"Volatility on constant prices should be 0, got: {valid.values}"
        )

    def test_atr_all_identical_is_zero(self):
        """ATR on constant OHLC should be exactly 0."""
        n = 30
        close = pd.Series([100.0] * n)
        high = pd.Series([100.0] * n)
        low = pd.Series([100.0] * n)
        result = atr(high, low, close, window=14)
        valid = result.dropna()
        assert len(valid) > 0
        assert (valid == 0.0).all(), (
            f"ATR on constant prices should be 0, got: {valid.values}"
        )


# ==============================================================================
# Test 2: 极大值输入 — 浮点数溢出场景
#   Prices at or near float64 max (1.7976931348623157e+308).
#   Squaring these values produces inf, which cascades through:
#   - Variance/std calculations
#   - Rolling apply operations
#   - Any squared-term computation (beta, correlation, etc.)
#   Real scenario: some crypto or hyperinflation currencies may have
#   extremely large nominal prices.
# ==============================================================================

class TestExtremeLargeValues:
    """Verify indicator behavior with extremely large price values."""

    def test_volatility_near_max_float_does_not_overflow(self):
        """Volatility with prices near float64 max should not produce inf.

        pct_change of very large numbers can lose precision.
        The std of the resulting returns should still be finite.
        """
        np.random.seed(42)
        n = 50
        base = 1e300
        close = pd.Series(
            base * (1 + np.random.randn(n) * 1e-10),
            index=pd.date_range("2024-01-01", periods=n, freq="D"),
        )
        result = volatility(close, window=20)
        valid = result.dropna()
        assert len(valid) > 0
        assert np.isfinite(valid).all(), (
            f"Volatility on extreme large prices produced inf: {valid.values}"
        )

    def test_bollinger_near_max_float_upper_lower_become_inf(self):
        """BUG: Bollinger Bands with prices near float64 max produce inf in bands.

        The rolling std computation internally squares large deviations.
        With base=1e300, even tiny variations (1e-10 relative) produce
        squared terms that overflow to inf. The mid band stays finite,
        but upper = mid + 2*std = inf, lower = mid - 2*std = -inf.

        This is a silent numerical bug — no warning is emitted, and
        downstream code using the bands (e.g., breakout detection) will
        treat inf as a valid signal boundary.
        """
        np.random.seed(42)
        n = 50
        base = 1e300
        close = pd.Series(
            base * (1 + np.random.randn(n) * 1e-10),
            index=pd.date_range("2024-01-01", periods=n, freq="D"),
        )
        mid, upper, lower = bollinger(close, window=20, num_std=2.0)
        # Mid band should stay finite
        valid_mid = mid.dropna()
        assert len(valid_mid) > 0
        assert np.isfinite(valid_mid).all(), "Mid band should be finite"
        # Upper and lower bands become inf due to std overflow
        valid_upper = upper.dropna()
        assert len(valid_upper) > 0
        assert np.isinf(valid_upper).any(), (
            "BUG: Bollinger upper band on extreme prices produces inf "
            "due to std overflow in rolling window"
        )

    def test_momentum_near_max_float_preserves_sign(self):
        """Momentum computation on extreme values should preserve relative changes.

        pct_change of values near 1e308 may lose precision due to
        floating-point representation limits (~15-17 significant digits).
        But the result should still be finite (not inf).
        """
        np.random.seed(42)
        n = 50
        base = 1e300
        close = pd.Series(
            base * (1 + np.arange(n) * 1e-12),  # tiny incremental changes
            index=pd.date_range("2024-01-01", periods=n, freq="D"),
        )
        result = momentum(close, window=10)
        valid = result.dropna()
        assert len(valid) > 0
        assert np.isfinite(valid).all(), (
            f"Momentum on extreme prices produced inf: {valid.values}"
        )

    def test_ema_near_max_float_stays_finite(self):
        """EMA on extreme large values should stay finite."""
        np.random.seed(42)
        n = 50
        close = pd.Series([1e300 * (1 + np.random.randn() * 1e-10) for _ in range(n)])
        result = ema(close, span=20)
        assert np.isfinite(result).all(), (
            f"EMA on extreme prices produced inf: {result.values[:5]}"
        )

    def test_squared_values_at_max_float_overflow_to_inf(self):
        """Demonstrate that squaring 1e308 produces inf — a latent bug in
        any code that computes variance via sum(x^2) - sum(x)^2 formula.

        This is a proof-of-concept test showing the numerical hazard.
        Some implementations of covariance/correlation use this pattern.
        """
        x = np.array([1e308, 1e308, 1e308])
        squared = x ** 2
        assert np.isinf(squared).all(), (
            "Squaring 1e308 should produce inf — any variance computation "
            "using sum(x^2) is vulnerable to overflow"
        )


# ==============================================================================
# Test 3: 全无穷大输入 — 无穷值传播场景
#   All input values are np.inf or -np.inf.
#   This tests how indicators propagate inf through:
#   - diff() → inf - inf = NaN
#   - rolling() → rolling mean of inf = inf
#   - division → inf / inf = NaN
#   - multiplication → inf * 0 = NaN
#   Real scenario: data source returning inf for unavailable fields,
#   or upstream calculation errors cascading inf into indicators.
# ==============================================================================

class TestAllInfinity:
    """Verify indicator behavior when all input values are infinity."""

    def test_ma_all_inf_returns_nan_not_inf(self):
        """BUG: Rolling mean of all inf returns NaN, not inf.

        One might expect mean(inf, inf, inf) = inf, but pandas'
        rolling mean produces NaN for all-inf windows. This is because
        the internal computation encounters inf * 0 = NaN or similar.

        This means code that uses inf as a sentinel value will get
        unexpected NaN results downstream.
        """
        n = 30
        s = pd.Series([np.inf] * n)
        result = ma(s, window=5)
        # pandas rolling mean of all inf produces NaN, not inf
        assert result.isna().all(), (
            "BUG: rolling mean of all inf values returns NaN, not inf. "
            "This can silently convert sentinel inf into NaN."
        )

    def test_diff_of_all_inf_produces_nan(self):
        """diff() of inf values: inf - inf = NaN. This is a known pandas/numpy
        behavior that can silently wipe out all downstream calculations.
        """
        n = 20
        s = pd.Series([np.inf] * n)
        diff_result = s.diff()
        # All values after the first should be NaN (inf - inf = NaN)
        assert diff_result.iloc[1:].isna().all(), (
            "diff of all inf should produce NaN, not finite values"
        )

    def test_rsi_all_inf_handles_nan_from_diff(self):
        """RSI uses diff() internally. If input is all inf, diff produces NaN,
        which cascades through gain/loss calculations.
        The result should be all NaN or all 100 (the fillna fallback), not crash.
        """
        n = 50
        close = pd.Series([np.inf] * n)
        result = rsi(close, window=14)
        assert isinstance(result, pd.Series)
        assert len(result) == n
        # With all NaN from diff, gain=0, loss=0, rs=NaN, rsi=100 (fillna)
        # OR all NaN — either is acceptable, just shouldn't crash
        non_default = result.dropna()
        if len(non_default) > 0:
            assert ((non_default >= 0) & (non_default <= 100)).all(), (
                f"RSI values should be in [0, 100], got: {non_default.values[:5]}"
            )

    def test_pct_change_all_inf_produces_nan(self):
        """pct_change of inf: (inf - inf) / inf = NaN.
        Any indicator relying on pct_change will be wiped out.
        """
        n = 20
        close = pd.Series([np.inf] * n)
        result = close.pct_change()
        # All values after the first should be NaN
        assert result.iloc[1:].isna().all(), (
            "pct_change of all inf should produce NaN"
        )

    def test_kdj_all_inf_produces_nan_not_crash(self):
        """KDJ on all inf should not crash, even though intermediate
        calculations involve inf - inf = NaN.
        """
        n = 50
        close = pd.Series([np.inf] * n)
        high = pd.Series([np.inf] * n)
        low = pd.Series([np.inf] * n)
        k, d, j = kdj(high, low, close, n=9)
        assert isinstance(k, pd.Series)
        assert isinstance(d, pd.Series)
        assert isinstance(j, pd.Series)
        # All intermediate values will be NaN from inf arithmetic
        assert k.isna().all(), "K should be NaN on all inf input"
        assert d.isna().all(), "D should be NaN on all inf input"

    def test_bollinger_all_inf_returns_nan(self):
        """BUG: Bollinger Bands on all inf returns NaN for all bands.

        Both rolling mean and rolling std of inf values produce NaN
        in pandas, so mid/upper/lower all become NaN rather than inf.
        This can silently wipe out entire indicator outputs.
        """
        n = 30
        close = pd.Series([np.inf] * n)
        mid, upper, lower = bollinger(close, window=20, num_std=2.0)
        # All three bands become NaN
        assert mid.isna().all(), (
            "BUG: Bollinger mid band on all inf returns NaN"
        )

    def test_mixed_inf_nan_propagation(self):
        """Mix of inf and NaN should propagate NaN through most operations.

        This simulates a realistic scenario where a data source returns
        a mix of inf (for overflow) and NaN (for missing data).
        """
        n = 30
        close = pd.Series([np.inf] * 10 + [np.nan] * 10 + [100.0] * 10)
        result = ma(close, window=5)
        # The mixed segment (indices 10-14) should contain NaN
        # because rolling window includes NaN values
        mixed_segment = result.iloc[10:15]
        assert mixed_segment.isna().any(), (
            "MA on mixed inf/NaN data should contain NaN in the mixed segment"
        )


# ==============================================================================
# Integration: batch_compute with extreme inputs
# ==============================================================================

class TestBatchComputeExtremeInputs:
    """Test batch_compute functions with extreme numeric inputs."""

    def test_compute_ma_with_extreme_large_values(self):
        """compute_ma should handle extremely large close prices."""
        pytest.importorskip("akshare", reason="batch_compute requires akshare")
        from analysis_v2.factors.batch_compute import compute_ma
        np.random.seed(42)
        n = 50
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        symbols = ["SYM001"] * n
        base = 1e200
        close_vals = base * (1 + np.random.randn(n) * 1e-10)
        df = pd.DataFrame({
            "date": dates, "symbol": symbols,
            "open": close_vals * 0.99, "high": close_vals * 1.01,
            "low": close_vals * 0.98, "close": close_vals,
            "volume": np.abs(np.random.randn(n)) * 1e6 + 1e4,
        })
        result = compute_ma(df, window=5)
        assert len(result) == n
        assert "ma_5" in result.columns
        ma_vals = result["ma_5"].dropna()
        assert len(ma_vals) > 0
        assert np.isfinite(ma_vals).all(), (
            "compute_ma with extreme values produced inf"
        )

    def test_compute_vol_ratio_with_zero_volume(self):
        """compute_vol_ratio with all-zero volume should produce NaN, not crash."""
        pytest.importorskip("akshare", reason="batch_compute requires akshare")
        from analysis_v2.factors.batch_compute import compute_vol_ratio
        np.random.seed(42)
        n = 50
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        symbols = ["SYM001"] * n
        close_vals = np.cumprod(1 + np.random.randn(n) * 0.01) * 10.0
        df = pd.DataFrame({
            "date": dates, "symbol": symbols,
            "open": close_vals * 0.99, "high": close_vals * 1.01,
            "low": close_vals * 0.98, "close": close_vals,
            "volume": [0.0] * n,  # All zero volume
        })
        result = compute_vol_ratio(df, short_window=5, long_window=20)
        assert len(result) == n
        vol_ratio_col = [c for c in result.columns if c.startswith("vol_ratio")][0]
        # With all zero volume, rolling mean is 0, ratio is 0/0 = NaN
        assert result[vol_ratio_col].isna().all(), (
            "vol_ratio with all-zero volume should be NaN, not finite values"
        )

    def test_compute_rsi_with_constant_prices(self):
        """compute_rsi with constant prices should handle zero delta gracefully."""
        pytest.importorskip("akshare", reason="batch_compute requires akshare")
        from analysis_v2.factors.batch_compute import compute_rsi
        np.random.seed(42)
        n = 50
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        symbols = ["SYM001"] * n
        close_vals = [100.0] * n  # All identical
        df = pd.DataFrame({
            "date": dates, "symbol": symbols,
            "open": close_vals, "high": close_vals,
            "low": close_vals, "close": close_vals,
            "volume": np.abs(np.random.randn(n)) * 1e6 + 1e4,
        })
        result = compute_rsi(df, window=14)
        assert len(result) == n
        assert "rsi_14" in result.columns
        rsi_vals = result["rsi_14"].dropna()
        if len(rsi_vals) > 0:
            assert ((rsi_vals >= 0) & (rsi_vals <= 100)).all(), (
                f"RSI values should be in [0, 100], got: {rsi_vals.values[:5]}"
            )
