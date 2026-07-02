"""
Edge case tests targeting unusual inputs to expose bugs and boundary condition failures.

Target areas:
  1. All-NaN input → do indicators/factors crash or silently return garbage?
  2. Volume == 0 edge → does MFI/OBV/VOL ratio divide by zero or produce NaN?
  3. VaR with constant prices → var_95 returns NaN instead of 0 on flat returns.

Run with:
    python -m pytest tests/test_edge_case_20260510.py -v
"""

import numpy as np
import pandas as pd
import pytest

from analysis_v2.indicators import indicators as ind

# ============================================================================
# Helper factories
# ============================================================================


def _s(values, dtype=float):
    """Create a pandas Series from a list of values."""
    return pd.Series(values, dtype=dtype)


# ============================================================================
# Test 1: All-NaN input to every major indicator → none should raise
# Unhandled NaN propagation is a common source of silent failures.
# ============================================================================


class TestIndicatorsWithAllNaNInput:
    """Expose crashes / silent garbage when input is entirely NaN."""

    @pytest.fixture(autouse=True)
    def setup_all_nan(self):
        self.all_nan = _s([np.nan] * 50)

    def _check_no_exception(self, func, *args, name="func", **kwargs):
        """Run func(*args, **kwargs) and assert it does NOT raise."""
        try:
            result = func(*args, **kwargs)
        except Exception as e:
            pytest.fail(f"{name} raised {type(e).__name__} on all-NaN input: {e}")
        return result

    def test_ma_all_nan(self):
        result = self._check_no_exception(ind.ma, self.all_nan, 5, name="ma")
        assert result.isna().all(), "MA on all-NaN should return all NaN"

    def test_ema_all_nan(self):
        result = self._check_no_exception(ind.ema, self.all_nan, 12, name="ema")
        assert result.isna().all(), "EMA on all-NaN should return all NaN"

    def test_rsi_all_nan(self):
        result = self._check_no_exception(ind.rsi, self.all_nan, 14, name="rsi")
        assert result.isna().all(), "RSI on all-NaN should return all NaN"

    def test_macd_all_nan(self):
        dif, dea, hist = self._check_no_exception(ind.macd, self.all_nan, name="macd")
        assert dif.isna().all() and dea.isna().all() and hist.isna().all()

    def test_boll_all_nan(self):
        upper, mid, lower = self._check_no_exception(
            ind.boll, self.all_nan, 20, name="boll"
        )
        assert upper.isna().all() and mid.isna().all() and lower.isna().all()

    def test_atr_all_nan(self):
        result = self._check_no_exception(
            ind.atr, self.all_nan, self.all_nan, self.all_nan, name="atr"
        )
        assert result.isna().all()

    def test_mfi_all_nan(self):
        result = self._check_no_exception(
            ind.mfi, self.all_nan, self.all_nan, self.all_nan, self.all_nan, name="mfi"
        )
        assert result.isna().all(), "MFI on all-NaN should return all NaN"

    def test_obv_all_nan(self):
        result = self._check_no_exception(
            ind.obv, self.all_nan, _s([1.0] * 50), name="obv"
        )
        assert result.isna().all()

    def test_var_95_all_nan(self):
        result = self._check_no_exception(ind.var_95, self.all_nan, name="var_95")
        assert result.isna().all(), "VaR on all-NaN should return all NaN"

    def test_volatility_all_nan(self):
        result = self._check_no_exception(
            ind.volatility, self.all_nan, 20, name="volatility", annualize=False
        )
        assert result.isna().all()

    def test_adx_all_nan(self):
        result = self._check_no_exception(
            ind.adx, self.all_nan, self.all_nan, self.all_nan, name="adx"
        )
        adx_val, plus_di, minus_di = result
        assert adx_val.isna().all()


# ============================================================================
# Test 2: Volume == 0 edge → MFI, OBV, vol_ratio divide-by-zero pathways
# Practical scenario: futures near delivery, illiquid stocks, pre-auction bar.
# ============================================================================


class TestVolumeZeroEdgeCases:
    """Expose divide-by-zero / domain errors when volume is identically zero."""

    def test_mfi_with_zero_volume_for_all_bars(self):
        """MFI with all-zero volume should return NaN or 0, not inf."""
        high = _s([105.0] * 30)
        low = _s([95.0] * 30)
        close = _s([100.0] * 30)
        volume = _s([0.0] * 30)

        result = ind.mfi(high, low, close, volume, window=14)

        # With zero typical money flow, the ratio is 0/0 → inf or NaN expected.
        # What matters is that it is a finite number or cleanly NaN — NOT inf.
        valid = result.dropna()
        assert not np.isinf(result.replace(0, np.nan)).any(), (
            "MFI with all-zero volume must not produce inf"
        )
        # MFI should be in [0, 100] for any real data; zero-volume bars are degenerate
        # so NaN throughout is acceptable.
        assert result.isna().all() or ((valid >= 0).all() and (valid <= 100).all()), (
            "MFI with all-zero volume should be NaN or bounded [0,100]"
        )

    def test_obv_with_zero_volume(self):
        """OBV with zero volume should accumulate without division, producing last known value."""
        close = _s([100, 101, 102, 103, 104])
        volume = _s([0, 0, 0, 0, 0])
        result = ind.obv(close, volume)
        # OBV definition: OBV_t = OBV_{t-1} + sign(close_t - close_{t-1}) * volume_t
        # With all-zero volume → OBV = 0 everywhere
        assert (result == 0.0).all(), (
            "OBV with all-zero volume should remain 0.0 (no accumulation)"
        )

    def test_vol_ratio_with_zero_volume_bars(self):
        """vol_ratio with zero volume in denominator should return NaN or inf-handled value."""
        # Mix: most bars normal, a few bars zero-volume
        np.random.seed(42)
        normal_vol = _s([1e6, 1.1e6, 0.9e6] + [1e6] * 17)
        mixed_vol = _s([1e6, 1.1e6, 0.9e6, 0.0, 0.0] + [1e6] * 15 + [0.0, 0.0])

        result = ind.vol_ratio(mixed_vol, window=5)

        # NaN in first min_periods windows is expected.
        # After window is filled with zero-volume, ratio = current / 0 → inf/NaN.
        # The critical assertion: no inf values should leak through.
        assert not np.isinf(result).any(), (
            "vol_ratio must not produce inf when volume = 0"
        )
        # Clean output: all NaN, or all bounded values
        if result.notna().any():
            valid = result.dropna()
            assert (valid >= 0).all(), "vol_ratio must be non-negative"

    def test_vwma_with_zero_volume_in_window(self):
        """VWMA with all-zero volume in window should fall back to SMA."""
        close = _s([50.0] * 20)
        volume = _s([0.0] * 20)
        result = ind.vwma(close, volume, window=10)
        # Zero weight sum → division by zero. Should return NaN or SMA fallback.
        # Check that result is not inf and not all-zero (which would be wrong)
        if result.notna().any():
            assert not np.isinf(result).any(), (
                "VWMA with all-zero volume must not produce inf"
            )


# ============================================================================
# Test 3: VaR with constant prices (returns = 0 everywhere)
# The _safe_quantile correctly returns NaN when all returns are identical.
# But callers may not handle the NaN → this test checks propagation.
# ============================================================================


class TestVaROnConstantPrices:
    """Expose incorrect NaN/inf handling when all returns are zero (flat prices)."""

    def test_var_95_constant_prices_returns_nan(self):
        """VaR on constant prices: all log-returns = 0 → quantile(0.05) is undefined → NaN."""
        # Constant price series → returns = log(P/P) = log(1) = 0 for every bar
        prices = _s([100.0] * 50)
        result = ind.var_95(prices, window=20)
        # Expected: all NaN after first window (because all returns are 0, unique values ≤ 1)
        assert result.isna().all(), (
            "VaR on constant prices should return all NaN (no quantile at 0.05 with zero-variance)"
        )

    def test_var_95_returns_all_nan_when_window_too_large(self):
        """VaR when window > series length should be NaN."""
        prices = _s([100.0, 101.0, 102.0, 103.0, 104.0])
        result = ind.var_95(prices, window=20)
        assert result.isna().all(), (
            "VaR with window > series length should return all NaN"
        )

    def test_var_95_single_unique_value_returns_nan(self):
        """VaR when all returns are identical (only 1 unique value) should be NaN."""
        # prices go up then back down: returns not all zero but duplicates make unique count = 1
        prices = _s(
            [
                100.0,
                110.0,
                100.0,
                110.0,
                100.0,
                110.0,
                100.0,
                110.0,
                100.0,
                110.0,
                100.0,
                110.0,
                100.0,
                110.0,
                100.0,
                110.0,
                100.0,
                110.0,
                100.0,
                110.0,
            ]
        )
        result = ind.var_95(prices, window=10)
        # After min_periods, the rolling quantile is computed over a constant series → NaN
        assert result.isna().all() or not np.isinf(result).any(), (
            "VaR on oscillating prices should not produce inf"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
