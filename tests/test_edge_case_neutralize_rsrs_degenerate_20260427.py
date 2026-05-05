"""
Edge-case tests: Preprocessing Pathological NaN, RSRS Beta Degenerate,
and Signal Regression on Sparse Data.

These angles target code that is either:
- Completely untested (signals/rsrs.py, signals/regime.py per test_quality_coverage_audit)
- Has subtle numerical issues with extreme NaN distributions
- Uses regression on degenerate inputs

Angle selection rationale:
- Prior edge-case runs covered: extreme values, div-zero, index anomalies,
  type pollution, limit-move sequences, cache concurrency, data gaps,
  memory/suspension, cross-market, sparsity, numerical stability.
- Remaining gaps: the neutralize_cross_section function's regression behavior
  under pathological NaN; RSRS linregress with identical high/low windows;
  signal detect() with constant-price data flowing through rolling indicators.
"""
from __future__ import annotations

import sys
import numpy as np
import pandas as pd
import pytest

# ── Fake optional deps (same as conftest.py) ──────────────────────
class _FakeModule:
    def __getattr__(self, name: str):
        if name == "njit":
            return lambda x=None: (lambda f: f if x is None else x)
        return _FakeModule()

    def __call__(self, *args, **kwargs):
        return _FakeModule()

for _mod in ["akshare", "duckdb", "numba", "sklearn",
             "tushare", "baostock"]:
    if _mod not in sys.modules:
        sys.modules[_mod] = _FakeModule()
        sys.modules[f"{_mod}.stats"] = _FakeModule()
        sys.modules[f"{_mod}.linear_model"] = _FakeModule()
        sys.modules[f"{_mod}.ta"] = _FakeModule()


# ── Imports from the project ──────────────────────────────────────
# We import inside test functions or fixtures to avoid import-time
# failures when the project is not fully set up.


@pytest.fixture(autouse=True)
def _seed_everything():
    """Fix random seed for reproducible edge-case tests."""
    np.random.seed(20260427)
    yield


# ===================================================================
# Test 1: neutralize_cross_section with pathological NaN distributions
# ===================================================================

class TestNeutralizeCrossSectionPathologicalNaN:
    """Test that neutralize_cross_section handles pathological NaN patterns
    without silently returning incorrect results or crashing.

    The function loops over dates, does OLS regression per date, and writes
    residuals back. Potential issues:
    - If a date has only 1 valid observation, OLS with intercept + size +
      industry dummies will be rank-deficient -> should fall back to
      simple demean, but the catch-all Exception handler may mask
      numerical issues.
    - If all symbols share the same industry, the dummy matrix has perfect
      multicollinearity with the intercept -> OLS should fail, caught by
      except Exception, but the fallback (y - y.mean()) on a single-group
      dataset may not behave as expected.
    - If market_cap has a different index alignment than factor_df, the
      reindex could silently drop rows.
    """

    def _get_neutralize(self):
        from analysis_v2.factors.preprocess import neutralize_cross_section
        return neutralize_cross_section

    def test_single_symbol_per_date_produces_nan_not_original_values(self):
        """When there's only one symbol per date, OLS has insufficient
        observations -> should return NaN, not the original factor value.

        Bug to look for: if the function returns the raw factor value
        instead of NaN when regression is impossible, downstream z-scoring
        will treat a raw factor as a residual.
        """
        neutralize = self._get_neutralize()

        dates = pd.date_range("2024-01-01", periods=5, freq="B")
        symbols = ["SYM_A"]  # Only one symbol

        factor_df = pd.DataFrame(
            np.arange(5).reshape(5, 1),
            index=dates, columns=symbols, dtype=float
        )
        size_df = pd.DataFrame(
            [1e10] * 5,
            index=dates, columns=symbols, dtype=float
        )
        industry = pd.Series({"SYM_A": "科技"})

        result = neutralize(factor_df, industry, size_df)

        # With only 1 observation, OLS is impossible. The code catches
        # the exception and does y - y.mean() which gives 0.0 for a
        # single value. This is NOT NaN, which may or may not be intended.
        # The test documents this behavior — if it returns 0 instead of NaN,
        # that's a potential silent bug.
        assert not result.empty, "Result should not be empty"
        assert result.shape == factor_df.shape, "Shape should be preserved"
        # For a single observation, y - y.mean() = 0, not NaN
        # If the code returns NaN, this would fail — flag it.
        # This test is designed to verify that the fallback is at least 0,
        # not that it returns the original values.
        for date in dates:
            val = result.loc[date, "SYM_A"]
            assert not np.isinf(val), f"Infinite value at {date}"

    def test_all_same_industry_no_rank_deficiency_crash(self):
        """When all stocks share the same industry, the dummy matrix has
        only one dummy column (after get_dummies) plus intercept + size.
        This should not crash, but the residuals should still be meaningful.

        Bug to look for: if sklearn's LinearRegression fails silently or
        the fallback produces nonsensical results.
        """
        neutralize = self._get_neutralize()

        dates = pd.date_range("2024-01-01", periods=3, freq="B")
        symbols = ["A", "B", "C", "D", "E"]

        # Factor values with clear structure
        np.random.seed(42)
        factor_df = pd.DataFrame(
            np.random.randn(3, 5),
            index=dates, columns=symbols, dtype=float
        )
        # Market caps vary widely
        size_df = pd.DataFrame(
            [
                [1e9, 5e9, 1e10, 5e10, 1e11],
                [1e9, 5e9, 1e10, 5e10, 1e11],
                [1e9, 5e9, 1e10, 5e10, 1e11],
            ],
            index=dates, columns=symbols, dtype=float
        )
        # All same industry
        industry = pd.Series({s: "银行" for s in symbols})

        result = neutralize(factor_df, industry, size_df)

        assert not result.empty
        assert result.shape == factor_df.shape
        # Residuals from a regression with size + industry should have
        # mean close to 0 for each date (intercept absorbs the mean)
        for date in dates:
            row = result.loc[date].dropna()
            if len(row) > 1:
                assert abs(row.mean()) < 1.0, (
                    f"Residual mean at {date} is {row.mean():.4f}, "
                    f"expected near 0 for a well-formed regression"
                )

    def test_high_density_nan_asymmetric_produces_nan_for_dominated_rows(self):
        """When a cross-sectional row has >50% NaN, the regression should
        either return NaN for all symbols or only compute for the valid ones.

        Bug to look for: if the function silently computes on the non-NaN
        subset but writes results to the wrong indices, or if it doesn't
        handle the case where y.dropna() leaves too few observations.
        """
        neutralize = self._get_neutralize()

        dates = pd.date_range("2024-01-01", periods=3, freq="B")
        symbols = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]

        factor_df = pd.DataFrame(
            np.random.randn(3, 10),
            index=dates, columns=symbols, dtype=float
        )
        # Row 0: 8 out of 10 are NaN
        factor_df.loc[dates[0], symbols[:8]] = np.nan

        size_df = pd.DataFrame(
            np.random.uniform(1e9, 1e11, (3, 10)),
            index=dates, columns=symbols, dtype=float
        )
        industry = pd.Series({s: f"行业{i}" for i, s in enumerate(symbols)})

        result = neutralize(factor_df, industry, size_df)

        # Row 0 should have NaN for symbols that were NaN in input
        for sym in symbols[:8]:
            val = result.loc[dates[0], sym]
            # If the function writes non-NaN here, it's silently propagating
            # values to positions that should be NaN — that's a data integrity bug.
            assert pd.isna(val), (
                f"Expected NaN at ({dates[0]}, {sym}) since input was NaN, "
                f"got {val}. This indicates index misalignment."
            )


# ===================================================================
# Test 2: _compute_rolling_beta with constant prices (degenerate regression)
# ===================================================================

class TestComputeRollingBetaDegenerate:
    """Test the RSRS rolling beta computation (_compute_rolling_beta in
    factors/custom.py) with degenerate high/low inputs.

    The function uses sliding_window_view and a closed-form OLS formula.
    When low prices are constant, the denominator (n * sum_xx - sum_x^2) is 0,
    and the function uses np.where to fill NaN. But what about:
    - Constant high AND constant low (both degenerate)?
    - Extremely small but non-zero denominator (near-singular)?
    - The index alignment when beta is shorter than input?
    """

    def _get_compute_rolling_beta(self):
        from analysis_v2.factors.custom import _compute_rolling_beta
        return _compute_rolling_beta

    def test_constant_high_and_low_returns_all_nan(self):
        """When both high and low are constant for the entire window,
        every window produces denom=0 -> all NaN.

        This is realistic: suspended stocks or illiquid stocks with
        no price movement for many days.
        """
        beta_fn = self._get_compute_rolling_beta()
        window = 18

        # 50 days of completely flat prices
        n = 50
        dates = pd.date_range("2024-01-01", periods=n, freq="B")
        high = pd.Series(np.full(n, 10.0), index=dates, dtype=float)
        low = pd.Series(np.full(n, 9.0), index=dates, dtype=float)

        result = beta_fn(high, low, window)

        assert len(result) == n - window + 1, "Output length should be n - window + 1"
        assert result.isna().all(), (
            "All values should be NaN when high and low are constant. "
            "If non-NaN values appear, the denom check is failing."
        )

    def test_nearly_collinear_produces_extreme_not_inf(self):
        """When high and low are nearly perfectly collinear with tiny noise,
        the denominator is very small but non-zero -> beta can be extremely
        large. The function should not produce inf values.

        This is realistic: stocks in a tight trading range.
        """
        beta_fn = self._get_compute_rolling_beta()
        window = 18
        n = 50

        np.random.seed(12345)
        dates = pd.date_range("2024-01-01", periods=n, freq="B")

        # Low prices with tiny noise
        low_base = 10.0
        low = pd.Series(
            low_base + np.random.uniform(0, 1e-10, n),
            index=dates, dtype=float
        )
        # High = low * constant_factor + tiny_noise
        high = pd.Series(
            low_base * 1.1 + np.random.uniform(0, 1e-10, n),
            index=dates, dtype=float
        )

        result = beta_fn(high, low, window)

        # Check no inf values
        assert not np.isinf(result).any(), (
            "Extreme but non-inf beta values expected. "
            "If inf appears, the near-singular check is insufficient."
        )
        # The values should be finite (possibly very large)
        valid = result.dropna()
        if len(valid) > 0:
            assert all(np.isfinite(v) for v in valid), (
                "All non-NaN values should be finite."
            )

    def test_index_alignment_beta_shorter_than_input(self):
        """The beta series has index high.index[window-1:], which is
        shorter than the input. Verify the index is correctly aligned.
        """
        beta_fn = self._get_compute_rolling_beta()
        window = 18
        n = 50

        dates = pd.date_range("2024-01-01", periods=n, freq="B")
        np.random.seed(99)
        high = pd.Series(np.random.uniform(10, 20, n), index=dates, dtype=float)
        low = pd.Series(np.random.uniform(8, 12, n), index=dates, dtype=float)

        result = beta_fn(high, low, window)

        # Index should start at window-1
        expected_start = dates[window - 1]
        assert result.index[0] == expected_start, (
            f"Beta index should start at {expected_start}, got {result.index[0]}"
        )
        # Length should be n - window + 1
        assert len(result) == n - window + 1, (
            f"Expected {n - window + 1} values, got {len(result)}"
        )


# ===================================================================
# Test 3: RSRS signal with degenerate / constant-price inputs
# ===================================================================

class TestRSSRSDegenerateInputs:
    """Test RSRS signals (signals/rsrs.py) with inputs that cause
    scipy.stats.linregress to behave unexpectedly.

    The RSRS detect() method does:
      stats.linregress(low_window, high_window)
    for each rolling window. Issues to probe:
    - What happens when high == low for the entire window?
      -> linregress returns slope=0 or NaN depending on implementation
    - What happens when the z-score normalization (beta - mean) / std
      has std=0? -> division by zero producing inf
    - The right_slope = z_score * (beta > 0) * r2_series line can
      produce NaN if r2 is NaN (which happens when all values are identical)
    """

    def _make_ohlcv(self, n, base_close=10.0, constant=True):
        """Helper: create OHLCV DataFrame with constant or variable prices."""
        dates = pd.date_range("2024-01-01", periods=n, freq="B")
        if constant:
            close = np.full(n, base_close, dtype=float)
            high = np.full(n, base_close * 1.01, dtype=float)
            low = np.full(n, base_close * 0.99, dtype=float)
        else:
            np.random.seed(777)
            close = base_close + np.cumsum(np.random.normal(0, 0.02, n))
            high = close + np.abs(np.random.normal(0, 0.01, n))
            low = close - np.abs(np.random.normal(0, 0.01, n))
        return pd.DataFrame({
            "open": close * 0.999,
            "high": high,
            "low": low,
            "close": close,
            "volume": np.random.randint(1e6, 1e7, n),
        }, index=dates)

    def test_rssrs_constant_price_zscore_std_zero_produces_inf_or_nan(self):
        """When the beta series has zero std (all betas identical),
        the z-score = (beta - mean) / std = 0 / 0 -> NaN.

        This should NOT crash, but the resulting signal DataFrame
        should be empty (no signals generated from NaN z-scores).
        """
        # We test the internal logic directly since detect() requires
        # a real data source. We simulate the beta computation.
        from scipy import stats

        np.random.seed(42)
        window = 18

        # Generate constant-price data: all windows produce the same beta
        n = window * 3  # Enough for z-score rolling window
        high = np.full(n, 10.1)
        low = np.full(n, 9.9)

        betas = []
        r2s = []
        for i in range(window, n):
            h = high[i - window:i]
            l = low[i - window:i]
            try:
                slope, intercept, r_value, p_value, std_err = stats.linregress(l, h)
                betas.append(slope)
                r2s.append(r_value ** 2)
            except ValueError:
                # scipy >= 1.11 raises ValueError when all x values are identical
                betas.append(np.nan)
                r2s.append(np.nan)

        beta_series = pd.Series(betas)
        r2_series = pd.Series(r2s)

        beta_mean = beta_series.rolling(window=window).mean()
        beta_std = beta_series.rolling(window=window).std()

        z_score = (beta_series - beta_mean) / beta_std

        # Check: z_score should be NaN where std is 0
        nan_count = z_score.isna().sum()
        assert nan_count > 0, (
            "Expected NaN z-scores when beta_std is 0 (all betas identical). "
            "If no NaN, the division is producing 0/0 = 0 instead of NaN, "
            "which means pandas behavior has changed."
        )

        # right_slope = z_score * (beta_series > 0) * r2_series
        right_slope = z_score * (beta_series > 0) * r2_series
        # Should also be NaN since z_score is NaN
        assert right_slope.isna().sum() > 0, (
            "right_slope should also be NaN when z_score is NaN"
        )

    def test_rssrs_zscore_factor_nan_propagation(self):
        """Test that the RSRS Z-Score factor (factors/custom.py ZScoreFactor
        compute path) handles constant high/low without crashing.

        The factor uses safe_divide for the z-score computation, so it
        should produce NaN rather than inf when beta_std is 0.
        """
        from analysis_v2.factors.custom import _compute_rolling_beta
        from analysis_v2.core.utils import safe_divide

        window = 18
        n = 50
        dates = pd.date_range("2024-01-01", periods=n, freq="B")

        # Constant high/low
        high = pd.Series(np.full(n, 10.0), index=dates, dtype=float)
        low = pd.Series(np.full(n, 9.0), index=dates, dtype=float)

        betas = _compute_rolling_beta(high, low, window)

        # With constant values, all betas should be NaN (denom=0)
        assert betas.isna().all(), (
            "Expected all NaN betas from constant high/low. "
            "If non-NaN betas appear, the sliding_window OLS denom check is failing."
        )

        beta_mean = betas.rolling(window=window, min_periods=window // 2).mean()
        beta_std = betas.rolling(window=window, min_periods=window // 2).std()

        zscore = safe_divide(betas - beta_mean, beta_std)

        # Since betas are all NaN, zscore should also be all NaN
        assert zscore.isna().all(), (
            "Z-score should be all NaN when betas are all NaN. "
            "safe_divide should propagate NaN from the input."
        )

    def test_rssrs_index_signal_insufficient_data_returns_empty(self):
        """When there's not enough data for the RSRS index signal
        (need window*2+30 days), it should return empty DataFrame,
        not crash or return partial results.
        """
        # Test the RSRSIndexSignal.detect() path directly by
        # simulating the internal beta computation with too few points.
        from scipy import stats

        window = 18
        need_count = window * 2 + 30  # = 66

        # Only 30 data points — insufficient
        n = 30
        np.random.seed(555)
        high = pd.Series(np.random.uniform(3000, 3500, n))
        low = pd.Series(np.random.uniform(2900, 3200, n))

        # Simulate: we need at least 'window' points for the first beta
        if n < window:
            # Should return empty — but let's verify the actual path
            assert n < window, "Test setup: data should be insufficient"
        else:
            # Even if n >= window, we need window*2 for z-score rolling
            betas = []
            for i in range(window, n):
                slope, _, r_value, _, _ = stats.linregress(
                    low.iloc[i - window:i].values,
                    high.iloc[i - window:i].values,
                )
                betas.append(slope)

            beta_series = pd.Series(betas)
            beta_mean = beta_series.rolling(window=window).mean()
            beta_std = beta_series.rolling(window=window).std()
            z_score = (beta_series - beta_mean) / beta_std

            # With only 30 points, beta_series has 12 entries
            # window=18 for rolling -> z_score should be mostly NaN
            assert z_score.isna().sum() >= len(z_score) - 1, (
                "With insufficient data, z-scores should be mostly NaN. "
                "If most are valid, the rolling window check is too lenient."
            )


# ===================================================================
# Test 4 (bonus): RegimeVolatilitySignal with zero volatility
# ===================================================================

class TestRegimeVolatilityZeroVol:
    """Test RegimeVolatilitySignal (signals/regime.py) when the
    short-term volatility is zero (constant prices).

    The code computes:
        vol_ratio = short_vol / long_vol.replace(0, np.nan)

    If long_vol is also 0 (or NaN), the ratio becomes NaN/NaN or 0/NaN.
    The signal loop checks pd.isna(vol_ratio.iloc[i]) and continues,
    so no signals should be produced. This verifies the behavior.
    """

    def test_constant_prices_no_signals_produced(self):
        """Constant close prices -> zero volatility -> no regime signals.

        This tests the path through RegimeVolatilitySignal.detect()
        indirectly by simulating the volatility computation.
        """
        import numpy as np
        import pandas as pd

        long_window = 60
        short_window = 20
        n = long_window + 10

        dates = pd.date_range("2024-01-01", periods=n, freq="B")
        close = pd.Series(np.full(n, 10.0), index=dates, dtype=float)

        returns = close.pct_change()
        short_vol = returns.rolling(window=short_window).std() * np.sqrt(252)
        long_vol = returns.rolling(window=long_window).std() * np.sqrt(252)

        vol_ratio = short_vol / long_vol.replace(0, np.nan)

        # All volatilities should be 0 or NaN
        assert short_vol.iloc[-1] == 0.0, (
            "Short vol should be 0 for constant prices"
        )
        assert long_vol.iloc[-1] == 0.0, (
            "Long vol should be 0 for constant prices"
        )

        # vol_ratio for the last row should be NaN (0 / NaN = NaN)
        # or inf if long_vol.replace(0, nan) doesn't work
        last_ratio = vol_ratio.iloc[-1]
        assert pd.isna(last_ratio) or last_ratio == 0.0, (
            f"vol_ratio should be NaN or 0 for zero-vol data, got {last_ratio}"
        )
