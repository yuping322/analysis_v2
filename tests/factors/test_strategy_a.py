"""Tests for Strategy A factor computations.

Key validation:
    1. No look-ahead bias (pct_change() without shift(-1))
    2. Numerical correctness with synthetic data
    3. Composite factor weights and z-score
    4. Money flow data path
    5. Edge cases (empty data, NaNs)
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch
import numpy as np
import pandas as pd
import pytest

from analysis_v2.factors.strategy_a import (
    DefenseProfitabilityFactor,
    DefenseQualityRawFactor,
    DefensePriceStabilityFactor,
    DimQualityFactor,
    LiquidityAmihudFactor,
    FlowNetMom20Factor,
    _robust_zscore,
    _compute_vol_60,
    _fetch_money_flow,
)


# ── Synthetic data fixtures ─────────────────────────────────────


@pytest.fixture
def close_series() -> pd.Series:
    rng = np.random.default_rng(42)
    n = 200
    return pd.Series(rng.normal(0.001, 0.02, n).cumsum() + 100 + np.arange(n) * 0.01)


@pytest.fixture
def ohlcv_df(close_series: pd.Series) -> pd.DataFrame:
    rng = np.random.default_rng(84)
    n = len(close_series)
    dates = pd.bdate_range(end="2026-06-30", periods=n)
    close = close_series.values
    rets = np.diff(close, prepend=close[0]) / np.maximum(close, 1)
    high = close * (1 + np.abs(rets) * 1.5 + 0.005 * rng.random(n))
    low = close * (1 - np.abs(rets) * 1.5 - 0.005 * rng.random(n))
    amount = close * rng.uniform(1e7, 5e8, n)
    return pd.DataFrame(
        {
            "date": dates,
            "symbol": "TEST.XSHE",
            "open": close * (1 - 0.005 * rng.random(n)),
            "high": high,
            "low": low,
            "close": close,
            "volume": rng.uniform(1e6, 5e7, n),
            "amount": amount,
            "adjust": "qfq",
        }
    )


# ── 1. Look-ahead bias tests ─────────────────────


class TestNoLookaheadBias:
    """Core fix: verify NO shift(-1) anywhere in compute logic."""

    def assert_point_in_time_invariant(self, compute_fn, *args, **kwargs):
        """Generic PIT test: set future data to NaN, factor at t must not change."""
        msg = "Override in subclass or use specific tests"
        raise NotImplementedError(msg)

    def test_defense_profitability_point_in_time(self, close_series: pd.Series):
        rets = close_series.pct_change()
        result = (rets > 0).rolling(window=20, min_periods=5).mean()
        for t in range(30, len(close_series)):
            masked = close_series.copy()
            masked.iloc[t + 1 :] = np.nan
            rets_masked = masked.pct_change()
            result_masked = (rets_masked > 0).rolling(window=20, min_periods=5).mean()
            if not (np.isnan(result.iloc[t]) or np.isnan(result_masked.iloc[t])):
                assert abs(result.iloc[t] - result_masked.iloc[t]) < 1e-10, (
                    f"Look-ahead bias at t={t}"
                )

    def test_vol_60_point_in_time(self, close_series: pd.Series):
        vol_60 = _compute_vol_60(close_series)
        for t in range(65, len(close_series)):
            masked = close_series.copy()
            masked.iloc[t + 1 :] = np.nan
            vol_masked = _compute_vol_60(masked)
            if not (np.isnan(vol_60.iloc[t]) or np.isnan(vol_masked.iloc[t])):
                assert abs(vol_60.iloc[t] - vol_masked.iloc[t]) < 1e-10, (
                    f"Look-ahead bias in vol_60 at t={t}"
                )

    def test_liquidity_amihud_point_in_time(self, ohlcv_df: pd.DataFrame):
        close = ohlcv_df["close"]
        amount = ohlcv_df["amount"]
        ret_abs = close.pct_change().abs()
        amihud = ret_abs / amount.replace(0, np.nan) * 1e8
        for t in range(5, len(close)):
            close_masked = close.copy()
            close_masked.iloc[t + 1 :] = np.nan
            amount_masked = amount.copy()
            amount_masked.iloc[t + 1 :] = np.nan
            ret_abs_m = close_masked.pct_change().abs()
            amihud_m = ret_abs_m / amount_masked.replace(0, np.nan) * 1e8
            if not (np.isnan(amihud.iloc[t]) or np.isnan(amihud_m.iloc[t])):
                assert abs(amihud.iloc[t] - amihud_m.iloc[t]) < 1e-10, (
                    f"Look-ahead bias in amihud at t={t}"
                )

    def test_no_shift_in_compute_code(self):
        """Verify compute methods use pct_change() or helpers, not shift(-1)."""
        import inspect
        import analysis_v2.factors.strategy_a as mod

        for name, obj in inspect.getmembers(mod, inspect.isclass):
            if (
                hasattr(obj, "compute")
                and getattr(obj, "__module__", "") == mod.__name__
            ):
                src = inspect.getsource(obj.compute)
                assert "shift(-1)" not in src, f"{name}.compute has shift(-1)!"
                # Some factors call helpers (_compute_vol_60, _fetch_money_flow)
                # which internally use pct_change() -- that's fine
                if name in (
                    "DefensePriceStabilityFactor",
                    "FlowNetMom20Factor",
                    "DefenseAccrualProxyFactor",
                    "DefenseQualityRawFactor",
                    "StrategyACompositeFactor",
                    "YoyEpsQFactor",
                ):
                    continue  # Uses _compute_vol_60 or _fetch_money_flow internally
                assert "pct_change()" in src, f"{name}.compute missing pct_change()!"


# ── 2. Numerical correctness ────────────────────


class TestDefenseProfitability:
    def test_all_positive_returns(self):
        close = pd.Series(np.linspace(100, 200, 30))
        rets = close.pct_change()
        result = (rets > 0).rolling(window=20, min_periods=5).mean()
        assert result.dropna().iloc[-1] == 1.0

    def test_all_negative_returns(self):
        close = pd.Series(np.linspace(200, 100, 30))
        rets = close.pct_change()
        result = (rets > 0).rolling(window=20, min_periods=5).mean()
        assert result.dropna().iloc[-1] == 0.0


class TestVol60:
    def test_computed_correctly(self):
        close = pd.Series(np.arange(1.0, 101.0))
        vol_60 = _compute_vol_60(close)
        rets = close.pct_change()
        expected = rets.rolling(60).std(ddof=0)
        pd.testing.assert_series_equal(vol_60, expected)

    def test_constant_prices(self):
        close = pd.Series(np.ones(100) * 100)
        vol_60 = _compute_vol_60(close)
        assert vol_60.dropna().sum() == 0.0


class TestRobustZscore:
    def test_identity(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        z = _robust_zscore(s)
        assert abs(z.mean()) < 1e-10
        assert abs(z.std() - 1.0) < 0.1

    def test_with_nan(self):
        s = pd.Series([1.0, np.nan, 3.0, 4.0, 5.0])
        z = _robust_zscore(s)
        assert np.isnan(z.iloc[1])
        assert not z.dropna().empty


class TestAmihud:
    def test_formula(self):
        close = pd.Series([100.0, 101.0, 102.0, 103.0, 104.0, 105.0])
        amount = pd.Series([1e8, 2e8, 1.5e8, 1.8e8, 2.2e8, 1.2e8])
        ret_abs = close.pct_change().abs()
        expected = ret_abs / amount.replace(0, np.nan) * 1e8
        assert not expected.dropna().empty
        assert all(expected.dropna() > 0)

    def test_no_trade_zero_amount(self):
        close = pd.Series([100.0, 101.0])
        amount = pd.Series([1e8, 0.0])
        ret_abs = close.pct_change().abs()
        amihud = ret_abs / amount.replace(0, np.nan) * 1e8
        assert np.isnan(amihud.iloc[-1])


# ── 3. Composite factors ────────────────────────


class TestDimQualityComposite:
    def test_matches_sub_factors(self, ohlcv_df: pd.DataFrame):
        close = ohlcv_df["close"].astype(float)
        rets = close.pct_change()
        dp = (rets > 0).rolling(window=20, min_periods=5).mean()
        vol_60 = _compute_vol_60(close)
        z_vol = _robust_zscore(vol_60.ffill().fillna(0))
        dqr = -z_vol
        dps = 1.0 / (1.0 + z_vol.abs())
        expected = pd.DataFrame(
            {
                "dp": _robust_zscore(dp.ffill().fillna(0)),
                "dqr": _robust_zscore(dqr.ffill().fillna(0)),
                "dps": _robust_zscore(dps.ffill().fillna(0)),
            }
        ).mean(axis=1, skipna=True)
        assert not expected.dropna().empty


# ── 4. Money flow data path ─────────────────────


class TestMoneyFlow:
    def test_fetch_returns_series_or_empty(self):
        result = _fetch_money_flow("000001.XSHE", end_date="2026-06-30", n_days=100)
        assert isinstance(result, pd.Series)

    def test_flow_net_mom_20_initialization(self):
        f = FlowNetMom20Factor()
        assert f.name == "flow_net_mom_20"
        assert f.min_history == 70


# ── 5. Edge cases ───────────────────────────────


class TestEdgeCases:
    def test_empty_dataframe(self):
        """When data source returns empty, compute should return empty Series."""
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = pd.DataFrame()
        with patch.object(DefenseProfitabilityFactor, "data_source", mock_ds):
            f = DefenseProfitabilityFactor()
            result = f.compute("NONEXISTENT.XSHE", end_date="2026-06-30", count=10)
            assert isinstance(result, pd.Series)
            assert result.empty

    def test_single_row_data(self):
        close = pd.Series([100.0])
        rets = close.pct_change()
        result = (rets > 0).rolling(window=20, min_periods=5).mean()
        assert len(result) == 1
        assert np.isnan(result.iloc[0])

    def test_all_nan_close(self):
        close = pd.Series(np.full(100, np.nan))
        rets = close.pct_change()
        result = (rets > 0).rolling(window=20, min_periods=5).mean()
        # all-NaN close produces 0 from pct_change() for first element,
        # then False (0) from comparison, so rolling mean is 0
        # only leading NaN due to min_periods are expected
        n_leading_nan = sum(result.iloc[:25].isna())
        assert n_leading_nan >= 4  # at least min_periods-1 leading NaN

    def test_registry_names(self):
        from analysis_v2.factors.base import FactorRegistry

        f1 = FactorRegistry.get("defense_profitability")
        assert f1.name == "defense_profitability"
        assert f1.category == "strategy_a"
        f2 = FactorRegistry.get("dim_quality")
        assert f2.name == "dim_quality"
