"""Contract tests for the *real* implementations in risk_volatility.py.

risk_volatility.py has a "Stubs for __init__.py compatibility" section near
the bottom that redefines calculate_downside_deviation, calculate_tail_ratio,
compute_volatility_adjusted_position, compute_volatility_from_prices and
compute_volatility_summary with different (narrower or outright
different-algorithm/different-function) signatures. Because Python's
last-definition-wins, importing these names today resolves to the *stub*,
not the real, first-defined implementation above it.

These tests are written against the real implementation's contract (see
docs/backtesting_audit_consolidated_20260807.md) and are expected to fail
against the current stub-shadowed names — hence `xfail(strict=True)`. Once
the stub block is deleted (backtesting refactor PR#4), these markers must be
removed; if they aren't, the tests will unexpectedly pass (XPASS) and fail
the suite under strict=True, which is the intended trip wire.
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from analysis_v2.backtesting.risk_volatility import (
    calculate_downside_deviation,
    calculate_tail_ratio,
    compute_volatility_adjusted_position,
    compute_volatility_from_prices,
    compute_volatility_summary,
)
from analysis_v2.core.types import VolatilityResult
from analysis_v2.data.context import DataSourceContext

pytestmark = pytest.mark.xfail(
    strict=True,
    reason=(
        "risk_volatility.py 的 stub 段（'Stubs for __init__.py compatibility'）"
        "遮蔽了真实现；PR#4 删除 stub 后应移除本文件的 xfail 标记"
    ),
)


def _mock_data_source(df: pd.DataFrame) -> MagicMock:
    ds = MagicMock()
    ds.get_stock_daily.return_value = df
    return ds


def _synthetic_ohlcv(n: int = 40, vol_scale: float = 0.02, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n)
    returns = rng.normal(scale=vol_scale, size=n)
    close = 10.0 * np.cumprod(1 + returns)
    high = close * 1.01
    low = close * 0.99
    return pd.DataFrame({"close": close, "high": high, "low": low}, index=dates)


class TestCalculateDownsideDeviation:
    def test_real_signature_has_threshold_and_annual_trading_days(self):
        # Real impl: (returns, threshold=0.0, annual_trading_days=252). The
        # stub only accepts `target` and hardcodes no annualization.
        returns = pd.Series([0.02, -0.01, 0.03, -0.02, 0.01, -0.015])
        result = calculate_downside_deviation(
            returns, threshold=0.0, annual_trading_days=252
        )
        downside = returns[returns < 0.0]
        expected = float(downside.std() * np.sqrt(252))
        assert result == pytest.approx(expected)

    def test_annual_trading_days_changes_scale(self):
        returns = pd.Series([0.02, -0.01, 0.03, -0.02, 0.01, -0.015])
        low = calculate_downside_deviation(returns, threshold=0.0, annual_trading_days=4)
        high = calculate_downside_deviation(
            returns, threshold=0.0, annual_trading_days=252
        )
        assert high > low
        assert high / low == pytest.approx(np.sqrt(252 / 4))

    def test_no_downside_returns_zero(self):
        returns = pd.Series([0.01, 0.02, 0.03])
        assert calculate_downside_deviation(returns, threshold=0.0) == 0.0


class TestCalculateTailRatio:
    def test_real_signature_uses_lower_upper_percentile_kwargs(self):
        # Real impl: (returns, lower_percentile=5.0, upper_percentile=95.0),
        # formula = quantile(upper%) / abs(quantile(lower%)). The stub takes
        # a single `percentile` int and computes a completely different
        # top/bottom-tail-mean ratio.
        returns = pd.Series(np.linspace(-1.0, 1.0, 100))
        result = calculate_tail_ratio(
            returns, lower_percentile=5.0, upper_percentile=95.0
        )
        upper = float(returns.quantile(0.95))
        lower = float(returns.quantile(0.05))
        assert result == pytest.approx(upper / abs(lower))

    def test_fewer_than_20_points_returns_neutral_one(self):
        returns = pd.Series(np.linspace(-1.0, 1.0, 10))
        assert (
            calculate_tail_ratio(returns, lower_percentile=5.0, upper_percentile=95.0)
            == 1.0
        )


class TestComputeVolatilityFromPrices:
    def test_real_signature_takes_high_low_annualize(self):
        # Real impl: (prices, high=None, low=None, window=20, annualize=True)
        # -> VolatilityResult. The stub is (prices, window=20) -> a Series.
        df = _synthetic_ohlcv(n=40)
        result = compute_volatility_from_prices(
            prices=df["close"],
            high=df["high"],
            low=df["low"],
            window=20,
            annualize=True,
        )
        assert isinstance(result, VolatilityResult)
        assert result.volatility > 0
        assert not np.isnan(result.atr)
        assert not np.isnan(result.atr_ratio)

    def test_annualize_false_scales_down_by_sqrt_252(self):
        df = _synthetic_ohlcv(n=40)
        annualized = compute_volatility_from_prices(
            prices=df["close"], window=20, annualize=True
        )
        raw = compute_volatility_from_prices(
            prices=df["close"], window=20, annualize=False
        )
        assert annualized.volatility == pytest.approx(raw.volatility * np.sqrt(252))

    def test_missing_high_low_leaves_atr_nan(self):
        df = _synthetic_ohlcv(n=40)
        result = compute_volatility_from_prices(prices=df["close"], window=20)
        assert np.isnan(result.atr)
        assert np.isnan(result.atr_ratio)

    def test_too_few_prices_returns_all_nan(self):
        prices = pd.Series([10.0, 10.1, 10.2])
        result = compute_volatility_from_prices(prices=prices, window=20)
        assert np.isnan(result.volatility)
        assert np.isnan(result.atr)
        assert np.isnan(result.atr_ratio)


class TestComputeVolatilityAdjustedPosition:
    def test_real_signature_takes_symbol_not_weights(self):
        # Real impl: (symbol, target_volatility=0.15, end_date=None), fetches
        # data via DataSourceContext and delegates to compute_volatility. The
        # stub takes (weights, vol, target_vol=0.15) — a portfolio scaling fn.
        df = _synthetic_ohlcv(n=40, vol_scale=0.02)
        with patch.object(
            DataSourceContext, "get_data_source", return_value=_mock_data_source(df)
        ):
            position = compute_volatility_adjusted_position(
                symbol="TEST.SZ", target_volatility=0.15
            )
        assert 0.0 <= position <= 1.0

    def test_zero_volatility_returns_zero_position(self):
        flat = pd.DataFrame(
            {"close": [10.0] * 40, "high": [10.1] * 40, "low": [9.9] * 40},
            index=pd.bdate_range("2023-01-02", periods=40),
        )
        with patch.object(
            DataSourceContext, "get_data_source", return_value=_mock_data_source(flat)
        ):
            position = compute_volatility_adjusted_position(
                symbol="FLAT.SZ", target_volatility=0.15
            )
        assert position == 0.0

    def test_large_target_volatility_clips_to_one(self):
        df = _synthetic_ohlcv(n=40, vol_scale=0.001)
        with patch.object(
            DataSourceContext, "get_data_source", return_value=_mock_data_source(df)
        ):
            position = compute_volatility_adjusted_position(
                symbol="LOWVOL.SZ", target_volatility=100.0
            )
        assert position == 1.0


class TestComputeVolatilitySummary:
    def test_real_signature_takes_symbol_and_returns_dict(self):
        # Real impl: (symbol, window=20, end_date=None) -> dict with
        # volatility/atr/atr_ratio (delegates to compute_volatility). The
        # stub takes a `returns` Series and window=60, returning a DataFrame
        # with realized_vol/tail_ratio_5 columns.
        df = _synthetic_ohlcv(n=40)
        with patch.object(
            DataSourceContext, "get_data_source", return_value=_mock_data_source(df)
        ):
            result = compute_volatility_summary(symbol="TEST.SZ", window=20)
        assert set(result.keys()) >= {"volatility", "atr", "atr_ratio"}
        assert result["volatility"] > 0

    def test_delegates_to_compute_volatility_with_annualize_true(self):
        df = _synthetic_ohlcv(n=40)
        mock_ds = _mock_data_source(df)
        with patch.object(DataSourceContext, "get_data_source", return_value=mock_ds):
            summary = compute_volatility_summary(symbol="TEST.SZ", window=20)
            direct = compute_volatility_from_prices(
                prices=df["close"],
                high=df["high"],
                low=df["low"],
                window=20,
                annualize=True,
            )
        assert summary["volatility"] == pytest.approx(direct.volatility)
