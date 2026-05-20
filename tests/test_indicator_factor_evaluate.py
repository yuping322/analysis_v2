"""IndicatorFactor.evaluate 与 Phase1 OHLCV 加载边界。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factor_batch.pipeline import _phase1_ohlcv_load_start
from analysis_v2.factors import FactorRegistry
from analysis_v2.factors.context import DataContext
from analysis_v2.factors.factory import IndicatorFactor, _assign_to_group_mask


def _panel_daily(n_per_sym: int = 80) -> pd.DataFrame:
    rows = []
    for sym in ("000001.sz", "600519.sh"):
        close = np.linspace(10.0, 20.0, n_per_sym)
        for i in range(n_per_sym):
            rows.append(
                {
                    "date": pd.Timestamp("2024-01-02") + pd.Timedelta(days=i),
                    "symbol": sym,
                    "open": close[i],
                    "high": close[i] + 0.5,
                    "low": close[i] - 0.5,
                    "close": close[i],
                    "volume": 1_000_000.0,
                    "amount": 1e7,
                }
            )
    return pd.DataFrame(rows)


class TestAssignToGroupMask:
    def test_shorter_series_pads_leading_nan(self) -> None:
        out = np.full(5, np.nan)
        mask = np.array([True, True, True, False, False])
        short = np.array([2.0, 3.0])
        _assign_to_group_mask(out, mask, short)
        expected = np.array([np.nan, 2.0, 3.0, np.nan, np.nan])
        np.testing.assert_allclose(out, expected, equal_nan=True)

    def test_empty_series_leaves_nan(self) -> None:
        out = np.full(3, np.nan)
        mask = np.ones(3, dtype=bool)
        _assign_to_group_mask(out, mask, np.array([]))
        assert np.isnan(out).all()


class TestGsPartialAutocorrelationWrapper:
    def test_rolling_values_not_constant_broadcast(self) -> None:
        from analysis_v2.factors.gs_quant_factors import _partial_autocorrelation_wrapper

        rng = np.random.default_rng(0)
        close = pd.Series(10.0 + np.cumsum(rng.normal(0, 0.2, 80)))
        out = _partial_autocorrelation_wrapper(close, lags=5)
        valid = out.dropna()
        assert len(valid) > 5
        assert valid.nunique() > 1


class TestGsAutocorrelationBatchEvaluate:
    def test_evaluate_length_matches_panel(self) -> None:
        daily = _panel_daily()
        from analysis_v2.factors.base import Factor

        fac = FactorRegistry.get("gs_autocorrelation")
        assert isinstance(fac, Factor)
        ctx = DataContext.from_df(
            daily, fac.batch_input_map(), mode="batch", symbol_col="symbol"
        )
        out = fac.evaluate(ctx)
        assert len(out) == len(daily)
        assert np.isfinite(out).any()

    def test_autocorrelation_same_length_as_close_index(self) -> None:
        from analysis_v2.factors.gs_quant_factors import _autocorrelation_wrapper

        close = pd.Series(np.linspace(10.0, 20.0, 50))
        out = _autocorrelation_wrapper(close, lags=5)
        assert len(out) == len(close)
        assert out.index.equals(close.index)

    def test_single_row_group_does_not_raise(self) -> None:
        daily = _panel_daily(n_per_sym=1)
        fac = FactorRegistry.get("gs_partial_autocorrelation")
        ctx = DataContext.from_df(
            daily, fac.batch_input_map(), mode="batch", symbol_col="symbol"
        )
        out = fac.evaluate(ctx)
        assert len(out) == len(daily)
        assert np.isnan(out).all()


class TestPhase1OhlcvLoadStart:
    def test_single_date_uses_calendar_lookback(self) -> None:
        start = _phase1_ohlcv_load_start(["2026-05-15"], 0, 120)
        assert start < "2026-05-15"

    def test_mid_chunk_uses_trading_date_index(self) -> None:
        dates = [f"2026-05-{d:02d}" for d in range(1, 11)]
        start = _phase1_ohlcv_load_start(dates, 3, 120)
        assert start == dates[3]
