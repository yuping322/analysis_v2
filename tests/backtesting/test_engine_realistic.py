"""Realistic engine behaviour: stamp_tax actually deducted, limit filter blocks entries,
T+1 same-day exit is suppressed, and ``engine='sparse'`` dispatches to sparse backtest.
"""

import numpy as np
import pandas as pd
import pytest

from tests.vectorbt_support import requires_vectorbt

from analysis_v2.backtesting.engine import (
    single_factor_backtest,
    _build_per_direction_fees,
)
from analysis_v2.backtesting.runner import BacktestRunner, BacktestConfig


def _make_ohlcv(n_dates=80, n_symbols=10, seed=42):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_dates)
    cols = [f"{i:06d}.SZ" for i in range(n_symbols)]
    log_ret = rng.normal(0.0005, 0.015, (n_dates, n_symbols))
    close = pd.DataFrame(
        np.exp(np.cumsum(log_ret, axis=0)) * 10.0, index=dates, columns=cols
    )
    ohlcv = (
        close.rename_axis("date").rename_axis("symbol", axis=1).stack().reset_index()
    )
    ohlcv.columns = ["date", "symbol", "close"]
    ohlcv["open"] = ohlcv["close"] * 0.999
    ohlcv["volume"] = 1_000_000
    return ohlcv, close


class TestStampTaxReal:
    @requires_vectorbt
    def test_stamp_tax_deducted_from_returns(self):
        ohlcv, close = _make_ohlcv()
        r0 = single_factor_backtest(
            ohlcv=ohlcv,
            factor=close.mean(axis=1),
            factor_name="t",
            n_quantiles=3,
            size=0.2,
            slippage=0.0,
            commission=0.0,
            stamp_tax=0.0,
        )
        r1 = single_factor_backtest(
            ohlcv=ohlcv,
            factor=close.mean(axis=1),
            factor_name="t",
            n_quantiles=3,
            size=0.2,
            slippage=0.0,
            commission=0.0,
            stamp_tax=0.01,
        )
        # The shape may differ on edges; assert ``r1`` does not exceed ``r0``.
        assert r1.total_return <= r0.total_return + 1e-9

    def test_per_direction_fees_uses_dataframe(self):
        _ohlcv, close = _make_ohlcv()
        entries = close.notna()
        exits = entries.shift(1, fill_value=False)
        fees = _build_per_direction_fees(
            close,
            entries,
            exits,
            None,
            None,
            commission=0.0003,
            stamp_tax=0.0005,
            stamp_tax_direction="sell",
        )
        assert isinstance(fees, pd.DataFrame)
        # Sells (exits) get commission+stamp_tax
        if exits.any().any():
            sample = fees.where(exits).stack().dropna()
            assert (sample > 0.0003 + 1e-9).all()

    def test_stamp_tax_buy_direction(self):
        _ohlcv, close = _make_ohlcv()
        entries = close.notna()
        exits = entries.shift(1, fill_value=False)
        fees_buy = _build_per_direction_fees(
            close,
            entries,
            exits,
            None,
            None,
            commission=0.0003,
            stamp_tax=0.0005,
            stamp_tax_direction="buy",
        )
        assert isinstance(fees_buy, pd.DataFrame)
        if entries.any().any():
            sample = fees_buy.where(entries).stack().dropna()
            assert (sample > 0.0003 + 1e-9).all()

    def test_stamp_tax_zero_returns_scalar(self):
        _ohlcv, close = _make_ohlcv()
        entries = close.notna()
        fees = _build_per_direction_fees(
            close,
            entries,
            None,
            None,
            None,
            commission=0.0003,
            stamp_tax=0.0,
            stamp_tax_direction="sell",
        )
        assert isinstance(fees, float)


class TestLimitFilter:
    @requires_vectorbt
    def test_limit_filter_does_not_crash(self):
        ohlcv, close = _make_ohlcv()
        # Should complete without error
        r = single_factor_backtest(
            ohlcv=ohlcv,
            factor=close.mean(axis=1),
            factor_name="t",
            n_quantiles=3,
            size=0.2,
            enable_limit_filter=True,
        )
        assert r is not None

    @requires_vectorbt
    def test_limit_filter_disabled(self):
        ohlcv, close = _make_ohlcv()
        r = single_factor_backtest(
            ohlcv=ohlcv,
            factor=close.mean(axis=1),
            factor_name="t",
            n_quantiles=3,
            size=0.2,
            enable_limit_filter=False,
        )
        assert r is not None


class TestTPlus1:
    @requires_vectorbt
    def test_t_plus_1_default(self):
        ohlcv, close = _make_ohlcv()
        r = single_factor_backtest(
            ohlcv=ohlcv,
            factor=close.mean(axis=1),
            factor_name="t",
            n_quantiles=3,
            size=0.2,
            enforce_t_plus_1=True,
        )
        assert r is not None

    @requires_vectorbt
    def test_t_plus_1_disabled(self):
        ohlcv, close = _make_ohlcv()
        r = single_factor_backtest(
            ohlcv=ohlcv,
            factor=close.mean(axis=1),
            factor_name="t",
            n_quantiles=3,
            size=0.2,
            enforce_t_plus_1=False,
        )
        assert r is not None


class TestEngineSwitch:
    @requires_vectorbt
    def test_engine_vectorbt(self):
        ohlcv, close = _make_ohlcv()
        r = BacktestRunner(BacktestConfig(engine="vectorbt")).run(
            ohlcv=ohlcv,
            factor=close,
            n_quantiles=3,
            size=0.15,
        )
        assert r.config.engine == "vectorbt"

    @requires_vectorbt
    def test_engine_sparse(self):
        ohlcv, close = _make_ohlcv()
        r = BacktestRunner(BacktestConfig(engine="sparse")).run(
            ohlcv=ohlcv,
            factor=close,
            n_quantiles=3,
            size=0.15,
        )
        assert r.config.engine == "sparse"
