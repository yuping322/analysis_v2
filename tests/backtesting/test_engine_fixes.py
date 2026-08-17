"""Test engine.py fixes: stamp_tax, default slippage, stop_loss_config.

Verifies:
1. Default slippage is now 0.001 (was 0.0)
2. stamp_tax parameter is accepted
3. stop_loss_config is accepted
4. _build_portfolio handles stamp_tax
"""

import numpy as np
import pandas as pd
import pytest

from analysis_v2.backtesting.engine import (
    single_factor_backtest,
    _build_portfolio,
    _empty_result,
)
from analysis_v2.backtesting.risk_stop_loss import StopLossConfig

# `single_factor_backtest` 需要可选依赖 vectorbt（pyproject extra: backtesting）。
# CI 装的是 `pip install -e .[dev]`，默认 `uv sync` 也不装它——没有这道守卫时
# 本文件的用例在这两种环境下全部 ImportError 失败，把"环境没装可选依赖"伪装
# 成"回测坏了"，淹没真正的失败信号。
pytest.importorskip(
    "vectorbt", reason="回测引擎需要可选依赖 vectorbt（extra: backtesting）"
)


def _make_synthetic_backtest_data(
    n_dates: int = 252,
    n_symbols: int = 50,
) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(42)
    idx = pd.bdate_range("2024-01-01", periods=n_dates)
    cols = [f"S{i:04d}.SZ" for i in range(n_symbols)]
    log_ret = rng.normal(0.0005, 0.015, (n_dates, n_symbols))
    close = pd.DataFrame(
        np.exp(np.cumsum(log_ret, axis=0)) * 10.0,
        index=idx,
        columns=cols,
    )
    # Build flat OHLCV — engine expects close column specifically but accepts flat
    ohlcv = close.copy()

    factor = pd.Series(
        rng.uniform(0, 1, n_dates * n_symbols),
        index=pd.MultiIndex.from_product([idx, cols], names=["date", "symbol"]),
    )
    return ohlcv, factor


class TestEngineDefaults:
    """Verify the parameter defaults were changed correctly."""

    def test_default_slippage_positive(self):
        """Default slippage comes from the shared DEFAULT_COSTS (ADR-0004)."""
        import inspect
        from analysis_v2.backtesting.cost_model import DEFAULT_COSTS
        sig = inspect.signature(single_factor_backtest)
        default_slippage = sig.parameters["slippage"].default
        assert default_slippage == DEFAULT_COSTS.slippage, (
            f"Expected {DEFAULT_COSTS.slippage}, got {default_slippage}"
        )

    def test_default_commission_not_zero(self):
        import inspect

        sig = inspect.signature(single_factor_backtest)
        default_commission = sig.parameters["commission"].default
        assert default_commission > 0, "Commission must be > 0"

    def test_stamp_tax_param_exists(self):
        import inspect

        sig = inspect.signature(single_factor_backtest)
        assert "stamp_tax" in sig.parameters, "stamp_tax parameter missing"
        default_stamp = sig.parameters["stamp_tax"].default
        assert default_stamp == 0.0005, "stamp_tax default should be 0.0005"

    def test_stop_loss_config_param_exists(self):
        import inspect

        sig = inspect.signature(single_factor_backtest)
        assert "stop_loss_config" in sig.parameters, (
            "stop_loss_config parameter missing"
        )


class TestEngineStampTax:
    """Verify stamp_tax is applied."""

    def test_stamp_tax_does_not_crash(self):
        ohlcv, factor = _make_synthetic_backtest_data(n_dates=120, n_symbols=20)
        result = single_factor_backtest(
            ohlcv=ohlcv,
            factor=factor,
            factor_name="test_factor",
            initial_capital=1_000_000,
            commission=0.0003,
            slippage=0.001,
            stamp_tax=0.0005,
            n_quantiles=5,
            direction="long",
            size=0.2,
            enforce_t_plus_1=True,
        )
        assert result is not None
        assert hasattr(result, "total_return")

    def test_stamp_tax_reduces_returns(self):
        ohlcv, factor = _make_synthetic_backtest_data(n_dates=120, n_symbols=20)
        r0 = single_factor_backtest(
            ohlcv=ohlcv,
            factor=factor,
            factor_name="test",
            stamp_tax=0.0,
            slippage=0.0,
            commission=0.0,
            n_quantiles=3,
            size=0.2,
        )
        r1 = single_factor_backtest(
            ohlcv=ohlcv,
            factor=factor,
            factor_name="test",
            stamp_tax=0.01,
            slippage=0.0,
            commission=0.0,
            n_quantiles=3,
            size=0.2,
        )
        assert r1.total_return <= r0.total_return + 1e-9, (
            "stamp tax should not increase returns"
        )

    def test_stamp_tax_accepts_none(self):
        ohlcv, factor = _make_synthetic_backtest_data(n_dates=60, n_symbols=10)
        result = single_factor_backtest(
            ohlcv=ohlcv,
            factor=factor,
            stamp_tax=0.0,  # explicitly 0
        )
        assert result is not None


class TestEngineStopLoss:
    """Verify stop_loss_config is accepted."""

    def test_stop_loss_config_applied(self):
        ohlcv, factor = _make_synthetic_backtest_data(n_dates=120, n_symbols=20)
        config = StopLossConfig(
            position_stop_loss_pct=0.05,
            portfolio_max_drawdown_pct=0.15,
            max_holding_days=10,
        )
        result = single_factor_backtest(
            ohlcv=ohlcv,
            factor=factor,
            factor_name="test",
            stop_loss_config=config,
        )
        assert result is not None
        assert hasattr(result, "total_return")

    def test_stop_loss_config_none(self):
        ohlcv, factor = _make_synthetic_backtest_data(n_dates=120, n_symbols=20)
        result = single_factor_backtest(
            ohlcv=ohlcv,
            factor=factor,
            factor_name="test",
            stop_loss_config=None,
        )
        assert result is not None


class TestRebalanceFrequency:
    def test_weekly_frequency_keeps_observed_trading_day_signals(self):
        dates = pd.bdate_range("2024-01-01", periods=15)
        symbols = [f"S{index:02d}.SZ" for index in range(10)]
        close = pd.DataFrame(10.0, index=dates, columns=symbols)
        factor = pd.DataFrame(
            np.tile(np.arange(10, dtype=float), (len(dates), 1)),
            index=dates,
            columns=symbols,
        )

        class CapturingGenerator:
            seen: pd.DataFrame | None = None

            def generate(self, values, n_quantiles, direction):
                self.seen = values.copy()
                entries = values.notna()
                exits = pd.DataFrame(False, index=values.index, columns=values.columns)
                return entries, exits

        generator = CapturingGenerator()
        single_factor_backtest(
            ohlcv=close,
            factor=factor,
            rebalance_freq="W",
            signal_generator=generator,
            enforce_t_plus_1=False,
            n_quantiles=5,
            size=0.1,
        )

        assert generator.seen is not None
        assert generator.seen.loc[dates[0]].isna().all()
        pd.testing.assert_series_equal(
            generator.seen.loc[dates[4]],
            factor.loc[dates[4]],
            check_names=False,
        )
        pd.testing.assert_series_equal(
            generator.seen.loc[dates[5]],
            factor.loc[dates[4]],
            check_names=False,
        )


class TestBuildPortfolio:
    """Verify _build_portfolio handles new params."""

    def test_stamp_tax_accepted(self):
        import inspect

        sig = inspect.signature(_build_portfolio)
        assert "stamp_tax" in sig.parameters, "_build_portfolio missing stamp_tax param"


class TestEmptyResult:
    """Verify _empty_result contracts."""

    def test_empty_result_shape(self):
        r = _empty_result("test")
        assert r.total_return == 0.0
        assert r.sharpe_ratio == 0.0
        assert r.max_drawdown == 0.0
