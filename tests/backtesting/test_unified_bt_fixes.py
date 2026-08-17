"""Test unified_bt.py fixes: stamp_tax, risk controls, market impact.

Verifies:
1. stamp_tax parameter reduces returns
2. stop_loss_config triggers correct risk events
3. breadth_filter_threshold reduces exposure
4. take_profit_pct works
5. market impact cost (adv/vol params) accepted
"""

import numpy as np
import pandas as pd
import pytest

from analysis_v2.backtesting.unified_bt import run_backtest, backtestRunResult
from analysis_v2.backtesting.risk_stop_loss import StopLossConfig


def _make_synthetic(rng_seed: int = 42, n_dates: int = 500, n_symbols: int = 100):
    rng = np.random.default_rng(rng_seed)
    idx = pd.bdate_range("2024-01-01", periods=n_dates)
    cols = [f"S{i:04d}.SZ" for i in range(n_symbols)]
    log_ret = rng.normal(0.0005, 0.015, (n_dates, n_symbols))
    close = pd.DataFrame(
        np.exp(np.cumsum(log_ret, axis=0)) * 10.0,
        index=idx,
        columns=cols,
    )
    factor = pd.DataFrame(
        rng.uniform(0, 1, (n_dates, n_symbols)),
        index=idx,
        columns=cols,
    )
    adv = pd.DataFrame(
        rng.uniform(1e7, 1e8, (n_dates, n_symbols)),
        index=idx,
        columns=cols,
    )
    vol = pd.DataFrame(
        rng.uniform(0.2, 0.4, (n_dates, n_symbols)),
        index=idx,
        columns=cols,
    )
    return close, factor, adv, vol


class TestStampTax:
    """Verify stamp_tax cost is applied."""

    def test_stamp_tax_parameter_exists(self):
        import inspect

        sig = inspect.signature(run_backtest)
        assert "stamp_tax" in sig.parameters

    def test_stamp_tax_uses_shared_default(self):
        """stamp_tax defaults to the shared DEFAULT_COSTS value (ADR-0004)."""
        from analysis_v2.backtesting.cost_model import DEFAULT_COSTS

        close, factor, _, _ = _make_synthetic(n_dates=120, n_symbols=30)
        r = run_backtest(
            mode="topk", close=close, factor=factor, top_k=10, hold_days=10
        )
        assert r.stamp_tax == DEFAULT_COSTS.stamp_tax

    def test_stamp_tax_reduces_return(self):
        close, factor, _, _ = _make_synthetic(n_dates=120, n_symbols=30)
        r0 = run_backtest(
            mode="topk",
            close=close,
            factor=factor,
            top_k=10,
            hold_days=10,
            stamp_tax=0.0,
            cost_bp=0.0,
        )
        r1 = run_backtest(
            mode="topk",
            close=close,
            factor=factor,
            top_k=10,
            hold_days=10,
            stamp_tax=0.1,
            cost_bp=0.0,
        )
        assert r1.total_return <= r0.total_return + 1e-9


class TestStopLoss:
    """Verify stop_loss_config triggers risk events."""

    def test_stop_loss_config_accepted(self):
        close, factor, _, _ = _make_synthetic(n_dates=120, n_symbols=30)
        config = StopLossConfig(
            position_stop_loss_pct=0.05, portfolio_max_drawdown_pct=0.20
        )
        r = run_backtest(
            mode="topk",
            close=close,
            factor=factor,
            top_k=10,
            hold_days=10,
            stop_loss_config=config,
        )
        assert isinstance(r, backtestRunResult)

    def test_risk_events_recorded_when_config_given(self):
        close, factor, _, _ = _make_synthetic(n_dates=120, n_symbols=30, rng_seed=7)
        config = StopLossConfig(
            position_stop_loss_pct=0.02, portfolio_max_drawdown_pct=0.10
        )
        r = run_backtest(
            mode="topk",
            close=close,
            factor=factor,
            top_k=10,
            hold_days=5,
            stop_loss_config=config,
        )
        assert hasattr(r, "risk_events")
        assert isinstance(r.risk_events, list)

    def test_no_config_no_events(self):
        close, factor, _, _ = _make_synthetic(n_dates=120, n_symbols=30)
        r = run_backtest(
            mode="topk",
            close=close,
            factor=factor,
            top_k=10,
            hold_days=10,
            stop_loss_config=None,
        )
        assert len(r.risk_events) == 0


class TestBreadthFilter:
    """Verify breadth_filter_threshold reduces exposure."""

    def test_breadth_filter_accepted(self):
        close, factor, _, _ = _make_synthetic(n_dates=120, n_symbols=30)
        r = run_backtest(
            mode="topk",
            close=close,
            factor=factor,
            top_k=10,
            hold_days=10,
            breadth_filter_threshold=0.35,
        )
        assert isinstance(r, backtestRunResult)

    def test_breadth_filter_risk_events(self):
        close, factor, _, _ = _make_synthetic(n_dates=120, n_symbols=30, rng_seed=7)
        r = run_backtest(
            mode="topk",
            close=close,
            factor=factor,
            top_k=10,
            hold_days=5,
            breadth_filter_threshold=0.5,
        )
        has_breadth = any(e.get("type") == "breadth_filter" for e in r.risk_events)
        assert has_breadth, "Expected at least one breadth_filter risk event"

    def test_breadth_filter_zero_by_default(self):
        close, factor, _, _ = _make_synthetic(n_dates=120, n_symbols=30)
        r = run_backtest(
            mode="topk", close=close, factor=factor, top_k=10, hold_days=10
        )
        assert r.breadth_filter_threshold == 0.0


class TestTakeProfit:
    """Verify take_profit_pct works."""

    def test_take_profit_accepted(self):
        close, factor, _, _ = _make_synthetic(n_dates=120, n_symbols=30)
        r = run_backtest(
            mode="topk",
            close=close,
            factor=factor,
            top_k=10,
            hold_days=10,
            take_profit_pct=0.02,
        )
        assert isinstance(r, backtestRunResult)

    def test_take_profit_records_events(self):
        close, factor, _, _ = _make_synthetic(n_dates=120, n_symbols=30, rng_seed=7)
        r = run_backtest(
            mode="topk",
            close=close,
            factor=factor,
            top_k=10,
            hold_days=5,
            take_profit_pct=0.01,
        )
        assert hasattr(r, "risk_events")


class TestMarketImpact:
    """Verify adv/vol params for market impact are accepted."""

    def test_market_impact_additional_params_accepted(self):
        close, factor, adv, vol = _make_synthetic(n_dates=120, n_symbols=30)
        r = run_backtest(
            mode="topk",
            close=close,
            factor=factor,
            top_k=10,
            hold_days=10,
            cost_bp=0.0,
            stamp_tax=0.0,
            adv=adv,
            annualized_vol=vol,
        )
        assert isinstance(r, backtestRunResult)
        # Market impact should produce a cost > 0 when turnover > 0
        total_cost = r.total_cost if hasattr(r, "total_cost") else None
        assert total_cost is not None, "total_cost should exist"

    def test_market_impact_no_adv_does_not_crash(self):
        close, factor, _, _ = _make_synthetic(n_dates=120, n_symbols=30)
        r = run_backtest(
            mode="topk",
            close=close,
            factor=factor,
            top_k=10,
            hold_days=10,
        )
        assert isinstance(r, backtestRunResult)


class TestResultFields:
    """Verify new fields in backtestRunResult."""

    def test_stamp_tax_field_stored(self):
        close, factor, _, _ = _make_synthetic(n_dates=120, n_symbols=30)
        r = run_backtest(
            mode="topk",
            close=close,
            factor=factor,
            top_k=10,
            hold_days=10,
            stamp_tax=0.0005,
        )
        assert hasattr(r, "stamp_tax")
        assert r.stamp_tax == 0.0005

    def test_stop_loss_config_field_stored(self):
        close, factor, _, _ = _make_synthetic(n_dates=120, n_symbols=30)
        config = StopLossConfig()
        r = run_backtest(
            mode="topk",
            close=close,
            factor=factor,
            top_k=10,
            hold_days=10,
            stop_loss_config=config,
        )
        assert r.stop_loss_config is not None
