"""Tests for backtesting/multi_asset.py."""

import numpy as np
import pandas as pd
import pytest

from analysis_v2.backtesting.multi_asset import (
    AssetConfig,
    MultiAssetBacktestResult,
    RebalanceCalendar,
    _daily_rate,
    _rank_weight_signal,
    _resolve_cash_returns,
    multi_asset_backtest,
)


def _price_panel(dates, symbols):
    np.random.seed(42)
    data = {}
    for j, s in enumerate(symbols):
        vals = [100.0 + j * 10]
        for _i in range(1, len(dates)):
            vals.append(vals[-1] * (1 + np.random.randn() * 0.01))
        data[s] = vals
    return pd.DataFrame(data, index=dates)


def _signal_panel(dates, symbols):
    np.random.seed(1)
    return pd.DataFrame({s: np.random.rand(len(dates)) for s in symbols}, index=dates)


# ── AssetConfig ─────────────────────────────────────────────────


def test_asset_config_valid():
    c = AssetConfig(asset_type="etf", transaction_cost=0.0005)
    assert c.asset_type == "etf"

    with pytest.raises(ValueError, match="asset_type"):
        AssetConfig(asset_type="invalid")

    with pytest.raises(ValueError, match="transaction_cost"):
        AssetConfig(transaction_cost=-1)

    with pytest.raises(ValueError, match="slippage"):
        AssetConfig(slippage=-0.1)

    with pytest.raises(ValueError, match="min_holding_period"):
        AssetConfig(min_holding_period=0)


# ── RebalanceCalendar ───────────────────────────────────────────


def test_rebalance_calendar_fixed():
    dates = pd.date_range("2026-01-01", periods=60, freq="D")
    cal = RebalanceCalendar(mode="fixed", frequency="monthly")
    rb = cal.get_rebalance_dates(dates)
    assert len(rb) > 0
    assert all(d in dates for d in rb)

    cal_daily = RebalanceCalendar(mode="fixed", frequency="daily")
    rb_daily = cal_daily.get_rebalance_dates(dates)
    assert len(rb_daily) == len(dates)


def test_rebalance_calendar_threshold():
    dates = pd.date_range("2026-01-01", periods=60, freq="D")
    signals = pd.DataFrame(
        {"A": np.random.rand(60), "B": np.random.rand(60)}, index=dates
    )
    cal = RebalanceCalendar(mode="threshold", threshold=0.3, min_interval=5)
    rb = cal.get_rebalance_dates(dates, signals)
    assert len(rb) >= 1


def test_rebalance_calendar_conditional():
    dates = pd.date_range("2026-01-01", periods=60, freq="D")

    def condition_fn(dates_, _signals):
        return dates_[[0, 10, 20]]

    cal = RebalanceCalendar(mode="conditional", condition_fn=condition_fn)
    rb = cal.get_rebalance_dates(dates)
    # only dates[0,10,20] and they are in `dates`
    assert 3 == len(rb)


def test_rebalance_calendar_validation():
    with pytest.raises(ValueError, match="mode"):
        RebalanceCalendar(mode="unknown")

    with pytest.raises(ValueError, match="frequency"):
        RebalanceCalendar(mode="fixed", frequency="yearly")

    with pytest.raises(ValueError, match="threshold"):
        RebalanceCalendar(mode="threshold")

    with pytest.raises(ValueError, match="condition_fn"):
        RebalanceCalendar(mode="conditional")

    with pytest.raises(ValueError, match="on_day"):
        RebalanceCalendar(on_day=0)


def test_rebalance_calendar_empty_dates():
    cal = RebalanceCalendar(mode="fixed", frequency="daily")
    assert cal.get_rebalance_dates(pd.DatetimeIndex([])) == []


# ── multi_asset_backtest ────────────────────────────────────────


def test_multi_asset_backtest_basic():
    dates = pd.date_range("2026-01-01", periods=60, freq="D")
    symbols_a = ["A1", "A2", "A3", "A4"]
    symbols_b = ["B1", "B2", "B3"]

    price_dict = {
        "stock": _price_panel(dates, symbols_a),
        "bond": _price_panel(dates, symbols_b),
    }
    signal_dict = {
        "stock": _signal_panel(dates, symbols_a),
        "bond": _signal_panel(dates, symbols_b),
    }
    asset_configs = {
        "stock": AssetConfig(asset_type="stock", transaction_cost=0.001),
        "bond": AssetConfig(asset_type="bond", transaction_cost=0.0005),
    }
    weights = {"stock": 0.6, "bond": 0.3}
    top_n = {"stock": 2}

    result = multi_asset_backtest(
        price_dict=price_dict,
        signal_dict=signal_dict,
        asset_configs=asset_configs,
        weights=weights,
        top_n=top_n,
        rebalance="weekly",
        initial_capital=1_000_000,
    )

    assert isinstance(result, MultiAssetBacktestResult)
    assert len(result.nav_series) > 1
    assert result.metrics.sharpe_ratio != 0.0 or result.metrics.total_return != 0.0
    assert len(result.trade_log) > 0


def test_multi_asset_empty_price_dict():
    with pytest.raises(ValueError, match="price_dict"):
        multi_asset_backtest(
            price_dict={},
            signal_dict={},
            asset_configs={},
            weights={},
        )


def test_multi_asset_key_mismatch():
    dates = pd.date_range("2026-01-01", periods=10, freq="D")
    p = {"stock": _price_panel(dates, ["A"])}
    s = {"stock": _signal_panel(dates, ["A"])}
    c = {"stock": AssetConfig()}
    with pytest.raises(ValueError, match="must share the same"):
        multi_asset_backtest(
            price_dict=p,
            signal_dict={**s, "bond": _signal_panel(dates, ["B"])},
            asset_configs=c,
            weights={"stock": 1.0},
        )


def test_multi_asset_weight_too_high():
    dates = pd.date_range("2026-01-01", periods=10, freq="D")
    p = {"stock": _price_panel(dates, ["A"])}
    s = {"stock": _signal_panel(dates, ["A"])}
    c = {"stock": AssetConfig()}
    with pytest.raises(ValueError, match="weights sum"):
        multi_asset_backtest(
            price_dict=p,
            signal_dict=s,
            asset_configs=c,
            weights={"stock": 1.5},
        )


def test_multi_asset_negative_weight():
    dates = pd.date_range("2026-01-01", periods=10, freq="D")
    p = {"stock": _price_panel(dates, ["A"])}
    s = {"stock": _signal_panel(dates, ["A"])}
    c = {"stock": AssetConfig()}
    with pytest.raises(ValueError, match="non-negative"):
        multi_asset_backtest(
            price_dict=p,
            signal_dict=s,
            asset_configs=c,
            weights={"stock": -0.1},
        )


# ── Helpers ─────────────────────────────────────────────────────


def test_rank_weight_signal():
    signals = pd.DataFrame({"A": [10, 20], "B": [30, 5], "C": [20, 15]})
    r = _rank_weight_signal(signals)
    assert r.shape == signals.shape
    assert r.notna().all().all()
    # rank(pct=True) / n, so row sums = (0.33+0.67+1.0)/3 ≈ 0.667 per row
    row_sums = r.sum(axis=1)
    assert abs(row_sums.iloc[0] - 2 / 3) < 1e-4
    assert abs(row_sums.iloc[1] - 2 / 3) < 1e-4


def test_daily_rate():
    assert _daily_rate(0.0, 252) == 0.0
    r = _daily_rate(0.03, 252)
    assert 0 < r < 0.001


def test_resolve_cash_returns_none():
    assert _resolve_cash_returns(None, {}, 0.0001) is None


def test_resolve_cash_returns_found():
    dates = pd.date_range("2026-01-01", periods=10, freq="D")
    panel = {
        "stock": pd.DataFrame({"CASH": [100.0 + i for i in range(10)]}, index=dates)
    }
    ret = _resolve_cash_returns("CASH", panel, 0.0001)
    assert ret is not None
    assert "cash_return" in ret.name if ret.name else False
