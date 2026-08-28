"""T7: liquidity-aware execution cost + tradability mask.

Ported from short-alpha-admission's ``execution/simulator.py`` — see
``docs/plans/backend_tasks/T7_execution_cost.md``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.backtesting.cost_model import (
    LiquidityAwareCosts,
    TradingCosts,
    apply_costs,
    apply_costs_detailed,
    compute_adv20,
)
from analysis_v2.backtesting.execution import apply_tradability_mask
from analysis_v2.backtesting.strategy_runner import execute_weights


# ─── Fixtures ──────────────────────────────────────────────────────────────


@pytest.fixture
def toy_panel():
    """4-date, 3-symbol close panel (deterministic, no randomness)."""
    dates = pd.bdate_range("2024-01-01", periods=4)
    symbols = ["S0", "S1", "S2"]
    data = {
        "S0": [100, 102, 101, 105],
        "S1": [50, 49, 51, 52],
        "S2": [20, 21, 19, 22],
    }
    return pd.DataFrame(data, index=dates, columns=symbols, dtype=float)


def _weights(toy_panel, per_symbol: float):
    return pd.DataFrame(per_symbol, index=toy_panel.index, columns=toy_panel.columns)


# ─── 判据 2: 向后兼容 —— 普通 TradingCosts 结果与改造前逐值一致 ─────────────


def test_plain_trading_costs_matches_legacy_formula(toy_panel):
    """apply_costs_detailed's 4-way breakdown must sum to the exact legacy
    single-series formula: turnover*(commission+slippage) +
    stamp_tax*turnover.clip(lower=0)/2 — this is the T7 acceptance-critical
    regression guard (§5 判据 2)."""
    weights = _weights(toy_panel, 1.0 / 3)
    returns = toy_panel.pct_change(fill_method=None)
    costs = TradingCosts(commission=0.0003, slippage=0.0005, stamp_tax=0.0005)

    result = execute_weights(weights, returns, costs=costs)

    legacy_cost = result.turnover * (costs.commission + costs.slippage) + (
        costs.stamp_tax * result.turnover.clip(lower=0.0) / 2.0
    )
    legacy_net = result.gross_returns - legacy_cost

    assert (result.cost - legacy_cost).abs().max() < 1e-12
    assert (result.net_returns - legacy_net).abs().max() < 1e-12
    # cost_impact must be zero for a plain (non-liquidity-aware) cost model.
    assert result.cost_impact is not None
    assert (result.cost_impact.abs() < 1e-15).all()


def test_apply_costs_unchanged_for_plain_costs(toy_panel):
    """The public ``apply_costs`` wrapper (still used elsewhere) must be
    untouched by the T7 refactor."""
    weights = _weights(toy_panel, 1.0 / 3)
    returns = toy_panel.pct_change(fill_method=None)
    costs = TradingCosts(commission=0.001, slippage=0.0007, stamp_tax=0.0005)

    executed = weights.shift(1).fillna(0.0)
    turnover = executed.diff().abs().sum(axis=1).fillna(executed.abs().sum(axis=1))
    gross = (executed.shift(1).fillna(0.0) * returns.fillna(0.0)).sum(axis=1)

    net, cost = apply_costs(gross, turnover, costs)
    expected_cost = turnover * (costs.commission + costs.slippage) + (
        costs.stamp_tax * turnover.clip(lower=0.0) / 2.0
    )
    assert (cost - expected_cost).abs().max() < 1e-12
    assert (net - (gross - expected_cost)).abs().max() < 1e-12


# ─── 判据 3: ADV 分档生效 ────────────────────────────────────────────────


def test_adv_tier_slippage_matches_table():
    """10 symbols, ADV ranked 1..10 → highest gets 15bp, lowest gets 80bp."""
    dates = pd.bdate_range("2024-01-01", periods=1)
    symbols = [f"S{i}" for i in range(10)]
    # S0 has the smallest ADV (rank pct = 0.1 -> 80bp tier);
    # S9 has the largest ADV (rank pct = 1.0 -> 15bp tier).
    adv_panel = pd.DataFrame(
        [[float(i + 1) for i in range(10)]], index=dates, columns=symbols
    )
    costs = LiquidityAwareCosts(
        commission=0.0,
        slippage=0.0,
        stamp_tax=0.0,
        adv_panel=adv_panel,
        impact_model="adv_tier",
    )
    gross_returns = pd.Series(0.0, index=dates)

    for symbol, expected_bps in (("S0", 80.0), ("S9", 15.0)):
        weight_diff = pd.DataFrame(0.0, index=dates, columns=symbols)
        weight_diff.loc[dates[0], symbol] = 0.05
        turnover = weight_diff.sum(axis=1)
        breakdown = apply_costs_detailed(
            gross_returns, turnover, costs, weight_diff=weight_diff
        )
        expected = 0.05 * expected_bps / 10000.0
        assert breakdown.cost_slippage.iloc[0] == pytest.approx(expected, abs=1e-12), (
            f"{symbol} expected {expected_bps}bp slippage"
        )


# ─── 判据 4: 恒等式 —— 四分项之和 == cost ───────────────────────────────


def test_cost_breakdown_identity_adv_tier(toy_panel):
    dates = toy_panel.index
    adv_panel = pd.DataFrame({"S0": 1e6, "S1": 5e5, "S2": 1e4}, index=dates)
    costs = LiquidityAwareCosts(adv_panel=adv_panel, impact_model="adv_tier")
    weights = _weights(toy_panel, 1.0 / 3)
    returns = toy_panel.pct_change(fill_method=None)

    result = execute_weights(weights, returns, costs=costs)
    for c in (
        result.cost_commission,
        result.cost_stamp_tax,
        result.cost_slippage,
        result.cost_impact,
    ):
        assert c is not None
    total = (
        result.cost_commission
        + result.cost_stamp_tax
        + result.cost_slippage
        + result.cost_impact
    )
    assert (result.cost - total).abs().max() < 1e-12


def test_cost_breakdown_identity_almgren_chriss(toy_panel):
    dates = toy_panel.index
    adv_panel = pd.DataFrame({"S0": 1e8, "S1": 5e7, "S2": 1e6}, index=dates)
    costs = LiquidityAwareCosts(
        adv_panel=adv_panel, impact_model="almgren_chriss", capital_base=1e7
    )
    weights = _weights(toy_panel, 1.0 / 3)
    returns = toy_panel.pct_change(fill_method=None)

    result = execute_weights(weights, returns, costs=costs)
    for c in (
        result.cost_commission,
        result.cost_stamp_tax,
        result.cost_slippage,
        result.cost_impact,
    ):
        assert c is not None
    total = (
        result.cost_commission
        + result.cost_stamp_tax
        + result.cost_slippage
        + result.cost_impact
    )
    assert (result.cost - total).abs().max() < 1e-12
    # Almgren-Chriss mode should actually produce a nonzero impact cost here.
    assert result.cost_impact.abs().sum() > 0


# ─── 判据 5/6: 涨跌停 / 停牌冻结 ─────────────────────────────────────────


def test_tradability_mask_freezes_limit_up_buy():
    dates = pd.bdate_range("2024-01-01", periods=2)
    symbols = ["A"]
    close = pd.DataFrame({"A": [10.0, 11.0]}, index=dates)  # +10% = limit up on day 2
    status_panel = {"close": close}

    prev_weights = pd.DataFrame({"A": [0.1, 0.1]}, index=dates)
    weights = pd.DataFrame(
        {"A": [0.1, 0.3]}, index=dates
    )  # tries to buy more on limit-up day

    masked = apply_tradability_mask(weights, prev_weights, status_panel)
    assert masked.loc[dates[1], "A"] == pytest.approx(0.1)  # can't buy more


def test_tradability_mask_allows_sell_on_limit_up():
    dates = pd.bdate_range("2024-01-01", periods=2)
    close = pd.DataFrame({"A": [10.0, 11.0]}, index=dates)
    status_panel = {"close": close}
    prev_weights = pd.DataFrame({"A": [0.1, 0.1]}, index=dates)
    weights = pd.DataFrame({"A": [0.1, 0.05]}, index=dates)  # tries to sell down

    masked = apply_tradability_mask(weights, prev_weights, status_panel)
    assert masked.loc[dates[1], "A"] == pytest.approx(0.05)  # selling is allowed


def test_tradability_mask_freezes_limit_down_sell():
    dates = pd.bdate_range("2024-01-01", periods=2)
    close = pd.DataFrame({"A": [10.0, 9.0]}, index=dates)  # -10% = limit down on day 2
    status_panel = {"close": close}
    prev_weights = pd.DataFrame({"A": [0.1, 0.1]}, index=dates)
    weights = pd.DataFrame({"A": [0.1, 0.02]}, index=dates)  # tries to sell down

    masked = apply_tradability_mask(weights, prev_weights, status_panel)
    assert masked.loc[dates[1], "A"] == pytest.approx(0.1)  # can't sell


def test_tradability_mask_freezes_suspended():
    dates = pd.bdate_range("2024-01-01", periods=2)
    close = pd.DataFrame({"A": [10.0, np.nan]}, index=dates)  # suspended day 2
    status_panel = {"close": close}
    prev_weights = pd.DataFrame({"A": [0.1, 0.1]}, index=dates)
    weights = pd.DataFrame({"A": [0.1, 0.5]}, index=dates)  # target wants to buy a lot

    masked = apply_tradability_mask(weights, prev_weights, status_panel)
    assert masked.loc[dates[1], "A"] == pytest.approx(0.1)  # frozen at prior weight


def test_tradability_mask_explicit_suspended_flag_overrides_price():
    """An explicit 'suspended' panel entry freezes the position even when a
    (stale) close price is still present."""
    dates = pd.bdate_range("2024-01-01", periods=2)
    close = pd.DataFrame({"A": [10.0, 10.0]}, index=dates)
    suspended = pd.DataFrame({"A": [False, True]}, index=dates)
    status_panel = {"close": close, "suspended": suspended}
    prev_weights = pd.DataFrame({"A": [0.1, 0.1]}, index=dates)
    weights = pd.DataFrame({"A": [0.1, 0.4]}, index=dates)

    masked = apply_tradability_mask(weights, prev_weights, status_panel)
    assert masked.loc[dates[1], "A"] == pytest.approx(0.1)


# ─── 判据 7: 防未来函数 —— ADV20 只用 T-1 及更早的数据 ──────────────────


def test_compute_adv20_no_lookahead():
    dates = pd.bdate_range("2024-01-01", periods=10)
    base = pd.DataFrame({"S0": [1_000.0] * 10}, index=dates)
    adv20_baseline = compute_adv20(base)

    # Change ONLY the last day's amount to a huge spike — T-day ADV20 must
    # be identical, because it may only see T-1 and earlier.
    spiked = base.copy()
    spiked.iloc[-1, 0] = 10_000_000.0
    adv20_spiked = compute_adv20(spiked)

    assert adv20_baseline.iloc[-1, 0] == pytest.approx(adv20_spiked.iloc[-1, 0])
    # And the *next* day's ADV20 (if it existed) would differ — sanity that
    # compute_adv20 is not simply constant/ignoring input entirely.
    assert not np.isnan(adv20_spiked.iloc[-1, 0])
    manual = base["S0"].shift(1).rolling(20, min_periods=5).mean().iloc[-1]
    assert adv20_baseline.iloc[-1, 0] == pytest.approx(manual)


def test_liquidity_aware_costs_use_lagged_adv_end_to_end():
    """execute_weights + LiquidityAwareCosts must not change T-day slippage
    when only T-day's raw amount (hence a same-day, unlagged ADV) changes —
    guards against accidentally wiring an unlagged ADV panel into the cost
    path."""
    dates = pd.bdate_range("2024-01-01", periods=25)
    symbols = ["S0", "S1"]
    close = pd.DataFrame(100.0, index=dates, columns=symbols)
    weights = pd.DataFrame(0.5, index=dates, columns=symbols)
    returns = close.pct_change(fill_method=None)

    amount = pd.DataFrame({"S0": 1_000.0, "S1": 2_000.0}, index=dates)
    adv_panel = compute_adv20(amount)  # explicitly lagged

    costs = LiquidityAwareCosts(adv_panel=adv_panel, impact_model="adv_tier")
    result_a = execute_weights(weights, returns, costs=costs)

    amount_spiked = amount.copy()
    amount_spiked.iloc[-1] = [999_999.0, 999_999.0]  # spike only on the last day
    adv_panel_spiked = compute_adv20(amount_spiked)
    costs_spiked = LiquidityAwareCosts(
        adv_panel=adv_panel_spiked, impact_model="adv_tier"
    )
    result_b = execute_weights(weights, returns, costs=costs_spiked)

    assert result_a.cost_slippage is not None
    assert result_b.cost_slippage is not None
    last = dates[-1]
    assert result_a.cost_slippage.loc[last] == pytest.approx(
        result_b.cost_slippage.loc[last]
    )
