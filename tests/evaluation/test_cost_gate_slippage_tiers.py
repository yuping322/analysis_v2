"""Regression test: CostGate must pick a slippage tier based on the factor's
actual traded-universe liquidity, not always the best (lowest-cost) tier.

A prior implementation unconditionally used ``slippage_tiers[0]["rate"]``
regardless of what the factor actually traded — an illiquid-universe factor
got costed at the best-liquidity rate, systematically overstating its
cost-adjusted (net) Sharpe ratio.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.evaluation.gates.cost_gate import CostGate
from analysis_v2.evaluation.unified_types import GateContext

TIERS = [
    {"condition": "avg_daily_volume >= 500000000", "rate": 0.001},
    {"condition": "avg_daily_volume >= 100000000", "rate": 0.002},
    {"condition": None, "rate": 0.0035},
]


def _make_ctx(amount_panel: pd.DataFrame | None, seed: int = 5) -> GateContext:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-01", periods=60)
    cols = [f"S{i:03d}" for i in range(20)]
    factor = pd.DataFrame(rng.normal(size=(60, 20)), index=dates, columns=cols)
    returns = pd.DataFrame(rng.normal(scale=0.02, size=(60, 20)), index=dates, columns=cols)
    return GateContext(
        factor_panel=factor,
        close_data=pd.DataFrame(),
        returns_panel={1: returns},
        universe="csi500",
        factor_name="f1",
        config={"horizon": 1},
        cache={"amount_panel": amount_panel},
    )


@pytest.mark.parametrize(
    ("avg_volume", "expected_rate"),
    [
        (600_000_000, 0.001),
        (200_000_000, 0.002),
        (10_000_000, 0.0035),
    ],
)
def test_select_slippage_rate_picks_correct_tier(avg_volume, expected_rate):
    gate = CostGate(slippage_tiers=TIERS)
    assert gate._select_slippage_rate(avg_volume) == expected_rate


def test_select_slippage_rate_falls_back_to_worst_tier_when_unknown():
    """No liquidity estimate available: must not silently assume the best
    (lowest-cost) tier — fall back to the worst (most conservative) one."""
    gate = CostGate(slippage_tiers=TIERS)
    assert gate._select_slippage_rate(None) == 0.0035


def test_evaluate_uses_worse_slippage_for_illiquid_factor_universe():
    dates = pd.bdate_range("2022-01-01", periods=60)
    cols = [f"S{i:03d}" for i in range(20)]

    liquid_amount = pd.DataFrame(6e8, index=dates, columns=cols)
    illiquid_amount = pd.DataFrame(5e6, index=dates, columns=cols)

    gate = CostGate(slippage_tiers=TIERS)

    liquid_ctx = _make_ctx(liquid_amount, seed=1)
    illiquid_ctx = _make_ctx(illiquid_amount, seed=1)
    # Use the identical factor/returns panels for both so the only
    # difference is the amount panel driving the tier selection.
    illiquid_ctx.factor_panel = liquid_ctx.factor_panel
    illiquid_ctx.returns_panel = liquid_ctx.returns_panel

    liquid_result = gate.evaluate(liquid_ctx)
    illiquid_result = gate.evaluate(illiquid_ctx)

    assert liquid_result.evidence["slippage_used"] == 0.001
    assert illiquid_result.evidence["slippage_used"] == 0.0035
    # Same gross signal, higher assumed cost -> net Sharpe should be no
    # better (typically strictly worse) for the illiquid case.
    assert illiquid_result.evidence["net_sharpe"] <= liquid_result.evidence["net_sharpe"]
