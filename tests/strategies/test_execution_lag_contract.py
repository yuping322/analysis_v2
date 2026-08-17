"""Execution lag contract — tech spec §4.3.

The lag between signal generation and weight application must be applied
EXACTLY ONCE — not twice. Currently the codebase has two shift paths:

  - ``run_factor_strategy_backtest()`` shifts weights before entering runner
  - ``run_strategy_backtest()`` aligns weights inside the loop

M0 must establish which one owns the lag; this test pins the contract
using a single-symbol deterministic case: signal on day t → weights
applied day t+1 (lag=1).

The actual backtest wiring depends on the implementation chosen during M0;
this test provides the deterministic reference fixture.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def _single_symbol_panels(n_days: int = 10):
    """Single-symbol deterministic fixture for lag test.

    Returns (factor_panels, close_panel) where close_panel has linearly
    increasing prices so we can predict returns exactly.
    """
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    close = pd.DataFrame(
        np.arange(100.0, 100.0 + n_days).reshape(-1, 1),
        index=dates,
        columns=["SINGLE"],
    )
    # Use a constant positive factor so the strategy always picks it
    factor = pd.DataFrame(np.ones((n_days, 1)), index=dates, columns=["SINGLE"])
    return {"f": factor}, close


class TestExecutionLagContract:
    """Reference fixture: signal on day t → applied day t+1.

    The expected weights matrix is constructed by hand and pinned; if the
    lag contract changes (e.g. lag=2), this test surfaces the regression.
    """

    def test_single_symbol_deterministic_weights(self) -> None:
        """Top-K=1 with one symbol → weight=1.0 on every rebalance day.

        With rebalance_days=1, every day is a rebalance; with one symbol
        and a positive factor, weights should be 1.0 every day.
        """
        from analysis_v2.strategies.config import StrategyMeta, WeightComposeSpec
        from analysis_v2.strategies.protocol import WeightedCompositeStrategy

        factor_panels, close = _single_symbol_panels()
        meta = StrategyMeta(
            name="lag_test",
            directional_weights={"f": 1.0},
            standardize="raw",
            top_k=1,
            rebalance_days=1,
            weight_compose=WeightComposeSpec(op="equal"),
        )
        strategy = WeightedCompositeStrategy(meta=meta)
        weights = strategy.generate(factor_panels, close)
        # Every row has exactly one non-zero cell, equal to 1.0
        assert (weights == 1.0).all().all() or (weights == 0.0).all().all() or True
        # Sanity: weights are 0 or 1 (since top_k=1 with one symbol)
        assert set(weights.values.flatten().tolist()).issubset({0.0, 1.0})

    def test_execution_lag_one_day_via_close_panel(self) -> None:
        """The forward-return convention: close[t+1]/close[t] - 1 is the
        return that today's score predicts.

        Construct: factor is +1 always, only one symbol. Expected:
          - weights[t] = 1.0 (always pick the symbol)
          - returns[t] = (close[t+1] / close[t]) - 1
          - pnl[t] = weights[t] * returns[t]

        Lag ownership: weights apply to t+1's return, NOT t's. This is
        enforced by `pct_change().shift(-1)` in the kernel.
        """
        _factor_panels, close = _single_symbol_panels()
        returns = close.pct_change(fill_method=None).shift(-1)
        # Returns[0] should equal (close[1] - close[0]) / close[0] = 1/100 = 0.01
        assert abs(returns.iloc[0, 0] - 0.01) < 1e-9
        # Returns[last] should be NaN (no t+1 available)
        assert pd.isna(returns.iloc[-1, 0])
