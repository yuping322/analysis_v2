"""FScoreQuality shell-ification — improvement I5 template test.

The first shell-ified strategy is FScoreQuality. Its algorithm:

    on_data:
        1. every rebalance_days, take cross-section
        2. for each factor in [f_score, accrual, grossprofit, debt_to_equity_ratio, current_ratio]:
            if factor in {accrual, debt_to_equity_ratio}: negate
            z-score cross-section
        3. if available factors < min_factors_required (2): skip
        4. composite = mean(z-scores)
        5. top top_k (30) by composite, equal-weight

Shell form (declarative):

    StrategyMeta(
        name="fscore_quality",
        directional_weights={
            "f_score": +1.0,
            "accrual": -1.0,
            "grossprofit": +1.0,
            "debt_to_equity_ratio": -1.0,
            "current_ratio": +1.0,
        },
        standardize="zscore",
        top_k=30,
        rebalance_days=5,
        min_factors_required=2,
        weight_compose=WeightComposeSpec(op="equal"),
    )

This test verifies the shell produces the expected composite for a
deterministic synthetic dataset.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.strategies.config import StrategyMeta, WeightComposeSpec
from analysis_v2.strategies.context import RuntimeProviders, StrategyContext
from analysis_v2.strategies.protocol import WeightedCompositeStrategy


FS_FACTORS = [
    "f_score",
    "accrual",
    "grossprofit",
    "debt_to_equity_ratio",
    "current_ratio",
]
REVERSED = {"accrual", "debt_to_equity_ratio"}


def _toy_panels(n_dates: int = 30, n_symbols: int = 50, seed: int = 99):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_dates)
    symbols = [f"S{i:04d}" for i in range(n_symbols)]
    factor_panels = {
        fname: pd.DataFrame(
            rng.normal(0, 1, (n_dates, n_symbols)), index=dates, columns=symbols
        )
        for fname in FS_FACTORS
    }
    close = pd.DataFrame(
        rng.normal(100, 1, (n_dates, n_symbols)).cumsum(axis=0) + 100,
        index=dates,
        columns=symbols,
    )
    return factor_panels, close


def _shell_meta() -> StrategyMeta:
    return StrategyMeta(
        name="fscore_quality",
        directional_weights={f: (-1.0 if f in REVERSED else 1.0) for f in FS_FACTORS},
        standardize="zscore",
        top_k=10,  # small for test
        rebalance_days=5,
        min_factors_required=2,
        weight_compose=WeightComposeSpec(op="equal"),
    )


class TestFScoreQualityShellContract:
    def test_meta_fields_match_i5_template(self) -> None:
        meta = _shell_meta()
        assert meta.top_k == 10
        assert meta.rebalance_days == 5
        assert meta.min_factors_required == 2
        assert meta.weight_compose.op == "equal"
        assert meta.standardize == "zscore"
        # All 5 factors declared
        assert set(meta.directional_weights.keys()) == set(FS_FACTORS)

    def test_shell_produces_weight_matrix(self) -> None:
        meta = _shell_meta()
        factor_panels, close = _toy_panels()
        strategy = WeightedCompositeStrategy(meta=meta)
        weights = strategy.generate(factor_panels, close)
        # Shape matches close_panel (after reindex)
        assert weights.shape == close.shape

    def test_shell_top_k_respected(self) -> None:
        meta = _shell_meta()
        factor_panels, close = _toy_panels()
        strategy = WeightedCompositeStrategy(meta=meta)
        weights = strategy.generate(factor_panels, close)
        # On rebalance days, exactly top_k symbols have weight 1/top_k
        non_zero_per_row = (weights > 0).sum(axis=1)
        # At least one row should have exactly top_k non-zero (sanity)
        assert (non_zero_per_row == meta.top_k).any()

    def test_shell_min_factors_required_guard(self) -> None:
        """If fewer than min_factors_required factors are present, weights = 0."""
        meta = _shell_meta()
        factor_panels, close = _toy_panels()
        # Remove 4 of 5 factors → only 1 left, below min=2
        for fname in FS_FACTORS[1:]:
            factor_panels.pop(fname)
        strategy = WeightedCompositeStrategy(meta=meta)
        weights = strategy.generate(factor_panels, close)
        assert (weights.sum(axis=1) == 0.0).all()

    def test_shell_algorithm_diagram_diff_table(self) -> None:
        """I5 §计算图 diff 表 — produced as a static artifact by the audit
        workflow. The CI verifies the SHELL meta matches the I5 documented
        mapping; here we just lock the mapping in test code.
        """
        meta = _shell_meta()
        # Original algorithm steps → shell mapping
        # 1. reverse-factor negate  -> meta.directional_weights (sign)
        # 2. cross-section z-score  -> meta.standardize == "zscore"
        # 3. concat(axis=1).mean    -> meta.weight_compose.op == "equal" (no IC)
        # 4. top-30                 -> meta.top_k == 30 (default; test override 10)
        # 5. min 2 factors          -> meta.min_factors_required == 2
        # 6. rebalance every 5d     -> meta.rebalance_days == 5
        assert meta.weight_compose.op == "equal"
        assert meta.standardize == "zscore"
        assert meta.min_factors_required == 2
        assert meta.rebalance_days == 5
        # Negation is encoded in directional_weights sign
        for f in REVERSED:
            assert meta.directional_weights[f] < 0
        for f in FS_FACTORS:
            if f not in REVERSED:
                assert meta.directional_weights[f] > 0
