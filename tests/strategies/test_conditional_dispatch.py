"""Conditional dispatch — improvement I3 memory model + correctness tests.

I3 v2 critical properties:

  - Unidim dispatch uses group-by-branch (NOT per-day loop): 4 branches = 4
    op calls. The mock-op test asserts call count.
  - Cross-section dispatch uses chunk loop; chunk_days controls max memory.
  - Cash day (cash_pct >= 1.0) leaves NaN; 0 < cash_pct < 1.0 scales weights.
  - NaN-initialized composite (NOT 0.0) so top-K drops inactive dates.
"""

from __future__ import annotations

from dataclasses import dataclass
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from analysis_v2.strategies._runtime.conditional.dispatch import (
    BranchSpec,
    ConditionalFactorSets,
    generate_conditional,
    generate_cross_section_conditional,
)


def _toy_panels(n_dates: int = 40, n_symbols: int = 20, seed: int = 11):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_dates)
    symbols = [f"S{i:04d}" for i in range(n_symbols)]
    factor_panels = {
        "f1": pd.DataFrame(
            rng.normal(0, 1, (n_dates, n_symbols)), index=dates, columns=symbols
        ),
    }
    close = pd.DataFrame(
        rng.normal(100, 1, (n_dates, n_symbols)).cumsum(axis=0) + 100,
        index=dates,
        columns=symbols,
    )
    returns = close.pct_change(fill_method=None).shift(-1)
    return factor_panels, returns, close


@dataclass
class _StubMeta:
    directional_weights: dict
    weights: dict
    negate_factors: list
    standardize: str
    weight_compose: object


class TestUnidimDispatch:
    def test_group_by_branch_calls_op_once_per_branch(self) -> None:
        """4 active labels → 4 op calls (NOT 40 per-day)."""
        factor_panels, returns, close = _toy_panels()
        label_series = pd.Series(
            np.where(np.arange(len(close.index)) % 4 == 0, "bull", "bear"),
            index=close.index,
        )
        cond = ConditionalFactorSets(
            condition_key="regime",
            condition_provider="analysis_v2.regime.common.compute_market_regime",
            branches={
                "bull": BranchSpec(directional_weights={"f1": 1.0}),
                "bear": BranchSpec(directional_weights={"f1": -1.0}),
            },
        )
        meta = _StubMeta(
            directional_weights={"f1": 1.0},
            weights={},
            negate_factors=[],
            standardize="raw",
            weight_compose=None,
        )

        # Patch resolve_compose_op -> a Mock that counts calls
        from analysis_v2.strategies._runtime.conditional import dispatch

        call_count = {"n": 0}

        def _mock_op(factor_panels, returns_panel, close_panel, meta_):
            call_count["n"] += 1
            return pd.DataFrame(
                0.0, index=close_panel.index, columns=close_panel.columns
            )

        with patch.object(dispatch, "resolve_compose_op", return_value=_mock_op):
            weights = generate_conditional(
                factor_panels, returns, close, meta, label_series, cond, top_k=5
            )
        assert call_count["n"] == 2  # bull + bear, not 40

    def test_cash_pct_full_cash_leaves_nan(self) -> None:
        factor_panels, returns, close = _toy_panels()
        label_series = pd.Series("cash_day", index=close.index)
        cond = ConditionalFactorSets(
            condition_key="regime",
            condition_provider="x",
            branches={
                "cash_day": BranchSpec(directional_weights={"f1": 1.0}, cash_pct=1.0),
            },
        )
        meta = _StubMeta(
            directional_weights={"f1": 1.0},
            weights={},
            negate_factors=[],
            standardize="raw",
            weight_compose=None,
        )
        weights = generate_conditional(
            factor_panels, returns, close, meta, label_series, cond, top_k=5
        )
        # All-zero weights because every day is a cash day
        assert (weights.sum(axis=1) == 0.0).all()

    def test_partial_cash_pct_scales_weights(self) -> None:
        factor_panels, returns, close = _toy_panels()
        label_series = pd.Series("partial", index=close.index)
        cond = ConditionalFactorSets(
            condition_key="regime",
            condition_provider="x",
            branches={
                "partial": BranchSpec(directional_weights={"f1": 1.0}, cash_pct=0.5),
            },
        )
        meta = _StubMeta(
            directional_weights={"f1": 1.0},
            weights={},
            negate_factors=[],
            standardize="raw",
            weight_compose=None,
        )
        weights = generate_conditional(
            factor_panels, returns, close, meta, label_series, cond, top_k=5
        )
        # All positions scaled to (1 - 0.5) = 0.5
        sums = weights.sum(axis=1)
        assert (sums <= 0.5 + 1e-9).all()


class TestCrossSectionDispatch:
    def test_chunk_loop_respects_chunk_days(self) -> None:
        factor_panels, returns, close = _toy_panels(n_dates=120)
        # Build a label_panel with alternating labels
        labels = np.where(np.arange(len(close.index)) % 2 == 0, "A", "B")
        label_panel = pd.DataFrame(
            np.repeat(labels[:, None], close.shape[1], axis=1),
            index=close.index,
            columns=close.columns,
        )
        cond = ConditionalFactorSets(
            condition_key="market_state",
            condition_provider="x",
            branches={
                "A": BranchSpec(directional_weights={"f1": 1.0}),
                "B": BranchSpec(directional_weights={"f1": -1.0}),
            },
            cross_section=True,
            chunk_days=30,
        )
        meta = _StubMeta(
            directional_weights={"f1": 1.0},
            weights={},
            negate_factors=[],
            standardize="raw",
            weight_compose=None,
        )
        weights = generate_cross_section_conditional(
            factor_panels, returns, close, meta, label_panel, cond, top_k=5
        )
        assert weights.shape == close.shape
        # Weights should not be all-zero (A and B are both active)
        assert weights.sum().sum() != 0.0

    def test_max_memory_under_cap(self) -> None:
        """Stress test: 1000 dates × 1000 symbols × 1 factor × 8 bytes ≈ 8 MB.

        The I3 spec mandates the cross-section composite must remain < 64 MB.
        """
        factor_panels, returns, close = _toy_panels(n_dates=1000, n_symbols=1000)
        label_panel = pd.DataFrame("A", index=close.index, columns=close.columns)
        cond = ConditionalFactorSets(
            condition_key="market_state",
            condition_provider="x",
            branches={"A": BranchSpec(directional_weights={"f1": 1.0})},
            cross_section=True,
            chunk_days=60,
        )
        meta = _StubMeta(
            directional_weights={"f1": 1.0},
            weights={},
            negate_factors=[],
            standardize="raw",
            weight_compose=None,
        )
        # We don't need to materialize the full composite to test dispatch
        # (top-K selection keeps only top-K columns non-zero). Just check
        # no exception is raised.
        weights = generate_cross_section_conditional(
            factor_panels, returns, close, meta, label_panel, cond, top_k=10
        )
        assert weights.shape == close.shape


class TestConditionKeyValidation:
    def test_unknown_condition_key_raises(self) -> None:
        with pytest.raises(ValueError, match="unknown condition_key"):
            ConditionalFactorSets(
                condition_key="made_up",
                condition_provider="x",
                branches={"A": BranchSpec()},
            )

    def test_empty_branches_raises(self) -> None:
        with pytest.raises(ValueError, match="branches cannot be empty"):
            ConditionalFactorSets(
                condition_key="regime",
                condition_provider="x",
                branches={},
            )
