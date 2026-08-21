"""Tests for vendored Portfolio Components (v2/portfolio/ → platform/components/portfolio/).

Covers: EqualWeightPortfolioComponent, QPOptimizerComponent,
TopNEqualWeightOptimizer. The QP solve logic itself (formerly QPOptimizer)
moved to analysis_v2.backtesting.portfolio.builder.PortfolioBuilder in T2 —
see tests/backtesting/test_portfolio_builder.py for its dedicated tests and
the legacy-vs-new parity test.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import pytest

from analysis_v2.backtesting.portfolio.builder import PortfolioBuilder
from analysis_v2.core.exceptions import (
    InfeasibleConstraints,
    SolverFailed,
    SolverUnavailable,
)
from analysis_v2.ml.platform import Context, registry
from analysis_v2.ml.platform.components.portfolio import (
    EqualWeightPortfolioComponent,
    QPOptimizerComponent,
    TopNEqualWeightOptimizer,
)


# =========================================================================
# TopNEqualWeightOptimizer (pure function, no context)
# =========================================================================


class TestTopNEqualWeightOptimizer:
    def test_basic(self) -> None:
        np.random.seed(42)
        alpha = pd.Series(np.random.randn(100), index=[f"S{i}" for i in range(100)])
        tradable = pd.Series(True, index=alpha.index)
        opt = TopNEqualWeightOptimizer(n_stocks=10)
        weights = opt.optimize(alpha, tradable_mask=tradable)
        assert isinstance(weights, pd.Series)
        assert (weights > 0).sum() <= 10
        assert abs(weights.sum() - 1.0) < 1e-10
        assert (weights >= 0).all()

    def test_with_tradable(self) -> None:
        np.random.seed(42)
        alpha = pd.Series(np.random.randn(100), index=[f"S{i}" for i in range(100)])
        tradable = pd.Series(True, index=alpha.index)
        tradable.iloc[::2] = False  # half not tradable
        opt = TopNEqualWeightOptimizer(n_stocks=10)
        weights = opt.optimize(alpha, tradable_mask=tradable)
        assert isinstance(weights, pd.Series)
        # positive-weight stocks should only be in tradable set
        assert (weights[weights > 0].index.isin(tradable[tradable].index)).all()
        # non-tradable stocks must have zero weight
        assert (weights[~tradable] == 0).all()

    def test_with_prev_weights(self) -> None:
        np.random.seed(42)
        alpha = pd.Series(np.random.randn(100), index=[f"S{i}" for i in range(100)])
        tradable = pd.Series(True, index=alpha.index)
        prev = pd.Series(1.0 / 100, index=alpha.index)
        opt = TopNEqualWeightOptimizer(n_stocks=10, max_turnover=0.1)
        weights = opt.optimize(alpha, tradable_mask=tradable, prev_weights=prev)
        assert isinstance(weights, pd.Series)
        assert abs(weights.sum() - 1.0) < 1e-10
        assert (weights >= 0).all()
        # turnover constraint: sum of blend reduces active positions
        assert (weights > 0).sum() >= 10

    def test_empty_alpha(self) -> None:
        opt = TopNEqualWeightOptimizer(n_stocks=10)
        weights = opt.optimize(
            pd.Series([], dtype=float), tradable_mask=pd.Series([], dtype=bool)
        )
        assert isinstance(weights, pd.Series)
        assert len(weights) == 0


# =========================================================================
# EqualWeightPortfolioComponent (platform Component wrapper)
# =========================================================================


class TestEqualWeightPortfolioComponent:
    def _make_alpha_ctx(self) -> Context:
        dates = pd.date_range("2024-01-01", periods=3, freq="D")
        symbols = [f"S{i}" for i in range(20)]
        idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
        np.random.seed(42)
        alpha = pd.DataFrame({"score": np.random.randn(len(idx))}, index=idx)
        tradable = pd.DataFrame({"tradable": [True] * len(idx)}, index=idx)
        ctx = Context()
        ctx = ctx.with_panel("alpha_panel", alpha)
        return ctx.with_panel("tradable_panel", tradable)

    def test_computes(self) -> None:
        ctx = self._make_alpha_ctx()
        comp = EqualWeightPortfolioComponent(n_stocks=5)
        result = comp(ctx)
        assert isinstance(result, pd.DataFrame)
        assert "weight" in result.columns
        assert len(result) > 0

    def test_lifecycle(self) -> None:
        comp = EqualWeightPortfolioComponent()
        assert comp.meta.lifecycle == "EXPERIMENTAL"

    def test_missing_panel(self) -> None:
        comp = EqualWeightPortfolioComponent()
        with pytest.raises(KeyError):
            comp(Context())


# =========================================================================
# PortfolioBuilder (utility class, moved to backtesting/portfolio/builder.py
# in T2 — kept here as a thin sanity check that QPOptimizerComponent's
# dependency still behaves as expected from the ml side)
# =========================================================================


class TestQPOptimizer:
    def test_init(self) -> None:
        """PortfolioBuilder should initialize without error."""
        opt = PortfolioBuilder()
        assert opt is not None

    def test_default_params(self) -> None:
        opt = PortfolioBuilder()
        assert opt.lambda_risk == 1.0
        assert opt.max_single_weight == 0.03

    def _make_alpha(self, n: int = 20) -> tuple[pd.Series, pd.Series]:
        np.random.seed(42)
        alpha = pd.Series(np.random.randn(n), index=[f"S{i}" for i in range(n)])
        tradable = pd.Series(True, index=alpha.index)
        return alpha, tradable

    def test_solves_with_cvxpy(self) -> None:
        """Sanity check: with cvxpy/osqp installed, build() succeeds and
        returns valid weights (no silent fallback in the way)."""
        alpha, tradable = self._make_alpha()
        opt = PortfolioBuilder(max_single_weight=0.2)
        weights = opt.build(alpha, tradable_mask=tradable).weights
        assert isinstance(weights, pd.Series)
        assert abs(weights.sum() - 1.0) < 1e-6
        assert (weights >= -1e-9).all()

    def test_solver_unavailable_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Missing cvxpy must raise SolverUnavailable, not silently return
        TopNEqualWeightOptimizer's weights."""
        monkeypatch.setitem(sys.modules, "cvxpy", None)
        alpha, tradable = self._make_alpha()
        opt = PortfolioBuilder()
        with pytest.raises(SolverUnavailable):
            opt.build(alpha, tradable_mask=tradable)

    def test_infeasible_constraints_raises(self) -> None:
        """Mutually exclusive constraints (sum(w)=1 but n * max_single_weight
        < 1) must raise InfeasibleConstraints, not silently equal-weight."""
        alpha, tradable = self._make_alpha(n=5)
        # 5 stocks, each capped at 10% -> max attainable sum is 50% < 1.
        opt = PortfolioBuilder(max_single_weight=0.10)
        with pytest.raises(InfeasibleConstraints):
            opt.build(alpha, tradable_mask=tradable)

    def test_solver_failed_when_w_value_none(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """If the solver runs but leaves w.value unset (no usable solution)
        without an infeasible status, raise generic SolverFailed."""
        import cvxpy as cp

        def _no_op_solve(*_args: object, **_kwargs: object) -> None:
            return None

        monkeypatch.setattr(cp.Problem, "solve", _no_op_solve)
        alpha, tradable = self._make_alpha()
        opt = PortfolioBuilder()
        with pytest.raises(SolverFailed) as excinfo:
            opt.build(alpha, tradable_mask=tradable)
        assert not issubclass(excinfo.type, InfeasibleConstraints)


# =========================================================================
# QPOptimizerComponent (platform Component wrapper)
# =========================================================================


class TestQPOptimizerComponent:
    def _make_alpha_ctx(self) -> Context:
        dates = pd.date_range("2024-01-01", periods=3, freq="D")
        symbols = [f"S{i}" for i in range(20)]
        idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
        np.random.seed(42)
        alpha = pd.DataFrame({"score": np.random.randn(len(idx))}, index=idx)
        tradable = pd.DataFrame({"tradable": [True] * len(idx)}, index=idx)
        ctx = Context()
        ctx = ctx.with_panel("alpha_panel", alpha)
        return ctx.with_panel("tradable_panel", tradable)

    def test_computes(self) -> None:
        # cvxpy/osqp are required dependencies (T1_solver_dependency.md) —
        # QPOptimizerComponent must solve and return real weights, not
        # silently degrade to equal-weight.
        ctx = self._make_alpha_ctx()
        comp = QPOptimizerComponent()
        result = comp(ctx)
        assert isinstance(result, pd.DataFrame)
        assert "weight" in result.columns
        assert len(result) > 0

    def test_lifecycle(self) -> None:
        comp = QPOptimizerComponent()
        assert comp.meta.lifecycle == "PERIPHERY"
