"""QP 组合优化组件测试（ADR-0014 移出主链）。

等权建仓部分留在 ``tests/ml_platform/test_portfolio.py``——它属于建仓层，
不是组合优化。
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import pytest

from analysis_v2.core.exceptions import (
    InfeasibleConstraints,
    SolverFailed,
    SolverUnavailable,
)
from analysis_v2.ml.platform import Context, registry
from portfolio_lab.ml_portfolio import QPOptimizerComponent
from portfolio_lab.portfolio.builder import PortfolioBuilder
from portfolio_lab.portfolio.constraints import ConstraintSet
from portfolio_lab.tests.portfolio_fixtures import make_identity_risk_model


# =========================================================================
# PortfolioBuilder (utility class, moved to backtesting/portfolio/builder.py
# in T2, ConstraintSet-driven since T4 — kept here as a thin sanity check
# that QPOptimizerComponent's dependency still behaves as expected from the
# ml side). See tests/backtesting/ for the full T4 test suite (constraint
# translation, factor-structure equivalence, scale, diagnostics, legacy
# parity).
# =========================================================================


class TestQPOptimizer:
    def test_init(self) -> None:
        """PortfolioBuilder should initialize without error."""
        opt = PortfolioBuilder(ConstraintSet())
        assert opt is not None

    def test_default_params(self) -> None:
        cs = ConstraintSet(abs_stock_cap=0.03)
        opt = PortfolioBuilder(cs)
        assert opt.constraints == cs

    def _make_alpha(self, n: int = 20) -> tuple[pd.Series, pd.Series]:
        np.random.seed(42)
        alpha = pd.Series(np.random.randn(n), index=[f"S{i}" for i in range(n)])
        tradable = pd.Series(True, index=alpha.index)
        return alpha, tradable

    def test_solves_with_cvxpy(self) -> None:
        """Sanity check: with cvxpy/osqp installed, build() succeeds and
        returns valid weights (no silent fallback in the way)."""
        alpha, tradable = self._make_alpha()
        risk_model = make_identity_risk_model(list(alpha.index), np.eye(len(alpha)))
        opt = PortfolioBuilder(ConstraintSet(abs_stock_cap=0.2))
        weights = opt.build(alpha, risk_model, tradable=tradable).weights
        assert isinstance(weights, pd.Series)
        assert abs(weights.sum() - 1.0) < 1e-6
        assert (weights >= -1e-9).all()

    def test_solver_unavailable_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Missing cvxpy must raise SolverUnavailable, not silently return
        TopNEqualWeightOptimizer's weights."""
        monkeypatch.setitem(sys.modules, "cvxpy", None)
        alpha, tradable = self._make_alpha()
        risk_model = make_identity_risk_model(list(alpha.index), np.eye(len(alpha)))
        opt = PortfolioBuilder(ConstraintSet())
        with pytest.raises(SolverUnavailable):
            opt.build(alpha, risk_model, tradable=tradable)

    def test_infeasible_constraints_raises(self) -> None:
        """Mutually exclusive constraints (sum(w)=1 but n * abs_stock_cap
        < 1) must raise InfeasibleConstraints, not silently equal-weight."""
        alpha, tradable = self._make_alpha(n=5)
        risk_model = make_identity_risk_model(list(alpha.index), np.eye(len(alpha)))
        # 5 stocks, each capped at 10% -> max attainable sum is 50% < 1.
        opt = PortfolioBuilder(ConstraintSet(abs_stock_cap=0.10))
        with pytest.raises(InfeasibleConstraints):
            opt.build(alpha, risk_model, tradable=tradable)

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
        risk_model = make_identity_risk_model(list(alpha.index), np.eye(len(alpha)))
        opt = PortfolioBuilder(ConstraintSet())
        with pytest.raises(SolverFailed) as excinfo:
            opt.build(alpha, risk_model, tradable=tradable)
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
